#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/media/backend/apple/encode.hpp"
#include "rei/media/backend/apple/pixel_buffer.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/clips.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/tracks.hpp"
#include "rei/media/video/detail.hpp"
#include "rei/media/video/h264.hpp"
#include "rei/media/video/h265.hpp"

namespace rei {
    namespace {
        using media::tests::has_error;

        auto moving(media::apple::pixel_buffer& picture, std::uint32_t frame) -> void {
            const auto deep = picture.format() == media::frame_format::p010;
            const auto sample = deep ? 2uz : 1uz;
            const auto width = std::size_t{picture.width()};
            const auto height = std::size_t{picture.height()};
            auto luma = std::vector<std::byte>(width * height * sample);
            for (auto row = 0uz; row < height; row++) {
                for (auto column = 0uz; column < width; column++) {
                    const auto value = ((column + (2 * row) + (3 * frame)) % 200) + 20;
                    const auto place = ((row * width) + column) * sample;
                    if (deep) {
                        luma[place] = std::byte{};
                        luma[place + 1] = static_cast<std::byte>(value);
                    } else {
                        luma[place] = static_cast<std::byte>(value);
                    }
                }
            }
            const auto chroma = std::vector(luma.size() / 2, std::byte{0x80});
            ASSERT_TRUE(picture.write(luma, chroma));
        }

        auto coded(media::apple::encode_session& session, std::uint32_t count,
                   std::span<const std::uint32_t> keys) -> std::vector<media::packet> {
            auto packets = std::vector<media::packet>{};
            for (auto i = 0U; i < count; i++) {
                auto picture = session.picture();
                EXPECT_TRUE(picture) << picture.error();
                if (!picture) {
                    return packets;
                }

                moving(*picture, i);
                auto arrived = session.encode(*picture, std::ranges::contains(keys, i));
                EXPECT_TRUE(arrived) << arrived.error();
                if (!arrived) {
                    return packets;
                }
                packets.append_range(*std::move(arrived));
            }

            auto rest = session.flush();
            EXPECT_TRUE(rest) << rest.error();
            if (rest) {
                packets.append_range(*std::move(rest));
            }

            return packets;
        }

        auto headers(const media::packet& packet) -> std::vector<std::uint32_t> {
            const auto units = media::detail::nal_units(packet.data, 4);
            EXPECT_TRUE(units) << units.error();
            if (!units) {
                return {};
            }

            return *units | std::views::transform([](const media::detail::nal_unit& unit) -> std::uint32_t {
                return std::to_integer<std::uint32_t>(unit.bytes[0]);
            }) | std::ranges::to<std::vector>();
        }

        TEST(apple_encode, h264_pictures_come_back_as_length_prefixed_packets_at_their_times) {
            if (!media::apple::encode_session::check("h264", 320, 128)) {
                GTEST_SKIP() << "this Mac has no hardware H.264 encoder";
            }

            const auto settings = media::apple::encode_settings{
                .codec = "h264",
                .width = 320,
                .height = 128,
                .tick = {.numerator = 1, .denominator = 30},
                .qp = 20,
            };
            const auto sets = media::apple::encode_session::parameter_sets(settings);
            ASSERT_TRUE(sets) << sets.error();
            const auto front = media::h264::encoder::make({}, *sets, settings.tick);
            ASSERT_TRUE(front) << front.error();
            const auto& frames = front->stream().frames;
            EXPECT_EQ(frames.width, 320U);
            EXPECT_EQ(frames.height, 128U);
            EXPECT_EQ(frames.format, media::frame_format::nv12);
            EXPECT_EQ(frames.color, settings.color);
            EXPECT_EQ(frames.matrix, media::matrix::bt709);
            EXPECT_EQ(frames.range, media::range::limited);
            EXPECT_EQ(frames.siting, media::chroma_siting::left);

            auto session = media::apple::encode_session::make(settings, *sets);
            ASSERT_TRUE(session) << session.error();
            EXPECT_EQ(session->held(), 0U);
            const auto keys = std::vector<std::uint32_t>{0, 7};
            const auto packets = coded(*session, 12, keys);
            ASSERT_EQ(packets.size(), 12U);

            auto decoder = media::h264::decoder::make(front->stream());
            ASSERT_TRUE(decoder) << decoder.error();
            auto shown = 0uz;
            for (auto i = 0uz; i < packets.size(); i++) {
                SCOPED_TRACE(i);
                const auto& packet = packets[i];
                const auto key = std::ranges::contains(keys, i);
                EXPECT_EQ(packet.time, static_cast<media::ticks>(i));
                EXPECT_EQ(packet.decode_time, static_cast<media::ticks>(i));
                EXPECT_EQ(packet.duration, 1);
                EXPECT_EQ(packet.key, key);

                const auto types = headers(packet) |
                                   std::views::transform(
                                       [](std::uint32_t header) -> std::uint32_t { return header & 0x1fU; }) |
                                   std::ranges::to<std::vector>();
                EXPECT_EQ(types, (std::vector{key ? 5U : 1U}))
                    << "a packet holds its slices, and neither parameter sets nor VideoToolbox's own SEI";

                const auto decoded = decoder->decode(packet);
                ASSERT_TRUE(decoded) << decoded.error();
                shown +=
                    static_cast<std::size_t>(std::ranges::count_if(*decoded, &media::h264::picture::shown));
            }
            shown += static_cast<std::size_t>(
                std::ranges::count_if(decoder->flush(), &media::h264::picture::shown));
            EXPECT_EQ(shown, packets.size());

            auto again = media::apple::encode_session::make(settings, *sets);
            ASSERT_TRUE(again) << again.error();
            const auto repeated = coded(*again, 12, keys);
            ASSERT_EQ(repeated.size(), packets.size());
            for (auto i = 0uz; i < packets.size(); i++) {
                EXPECT_EQ(repeated[i].data, packets[i].data)
                    << "another session codes packet " << i << " otherwise";
            }
        }

        TEST(apple_encode, reordered_pictures_decode_two_ticks_before_videotoolbox_says) {
            if (!media::apple::encode_session::check("h264", 320, 128)) {
                GTEST_SKIP() << "this Mac has no hardware H.264 encoder";
            }

            const auto settings = media::apple::encode_settings{
                .codec = "h264",
                .width = 320,
                .height = 128,
                .tick = {.numerator = 1001, .denominator = 30000},
                .qp = 24,
                .reordering = true,
                .in_flight = 1,
            };
            const auto sets = media::apple::encode_session::parameter_sets(settings);
            ASSERT_TRUE(sets) << sets.error();
            const auto front = media::h264::encoder::make({.b_frames = 3}, *sets, settings.tick);
            ASSERT_TRUE(front) << front.error();

            auto session = media::apple::encode_session::make(settings, *sets);
            ASSERT_TRUE(session) << session.error();
            EXPECT_EQ(session->held(), 3U);
            const auto packets = coded(*session, 24, std::vector<std::uint32_t>{0});
            ASSERT_EQ(packets.size(), 24U);

            auto times =
                packets | std::views::transform(&media::packet::time) | std::ranges::to<std::vector>();
            EXPECT_FALSE(std::ranges::is_sorted(times)) << "VideoToolbox coded no B pictures";
            std::ranges::sort(times);
            EXPECT_TRUE(std::ranges::equal(times, std::views::iota(media::ticks{}, media::ticks{24})));
            for (auto i = 0uz; i < packets.size(); i++) {
                SCOPED_TRACE(i);
                EXPECT_EQ(packets[i].decode_time, static_cast<media::ticks>(i) - 2);
                EXPECT_LE(packets[i].decode_time, packets[i].time);
                EXPECT_EQ(packets[i].key, i == 0);
            }

            auto decoder = media::h264::decoder::make(front->stream());
            ASSERT_TRUE(decoder) << decoder.error();
            auto shown = 0uz;
            for (const auto& packet : packets) {
                const auto decoded = decoder->decode(packet);
                ASSERT_TRUE(decoded) << decoded.error();
                shown +=
                    static_cast<std::size_t>(std::ranges::count_if(*decoded, &media::h264::picture::shown));
            }
            shown += static_cast<std::size_t>(
                std::ranges::count_if(decoder->flush(), &media::h264::picture::shown));
            EXPECT_EQ(shown, packets.size());

            auto abandoned = media::apple::encode_session::make(settings, *sets);
            ASSERT_TRUE(abandoned) << abandoned.error();
            for (auto i = 0U; i < 6U; i++) {
                auto picture = abandoned->picture();
                ASSERT_TRUE(picture) << picture.error();
                moving(*picture, i);
                ASSERT_TRUE(abandoned->encode(*picture, false));
            }
        }

        TEST(apple_encode, ten_bit_hevc_keeps_its_colour_and_records_out_of_the_parameter_sets) {
            if (!media::apple::encode_session::check("h265", 384, 128)) {
                GTEST_SKIP() << "this Mac has no hardware H.265 encoder";
            }

            const auto settings = media::apple::encode_settings{
                .codec = "h265",
                .width = 384,
                .height = 128,
                .format = media::frame_format::p010,
                .color = {.primaries = media::primaries::bt2020, .transfer = media::transfer::pq},
                .matrix = media::matrix::bt2020,
                .siting = media::chroma_siting::top_left,
                .tick = {.numerator = 1, .denominator = 25},
                .bitrate = 2'000'000,
                .mastering = media::tests::p3_display,
                .light_level = media::tests::thousand_nits,
            };
            const auto sets = media::apple::encode_session::parameter_sets(settings);
            ASSERT_TRUE(sets) << sets.error();
            const auto units = media::detail::annex_b_units(*sets);
            ASSERT_TRUE(units) << units.error();
            const auto set_types =
                *units | std::views::transform([](const media::detail::nal_unit& unit) -> std::uint32_t {
                    return std::to_integer<std::uint32_t>(unit.bytes[0]) >> 1U;
                }) |
                std::ranges::to<std::vector>();
            EXPECT_EQ(set_types, (std::vector<std::uint32_t>{32, 33, 34}));

            const auto front = media::h265::encoder::make({.bitrate = settings.bitrate}, *sets, settings.tick,
                                                          settings.mastering, settings.light_level);
            ASSERT_TRUE(front) << front.error();
            const auto& frames = front->stream().frames;
            EXPECT_EQ(frames.format, media::frame_format::p010);
            EXPECT_EQ(frames.color, settings.color);
            EXPECT_EQ(frames.matrix, media::matrix::bt2020);
            EXPECT_EQ(frames.siting, media::chroma_siting::top_left);

            auto session = media::apple::encode_session::make(settings, *sets);
            ASSERT_TRUE(session) << session.error();
            const auto packets = coded(*session, 8, std::vector<std::uint32_t>{0, 5});
            ASSERT_EQ(packets.size(), 8U);
            auto decoder = media::h265::decoder::make(front->stream());
            ASSERT_TRUE(decoder) << decoder.error();
            for (auto i = 0uz; i < packets.size(); i++) {
                SCOPED_TRACE(i);
                EXPECT_EQ(packets[i].time, static_cast<media::ticks>(i));
                EXPECT_EQ(packets[i].key, i == 0 || i == 5);
                const auto types = headers(packets[i]) |
                                   std::views::transform(
                                       [](std::uint32_t header) -> std::uint32_t { return header >> 1U; }) |
                                   std::ranges::to<std::vector>();
                EXPECT_FALSE(std::ranges::any_of(
                    types, [](std::uint32_t type) -> bool { return type >= 32 && type <= 34; }));
                EXPECT_EQ(std::ranges::contains(types, 19U) || std::ranges::contains(types, 20U),
                          packets[i].key);
                const auto decoded = decoder->decode(packets[i]);
                ASSERT_TRUE(decoded) << decoded.error();
            }
        }

        TEST(apple_encode, what_a_session_refuses) {
            if (!media::apple::encode_session::check("h264", 320, 128)) {
                GTEST_SKIP() << "this Mac has no hardware H.264 encoder";
            }

            EXPECT_TRUE(has_error(media::apple::encode_session::check("av1", 320, 128),
                                  media::error_code::not_supported, "no hardware av1 encoder"));
            EXPECT_TRUE(has_error(media::apple::encode_session::check("h264", 4112, 2160),
                                  media::error_code::not_supported,
                                  "no hardware h264 encoder for 4112x2160"));

            auto settings = media::apple::encode_settings{
                .codec = "av1",
                .width = 320,
                .height = 128,
                .tick = {.numerator = 1, .denominator = 30},
            };
            EXPECT_TRUE(has_error(media::apple::encode_session::parameter_sets(settings),
                                  media::error_code::not_supported, "h264 and h265 encoders, and av1"));

            settings.codec = "h264";
            const auto wider = media::apple::encode_session::parameter_sets(
                {.codec = "h264", .width = 384, .height = 128, .tick = settings.tick});
            ASSERT_TRUE(wider) << wider.error();
            auto session = media::apple::encode_session::make(settings, *wider);
            ASSERT_TRUE(session) << session.error();

            auto small =
                media::apple::pixel_buffer::make(media::frame_format::nv12, media::range::limited, 64, 64);
            ASSERT_TRUE(small) << small.error();
            EXPECT_TRUE(has_error(session->encode(*small, true), media::error_code::invalid_argument,
                                  "the pixel buffer is 64x64, and the session's frames are 320x128"));
            auto deep =
                media::apple::pixel_buffer::make(media::frame_format::p010, media::range::limited, 320, 128);
            ASSERT_TRUE(deep) << deep.error();
            EXPECT_TRUE(has_error(session->encode(*deep, true), media::error_code::invalid_argument,
                                  "limited-range 8-bit"));

            auto picture = session->picture();
            ASSERT_TRUE(picture) << picture.error();
            moving(*picture, 0);
            auto changed = session->encode(*picture, true);
            if (changed) {
                changed = session->flush();
            }
            EXPECT_TRUE(has_error(changed, media::error_code::invalid_data, "other parameter sets"));
        }
    } // namespace
} // namespace rei
