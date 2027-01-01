#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/audio/bits.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    namespace {
        enum class elsewhere : std::uint8_t { something };

        auto bytes_of(std::initializer_list<std::uint8_t> values) -> std::vector<std::byte> {
            return values |
                   std::views::transform([](std::uint8_t value) -> std::byte { return std::byte{value}; }) |
                   std::ranges::to<std::vector>();
        }

        auto sound_of(std::string codec, std::uint32_t rate, std::vector<std::byte> config = {})
            -> media::audio_stream {
            return {
                .codec = std::move(codec),
                .config = std::move(config),
                .sound = {.rate = rate},
                .time_base = {.numerator = 1, .denominator = rate},
            };
        }

        struct placed {
            media::ticks time;
            std::optional<media::ticks> duration;

            auto operator==(const placed& other) const noexcept -> bool = default;
        };

        auto written_at(std::span<const media::ticks> times, media::ticks length)
            -> std::vector<media::packet> {
            return times | std::views::transform([&](media::ticks time) -> media::packet {
                       return {.data = std::vector<std::byte>(static_cast<std::size_t>(length) * 4),
                               .time = time};
                   }) |
                   std::ranges::to<std::vector>();
        }

        struct milliseconds {
            class reader {
              private:
                std::vector<media::packet> m_packets;
                std::size_t m_next{};

              public:
                explicit reader(std::vector<media::packet> packets) noexcept
                    : m_packets(std::move(packets)) {}

                [[nodiscard]] static auto rounding() noexcept -> media::ticks { return 45; }

                auto read() -> std::expected<std::optional<media::packet>, rei::error> {
                    if (m_next == m_packets.size()) {
                        return std::nullopt;
                    }

                    return m_packets[m_next++];
                }

                auto seek(media::ticks time) -> std::expected<void, rei::error> {
                    const auto after = std::ranges::upper_bound(m_packets, time, {}, &media::packet::time);
                    m_next = after == m_packets.begin()
                                 ? 0
                                 : static_cast<std::size_t>(after - m_packets.begin()) - 1;
                    return {};
                }
            };

            class file {
              private:
                std::vector<media::track_info> m_tracks;
                std::vector<media::packet> m_packets;

              public:
                explicit file(std::vector<media::packet> packets) : m_packets(std::move(packets)) {
                    auto stream = sound_of("pcm_s16le", 44'100);
                    stream.preroll = 2'048;
                    m_tracks.push_back({.stream = std::move(stream)});
                }

                [[nodiscard]] auto tracks() const noexcept -> std::span<const media::track_info> {
                    return m_tracks;
                }

                [[nodiscard]] auto track([[maybe_unused]] std::size_t track) const
                    -> std::expected<reader, rei::error> {
                    return reader{m_packets};
                }
            };

            [[nodiscard]] static auto name() noexcept -> std::string_view { return "milliseconds"; }
            [[nodiscard]] static auto matches(std::span<const std::byte> head) noexcept -> bool {
                return !head.empty();
            }

            [[nodiscard]] static auto open([[maybe_unused]] media::file_source source)
                -> std::expected<file, rei::error> {
                auto times = std::vector<media::ticks>{};
                for (auto i = media::ticks{}; i < 200; i++) {
                    const auto exact = i * 1'024;
                    times.push_back(((exact * 1'000 / 44'100) * 44'100 + 500) / 1'000);
                }

                return file{written_at(times, 1'024)};
            }
        };

        auto tracks_of(std::initializer_list<media::stream> streams) -> std::vector<media::track_info> {
            return streams | std::views::transform([](const media::stream& stream) -> media::track_info {
                       return {.stream = stream};
                   }) |
                   std::ranges::to<std::vector>();
        }
    } // namespace

    TEST(media_tracks, counts_a_sound_packets_time_through_a_containers_rounding_and_after_a_seek) {
        using demuxer = media::basic_demuxer<milliseconds>;
        static_assert(media::file_demuxer<demuxer>);

        const auto opened = demuxer::open(media::file_source{bytes_of({1})});
        ASSERT_TRUE(opened) << opened.error();

        auto straight = opened->audio();
        ASSERT_TRUE(straight) << straight.error();
        for (auto i = media::ticks{}; i < 200; i++) {
            const auto packet = straight->read();
            ASSERT_TRUE(packet && *packet);
            EXPECT_EQ((*packet)->time, i * 1'024);
            EXPECT_EQ((*packet)->duration, 1'024);
        }

        auto jumping = opened->audio();
        ASSERT_TRUE(jumping) << jumping.error();
        for (const auto target : std::to_array<media::ticks>({150'000, 2'048, 0, 99'999})) {
            ASSERT_TRUE(jumping->seek(target));
            const auto packet = jumping->read();
            ASSERT_TRUE(packet && *packet);
            EXPECT_EQ((*packet)->time % 1'024, 0) << target;
            EXPECT_LE((*packet)->time, std::max<media::ticks>(target - 1'024, 0)) << target;
            EXPECT_GE((*packet)->time, target - 2'048 - 2'048) << target;
        }
    }

    TEST(media_tracks, shows_containers_what_lies_behind_tags_in_front_of_a_file) {
        auto tagged = bytes_of({'I', 'D', '3', 4, 0, 0x10, 0, 0, 1, 2});
        tagged.resize(tagged.size() + 130 + 10);
        tagged.append_range(bytes_of({'I', 'D', '3', 3, 0, 0, 0, 0, 0, 1, 0xaa}));
        tagged.append_range(bytes_of({'f', 'L', 'a', 'C'}));
        EXPECT_EQ(media::detail::read_head(media::file_source{tagged}), bytes_of({'f', 'L', 'a', 'C'}));

        tagged.resize(100);
        EXPECT_EQ(media::detail::read_head(media::file_source{tagged}), std::vector<std::byte>{});
        EXPECT_EQ(media::detail::read_head(media::file_source{bytes_of({'I', 'D', '3'})}),
                  bytes_of({'I', 'D', '3'}));
    }

    TEST(media_tracks, starts_the_count_again_at_a_gap_and_after_a_packet_the_container_cuts) {
        const auto stream = sound_of("pcm_s16le", 48'000);
        auto clock = media::detail::sound_clock{0};
        auto packets =
            written_at(std::to_array<media::ticks>({-312, 700, 1'800, 9'000, 9'990, 10'100, 11'130}), 1'024);
        packets[4].duration = 100;

        auto seen = std::vector<placed>{};
        for (auto& packet : packets) {
            clock.place(stream, packet);
            seen.push_back({.time = packet.time, .duration = packet.duration});
        }
        EXPECT_EQ(seen, (std::vector<placed>{
                            {.time = -312, .duration = 1'024},
                            {.time = 712, .duration = 1'024},
                            {.time = 1'736, .duration = 1'024},
                            {.time = 9'000, .duration = 1'024},
                            {.time = 10'024, .duration = 100},
                            {.time = 10'100, .duration = 1'024},
                            {.time = 11'124, .duration = 1'024},
                        }));

        auto unknown = media::packet{.data = bytes_of({1, 2, 3}), .time = 500, .duration = 64};
        media::detail::sound_clock{0}.place(sound_of("vorbis", 48'000), unknown);
        EXPECT_EQ(unknown.time, 500);
        EXPECT_EQ(unknown.duration, 64);
    }

    TEST(media_tracks, keeps_the_hole_of_one_lost_packet_and_gives_the_exact_time_after_it) {
        const auto stream = sound_of("pcm_s16le", 48'000);
        const auto times = std::to_array<media::ticks>({0, 960, 2'880, 3'888, 5'808, 6'720});

        auto exact = media::detail::sound_clock{0};
        auto rounded = media::detail::sound_clock{48};
        auto counted = std::vector<media::ticks>{};
        auto placed_back = std::vector<media::ticks>{};
        for (auto& packet : written_at(times, 960)) {
            auto copy = packet;
            exact.place(stream, packet);
            rounded.place(stream, copy);
            counted.push_back(packet.time);
            placed_back.push_back(copy.time);
        }
        EXPECT_EQ(counted, (std::vector<media::ticks>{0, 960, 2'880, 3'840, 5'808, 6'768}));
        EXPECT_EQ(placed_back, (std::vector<media::ticks>{0, 960, 2'880, 3'840, 5'760, 6'720}));
    }

    TEST(media_tracks, takes_a_containers_rounding_off_by_the_spacing_of_the_first_packets_only) {
        const auto stream = sound_of("pcm_s16le", 44'100);
        const auto found_after_a_seek = [&](std::span<const media::ticks> lengths, media::ticks time,
                                            media::ticks length) -> media::ticks {
            auto clock = media::detail::sound_clock{45};
            auto start = media::ticks{};
            for (const auto each : lengths) {
                auto packet = written_at({{start}}, each).front();
                clock.place(stream, packet);
                start += each;
            }

            clock.lose();
            auto packet = written_at({{time}}, length).front();
            clock.place(stream, packet);
            return packet.time;
        };

        const auto even = std::to_array<media::ticks>({1'024, 1'024, 1'024});
        EXPECT_EQ(found_after_a_seek(even, 9'173, 1'024), 9'216);
        EXPECT_EQ(found_after_a_seek(even, 9'173, 300), 9'216);

        const auto uneven = std::to_array<media::ticks>({1'000, 1'048, 1'000});
        EXPECT_EQ(found_after_a_seek(uneven, 6'043, 1'000), 6'043);
    }

    TEST(media_tracks, gives_packets_of_several_tracks_in_order_of_time_and_waits_for_the_slower_one) {
        auto video = media::video_stream{};
        video.time_base = {.numerator = 1, .denominator = 25};
        const auto tracks = tracks_of({video, sound_of("pcm_s16le", 48'000)});
        auto order = media::detail::interleaver{tracks};

        const auto drained = [&] -> std::vector<std::pair<std::size_t, media::ticks>> {
            auto popped = std::vector<std::pair<std::size_t, media::ticks>>{};
            while (const auto next = order.pop()) {
                popped.emplace_back(next->second, next->first.time);
            }

            return popped;
        };
        using taken = std::vector<std::pair<std::size_t, media::ticks>>;

        for (const auto& packet : written_at(std::to_array<media::ticks>({0, 960, 1'920, 2'880}), 960)) {
            order.push(packet, 1);
        }
        EXPECT_EQ(drained(), taken{});

        order.push({.data = {}, .time = 0}, 0);
        EXPECT_EQ(drained(), (taken{{1, 0}, {0, 0}}));

        order.push({.data = {}, .time = 3, .decode_time = 1}, 0);
        order.push({.data = {}, .time = 2}, 0);
        EXPECT_EQ(drained(), (taken{{1, 960}, {1, 1'920}, {0, 3}, {1, 2'880}}));

        order.finish(1);
        EXPECT_EQ(drained(), (taken{{0, 2}}));
        EXPECT_TRUE(has_error(order.check(1), media::error_code::invalid_argument, "track 1 is finished"));
        EXPECT_TRUE(has_error(order.check(2), media::error_code::invalid_argument, "there is no track 2"));

        auto alone = media::detail::interleaver{tracks};
        const auto large = std::size_t{40} << 20;
        alone.push({.data = std::vector<std::byte>(large), .time = 0}, 1);
        EXPECT_FALSE(alone.pop().has_value());
        alone.push({.data = std::vector<std::byte>(large), .time = 960}, 1);
        EXPECT_EQ(alone.pop()->first.time, 0);
        EXPECT_FALSE(alone.pop().has_value());
    }

    TEST(media_tracks, knows_how_long_a_packet_is_without_decoding_it) {
        const auto aac = bytes_of({0x11, 0x90});
        const auto high_efficiency = bytes_of({0x2b, 0x11, 0x88, 0x00});
        const auto low_delay = bytes_of({0xb9, 0x90});
        const auto alac = bytes_of({0x00, 0x00, 0x10, 0x00});
        const auto short_frames = bytes_of({0x11, 0x94});

        struct expectation {
            media::audio_stream stream;
            std::vector<std::byte> data;
            std::optional<media::ticks> length;
        };
        const auto expected = std::to_array<expectation>({
            {sound_of("pcm_s24be", 48'000), std::vector<std::byte>(60), 10},
            {sound_of("aac", 48'000, aac), {}, 1'024},
            {sound_of("aac", 48'000, high_efficiency), {}, 2'048},
            {sound_of("aac", 48'000, short_frames), {}, 960},
            {sound_of("aac", 48'000, low_delay), {}, std::nullopt},
            {sound_of("opus", 48'000), bytes_of({0xfc}), 960},
            {sound_of("opus", 48'000), bytes_of({0x78 | 1}), 1'920},
            {sound_of("opus", 48'000), bytes_of({0xe3, 0x06}), 720},
            {sound_of("opus", 48'000), bytes_of({0x1b, 0x3f}), std::nullopt},
            {sound_of("opus", 48'000), {}, std::nullopt},
            {sound_of("flac", 48'000), bytes_of({0xff, 0xf8, 0xc9, 0x18, 0x00, 0xc2}), 4'096},
            {sound_of("flac", 48'000), bytes_of({0xff, 0xf8, 0x79, 0x18, 0xc2, 0x80, 0x03, 0x1f, 0x00}), 800},
            {sound_of("mp3", 44'100), bytes_of({0xff, 0xfb, 0x90, 0x64}), 1'152},
            {sound_of("mp3", 22'050), bytes_of({0xff, 0xf3, 0x80, 0x64}), 576},
            {sound_of("ac3", 48'000), bytes_of({0x0b, 0x77, 0, 0, 0, 0}), 1'536},
            {sound_of("mp2", 48'000), bytes_of({0xff, 0xfd, 0xa4, 0x04}), 1'152},
            {sound_of("alac", 48'000, alac), bytes_of({0x20, 0x00, 0x00, 0x00}), 4'096},
            {sound_of("alac", 48'000, alac), bytes_of({0x20, 0x00, 0x10, 0x00, 0x00, 0x03, 0x20, 0x00}), 400},
            {sound_of("vorbis", 48'000), bytes_of({0}), std::nullopt},
        });
        for (auto i = 0uz; i < expected.size(); i++) {
            const auto& [stream, data, length] = expected[i];
            EXPECT_EQ(media::detail::packet_length(stream, data), length) << stream.codec << ' ' << i;
        }
    }

    TEST(media_tracks, reads_back_the_codec_records_it_writes_and_refuses_damaged_ones) {
        for (const auto& layout : {media::mono, media::stereo, media::surround_5_1, media::surround_7_1}) {
            const auto config = media::detail::write_aac_config({.rate = 44'100, .channels = layout});
            ASSERT_TRUE(config) << config.error();
            const auto read = media::detail::read_aac_config(*config);
            ASSERT_TRUE(read) << read.error();
            EXPECT_EQ(read->rate, 44'100U);
            EXPECT_EQ(media::detail::aac_layout(read->channels), layout);
        }
        EXPECT_TRUE(has_error(media::detail::write_aac_config({.rate = 44'000}),
                              media::error_code::not_supported, "at 44000 Hz"));

        auto head =
            media::detail::opus_head{.channels = 3, .pre_skip = 312, .gain = -256, .family = 1, .streams = 2};
        std::ranges::copy(std::to_array<std::uint8_t>({0, 2, 1}), head.mapping.begin());
        auto record = media::detail::write_opus_head(head);
        const auto read = media::detail::read_opus_head(record);
        ASSERT_TRUE(read) << read.error();
        EXPECT_EQ(read->pre_skip, 312);
        EXPECT_EQ(read->gain, -256);
        EXPECT_EQ(read->mapping[1], 2);

        record.back() = std::byte{3};
        EXPECT_TRUE(has_error(media::detail::read_opus_head(record), media::error_code::invalid_data,
                              "a stream it doesn't have"));
        record.pop_back();
        EXPECT_TRUE(has_error(media::detail::read_opus_head(record), media::error_code::invalid_data,
                              "ends inside its channel mapping"));

        auto projected =
            media::detail::write_opus_head({.channels = 4, .family = 3, .streams = 2, .coupled = 2});
        projected.resize(21 + 31);
        EXPECT_TRUE(has_error(media::detail::read_opus_head(projected), media::error_code::invalid_data,
                              "ends inside its demixing matrix"));
        projected.resize(21 + 32);
        const auto demixed = media::detail::read_opus_head(projected);
        ASSERT_TRUE(demixed) << demixed.error();
        EXPECT_EQ(media::detail::opus_layout(*demixed), (media::channel_layout{.count = 4, .speakers = 0}));

        const auto info = media::detail::flac_info{
            .smallest_block = 4'096,
            .largest_block = 4'096,
            .largest_frame = 0xabcdef,
            .rate = 655'350,
            .channels = 8,
            .depth = 32,
            .samples = 0xf'1234'5678,
        };
        const auto streaminfo = media::detail::read_flac_info(media::detail::write_flac_info(info));
        ASSERT_TRUE(streaminfo) << streaminfo.error();
        EXPECT_EQ(streaminfo->largest_frame, 0xabcdefU);
        EXPECT_EQ(streaminfo->rate, 655'350U);
        EXPECT_EQ(streaminfo->channels, 8);
        EXPECT_EQ(streaminfo->depth, 32);
        EXPECT_EQ(streaminfo->samples, 0xf'1234'5678U);
    }

    TEST(media_tracks, reads_bits_past_the_end_as_zeros_and_says_so) {
        auto written = std::vector<std::byte>{};
        auto into = media::detail::bit_writer{written};
        into.bits(0x5, 3);
        into.bits(0xdead'beef, 32);
        into.zeros(40);
        into.bits(1, 1);
        into.align();
        EXPECT_EQ(written.size(), 10uz);

        auto bits = media::detail::fast_bit_reader{written};
        EXPECT_EQ(bits.signed_bits(3), -3);
        EXPECT_EQ(bits.bits(32), 0xdead'beefU);
        EXPECT_EQ(bits.zeros(), 40U);
        EXPECT_EQ(bits.position(), 76uz);
        bits.align();
        EXPECT_EQ(bits.position(), 80uz);
        EXPECT_FALSE(bits.overran());
        EXPECT_EQ(bits.bits(5), 0U);
        EXPECT_TRUE(bits.overran());
        EXPECT_EQ(media::detail::fast_bit_reader{{}}.bits(32), 0U);
    }

    TEST(media_tracks, reads_rice_codes_of_any_length_up_to_the_last_bit) {
        constexpr auto parameters = std::to_array<std::uint32_t>({0, 1, 5, 14, 30});
        constexpr auto quotients = std::to_array<std::uint32_t>({0, 7, 16, 31, 32, 33, 95});

        auto written = std::vector<std::byte>{};
        auto into = media::detail::bit_writer{written};
        for (const auto parameter : parameters) {
            for (const auto quotient : quotients) {
                into.zeros(quotient);
                into.bits(1, 1);
                into.bits(0x2aaa'aaab, parameter);
            }
        }

        const auto end = into.position();
        into.align();
        auto bits = media::detail::fast_bit_reader{written};
        for (const auto parameter : parameters) {
            const auto rest = 0x2aaa'aaabULL & ((1ULL << parameter) - 1);
            for (const auto quotient : quotients) {
                EXPECT_EQ(bits.rice(parameter), (std::uint64_t{quotient} << parameter) | rest)
                    << parameter << ", " << quotient;
            }
        }

        EXPECT_EQ(bits.position(), end);
        EXPECT_FALSE(bits.overran());
        static_cast<void>(bits.rice(5));
        EXPECT_TRUE(bits.overran());
    }

    TEST(media_tracks, reads_a_file_source_at_any_offset_from_memory_and_from_disk) {
        auto kept = bytes_of({1, 2, 3, 4, 5});
        const auto path = scratch() / "source.bin";
        ASSERT_TRUE(media::file_sink::create(path)->write(0, kept));
        auto disk = media::file_source::open(path);
        ASSERT_TRUE(disk) << disk.error();

        auto sources = std::vector<media::file_source>{};
        sources.push_back(std::move(*disk));
        sources.emplace_back(std::move(kept));
        for (const auto& source : sources) {
            auto into = std::array<std::byte, 3>{};
            EXPECT_EQ(source.size(), 5U);
            EXPECT_EQ(source.read(3, into), 2uz);
            EXPECT_EQ(into[1], std::byte{5});
            EXPECT_EQ(source.read(0, into), 3uz);
            EXPECT_EQ(into[0], std::byte{1});
            EXPECT_EQ(source.read(std::numeric_limits<std::uint64_t>::max(), into), 0uz);
        }
        EXPECT_FALSE(media::file_source::open(scratch() / "nowhere.bin"));
        EXPECT_FALSE(media::file_source::open(scratch()));
    }

    TEST(media_tracks, enums_are_printed_by_name) {
        static_assert(std::formattable<media::pixel_format, char> &&
                      std::formattable<std::vector<media::chroma_siting>, char>);
        static_assert(!std::formattable<tests::elsewhere, char>);

        EXPECT_EQ(std::format("{} {} {}", media::matrix::bt2020, media::range::limited, media::transfer::pq),
                  "bt2020 limited pq");
        EXPECT_EQ(std::format("[{:>6}]", media::frame_format::nv12), "[  nv12]");
        EXPECT_EQ(std::format("{}", static_cast<media::primaries>(22)), "22");
    }
} // namespace rei::media::tests
