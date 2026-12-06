#include <array>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <ios>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/mp4.hpp"

namespace elsewhere {
    namespace media = rei::media;

    struct still {
        class reader {
          private:
            media::video_stream m_video{.codec = "still"};
            std::vector<std::byte> m_frame;
            bool m_done{};

          public:
            explicit reader(std::vector<std::byte> frame) noexcept : m_frame(std::move(frame)) {}

            [[nodiscard]] auto video() const noexcept -> const media::video_stream& { return m_video; }

            auto read() -> std::expected<std::optional<media::packet>, rei::error> {
                if (m_done) {
                    return std::nullopt;
                }

                m_done = true;
                return media::packet{.data = m_frame, .key = true};
            }

            auto seek([[maybe_unused]] media::ticks time) -> std::expected<void, rei::error> {
                m_done = false;
                return {};
            }
        };

        [[nodiscard]] static auto name() noexcept -> std::string_view { return "still"; }

        [[nodiscard]] static auto matches(std::span<const std::byte> head) noexcept -> bool {
            return head.size() >= 4 && std::ranges::equal(head.first(4), std::as_bytes(std::span{"STIL", 4}));
        }

        [[nodiscard]] static auto open(media::file_source source) -> std::expected<reader, rei::error> {
            auto frame = std::vector<std::byte>(*source.size() - 4);
            return source.read(4, frame).transform(
                [&]([[maybe_unused]] std::size_t count) -> reader { return reader{std::move(frame)}; });
        }
    };
} // namespace elsewhere

namespace rei::media::tests {
    namespace {
        using namespace std::chrono_literals;
        using demuxer = media::basic_demuxer<media::mp4>;
        using timing = std::tuple<media::ticks, std::optional<media::ticks>, media::ticks, bool>;

        static_assert(media::byte_source<media::file_source> && !std::copyable<media::file_source>);
        static_assert(media::readable_container<media::mp4> && media::readable_container<elsewhere::still>);
        static_assert(std::movable<demuxer> && !std::copyable<demuxer>);

        constexpr auto stored = std::to_array<std::uint8_t>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14});

        auto field(std::uint64_t value, std::size_t width) -> std::vector<std::byte> {
            auto bytes = std::vector<std::byte>(width);
            for (auto i = 0uz; i < width; i++) {
                bytes[width - 1 - i] = static_cast<std::byte>((value >> (8 * i)) & 0xff);
            }

            return bytes;
        }

        auto words(std::initializer_list<std::uint32_t> values) -> std::vector<std::byte> {
            auto bytes = std::vector<std::byte>{};
            for (const auto value : values) {
                bytes.append_range(field(value, 4));
            }

            return bytes;
        }

        auto text(std::string_view value) -> std::vector<std::byte> {
            return std::as_bytes(std::span{value}) | std::ranges::to<std::vector>();
        }

        auto box(std::string_view type, std::initializer_list<std::vector<std::byte>> parts)
            -> std::vector<std::byte> {
            auto payload = std::vector<std::byte>{};
            for (const auto& part : parts) {
                payload.append_range(part);
            }

            auto made = field(payload.size() + 8, 4);
            made.append_range(text(type));
            made.append_range(payload);
            return made;
        }

        auto visual(std::string_view type, std::initializer_list<std::vector<std::byte>> children)
            -> std::vector<std::byte> {
            auto fields = std::vector<std::byte>(24);
            fields.append_range(field(64, 2));
            fields.append_range(field(48, 2));
            fields.resize(78);
            for (const auto& child : children) {
                fields.append_range(child);
            }

            return box(type, {fields});
        }

        struct movie {
            std::vector<std::byte> entry = visual("av01", {box("av1C", {words({0x81000c00})})});
            std::vector<std::byte> stts = box("stts", {words({0, 1, 4, 100})});
            std::vector<std::byte> ctts{};
            std::vector<std::byte> stsc = box("stsc", {words({0, 1, 1, 2, 1})});
            std::vector<std::byte> sizes = box("stsz", {words({0, 0, 4, 3, 5, 2, 4})});
            std::vector<std::byte> chunks = box("stco", {words({0, 2, 32, 40})});
            std::vector<std::byte> stss = box("stss", {words({0, 2, 1, 3})});
            std::vector<std::byte> edts{};
            std::vector<std::byte> mvex{};
            std::array<std::uint32_t, 4> matrix{0x10000, 0, 0, 0x10000};
            std::uint32_t timescale{1000};
            std::uint32_t movie_timescale{1000};
            bool large{};
        };

        auto file(const movie& from) -> std::vector<std::byte> {
            const auto& turn = from.matrix;
            const auto matrix = words({turn[0], turn[1], 0, turn[2], turn[3], 0, 0, 0, 0x40000000});
            const auto tkhd = box("tkhd", {words({0, 0, 0, 1, 0, 0, 0, 0, 0, 0}), matrix, words({0, 0})});
            const auto mdhd = box("mdhd", {words({0, 0, 0, from.timescale, 0, 0})});
            const auto hdlr = box("hdlr", {words({0, 0}), text("vide"), words({0, 0, 0})});
            const auto stsd = box("stsd", {words({0, 1}), from.entry});
            const auto stbl =
                box("stbl", {stsd, from.stts, from.ctts, from.stsc, from.sizes, from.chunks, from.stss});
            const auto mdia = box("mdia", {mdhd, hdlr, box("minf", {stbl})});
            const auto mvhd = box("mvhd", {words({0, 0, 0, from.movie_timescale, 0})});
            auto moov = box("moov", {mvhd, from.mvex, box("trak", {tkhd, from.edts, mdia})});

            const auto payload = std::as_bytes(std::span{stored}) | std::ranges::to<std::vector>();
            auto bytes = box("ftyp", {text("isom"), words({0})});
            if (from.large) {
                bytes.append_range(words({1}));
                bytes.append_range(text("mdat"));
                bytes.append_range(field(16 + payload.size(), 8));
                bytes.append_range(payload);
                std::ranges::fill(std::span{moov}.first(4), std::byte{});
            } else {
                bytes.append_range(box("free", {}));
                bytes.append_range(box("mdat", {payload}));
            }

            bytes.append_range(moov);
            return bytes;
        }

        auto written(std::string_view name, std::span<const std::byte> bytes) -> std::filesystem::path {
            const auto path = scratch() / name;
            auto output = std::ofstream{path, std::ios::binary | std::ios::trunc};
            output.write(reinterpret_cast<const char*>(bytes.data()),
                         static_cast<std::streamsize>(bytes.size()));
            EXPECT_TRUE(output.good()) << path;

            return path;
        }

        auto drained(demuxer& opened) -> std::vector<media::packet> {
            auto packets = std::vector<media::packet>{};
            while (true) {
                auto packet = opened.read();
                EXPECT_TRUE(packet) << packet.error();
                if (!packet || !*packet) {
                    return packets;
                }

                packets.push_back(std::move(**packet));
            }
        }

        auto timings(std::span<const media::packet> packets) -> std::vector<timing> {
            return packets | std::views::transform([](const media::packet& packet) -> timing {
                       return {packet.time, packet.decode_time, packet.duration, packet.key};
                   }) |
                   std::ranges::to<std::vector>();
        }

        auto adler(std::span<const std::byte> bytes) -> std::uint32_t {
            auto low = std::uint32_t{};
            auto high = std::uint32_t{};
            for (const auto byte : bytes) {
                low = (low + std::to_integer<std::uint32_t>(byte)) % 65521;
                high = (high + low) % 65521;
            }

            return (high << 16) | low;
        }

        struct fixture_stream {
            std::string_view name;
            std::string_view codec;
            std::uint32_t width;
            std::uint32_t height;
            media::frame_format format;
            media::color_space color;
            media::matrix matrix;
            media::range range;
            media::orientation orientation;
            std::uint32_t timescale;
            media::ticks duration;
        };

        constexpr auto unspecified = media::color_space{
            .primaries = media::primaries::unspecified,
            .transfer = media::transfer::unspecified,
        };
        constexpr auto bt709 =
            media::color_space{.primaries = media::primaries::bt709, .transfer = media::transfer::bt709};

        constexpr auto fixtures = std::to_array<fixture_stream>({
            {
                .name = "av1_8bit",
                .codec = "av1",
                .width = 176,
                .height = 144,
                .format = media::frame_format::nv12,
                .color = unspecified,
                .matrix = media::matrix::unspecified,
                .range = media::range::limited,
                .orientation = media::orientation::upright,
                .timescale = 10240,
                .duration = 24576,
            },
            {
                .name = "av1_10bit",
                .codec = "av1",
                .width = 192,
                .height = 136,
                .format = media::frame_format::p010,
                .color = bt709,
                .matrix = media::matrix::bt709,
                .range = media::range::full,
                .orientation = media::orientation::upright,
                .timescale = 10240,
                .duration = 24576,
            },
            {
                .name = "av1_odd",
                .codec = "av1",
                .width = 116,
                .height = 68,
                .format = media::frame_format::nv12,
                .color = unspecified,
                .matrix = media::matrix::unspecified,
                .range = media::range::limited,
                .orientation = media::orientation::upright,
                .timescale = 10240,
                .duration = 24576,
            },
            {
                .name = "h264_bframes",
                .codec = "h264",
                .width = 192,
                .height = 128,
                .format = media::frame_format::nv12,
                .color = bt709,
                .matrix = media::matrix::bt709,
                .range = media::range::limited,
                .orientation = media::orientation::rotated_270,
                .timescale = 30000,
                .duration = 24024,
            },
            {
                .name = "h265_10bit",
                .codec = "h265",
                .width = 192,
                .height = 128,
                .format = media::frame_format::p010,
                .color = media::rec2020_pq,
                .matrix = media::matrix::bt2020,
                .range = media::range::limited,
                .orientation = media::orientation::upright,
                .timescale = 12800,
                .duration = 12288,
            },
        });
    } // namespace

    TEST(media_time_base, rounds_durations_up_and_ticks_down_so_a_tick_survives_the_round_trip) {
        const auto ntsc = media::time_base{.numerator = 1, .denominator = 30000};
        EXPECT_EQ(ntsc.to_duration(1001), 33'366'667ns);
        EXPECT_EQ(ntsc.to_ticks(33'366'667ns), 1001);
        EXPECT_EQ(ntsc.to_ticks(33'366'666ns), 1000);
        EXPECT_EQ(ntsc.to_duration(-1001), -33'366'666ns);
        EXPECT_EQ(ntsc.to_ticks(-33'366'667ns), -1002);

        const auto frames = media::time_base{.numerator = 1001, .denominator = 30000};
        EXPECT_EQ(frames.to_duration(270'000'000), 9'009'000'000'000'000ns);
        EXPECT_EQ(frames.to_ticks(9'009'000'000'000'000ns), 270'000'000);

        const auto mpeg = media::time_base{.numerator = 1, .denominator = 90000};
        const auto coarse = media::time_base{.numerator = 7, .denominator = 3};
        for (const auto base : {ntsc, frames, mpeg, coarse}) {
            for (const auto time : std::initializer_list<media::ticks>{-123'456'789, -1, 0, 1, 1 << 30}) {
                EXPECT_EQ(base.to_ticks(base.to_duration(time)), time)
                    << base.numerator << '/' << base.denominator;
            }
        }
    }

    TEST(media_time_base, saturates_what_doesnt_fit_and_never_divides_by_zero) {
        constexpr auto most = std::numeric_limits<media::ticks>::max();
        constexpr auto least = std::numeric_limits<media::ticks>::min();

        const auto nanoseconds = media::time_base{.numerator = 1, .denominator = 1'000'000'000};
        EXPECT_EQ(nanoseconds.to_duration(most).count(), most);
        EXPECT_EQ(nanoseconds.to_duration(least).count(), least);
        EXPECT_EQ(nanoseconds.to_ticks(std::chrono::nanoseconds{least}), least);

        const auto seconds = media::time_base{};
        EXPECT_EQ(seconds.to_duration(most), std::chrono::nanoseconds::max());
        EXPECT_EQ(seconds.to_duration(least), std::chrono::nanoseconds::min());
        EXPECT_EQ(seconds.to_duration(9'223'372'036), 9'223'372'036'000'000'000ns);
        EXPECT_EQ(seconds.to_duration(9'223'372'037), std::chrono::nanoseconds::max());

        const auto finest = media::time_base{.numerator = 1, .denominator = 0xffffffff};
        const auto coarsest = media::time_base{.numerator = 0xffffffff, .denominator = 1};
        EXPECT_EQ(finest.to_ticks(std::chrono::nanoseconds::max()), most);
        EXPECT_EQ(finest.to_ticks(std::chrono::nanoseconds::min()), least);
        EXPECT_EQ(coarsest.to_ticks(std::chrono::nanoseconds::max()), 2);
        EXPECT_EQ(coarsest.to_ticks(std::chrono::nanoseconds::min()), -3);

        const auto broken = media::time_base{.numerator = 1, .denominator = 0};
        EXPECT_EQ(broken.to_duration(5), std::chrono::nanoseconds::max());
        EXPECT_EQ(broken.to_duration(-5), std::chrono::nanoseconds::min());
        EXPECT_EQ(broken.to_duration(0), 0ns);
        EXPECT_EQ(media::time_base{.numerator = 0}.to_duration(5), 0ns);
        EXPECT_EQ(media::time_base{.numerator = 0}.to_ticks(5ns), most);
    }

    TEST(media_demuxer, tries_the_listed_containers_in_order_and_names_the_file_in_its_errors) {
        using either = media::basic_demuxer<elsewhere::still, media::mp4>;
        static_assert(media::file_demuxer<either>);
        static_assert(!media::file_demuxer<media::mp4::reader>);

        auto frame = text("STIL");
        frame.append_range(words({0x01020304}));
        auto still = either::open(written("frame.still", frame));
        ASSERT_TRUE(still) << still.error();
        EXPECT_EQ(still->format(), "still");
        EXPECT_EQ(still->video().codec, "still");
        EXPECT_EQ(still->read()->value().data, words({0x01020304}));
        EXPECT_FALSE(still->read()->has_value());
        ASSERT_TRUE(still->seek(0));
        EXPECT_TRUE(still->read()->has_value());

        auto movie = either::open(fixture("av1_8bit.mp4"));
        ASSERT_TRUE(movie) << movie.error();
        auto moved = std::move(*movie);
        EXPECT_EQ(moved.format(), "mp4");
        EXPECT_EQ(moved.video().codec, "av1");

        const auto prose = written("prose.mp4", text("not a video at all"));
        EXPECT_TRUE(has_error(either::open(prose), media::error_code::unknown_format,
                              "prose.mp4: none of still, mp4 recognises it"));
        EXPECT_TRUE(
            has_error(demuxer::open(prose), media::error_code::unknown_format, "prose.mp4: not a mp4"));
        EXPECT_TRUE(has_error(demuxer::open(written("empty.mp4", {})), media::error_code::unknown_format,
                              "empty.mp4: not a mp4"));
        EXPECT_TRUE(has_error(demuxer::open(scratch() / "missing.mp4"), std::errc::no_such_file_or_directory,
                              "missing.mp4"));
        EXPECT_TRUE(has_error(demuxer::open(scratch()), std::errc::is_a_directory, scratch().string()));
    }

    TEST(media_mp4, reads_every_fixtures_packets_and_stream_as_ffmpeg_reports_them) {
        for (const auto& expected : fixtures) {
            SCOPED_TRACE(expected.name);
            auto opened = demuxer::open(fixture(std::string{expected.name} + ".mp4"));
            ASSERT_TRUE(opened) << opened.error();

            const auto& video = opened->video();
            EXPECT_EQ(video.codec, expected.codec);
            EXPECT_EQ(video.frames.width, expected.width);
            EXPECT_EQ(video.frames.height, expected.height);
            EXPECT_EQ(video.frames.format, expected.format);
            EXPECT_EQ(video.frames.color, expected.color);
            EXPECT_EQ(video.frames.matrix, expected.matrix);
            EXPECT_EQ(video.frames.range, expected.range);
            EXPECT_EQ(video.orientation, expected.orientation);
            EXPECT_EQ(video.time_base.numerator, 1U);
            EXPECT_EQ(video.time_base.denominator, expected.timescale);
            EXPECT_EQ(video.duration, expected.duration);

            auto config = std::ifstream{fixture(std::string{expected.name} + ".config")};
            auto config_size = std::size_t{};
            auto config_checksum = std::uint32_t{};
            config >> config_size >> std::hex >> config_checksum;
            EXPECT_EQ(video.config.size(), config_size);
            EXPECT_EQ(adler(video.config), config_checksum);

            const auto packets = drained(*opened);
            auto lines = std::ifstream{fixture(std::string{expected.name} + ".packets")};
            auto count = 0uz;
            for (auto size = std::size_t{}; lines >> std::dec >> size; count++) {
                auto time = media::ticks{};
                auto decode_time = media::ticks{};
                auto duration = media::ticks{};
                auto key = std::uint32_t{};
                auto checksum = std::uint32_t{};
                lines >> time >> decode_time >> duration >> key >> std::hex >> checksum;
                ASSERT_LT(count, packets.size());

                const auto& packet = packets[count];
                EXPECT_EQ(packet.data.size(), size) << "packet " << count;
                EXPECT_EQ(timings(std::span{packets}.subspan(count, 1)),
                          (std::vector<timing>{{time, decode_time, duration, key != 0}}))
                    << "packet " << count;
                EXPECT_EQ(adler(packet.data), checksum) << "packet " << count;
            }

            EXPECT_EQ(count, 24uz);
            EXPECT_EQ(packets.size(), count);
            EXPECT_FALSE(opened->read()->has_value());
        }
    }

    TEST(media_mp4, seeks_to_the_keyframe_with_the_latest_time_at_or_before_the_one_asked_for) {
        for (const auto& expected : fixtures) {
            SCOPED_TRACE(expected.name);
            auto opened = demuxer::open(fixture(std::string{expected.name} + ".mp4"));
            ASSERT_TRUE(opened) << opened.error();

            const auto packets = drained(*opened);
            const auto keys =
                packets | std::views::filter([](const media::packet& packet) -> bool { return packet.key; }) |
                std::views::transform(
                    [](const media::packet& packet) -> media::ticks { return packet.time; }) |
                std::ranges::to<std::vector>();
            ASSERT_EQ(keys.size(), 3uz);

            const auto landing = [&](media::ticks time) -> media::ticks {
                EXPECT_TRUE(opened->seek(time));
                return opened->read()->value().time;
            };
            const auto wanted = [&](media::ticks time) -> media::ticks {
                auto earlier =
                    keys | std::views::filter([&](media::ticks key) -> bool { return key <= time; });
                return earlier.empty() ? keys.front() : std::ranges::max(earlier);
            };
            for (const auto& packet : packets) {
                EXPECT_EQ(landing(packet.time), wanted(packet.time)) << packet.time;
                EXPECT_EQ(landing(packet.time - 1), wanted(packet.time - 1)) << packet.time - 1;
            }

            EXPECT_EQ(landing(std::numeric_limits<media::ticks>::min()), keys.front());
            EXPECT_EQ(landing(opened->video().duration.value()), keys.back());
            EXPECT_EQ(landing(std::numeric_limits<media::ticks>::max()), keys.back());
        }
    }

    TEST(media_mp4, reads_64_bit_and_open_ended_boxes_and_every_layout_of_the_size_and_chunk_tables) {
        const auto split =
            [](std::initializer_list<std::size_t> sizes) -> std::vector<std::vector<std::byte>> {
            auto parts = std::vector<std::vector<std::byte>>{};
            auto from = 0uz;
            for (const auto size : sizes) {
                parts.push_back(std::as_bytes(std::span{stored}).subspan(from, size) |
                                std::ranges::to<std::vector>());
                from += size;
            }

            return parts;
        };

        const auto cases = std::to_array<
            std::tuple<std::string_view, movie, std::vector<std::vector<std::byte>>, std::vector<bool>>>({
            {
                "stz2-4.mp4",
                {
                    .sizes = box("stz2", {words({0, 4, 4}), field(0x3524, 2)}),
                    .chunks = box("co64", {words({0, 2}), field(32, 8), field(40, 8)}),
                    .stss = {},
                    .large = true,
                },
                split({3, 5, 2, 4}),
                {true, true, true, true},
            },
            {
                "stz2-16.mp4",
                {.sizes = box("stz2", {words({0, 16, 4}), field(0x0003000500020004, 8)})},
                split({3, 5, 2, 4}),
                {true, false, true, false},
            },
            {
                "constant.mp4",
                {.sizes = box("stsz", {words({0, 3, 4})}), .chunks = box("stco", {words({0, 2, 32, 38})})},
                split({3, 3, 3, 3}),
                {true, false, true, false},
            },
        });

        for (const auto& [name, parts, data, keys] : cases) {
            SCOPED_TRACE(name);
            auto opened = demuxer::open(written(name, file(parts)));
            ASSERT_TRUE(opened) << opened.error();

            const auto packets = drained(*opened);
            EXPECT_EQ(packets | std::views::transform(&media::packet::data) | std::ranges::to<std::vector>(),
                      data);
            EXPECT_EQ(packets | std::views::transform(&media::packet::key) | std::ranges::to<std::vector>(),
                      keys);
            EXPECT_EQ(packets | std::views::transform(&media::packet::time) | std::ranges::to<std::vector>(),
                      (std::vector<media::ticks>{0, 100, 200, 300}));
            EXPECT_EQ(opened->video().duration, 400);
        }
    }

    TEST(media_mp4, times_frames_in_presentation_order_with_negative_offsets_and_seeks_by_that_order) {
        constexpr auto back = [](std::uint32_t ticks) -> std::uint32_t { return ~ticks + 1; };
        auto opened = demuxer::open(
            written("reordered.mp4",
                    file({
                        .stts = box("stts", {words({0, 4, 1, 100, 1, 50, 1, 150, 1, 100})}),
                        .ctts = box("ctts", {words({0, 4, 1, 0, 1, 200, 1, back(50), 1, back(100)})}),
                    })));
        ASSERT_TRUE(opened) << opened.error();
        EXPECT_EQ(opened->video().duration, 350);
        EXPECT_EQ(timings(drained(*opened)), (std::vector<timing>{
                                                 {0, -100, 100, true},
                                                 {300, 0, 50, false},
                                                 {100, 50, 100, true},
                                                 {200, 200, 100, false},
                                             }));

        ASSERT_TRUE(opened->seek(300));
        EXPECT_EQ(timings(drained(*opened)),
                  (std::vector<timing>{{100, 50, 100, true}, {200, 200, 100, false}}));
        ASSERT_TRUE(opened->seek(99));
        EXPECT_EQ(drained(*opened).size(), 4uz);
    }

    TEST(media_mp4, starts_the_track_after_an_empty_edit_and_at_the_edits_media_time) {
        const auto edits = [](std::initializer_list<std::pair<std::uint64_t, std::int64_t>> entries)
            -> std::vector<std::byte> {
            auto table = words({0x01000000, static_cast<std::uint32_t>(entries.size())});
            for (const auto& [duration, start] : entries) {
                table.append_range(field(duration, 8));
                table.append_range(field(static_cast<std::uint64_t>(start), 8));
                table.append_range(words({0x10000}));
            }

            return box("edts", {box("elst", {table})});
        };

        auto opened = demuxer::open(
            written("edited.mp4", file({.edts = edits({{300, -1}, {1000, 100}}), .movie_timescale = 600})));
        ASSERT_TRUE(opened) << opened.error();
        EXPECT_EQ(opened->video().duration, 800);
        EXPECT_EQ(timings(drained(*opened)), (std::vector<timing>{
                                                 {400, 400, 100, true},
                                                 {500, 500, 100, false},
                                                 {600, 600, 100, true},
                                                 {700, 700, 100, false},
                                             }));

        EXPECT_TRUE(has_error(
            demuxer::open(written("far.mp4", file({
                                                 .edts = edits({{std::uint64_t{1} << 62, -1}, {0, 0}}),
                                                 .timescale = 0xffffffff,
                                             }))),
            media::error_code::invalid_data, "the edit list moves the track by 9223372036854775807 ticks"));
        EXPECT_TRUE(has_error(demuxer::open(written("before.mp4", file({.edts = edits({{1000, -2}})}))),
                              media::error_code::invalid_data, "the elst box has an edit at media time -2"));
    }

    TEST(media_mp4, describes_the_stream_from_its_configuration_record_colr_and_track_matrix) {
        const auto avcc = [](std::initializer_list<std::vector<std::byte>> parts) -> std::vector<std::byte> {
            return box("avcC", parts);
        };
        const auto hvcc = [](std::uint32_t formats) -> std::vector<std::byte> {
            return box("hvcC", {std::vector<std::byte>(16), field(formats, 3), std::vector<std::byte>(4)});
        };
        const auto high10 = std::vector{field(0x016e001effe1, 6), field(0x0002676e, 4), field(0x01000168, 4)};

        const auto readable =
            std::to_array<std::tuple<std::vector<std::byte>, std::string_view, media::frame_format>>({
                {visual("av01", {box("av1C", {words({0x81006c00})})}), "av1", media::frame_format::p012},
                {
                    visual("avc3", {avcc({field(0x0142001eff, 5), field(0xe000, 2)})}),
                    "h264",
                    media::frame_format::nv12,
                },
                {
                    visual("avc1", {avcc({high10[0], high10[1], high10[2], field(0xfdfafa00, 4)})}),
                    "h264",
                    media::frame_format::p010,
                },
                {visual("hev1", {hvcc(0xfdf8f8)}), "h265", media::frame_format::nv12},
            });
        for (const auto& [entry, codec, format] : readable) {
            auto opened = demuxer::open(written("format.mp4", file({.entry = entry})));
            ASSERT_TRUE(opened) << opened.error();
            EXPECT_EQ(opened->video().codec, codec);
            EXPECT_EQ(opened->video().frames.format, format) << codec;
            EXPECT_EQ(opened->video().config, std::span{entry}.subspan(94) | std::ranges::to<std::vector>());
        }

        const auto refused =
            std::to_array<std::tuple<std::vector<std::byte>, media::error_code, std::string_view>>({
                {
                    visual("avc1", {avcc({high10[0], high10[1], high10[2]})}),
                    media::error_code::not_supported,
                    "(profile 110) doesn't give its chroma format and bit depth",
                },
                {
                    visual("avc1", {avcc({high10[0], field(0x0009676e, 4)})}),
                    media::error_code::invalid_data,
                    "the avcC box's parameter sets run past its 10 bytes",
                },
                {
                    visual("av01", {box("av1C", {words({0x81001c00})})}),
                    media::error_code::not_supported,
                    "the av1 stream is 4:0:0, rei reads 4:2:0 video only",
                },
                {
                    visual("hvc1", {hvcc(0xfef8f8)}),
                    media::error_code::not_supported,
                    "the h265 stream is 4:2:2",
                },
                {
                    visual("hvc1", {hvcc(0xfdfaf8)}),
                    media::error_code::not_supported,
                    "the h265 stream has 10-bit luma and 8-bit chroma",
                },
                {visual("av01", {}), media::error_code::invalid_data, "the av01 box has no av1C box"},
            });
        for (const auto& [entry, code, mentioned] : refused) {
            EXPECT_TRUE(
                has_error(demuxer::open(written("refused.mp4", file({.entry = entry}))), code, mentioned));
        }

        const auto av1c = box("av1C", {words({0x81000c00})});
        const auto profile = box("colr", {text("prof"), words({0})});
        const auto legacy = box("colr", {text("nclc"), field(0x000100010006, 6)});
        auto tagged =
            demuxer::open(written("tagged.mp4", file({.entry = visual("av01", {av1c, profile, legacy})})));
        ASSERT_TRUE(tagged) << tagged.error();
        EXPECT_EQ(tagged->video().frames.color, bt709);
        EXPECT_EQ(tagged->video().frames.matrix, media::matrix::bt601);
        EXPECT_EQ(tagged->video().frames.range, media::range::limited);

        const auto matrices = std::to_array<std::pair<std::array<std::uint32_t, 4>, media::orientation>>({
            {{0, 0x10000, 0xffff0000, 0}, media::orientation::rotated_90},
            {{0, 0x10000, 0x10000, 0}, media::orientation::transposed},
            {{0xffff0000, 0, 0, 0x10000}, media::orientation::mirrored},
            {{0x20000, 0, 0, 0x20000}, media::orientation::upright},
            {{46341, 46341, 0xffff4afb, 46341}, media::orientation::upright},
        });
        for (const auto& [matrix, orientation] : matrices) {
            auto turned = demuxer::open(written("turned.mp4", file({.matrix = matrix})));
            ASSERT_TRUE(turned) << turned.error();
            EXPECT_EQ(turned->video().orientation, orientation) << matrix[0] << ' ' << matrix[1];
        }
    }

    TEST(media_mp4, refuses_fragmented_files_foreign_tracks_and_zero_timescales) {
        EXPECT_TRUE(has_error(
            demuxer::open(written("fragmented.mp4",
                                  file({.mvex = box("mvex", {box("trex", {words({0, 1, 1, 0, 0, 0})})})}))),
            media::error_code::not_supported, "fragmented MP4 isn't supported yet"));
        EXPECT_TRUE(
            has_error(demuxer::open(written(
                          "vp9.mp4", file({.entry = visual("vp09", {box("vpcC", {words({0x01000000})})})}))),
                      media::error_code::not_supported, "the file has no video track rei reads, only vp09"));
        EXPECT_TRUE(has_error(demuxer::open(written("still.mp4", file({.timescale = 0}))),
                              media::error_code::invalid_data, "the mdhd box has a timescale of 0"));
        EXPECT_TRUE(has_error(demuxer::open(written("frozen.mp4", file({.movie_timescale = 0}))),
                              media::error_code::invalid_data, "the mvhd box has a timescale of 0"));
    }

    TEST(media_mp4, reports_damage_saying_what_is_wrong_and_where) {
        const auto whole = file({});
        EXPECT_TRUE(has_error(demuxer::open(written("cut.mp4", std::span{whole}.first(whole.size() - 10))),
                              media::error_code::truncated, "the moov box at offset 46 is"));
        EXPECT_TRUE(has_error(demuxer::open(written("bare.mp4", std::span{whole}.first(16))),
                              media::error_code::invalid_data, "the file has no moov box"));

        const auto garbled = demuxer::open(written(
            "garbled.mp4", file({.edts = box("edts", {words({100}), text("\x1b[2J"), words({0, 0})})})));
        EXPECT_TRUE(has_error(garbled, media::error_code::invalid_data,
                              "the ?[2J box in the edts box is 100 bytes, more than the 16 left"));
        EXPECT_FALSE(garbled.error().detail().contains('\x1b'));

        const auto damaged = std::to_array<std::tuple<movie, media::error_code, std::string_view>>({
            {
                {.stss = box("stss", {words({0, 2, 1})})},
                media::error_code::invalid_data,
                "the stss box lists 2 entries of 4 bytes, more than its 4 bytes hold",
            },
            {
                {.stts = box("stts", {words({0, 1, 3, 100})})},
                media::error_code::invalid_data,
                "the stts box times 3 of the 4 samples",
            },
            {
                {.stsc = box("stsc", {words({0, 1, 2, 2, 1})})},
                media::error_code::invalid_data,
                "the stsc box's runs don't rise from chunk 1 through the 2 chunks",
            },
            {
                {.stsc = box("stsc", {words({0, 2, 1, 1, 1, 3, 1, 1})})},
                media::error_code::invalid_data,
                "the stsc box's runs don't rise from chunk 1 through the 2 chunks",
            },
            {
                {.stsc = box("stsc", {words({0, 1, 1, 2, 2})})},
                media::error_code::not_supported,
                "samples use sample description 2",
            },
            {
                {.stss = box("stss", {words({0, 1, 5})})},
                media::error_code::invalid_data,
                "the stss box names sample 5 of 4",
            },
            {
                {.sizes = box("stsz", {words({0, 1, 4'194'305})})},
                media::error_code::limit_exceeded,
                "the video track has 4194305 samples, more than the 4194304 rei indexes",
            },
        });
        for (const auto& [parts, code, mentioned] : damaged) {
            EXPECT_TRUE(has_error(demuxer::open(written("damaged.mp4", file(parts))), code, mentioned));
        }

        auto beyond =
            demuxer::open(written("beyond.mp4", file({.chunks = box("stco", {words({0, 2, 32, 4000})})})));
        ASSERT_TRUE(beyond) << beyond.error();
        EXPECT_TRUE(beyond->read()->has_value());
        EXPECT_TRUE(beyond->read()->has_value());
        EXPECT_TRUE(has_error(beyond->read(), media::error_code::truncated,
                              "sample 3 at offset 4000 is 2 bytes, past the end of the file at"));
        EXPECT_TRUE(
            has_error(beyond->read(), media::error_code::truncated, "sample 4 at offset 4002 is 4 bytes"));
        EXPECT_FALSE(beyond->read()->has_value());
    }
} // namespace rei::media::tests
