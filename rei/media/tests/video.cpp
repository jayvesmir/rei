#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <ios>
#include <iterator>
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

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/detail.hpp"
#include "rei/media/video/matroska.hpp"
#include "rei/media/video/mp4.hpp"

namespace elsewhere {
    namespace media = rei::media;

    struct still {
        class reader {
          private:
            std::vector<std::byte> m_frame;
            bool m_done{};

          public:
            explicit reader(std::vector<std::byte> frame) noexcept : m_frame(std::move(frame)) {}

            [[nodiscard]] static auto rounding() noexcept -> media::ticks { return 0; }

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

        class file {
          private:
            std::vector<media::track_info> m_tracks;
            std::vector<std::byte> m_frame;

          public:
            explicit file(std::vector<std::byte> frame) : m_frame(std::move(frame)) {
                auto video = media::video_stream{};
                video.codec = "still";
                m_tracks.push_back({.stream = std::move(video)});
            }

            [[nodiscard]] auto tracks() const noexcept -> std::span<const media::track_info> {
                return m_tracks;
            }

            [[nodiscard]] auto track([[maybe_unused]] std::size_t track) const
                -> std::expected<reader, rei::error> {
                return reader{m_frame};
            }
        };

        [[nodiscard]] static auto name() noexcept -> std::string_view { return "still"; }

        [[nodiscard]] static auto matches(std::span<const std::byte> head) noexcept -> bool {
            return head.size() >= 4 && std::ranges::equal(head.first(4), std::as_bytes(std::span{"STIL", 4}));
        }

        [[nodiscard]] static auto open(media::file_source source) -> std::expected<file, rei::error> {
            auto frame = std::vector<std::byte>(*source.size() - 4);
            return source.read(4, frame).transform(
                [&]([[maybe_unused]] std::size_t count) -> file { return file{std::move(frame)}; });
        }
    };
} // namespace elsewhere

namespace rei::media::tests {
    namespace {
        using namespace std::chrono_literals;
        using demuxer = media::basic_demuxer<media::mp4>;
        using both = media::basic_demuxer<media::mp4, media::matroska>;
        using muxer = media::basic_muxer<media::matroska>;
        using mp4_muxer = media::basic_muxer<media::mp4>;
        using fragmented_muxer = media::basic_muxer<media::fragmented_mp4>;
        using hybrid_muxer = media::basic_muxer<media::hybrid_mp4>;
        using timing =
            std::tuple<media::ticks, std::optional<media::ticks>, std::optional<media::ticks>, bool>;
        using leaf = std::pair<std::string, std::vector<std::byte>>;

        static_assert(media::byte_source<media::file_source> && !std::copyable<media::file_source>);
        static_assert(media::readable_container<media::mp4> && media::readable_container<media::matroska> &&
                      media::readable_container<elsewhere::still>);
        static_assert(std::copyable<both> && std::movable<both::video_track> &&
                      !std::copyable<both::video_track>);
        static_assert(media::byte_sink<media::file_sink> && !std::copyable<media::file_sink>);
        static_assert(media::writable_container<media::matroska> && media::writable_container<media::mp4>);
        static_assert(media::file_muxer<muxer> && !media::file_muxer<media::matroska::writer> &&
                      !std::copyable<muxer>);
        static_assert(media::file_muxer<media::basic_muxer<media::mp4>> &&
                      !std::copyable<media::mp4::writer>);
        static_assert(media::writable_container<media::fragmented_mp4> &&
                      media::file_muxer<media::basic_muxer<media::fragmented_mp4>> &&
                      !std::copyable<media::fragmented_mp4::writer>);
        static_assert(media::writable_container<media::hybrid_mp4> &&
                      media::file_muxer<media::basic_muxer<media::hybrid_mp4>> &&
                      !std::copyable<media::hybrid_mp4::writer>);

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

        auto contents(const std::filesystem::path& path) -> std::vector<std::byte> {
            auto input = std::ifstream{path, std::ios::binary};
            const auto bytes = std::vector<char>{std::istreambuf_iterator<char>{input}, {}};
            return std::as_bytes(std::span{bytes}) | std::ranges::to<std::vector>();
        }

        template <typename MuxerType = muxer>
        auto muxed(const std::filesystem::path& path, const media::video_stream& stream,
                   std::span<const media::packet> packets) -> MuxerType {
            auto created = MuxerType::create(path, stream);
            EXPECT_TRUE(created) << created.error();
            for (const auto& packet : packets) {
                EXPECT_TRUE(created->write(packet));
            }

            return *std::move(created);
        }

        template <typename DemuxerType> auto drained(DemuxerType& opened) -> std::vector<media::packet> {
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

        auto inside(std::span<const std::byte> bytes, std::initializer_list<std::string_view> path)
            -> std::optional<std::vector<std::byte>> {
            for (const auto type : path) {
                auto found = std::optional<std::span<const std::byte>>{};
                for (auto rest = bytes; !found && rest.size() >= 8;) {
                    const auto size = std::clamp<std::size_t>(
                        media::detail::big_endian<std::uint32_t>(rest, 0), 8, rest.size());
                    if (std::ranges::equal(rest.subspan(4, 4), std::as_bytes(std::span{type}))) {
                        found = rest.subspan(8, size - 8);
                    }

                    rest = rest.subspan(size);
                }
                if (!found) {
                    return std::nullopt;
                }

                bytes = *found;
            }

            return bytes | std::ranges::to<std::vector>();
        }

        auto begins_with(const std::optional<std::vector<std::byte>>& found,
                         std::span<const std::byte> prefix) -> testing::AssertionResult {
            if (!found) {
                return testing::AssertionFailure() << "there is no such box";
            }
            if (!has_prefix(*found, prefix)) {
                return testing::AssertionFailure() << "the box begins otherwise";
            }

            return testing::AssertionSuccess();
        }

        auto unchunked(std::span<const std::byte> bytes, std::string_view path) -> std::vector<leaf> {
            constexpr auto containers =
                std::to_array<std::string_view>({"moov", "trak", "edts", "mdia", "minf", "dinf", "stbl"});
            constexpr auto chunk_tables = std::to_array<std::string_view>({"stsc", "stco"});
            auto found = std::vector<leaf>{};
            for (auto rest = bytes; rest.size() >= 8;) {
                const auto size = std::clamp<std::size_t>(media::detail::big_endian<std::uint32_t>(rest, 0),
                                                          8, rest.size());
                const auto type = media::detail::printable(rest.subspan(4, 4));
                const auto named = std::format("{}/{}", path, type);
                if (std::ranges::contains(containers, type)) {
                    found.append_range(unchunked(rest.subspan(8, size - 8), named));
                } else if (!std::ranges::contains(chunk_tables, type)) {
                    found.emplace_back(named, rest.first(size) | std::ranges::to<std::vector>());
                }

                rest = rest.subspan(size);
            }

            return found;
        }

        auto timings(std::span<const media::packet> packets) -> std::vector<timing> {
            return packets | std::views::transform([](const media::packet& packet) -> timing {
                       return {packet.time, packet.decode_time, packet.duration, packet.key};
                   }) |
                   std::ranges::to<std::vector>();
        }

        auto rate_text(const std::optional<media::frame_rate>& rate) -> std::string {
            return rate ? std::format("{}/{}", rate->numerator, rate->denominator) : "none";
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
            std::optional<media::ticks> duration;
        };

        constexpr auto unspecified = media::color_space{
            .primaries = media::primaries::unspecified,
            .transfer = media::transfer::unspecified,
        };
        constexpr auto bt709 =
            media::color_space{.primaries = media::primaries::bt709, .transfer = media::transfer::bt709};

        constexpr auto fixtures = std::to_array<fixture_stream>({
            {
                .name = "av1_8bit.mp4",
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
                .name = "av1_10bit.mp4",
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
                .name = "av1_odd.mp4",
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
                .name = "h264_bframes.mp4",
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
                .name = "h264_tools.mp4",
                .codec = "h264",
                .width = 176,
                .height = 112,
                .format = media::frame_format::nv12,
                .color = unspecified,
                .matrix = media::matrix::unspecified,
                .range = media::range::limited,
                .orientation = media::orientation::upright,
                .timescale = 12800,
                .duration = 5120,
            },
            {
                .name = "h264_open.mp4",
                .codec = "h264",
                .width = 176,
                .height = 112,
                .format = media::frame_format::nv12,
                .color = unspecified,
                .matrix = media::matrix::unspecified,
                .range = media::range::limited,
                .orientation = media::orientation::upright,
                .timescale = 12800,
                .duration = 12800,
            },
            {
                .name = "h264_cropped.mp4",
                .codec = "h264",
                .width = 320,
                .height = 180,
                .format = media::frame_format::nv12,
                .color = unspecified,
                .matrix = media::matrix::unspecified,
                .range = media::range::limited,
                .orientation = media::orientation::upright,
                .timescale = 15360,
                .duration = 6144,
            },
            {
                .name = "h265_10bit.mp4",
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
            {
                .name = "h265_tools.mp4",
                .codec = "h265",
                .width = 176,
                .height = 112,
                .format = media::frame_format::nv12,
                .color = unspecified,
                .matrix = media::matrix::unspecified,
                .range = media::range::limited,
                .orientation = media::orientation::upright,
                .timescale = 12800,
                .duration = 12800,
            },
            {
                .name = "h264_fragmented.mp4",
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
                .name = "h265_fragmented.mp4",
                .codec = "h265",
                .width = 192,
                .height = 128,
                .format = media::frame_format::p010,
                .color = media::rec2020_pq,
                .matrix = media::matrix::bt2020,
                .range = media::range::limited,
                .orientation = media::orientation::upright,
                .timescale = 2500,
                .duration = 2600,
            },
            {
                .name = "av1_cues_last.mkv",
                .codec = "av1",
                .width = 176,
                .height = 144,
                .format = media::frame_format::nv12,
                .color = unspecified,
                .matrix = media::matrix::unspecified,
                .range = media::range::limited,
                .orientation = media::orientation::upright,
                .timescale = 1000,
                .duration = 2400,
            },
            {
                .name = "av1_cues_first.webm",
                .codec = "av1",
                .width = 192,
                .height = 136,
                .format = media::frame_format::p010,
                .color = bt709,
                .matrix = media::matrix::bt709,
                .range = media::range::full,
                .orientation = media::orientation::upright,
                .timescale = 1000,
                .duration = 2400,
            },
            {
                .name = "av1_live.webm",
                .codec = "av1",
                .width = 116,
                .height = 68,
                .format = media::frame_format::nv12,
                .color = unspecified,
                .matrix = media::matrix::unspecified,
                .range = media::range::limited,
                .orientation = media::orientation::upright,
                .timescale = 1000,
                .duration = std::nullopt,
            },
            {
                .name = "av1_groups.mkv",
                .codec = "av1",
                .width = 256,
                .height = 144,
                .format = media::frame_format::nv12,
                .color = unspecified,
                .matrix = media::matrix::unspecified,
                .range = media::range::limited,
                .orientation = media::orientation::upright,
                .timescale = 10000,
                .duration = 28000,
            },
            {
                .name = "h264_interleaved.mkv",
                .codec = "h264",
                .width = 192,
                .height = 128,
                .format = media::frame_format::nv12,
                .color = bt709,
                .matrix = media::matrix::bt709,
                .range = media::range::limited,
                .orientation = media::orientation::rotated_270,
                .timescale = 1000,
                .duration = 835,
            },
            {
                .name = "h265_pq.mkv",
                .codec = "h265",
                .width = 192,
                .height = 128,
                .format = media::frame_format::p010,
                .color = media::rec2020_pq,
                .matrix = media::matrix::bt2020,
                .range = media::range::limited,
                .orientation = media::orientation::upright,
                .timescale = 1000,
                .duration = 960,
            },
        });

        auto described(const fixture_stream& expected, std::string_view kind) -> std::filesystem::path {
            const auto name = std::string_view{expected.name};
            return fixture(std::string{name.substr(0, name.rfind('.'))} + std::string{kind});
        }

        auto optional_ticks(std::string_view token) -> std::optional<media::ticks> {
            auto value = media::ticks{};
            if (token == "N/A" ||
                std::from_chars(token.data(), token.data() + token.size(), value).ec != std::errc{}) {
                return std::nullopt;
            }

            return value;
        }

        namespace mkv {
            constexpr auto ebml = std::uint32_t{0x1A45DFA3};
            constexpr auto ebml_read_version = std::uint32_t{0x42F7};
            constexpr auto doc_type = std::uint32_t{0x4282};
            constexpr auto doc_type_read_version = std::uint32_t{0x4285};
            constexpr auto segment = std::uint32_t{0x18538067};
            constexpr auto seek_id = std::uint32_t{0x53AB};
            constexpr auto seek_position = std::uint32_t{0x53AC};
            constexpr auto info = std::uint32_t{0x1549A966};
            constexpr auto timestamp_scale = std::uint32_t{0x2AD7B1};
            constexpr auto duration = std::uint32_t{0x4489};
            constexpr auto tracks = std::uint32_t{0x1654AE6B};
            constexpr auto track_entry = std::uint32_t{0xAE};
            constexpr auto track_number = std::uint32_t{0xD7};
            constexpr auto track_type = std::uint32_t{0x83};
            constexpr auto codec_id = std::uint32_t{0x86};
            constexpr auto codec_private = std::uint32_t{0x63A2};
            constexpr auto default_duration = std::uint32_t{0x23E383};
            constexpr auto track_timestamp_scale = std::uint32_t{0x23314F};
            constexpr auto codec_delay = std::uint32_t{0x56AA};
            constexpr auto content_encodings = std::uint32_t{0x6D80};
            constexpr auto video = std::uint32_t{0xE0};
            constexpr auto pixel_width = std::uint32_t{0xB0};
            constexpr auto pixel_height = std::uint32_t{0xBA};
            constexpr auto colour = std::uint32_t{0x55B0};
            constexpr auto matrix_coefficients = std::uint32_t{0x55B1};
            constexpr auto chroma_siting_horz = std::uint32_t{0x55B7};
            constexpr auto chroma_siting_vert = std::uint32_t{0x55B8};
            constexpr auto range = std::uint32_t{0x55B9};
            constexpr auto transfer_characteristics = std::uint32_t{0x55BA};
            constexpr auto primaries = std::uint32_t{0x55BB};
            constexpr auto max_cll = std::uint32_t{0x55BC};
            constexpr auto max_fall = std::uint32_t{0x55BD};
            constexpr auto mastering_metadata = std::uint32_t{0x55D0};
            constexpr auto luminance_max = std::uint32_t{0x55D9};
            constexpr auto luminance_min = std::uint32_t{0x55DA};
            constexpr auto projection = std::uint32_t{0x7670};
            constexpr auto projection_type = std::uint32_t{0x7671};
            constexpr auto projection_pose_yaw = std::uint32_t{0x7673};
            constexpr auto projection_pose_pitch = std::uint32_t{0x7674};
            constexpr auto projection_pose_roll = std::uint32_t{0x7675};
            constexpr auto cluster = std::uint32_t{0x1F43B675};
            constexpr auto timestamp = std::uint32_t{0xE7};
            constexpr auto simple_block = std::uint32_t{0xA3};
            constexpr auto block_group = std::uint32_t{0xA0};
            constexpr auto block = std::uint32_t{0xA1};
            constexpr auto block_duration = std::uint32_t{0x9B};
            constexpr auto reference_block = std::uint32_t{0xFB};
            constexpr auto discard_padding = std::uint32_t{0x75A2};
            constexpr auto cues = std::uint32_t{0x1C53BB6B};
            constexpr auto cue_point = std::uint32_t{0xBB};
            constexpr auto cue_time = std::uint32_t{0xB3};
            constexpr auto cue_track_positions = std::uint32_t{0xB7};
            constexpr auto cue_track = std::uint32_t{0xF7};
            constexpr auto cue_cluster_position = std::uint32_t{0xF1};
            constexpr auto tags = std::uint32_t{0x1254C367};
            constexpr auto void_element = std::uint32_t{0xEC};
            constexpr auto crc = std::uint32_t{0xBF};

            auto joined(std::initializer_list<std::vector<std::byte>> parts) -> std::vector<std::byte> {
                auto bytes = std::vector<std::byte>{};
                for (const auto& part : parts) {
                    bytes.append_range(part);
                }

                return bytes;
            }

            auto element(std::uint32_t identity, std::initializer_list<std::vector<std::byte>> parts)
                -> std::vector<std::byte> {
                const auto payload = joined(parts);
                return joined({
                    field(identity, (std::bit_width(identity) + 7) / 8),
                    field(0x01, 1),
                    field(payload.size(), 7),
                    payload,
                });
            }

            auto unsized(std::uint32_t identity, std::initializer_list<std::vector<std::byte>> parts)
                -> std::vector<std::byte> {
                return joined({
                    field(identity, (std::bit_width(identity) + 7) / 8),
                    field(0x01ffffffffffffff, 8),
                    joined(parts),
                });
            }

            auto number(std::uint32_t identity, std::uint64_t value) -> std::vector<std::byte> {
                return element(identity, {field(value, 8)});
            }

            auto real(std::uint32_t identity, double value) -> std::vector<std::byte> {
                return element(identity, {field(std::bit_cast<std::uint64_t>(value), 8)});
            }

            auto frame(std::uint32_t identity, std::uint8_t track, std::int16_t offset, std::uint8_t flags,
                       std::size_t first, std::size_t count) -> std::vector<std::byte> {
                return element(identity, {
                                             field(0x80U | track, 1),
                                             field(static_cast<std::uint16_t>(offset), 2),
                                             field(flags, 1),
                                             std::as_bytes(std::span{stored}).subspan(first, count) |
                                                 std::ranges::to<std::vector>(),
                                         });
            }

            struct track_parts {
                std::uint64_t number{1};
                std::uint64_t type{1};
                std::string_view codec{"V_AV1"};
                std::vector<std::byte> record = words({0x81000c00});
                std::vector<std::byte> video{};
                std::vector<std::byte> extra{};
            };

            auto track(const track_parts& from) -> std::vector<std::byte> {
                return element(track_entry, {
                                                number(track_number, from.number),
                                                number(track_type, from.type),
                                                element(codec_id, {text(from.codec)}),
                                                element(codec_private, {from.record}),
                                                from.type == 1 ? element(video,
                                                                         {
                                                                             number(pixel_width, 64),
                                                                             number(pixel_height, 48),
                                                                             from.video,
                                                                         })
                                                               : std::vector<std::byte>{},
                                                from.extra,
                                            });
            }

            struct segment_parts {
                std::string_view doc_type{"matroska"};
                std::vector<std::byte> header{};
                std::vector<std::byte> info = number(timestamp_scale, 1'000'000);
                std::vector<std::byte> tracks = track({});
                std::vector<std::byte> body =
                    element(cluster, {number(timestamp, 0), frame(simple_block, 1, 0, 0x80, 0, 3)});
                bool streamed{};
            };

            auto file(const segment_parts& from) -> std::vector<std::byte> {
                const auto inside = {element(info, {from.info}), element(tracks, {from.tracks}), from.body};
                return joined({
                    element(ebml, {element(doc_type, {text(from.doc_type)}), from.header}),
                    from.streamed ? unsized(segment, inside) : element(segment, inside),
                });
            }
        } // namespace mkv

#if defined(__linux__)
        struct watched_syncs {
            std::vector<std::vector<std::byte>> files;
            std::vector<std::int32_t> failing_with;
        };

        auto syncs = std::optional<watched_syncs>{};

        class media_sync : public testing::Test {
          protected:
            auto SetUp() -> void override { syncs.emplace(); }

            auto TearDown() -> void override { syncs.reset(); }
        };
#endif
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
        const auto pictured = either::open(written("frame.still", frame));
        ASSERT_TRUE(pictured) << pictured.error();
        EXPECT_EQ(pictured->format(), "still");
        EXPECT_TRUE(has_error(pictured->audio(), media::error_code::not_supported, "has no audio track"));
        EXPECT_TRUE(has_error(pictured->audio(0), media::error_code::invalid_argument, "isn't audio"));
        EXPECT_TRUE(
            has_error(pictured->video(1), media::error_code::invalid_argument, "there is no track 1"));

        auto still = pictured->video();
        ASSERT_TRUE(still) << still.error();
        EXPECT_EQ(still->stream().codec, "still");
        EXPECT_EQ(still->read()->value().data, words({0x01020304}));
        EXPECT_FALSE(still->read()->has_value());
        ASSERT_TRUE(still->seek(0));
        EXPECT_TRUE(still->read()->has_value());

        auto movie = either::open(fixture("av1_8bit.mp4"));
        ASSERT_TRUE(movie) << movie.error();
        auto moved = std::move(*movie);
        EXPECT_EQ(moved.format(), "mp4");
        EXPECT_EQ(moved.video()->stream().codec, "av1");

        const auto prose = written("prose.mp4", text("not a video at all"));
        EXPECT_TRUE(has_error(video_of<either>(prose), media::error_code::unknown_format,
                              "prose.mp4: none of still, mp4 recognises it"));
        EXPECT_TRUE(
            has_error(video_of<demuxer>(prose), media::error_code::unknown_format, "prose.mp4: not a mp4"));
        EXPECT_TRUE(has_error(video_of<demuxer>(written("empty.mp4", {})), media::error_code::unknown_format,
                              "empty.mp4: not a mp4"));
        for (const auto brand : std::to_array<std::string_view>({"avif", "heic", "heix", "mif1"})) {
            const auto picture =
                written("picture.mp4", box("ftyp", {text(brand), words({0}), text("mif1miaf")}));
            EXPECT_TRUE(has_error(video_of<demuxer>(picture), media::error_code::unknown_format,
                                  "picture.mp4: not a mp4"))
                << brand;
        }
        EXPECT_TRUE(has_error(video_of<demuxer>(scratch() / "missing.mp4"),
                              std::errc::no_such_file_or_directory, "missing.mp4"));
        EXPECT_TRUE(has_error(video_of<demuxer>(scratch()), std::errc::is_a_directory, scratch().string()));
    }

    TEST(media_demuxer, reads_every_fixtures_packets_and_stream_as_ffmpeg_reports_them) {
        for (const auto& expected : fixtures) {
            SCOPED_TRACE(expected.name);
            auto opened = video_of<both>(fixture(expected.name));
            ASSERT_TRUE(opened) << opened.error();

            const auto& video = opened->stream();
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

            auto config = std::ifstream{described(expected, ".config")};
            auto config_size = std::size_t{};
            auto config_checksum = std::uint32_t{};
            config >> config_size >> std::hex >> config_checksum;
            EXPECT_EQ(video.config.size(), config_size);
            EXPECT_EQ(adler(video.config), config_checksum);

            const auto packets = drained(*opened);
            auto lines = std::ifstream{described(expected, ".packets")};
            auto count = 0uz;
            for (auto size = std::size_t{}; lines >> std::dec >> size; count++) {
                auto time = media::ticks{};
                auto decode_time = std::string{};
                auto duration = std::string{};
                auto key = std::uint32_t{};
                auto checksum = std::uint32_t{};
                lines >> time >> decode_time >> duration >> key >> std::hex >> checksum;
                ASSERT_LT(count, packets.size());

                const auto& packet = packets[count];
                EXPECT_EQ(packet.data.size(), size) << "packet " << count;
                EXPECT_EQ(timings(std::span{packets}.subspan(count, 1)),
                          (std::vector<timing>{
                              {time, optional_ticks(decode_time), optional_ticks(duration), key != 0},
                          }))
                    << "packet " << count;
                EXPECT_EQ(adler(packet.data), checksum) << "packet " << count;
            }

            EXPECT_NE(count, 0uz);
            EXPECT_EQ(packets.size(), count);
            EXPECT_FALSE(opened->read()->has_value());
        }
    }

    TEST(media_demuxer, seeks_to_the_keyframe_with_the_latest_time_at_or_before_the_one_asked_for) {
        for (const auto& expected : fixtures) {
            SCOPED_TRACE(expected.name);
            auto opened = video_of<both>(fixture(expected.name));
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
            if (const auto end = opened->stream().duration) {
                EXPECT_EQ(landing(*end), keys.back());
            }
            EXPECT_EQ(landing(std::numeric_limits<media::ticks>::max()), keys.back());
        }
    }

    TEST(media_demuxer, gives_the_rate_of_frames_that_all_last_equally_long_and_none_for_the_others) {
        const auto rate_in = [](std::string_view name, std::span<const std::byte> bytes) -> std::string {
            const auto opened = video_of<both>(written(name, bytes));
            EXPECT_TRUE(opened) << opened.error();
            return rate_text(opened ? opened->stream().rate : std::nullopt);
        };

        for (const auto& [timescale, stts, ctts, rate] : std::to_array<
                 std::tuple<std::uint32_t, std::vector<std::byte>, std::vector<std::byte>, std::string_view>>(
                 {
                     {12'288, words({0, 1, 4, 512}), {}, "24/1"},
                     {30'000, words({0, 1, 4, 1001}), {}, "30000/1001"},
                     {1000, words({0, 1, 4, 100}), words({0, 3, 1, 100, 1, 200, 2, 0}), "none"},
                     {1000, words({0, 1, 4, 100}), words({0, 4, 1, 100, 1, 300, 1, 0, 1, 0}), "10/1"},
                     {1000, words({0, 2, 3, 33, 1, 34}), {}, "none"},
                     {1000, words({0, 1, 4, 0}), {}, "none"},
                 })) {
            EXPECT_EQ(rate_in("rated.mp4", file({
                                               .stts = box("stts", {stts}),
                                               .ctts = ctts.empty() ? ctts : box("ctts", {ctts}),
                                               .timescale = timescale,
                                           })),
                      rate)
                << timescale;
        }

        for (const auto& [frame, rate] : std::to_array<std::pair<std::uint64_t, std::string_view>>({
                 {41'666'667, "24/1"},
                 {33'333'333, "30/1"},
                 {41'708'333, "24000/1001"},
                 {16'683'333, "60000/1001"},
                 {80'000'000, "25/2"},
                 {5'000'000'000, "1/5"},
                 {4'294'967'297, "none"},
             })) {
            EXPECT_EQ(
                rate_in("rated.mkv", mkv::file({.tracks = mkv::track(
                                                    {.extra = mkv::number(mkv::default_duration, frame)})})),
                rate)
                << frame;
        }
        EXPECT_EQ(rate_in("unrated.mkv", mkv::file({})), "none");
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
            auto opened = video_of<demuxer>(written(name, file(parts)));
            ASSERT_TRUE(opened) << opened.error();

            const auto packets = drained(*opened);
            EXPECT_EQ(packets | std::views::transform(&media::packet::data) | std::ranges::to<std::vector>(),
                      data);
            EXPECT_EQ(packets | std::views::transform(&media::packet::key) | std::ranges::to<std::vector>(),
                      keys);
            EXPECT_EQ(packets | std::views::transform(&media::packet::time) | std::ranges::to<std::vector>(),
                      (std::vector<media::ticks>{0, 100, 200, 300}));
            EXPECT_EQ(opened->stream().duration, 400);
        }
    }

    TEST(media_mp4, times_frames_in_presentation_order_with_negative_offsets_and_seeks_by_that_order) {
        constexpr auto back = [](std::uint32_t ticks) -> std::uint32_t { return ~ticks + 1; };
        auto opened = video_of<demuxer>(
            written("reordered.mp4",
                    file({
                        .stts = box("stts", {words({0, 4, 1, 100, 1, 50, 1, 150, 1, 100})}),
                        .ctts = box("ctts", {words({0, 4, 1, 0, 1, 200, 1, back(50), 1, back(100)})}),
                    })));
        ASSERT_TRUE(opened) << opened.error();
        EXPECT_EQ(opened->stream().duration, 350);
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

        auto opened = video_of<demuxer>(
            written("edited.mp4", file({.edts = edits({{300, -1}, {1000, 100}}), .movie_timescale = 600})));
        ASSERT_TRUE(opened) << opened.error();
        EXPECT_EQ(opened->stream().duration, 800);
        EXPECT_EQ(timings(drained(*opened)), (std::vector<timing>{
                                                 {400, 400, 100, true},
                                                 {500, 500, 100, false},
                                                 {600, 600, 100, true},
                                                 {700, 700, 100, false},
                                             }));

        EXPECT_TRUE(has_error(
            video_of<demuxer>(written("far.mp4", file({
                                                     .edts = edits({{std::uint64_t{1} << 62, -1}, {0, 0}}),
                                                     .timescale = 0xffffffff,
                                                 }))),
            media::error_code::invalid_data, "the edit list moves the track by 9223372036854775807 ticks"));
        EXPECT_TRUE(has_error(video_of<demuxer>(written("before.mp4", file({.edts = edits({{1000, -2}})}))),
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
            auto opened = video_of<demuxer>(written("format.mp4", file({.entry = entry})));
            ASSERT_TRUE(opened) << opened.error();
            EXPECT_EQ(opened->stream().codec, codec);
            EXPECT_EQ(opened->stream().frames.format, format) << codec;
            EXPECT_EQ(opened->stream().config, std::span{entry}.subspan(94) | std::ranges::to<std::vector>());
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
                    "the avcC record's parameter sets run past its 10 bytes",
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
            EXPECT_TRUE(has_error(video_of<demuxer>(written("refused.mp4", file({.entry = entry}))), code,
                                  mentioned));
        }

        const auto av1c = box("av1C", {words({0x81000c00})});
        const auto profile = box("colr", {text("prof"), words({0})});
        const auto legacy = box("colr", {text("nclc"), field(0x000100010006, 6)});
        auto tagged = video_of<demuxer>(
            written("tagged.mp4", file({.entry = visual("av01", {av1c, profile, legacy})})));
        ASSERT_TRUE(tagged) << tagged.error();
        EXPECT_EQ(tagged->stream().frames.color, bt709);
        EXPECT_EQ(tagged->stream().frames.matrix, media::matrix::bt601);
        EXPECT_EQ(tagged->stream().frames.range, media::range::limited);

        const auto matrices = std::to_array<std::pair<std::array<std::uint32_t, 4>, media::orientation>>({
            {{0, 0x10000, 0xffff0000, 0}, media::orientation::rotated_90},
            {{0, 0x10000, 0x10000, 0}, media::orientation::transposed},
            {{0xffff0000, 0, 0, 0x10000}, media::orientation::mirrored},
            {{0x20000, 0, 0, 0x20000}, media::orientation::upright},
            {{46341, 46341, 0xffff4afb, 46341}, media::orientation::upright},
        });
        for (const auto& [matrix, orientation] : matrices) {
            auto turned = video_of<demuxer>(written("turned.mp4", file({.matrix = matrix})));
            ASSERT_TRUE(turned) << turned.error();
            EXPECT_EQ(turned->stream().orientation, orientation) << matrix[0] << ' ' << matrix[1];
        }
    }

    TEST(media_mp4, refuses_foreign_tracks_and_zero_timescales) {
        EXPECT_TRUE(
            has_error(video_of<demuxer>(written(
                          "vp9.mp4", file({.entry = visual("vp09", {box("vpcC", {words({0x01000000})})})}))),
                      media::error_code::not_supported,
                      "in track 0, the video track's sample entry is vp09, which rei doesn't read"));
        EXPECT_TRUE(has_error(video_of<demuxer>(written("still.mp4", file({.timescale = 0}))),
                              media::error_code::invalid_data, "the mdhd box has a timescale of 0"));
        EXPECT_TRUE(has_error(video_of<demuxer>(written("frozen.mp4", file({.movie_timescale = 0}))),
                              media::error_code::invalid_data, "the mvhd box has a timescale of 0"));
    }

    TEST(media_mp4,
         reads_another_muxers_fragments_as_their_plain_source_and_fragments_after_the_moovs_samples) {
        auto plain = video_of<demuxer>(fixture("h264_bframes.mp4"));
        auto fragmented = video_of<demuxer>(fixture("h264_fragmented.mp4"));
        ASSERT_TRUE(plain) << plain.error();
        ASSERT_TRUE(fragmented) << fragmented.error();
        EXPECT_EQ(fragmented->stream().config, plain->stream().config);
        EXPECT_EQ(fragmented->stream().duration, plain->stream().duration);

        const auto copied = drained(*fragmented);
        const auto source = drained(*plain);
        EXPECT_EQ(timings(copied), timings(source));
        EXPECT_EQ(copied | std::views::transform(&media::packet::data) | std::ranges::to<std::vector>(),
                  source | std::views::transform(&media::packet::data) | std::ranges::to<std::vector>());

        auto both_kinds = file({.mvex = box("mvex", {box("trex", {words({0, 1, 1, 100, 3, 0x10000})})})});
        both_kinds.append_range(box("moof", {
                                                box("mfhd", {words({0, 1})}),
                                                box("traf",
                                                    {
                                                        box("tfhd", {words({1, 1}), field(32, 8)}),
                                                        box("trun", {words({0x205, 2, 0, 0, 3, 5})}),
                                                        box("trun", {words({0x201, 1, 8, 2})}),
                                                        box("trun", {words({0x200, 1, 4})}),
                                                    }),
                                            }));
        both_kinds.append_range(
            box("moof", {
                            box("mfhd", {words({0, 2})}),
                            box("traf",
                                {
                                    box("tfhd", {words({1, 1}), field(32, 8)}),
                                    box("tfdt", {words({0, 1000})}),
                                    box("trun", {words({0x01000a00, 2, 2, 100, 2, 0xffffffce})}),
                                }),
                        }));
        both_kinds.append_range(box("moof", {
                                                box("mfhd", {words({0, 3})}),
                                                box("traf",
                                                    {
                                                        box("tfhd", {words({1, 1}), field(32, 8)}),
                                                        box("trun", {words({0, 1})}),
                                                    }),
                                            }));
        both_kinds.append_range(box("moof", {
                                                box("mfhd", {words({0, 4})}),
                                                box("traf",
                                                    {
                                                        box("tfhd", {words({1, 1}), field(32, 8)}),
                                                        box("tfdt", {words({0, 1200})}),
                                                        box("trun", {words({0x800, 1, 100})}),
                                                    }),
                                            }));
        auto continued = video_of<demuxer>(written("continued.mp4", both_kinds));
        ASSERT_TRUE(continued) << continued.error();
        const auto read = drained(*continued);
        EXPECT_EQ(timings(read), (std::vector<timing>{
                                     {0, -50, 100, true},
                                     {100, 50, 100, false},
                                     {200, 150, 100, true},
                                     {300, 250, 100, false},
                                     {400, 350, 100, true},
                                     {500, 450, 100, false},
                                     {600, 550, 100, false},
                                     {700, 650, 350, false},
                                     {1100, 950, 100, false},
                                     {1050, 1050, 50, false},
                                     {1200, 1150, 100, false},
                                     {1300, 1150, 100, false},
                                 }));
        EXPECT_EQ(std::span{read}.last(8) | std::views::transform(&media::packet::data) |
                      std::ranges::to<std::vector>(),
                  (std::vector{
                      field(0x010203, 3),
                      field(0x0405060708, 5),
                      field(0x090a, 2),
                      field(0x0b0c0d0e, 4),
                      field(0x0102, 2),
                      field(0x0304, 2),
                      field(0x010203, 3),
                      field(0x010203, 3),
                  }));
        EXPECT_EQ(continued->stream().duration, 1400);
    }

    TEST(media_mp4, reads_a_cut_fragmented_file_up_to_its_last_whole_fragment_and_names_the_cut_once_a_pass) {
        const auto whole = contents(fixture("h264_fragmented.mp4"));
        auto tops = std::vector<std::pair<std::size_t, std::string>>{};
        for (auto offset = 0uz; offset + 8 <= whole.size();) {
            tops.emplace_back(offset,
                              std::string{reinterpret_cast<const char*>(whole.data() + offset + 4), 4});
            offset += media::detail::big_endian<std::uint32_t>(whole, offset);
        }
        const auto offset_of = [&](std::string_view type, std::size_t which) -> std::size_t {
            auto found =
                tops | std::views::filter([&](const auto& top) -> bool { return top.second == type; });
            return std::ranges::next(found.begin(), static_cast<std::ptrdiff_t>(which))->first;
        };
        const auto second = offset_of("moof", 1);
        const auto index = offset_of("mfra", 0);
        const auto cuts = std::to_array<std::tuple<std::size_t, std::size_t, std::string>>({
            {second + 10, 8, std::format("the moof box at offset {} is", second)},
            {
                offset_of("mdat", 1) + 100,
                8,
                std::format("in the moof box at offset {}, sample 1 of the trun box", second),
            },
            {offset_of("moof", 2), 16, ""},
            {index + 3, 24, std::format("the file ends 3 bytes into the box at offset {}", index)},
        });
        for (const auto& [length, packets, mentioned] : cuts) {
            SCOPED_TRACE(length);
            auto cut = video_of<demuxer>(written("cut.mp4", std::span{whole}.first(length)));
            ASSERT_TRUE(cut) << cut.error();
            for (auto pass = 0uz; pass < 2; pass++) {
                auto count = 0uz;
                auto error = std::optional<rei::error>{};
                while (true) {
                    auto packet = cut->read();
                    if (!packet) {
                        error = packet.error();
                        break;
                    }
                    if (!*packet) {
                        break;
                    }

                    count++;
                }
                EXPECT_EQ(count, packets);
                EXPECT_EQ(error.has_value(), !mentioned.empty());
                if (error) {
                    EXPECT_EQ(error->code(), std::error_code{media::error_code::truncated});
                    EXPECT_TRUE(error->detail().contains(mentioned)) << error->detail();
                    const auto after = cut->read();
                    ASSERT_TRUE(after) << after.error();
                    EXPECT_FALSE(after->has_value());
                }

                ASSERT_TRUE(cut->seek(9000));
                const auto landed = cut->read();
                ASSERT_TRUE(landed && *landed);
                EXPECT_EQ((*landed)->time, packets > 8 ? 8008 : 0);
                ASSERT_TRUE(cut->seek(0));
            }
        }
    }

    TEST(media_mp4, gives_the_packets_before_a_damaged_or_hostile_fragment_then_names_what_stopped_it) {
        const auto empty = movie{
            .stts = box("stts", {words({0, 0})}),
            .stsc = box("stsc", {words({0, 0})}),
            .sizes = box("stsz", {words({0, 0, 0})}),
            .chunks = box("stco", {words({0, 0})}),
            .stss = {},
            .mvex = box("mvex", {box("trex", {words({0, 1, 1, 100, 0, 0})})}),
        };
        const auto fragment =
            [](std::initializer_list<std::vector<std::byte>> trafs) -> std::vector<std::byte> {
            auto moof = box("mfhd", {words({0, 1})});
            for (const auto& traf : trafs) {
                moof.append_range(traf);
            }

            return box("moof", {moof});
        };
        const auto good = fragment({
            box("traf",
                {
                    box("tfhd", {words({1, 1}), field(32, 8)}),
                    box("trun", {words({0x200, 2, 3, 5})}),
                }),
        });
        const auto start = file(empty).size() + good.size();
        const auto farthest = std::uint64_t{1} << 62;

        const auto damaged = std::to_array<
            std::tuple<std::vector<std::byte>, media::error_code, std::string>>({
            {
                fragment({
                    box("traf",
                        {
                            box("tfhd", {words({1, 1}), field(32, 8)}),
                            box("trun", {words({0x200, 9, 3, 5})}),
                        }),
                }),
                media::error_code::invalid_data,
                std::format(
                    "in the moof box at offset {}, the trun box lists 9 samples of 4 bytes, more than its "
                    "16 bytes hold",
                    start),
            },
            {
                fragment({
                    box("traf",
                        {
                            box("tfhd", {words({0x11, 1}), field(32, 8), words({1})}),
                            box("trun", {words({0, 0xffffffff})}),
                        }),
                }),
                media::error_code::limit_exceeded,
                "the fragments hold more than the 4194304 samples rei indexes",
            },
            {
                fragment({
                    box("traf",
                        {
                            box("tfhd", {words({1, 1}), field(32, 8)}),
                            box("tfdt", {words({0x01000000}), field(farthest + 1, 8)}),
                            box("trun", {words({0x200, 1, 3})}),
                        }),
                }),
                media::error_code::limit_exceeded,
                "the tfdt box decodes at 4611686018427387905 ticks, past the 4611686018427387904 rei reads",
            },
            {
                fragment({
                    box("traf",
                        {
                            box("tfhd", {words({1, 1}), field(32, 8)}),
                            box("tfdt", {words({0x01000000}), field(farthest - 50, 8)}),
                            box("trun", {words({0x200, 1, 3})}),
                        }),
                }),
                media::error_code::limit_exceeded,
                "sample 1 of the trun box decodes past the 4611686018427387904 ticks rei reads",
            },
            {
                fragment({
                    box("traf",
                        {
                            box("tfhd", {words({1, 1}), field(32, 8)}),
                            box("tfdt", {words({0, 50})}),
                            box("trun", {words({0x200, 1, 3})}),
                        }),
                }),
                media::error_code::invalid_data,
                "the tfdt box decodes at 50 ticks, before the sample before it at 100",
            },
            {
                fragment({
                    box("traf",
                        {
                            box("tfhd", {words({0x20000, 1})}),
                            box("trun", {words({0x201, 1, 0xfff00000, 3})}),
                        }),
                }),
                media::error_code::invalid_data,
                std::format("the trun box's data offset of -1048576 from offset {} falls outside", start),
            },
            {
                fragment({
                    box("traf",
                        {
                            box("tfhd", {words({1, 1}), field(1'000'000, 8)}),
                            box("trun", {words({0x200, 1, 3})}),
                        }),
                }),
                media::error_code::truncated,
                "sample 1 of the trun box is 3 bytes at offset 1000000, past the end of the file at",
            },
            {
                fragment({
                    box("traf",
                        {
                            box("tfhd", {words({3, 1}), field(32, 8), words({2})}),
                            box("trun", {words({0x200, 1, 3})}),
                        }),
                }),
                media::error_code::not_supported,
                "samples use sample description 2, rei reads the first only",
            },
            {
                fragment({box("traf", {box("tfhd", {words({0x10009, 1}), field(32, 8), words({100})})})}),
                media::error_code::not_supported,
                "the traf box of track 1 says its fragment holds no samples",
            },
            {
                fragment({
                    box("traf", {box("tfhd", {words({1, 2}), field(32, 8)}), box("trun", {words({0, 1})})}),
                    box("traf", {box("tfhd", {words({0, 1})}), box("trun", {words({0x200, 1, 3})})}),
                }),
                media::error_code::not_supported,
                "the traf box of track 1 takes its data from where track 2's data end, which rei can't tell",
            },
            {
                fragment({box("traf", {box("trun", {words({0x200, 1, 3})})})}),
                media::error_code::invalid_data,
                "the traf box has no tfhd box",
            },
            {
                mkv::joined({words({4}), text("\x1b[2J")}),
                media::error_code::invalid_data,
                std::format("the ?[2J box at offset {} says it is 4 bytes, less than its header", start),
            },
        });
        for (const auto& [bad, code, mentioned] : damaged) {
            SCOPED_TRACE(mentioned);
            auto bytes = file(empty);
            bytes.append_range(good);
            bytes.append_range(bad);
            auto opened = video_of<demuxer>(written("damaged.mp4", bytes));
            ASSERT_TRUE(opened) << opened.error();
            auto before = std::vector<media::packet>{};
            for (auto i = 0uz; i < 2; i++) {
                auto packet = opened->read();
                ASSERT_TRUE(packet && *packet);
                before.push_back(**std::move(packet));
            }
            EXPECT_EQ(timings(before), (std::vector<timing>{{0, 0, 100, true}, {100, 100, 100, true}}));
            EXPECT_TRUE(has_error(opened->read(), code, mentioned));
            const auto after = opened->read();
            ASSERT_TRUE(after) << after.error();
            EXPECT_FALSE(after->has_value());
        }

        auto foreign = empty;
        foreign.mvex = box("mvex", {box("trex", {words({0, 2, 1, 100, 0, 0})})});
        EXPECT_TRUE(has_error(video_of<demuxer>(written("foreign.mp4", file(foreign))),
                              media::error_code::invalid_data, "the mvex box has no trex box for track 1"));
        auto described = empty;
        described.mvex = box("mvex", {box("trex", {words({0, 1, 2, 100, 0, 0})})});
        EXPECT_TRUE(has_error(video_of<demuxer>(written("described.mp4", file(described))),
                              media::error_code::not_supported, "samples use sample description 2"));
    }

    TEST(media_mp4, reports_damage_saying_what_is_wrong_and_where) {
        const auto whole = file({});
        EXPECT_TRUE(
            has_error(video_of<demuxer>(written("cut.mp4", std::span{whole}.first(whole.size() - 10))),
                      media::error_code::truncated, "the moov box at offset 46 is"));
        EXPECT_TRUE(has_error(video_of<demuxer>(written("bare.mp4", std::span{whole}.first(16))),
                              media::error_code::invalid_data, "the file has no moov box"));

        const auto garbled = video_of<demuxer>(written(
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
            EXPECT_TRUE(has_error(video_of<demuxer>(written("damaged.mp4", file(parts))), code, mentioned));
        }

        auto beyond = video_of<demuxer>(
            written("beyond.mp4", file({.chunks = box("stco", {words({0, 2, 32, 4000})})})));
        ASSERT_TRUE(beyond) << beyond.error();
        EXPECT_TRUE(beyond->read()->has_value());
        EXPECT_TRUE(beyond->read()->has_value());
        EXPECT_TRUE(has_error(beyond->read(), media::error_code::truncated,
                              "sample 3 at offset 4000 is 2 bytes, past the end of the file at"));
        EXPECT_TRUE(
            has_error(beyond->read(), media::error_code::truncated, "sample 4 at offset 4002 is 4 bytes"));
        EXPECT_FALSE(beyond->read()->has_value());
    }

    TEST(media_matroska,
         walks_unknown_sizes_and_block_groups_past_other_tracks_and_elements_and_seeks_with_cues) {
        const auto clusters = std::array{
            mkv::unsized(mkv::cluster,
                         {
                             mkv::element(mkv::crc, {words({0})}),
                             mkv::number(mkv::timestamp, 1000),
                             mkv::frame(mkv::simple_block, 2, 0, 0x80, 0, 3),
                             mkv::frame(mkv::simple_block, 1, 5, 0x82, 3, 2),
                             mkv::element(mkv::block_group,
                                          {
                                              mkv::number(mkv::block_duration, 50),
                                              mkv::element(mkv::reference_block, {field(0xd8, 1)}),
                                              mkv::frame(mkv::block, 2, 40, 0, 5, 4),
                                          }),
                             mkv::element(mkv::void_element, {}),
                         }),
            mkv::element(mkv::cluster,
                         {
                             mkv::number(mkv::timestamp, 2000),
                             mkv::element(mkv::block_group,
                                          {
                                              mkv::frame(mkv::block, 2, -5, 0, 9, 2),
                                              mkv::element(mkv::discard_padding, {field(0, 1)}),
                                          }),
                             mkv::frame(mkv::simple_block, 2, 30, 0, 11, 3),
                         }),
            mkv::unsized(mkv::cluster,
                         {
                             mkv::number(mkv::timestamp, 3000),
                             mkv::frame(mkv::simple_block, 2, 0, 0x80, 0, 2),
                         }),
        };
        const auto tracks = mkv::joined({
            mkv::track({.number = 1, .type = 2, .codec = "A_OPUS"}),
            mkv::track({.number = 2, .extra = mkv::number(mkv::default_duration, 40'000'000)}),
        });
        const auto cue = [](std::uint64_t time, std::uint64_t position) -> std::vector<std::byte> {
            const auto positions =
                mkv::element(mkv::cue_track_positions, {
                                                           mkv::number(mkv::cue_track, 2),
                                                           mkv::number(mkv::cue_cluster_position, position),
                                                       });
            return mkv::element(
                mkv::cues, {mkv::element(mkv::cue_point, {mkv::number(mkv::cue_time, time), positions})});
        };
        const auto front = mkv::element(mkv::info, {mkv::number(mkv::timestamp_scale, 1'000'000)}).size() +
                           mkv::element(mkv::tracks, {tracks}).size() + cue(0, 0).size();
        const auto last = front + clusters[0].size() + clusters[1].size();
        const auto body = [&](std::uint64_t position) -> std::vector<std::byte> {
            return mkv::joined(
                {cue(3000, position), clusters[0], clusters[1], clusters[2], mkv::element(mkv::tags, {})});
        };

        for (const auto streamed : {false, true}) {
            SCOPED_TRACE(streamed);
            auto opened = video_of<both>(written(
                "walked.mkv", mkv::file({.tracks = tracks, .body = body(last), .streamed = streamed})));
            ASSERT_TRUE(opened) << opened.error();
            EXPECT_EQ(opened->stream().time_base.numerator, 1U);
            EXPECT_EQ(opened->stream().time_base.denominator, 1000U);
            EXPECT_FALSE(opened->stream().duration.has_value());

            const auto packets = drained(*opened);
            const auto expected = std::vector<timing>{
                {1000, std::nullopt, 40, true}, {1040, std::nullopt, 50, false},
                {1995, std::nullopt, 40, true}, {2030, std::nullopt, 40, false},
                {3000, std::nullopt, 40, true},
            };
            EXPECT_EQ(timings(packets), expected);
            EXPECT_EQ(packets | std::views::transform(&media::packet::data) | std::ranges::to<std::vector>(),
                      (std::vector{mkv::joined({field(0x010203, 3)}), field(0x06070809, 4), field(0x0a0b, 2),
                                   field(0x0c0d0e, 3), field(0x0102, 2)}));

            for (const auto& [target, landing] : std::to_array<std::pair<media::ticks, media::ticks>>({
                     {3500, 3000},
                     {2999, 1995},
                     {1995, 1995},
                     {1994, 1000},
                     {std::numeric_limits<media::ticks>::min(), 1000},
                 })) {
                ASSERT_TRUE(opened->seek(target));
                EXPECT_EQ(opened->read()->value().time, landing) << target;
            }
        }

        auto astray = video_of<both>(
            written("astray.mkv", mkv::file({.tracks = tracks, .body = body(last + clusters[2].size())})));
        ASSERT_TRUE(astray) << astray.error();
        EXPECT_TRUE(astray->seek(2999));
        EXPECT_TRUE(has_error(astray->seek(3000), media::error_code::invalid_data,
                              "for time 3000, where there is a Tags element, not a Cluster"));
    }

    TEST(media_matroska, describes_the_stream_from_codec_private_colour_projection_and_info_as_mp4_does) {
        const auto opened =
            [](const mkv::segment_parts& parts) -> std::expected<both::video_track, rei::error> {
            return video_of<both>(written("described.mkv", mkv::file(parts)));
        };

        const auto readable = std::to_array<
            std::tuple<std::string_view, std::vector<std::byte>, std::string_view, media::frame_format>>({
            {"V_AV1", words({0x81006c00}), "av1", media::frame_format::p012},
            {
                "V_MPEG4/ISO/AVC",
                mkv::joined({field(0x0142001eff, 5), field(0xe000, 2)}),
                "h264",
                media::frame_format::nv12,
            },
            {
                "V_MPEGH/ISO/HEVC",
                mkv::joined({std::vector<std::byte>(16), field(0xfdfafa, 3), std::vector<std::byte>(4)}),
                "h265",
                media::frame_format::p010,
            },
        });
        for (const auto& [codec_id, record, codec, format] : readable) {
            const auto described = opened({.tracks = mkv::track({.codec = codec_id, .record = record})});
            ASSERT_TRUE(described) << described.error();
            EXPECT_EQ(described->stream().codec, codec);
            EXPECT_EQ(described->stream().frames.format, format) << codec;
            EXPECT_EQ(described->stream().config, record) << codec;
        }

        const auto colour = [&](std::uint64_t primaries, std::uint64_t transfer, std::uint64_t matrix,
                                std::uint64_t range) -> media::frame_info {
            const auto video =
                mkv::element(mkv::colour, {
                                              mkv::number(mkv::primaries, primaries),
                                              mkv::number(mkv::transfer_characteristics, transfer),
                                              mkv::number(mkv::matrix_coefficients, matrix),
                                              mkv::number(mkv::range, range),
                                          });
            const auto described = opened({.tracks = mkv::track({.video = video})});
            EXPECT_TRUE(described) << described.error();
            return described ? described->stream().frames : media::frame_info{};
        };
        const auto hdr = colour(9, 16, 9, 2);
        EXPECT_EQ(hdr.color, media::rec2020_pq);
        EXPECT_EQ(hdr.matrix, media::matrix::bt2020);
        EXPECT_EQ(hdr.range, media::range::full);
        EXPECT_EQ(colour(1, 1, 1, 1).range, media::range::limited);
        EXPECT_EQ(colour(1, 1, 1, 3).range, media::range::limited);
        EXPECT_EQ(colour(300, 1, 1, 2).color, unspecified);
        EXPECT_EQ(colour(300, 1, 1, 2).range, media::range::limited);
        EXPECT_EQ(hdr.siting, media::chroma_siting::unspecified);

        for (const auto& [horizontal, vertical, siting, what] :
             std::to_array<std::tuple<std::optional<std::uint64_t>, std::optional<std::uint64_t>,
                                      media::chroma_siting, std::string_view>>({
                 {1, 2, media::chroma_siting::left, "left collocated, half"},
                 {2, 2, media::chroma_siting::center, "half, half"},
                 {1, 1, media::chroma_siting::top_left, "left collocated, top collocated"},
                 {2, 1, media::chroma_siting::top, "half, top collocated"},
                 {1, std::nullopt, media::chroma_siting::unspecified, "the horizontal element alone"},
                 {std::nullopt, 2, media::chroma_siting::unspecified, "the vertical element alone"},
                 {0, 2, media::chroma_siting::unspecified, "horizontal unspecified"},
                 {1, 0, media::chroma_siting::unspecified, "vertical unspecified"},
                 {3, 2, media::chroma_siting::unspecified, "a horizontal value RFC 9559 doesn't define"},
                 {1, 3, media::chroma_siting::unspecified, "a vertical value RFC 9559 doesn't define"},
                 {0x101, 1, media::chroma_siting::unspecified, "a horizontal value whose low byte is 1"},
             })) {
            SCOPED_TRACE(what);
            auto children = std::vector<std::byte>{};
            if (vertical) {
                children.append_range(mkv::number(mkv::chroma_siting_vert, *vertical));
            }
            if (horizontal) {
                children.append_range(mkv::number(mkv::chroma_siting_horz, *horizontal));
            }

            const auto described =
                opened({.tracks = mkv::track({.video = mkv::element(mkv::colour, {children})})});
            ASSERT_TRUE(described) << described.error();
            EXPECT_EQ(described->stream().frames.siting, siting);
        }

        const auto beside = opened({
            .tracks = mkv::track({
                .video = mkv::element(mkv::colour,
                                      {
                                          mkv::number(mkv::primaries, 300),
                                          mkv::number(mkv::chroma_siting_horz, 1),
                                          mkv::number(mkv::chroma_siting_vert, 1),
                                      }),
            }),
        });
        ASSERT_TRUE(beside) << beside.error();
        EXPECT_EQ(beside->stream().frames.color, unspecified);
        EXPECT_EQ(beside->stream().frames.siting, media::chroma_siting::top_left)
            << "the siting stands without the colour codes rei can't hold";

        const auto turned = [&](std::uint64_t type, double yaw, double pitch,
                                double roll) -> media::orientation {
            const auto video = mkv::element(mkv::projection, {
                                                                 mkv::number(mkv::projection_type, type),
                                                                 mkv::real(mkv::projection_pose_yaw, yaw),
                                                                 mkv::real(mkv::projection_pose_pitch, pitch),
                                                                 mkv::real(mkv::projection_pose_roll, roll),
                                                             });
            const auto described = opened({.tracks = mkv::track({.video = video})});
            EXPECT_TRUE(described) << described.error();
            return described ? described->stream().orientation : media::orientation::upright;
        };
        for (const auto& [yaw, roll, orientation] :
             std::to_array<std::tuple<double, double, media::orientation>>({
                 {0, 0, media::orientation::upright},
                 {0, 90, media::orientation::rotated_270},
                 {0, -180, media::orientation::rotated_180},
                 {0, -90, media::orientation::rotated_90},
                 {-180, 0, media::orientation::mirrored},
                 {180, 90, media::orientation::transposed},
                 {180, 180, media::orientation::flipped},
                 {180, -90, media::orientation::transversed},
             })) {
            EXPECT_EQ(turned(0, yaw, 0, roll), orientation) << yaw << ' ' << roll;
        }
        EXPECT_EQ(turned(1, 0, 0, 90), media::orientation::upright);
        EXPECT_EQ(turned(0, 0, 10, 90), media::orientation::upright);
        EXPECT_EQ(turned(0, 0, 0, 45), media::orientation::upright);

        for (const auto& [scale, numerator, denominator] :
             std::to_array<std::tuple<std::uint64_t, std::uint32_t, std::uint32_t>>({
                 {100'000, 1, 10'000},
                 {1'001'000, 1001, 1'000'000},
                 {3'000'000'000, 3, 1},
             })) {
            const auto described = opened({.info = mkv::number(mkv::timestamp_scale, scale)});
            ASSERT_TRUE(described) << described.error();
            EXPECT_EQ(described->stream().time_base.numerator, numerator) << scale;
            EXPECT_EQ(described->stream().time_base.denominator, denominator) << scale;
        }

        const auto delayed = mkv::joined({
            mkv::number(mkv::default_duration, 41'708'333),
            mkv::number(mkv::codec_delay, 2'500'000),
        });
        auto timed = opened({
            .info =
                mkv::joined({mkv::number(mkv::timestamp_scale, 1'000'000), mkv::real(mkv::duration, 2400.5)}),
            .tracks = mkv::track({.extra = delayed}),
        });
        ASSERT_TRUE(timed) << timed.error();
        EXPECT_EQ(timed->stream().duration, 2401);
        EXPECT_EQ(timings(drained(*timed)), (std::vector<timing>{{-3, std::nullopt, 42, true}}));
    }

    TEST(media_matroska, refuses_what_it_doesnt_read_by_name_and_keeps_untrusted_bytes_out_of_its_texts) {
        const auto foreign =
            mkv::joined({mkv::track({.type = 2, .codec = "A_OPUS"}), mkv::track({.codec = "V_VP9"})});
        const auto refused =
            std::to_array<std::tuple<std::vector<std::byte>, media::error_code, std::string_view>>({
                {
                    mkv::file({.doc_type = "webm2"}),
                    media::error_code::unknown_format,
                    "the EBML document is a \"webm2\", not matroska or webm",
                },
                {
                    mkv::file({.header = mkv::number(mkv::ebml_read_version, 2)}),
                    media::error_code::not_supported,
                    "the EBML header asks for reader version 2",
                },
                {
                    mkv::file({.header = mkv::number(mkv::doc_type_read_version, 5)}),
                    media::error_code::not_supported,
                    "the file needs a Matroska reader of version 5",
                },
                {
                    mkv::file({.info = mkv::number(mkv::timestamp_scale, 5'000'000'001)}),
                    media::error_code::not_supported,
                    "the TimestampScale of 5000000001 ns is longer than rei's time base holds",
                },
                {
                    mkv::file({.tracks = foreign}),
                    media::error_code::not_supported,
                    "the codec of the V_VP9 track isn't one rei reads",
                },
                {
                    mkv::file({.tracks = mkv::track({.type = 2, .codec = "A_OPUS"})}),
                    media::error_code::not_supported,
                    "the file has no video track",
                },
                {
                    mkv::file({.tracks = mkv::track({.record = words({0x81000000})})}),
                    media::error_code::not_supported,
                    "the av1 stream is 4:4:4, rei reads 4:2:0 video only",
                },
                {
                    mkv::file({.tracks = mkv::track({.record = {}})}),
                    media::error_code::invalid_data,
                    "the av1C record has 0 bytes, too few for its fields",
                },
                {
                    mkv::file({.tracks = mkv::track({.extra = mkv::element(mkv::content_encodings, {})})}),
                    media::error_code::not_supported,
                    "the V_AV1 track's blocks are compressed or encrypted (ContentEncodings)",
                },
                {
                    mkv::file({.tracks = mkv::track({.extra = mkv::real(mkv::track_timestamp_scale, 2.0)})}),
                    media::error_code::not_supported,
                    "the V_AV1 track has a TrackTimestampScale of 2, rei reads 1 only",
                },
            });
        for (const auto& [bytes, code, mentioned] : refused) {
            EXPECT_TRUE(has_error(video_of<both>(written("refused.mkv", bytes)), code, mentioned));
        }

        const auto garbled =
            video_of<both>(written("garbled.mkv", mkv::file({.tracks = mkv::track({.codec = "V_\x1b[2J"})})));
        EXPECT_TRUE(has_error(garbled, media::error_code::not_supported, "the codec of the V_?[2J track"));
        EXPECT_FALSE(garbled.error().detail().contains('\x1b'));
    }

    TEST(media_matroska, reports_damage_saying_what_is_wrong_and_where_and_reads_on_after_it) {
        const auto overrun = mkv::joined({
            field(mkv::cluster, 4),
            field(0x01, 1),
            field(30, 7),
            mkv::number(mkv::timestamp, 300),
            field(mkv::simple_block, 1),
            field(0x01, 1),
            field(100, 7),
            words({0x81000080}),
        });
        const auto body = mkv::joined({
            mkv::element(mkv::cluster,
                         {
                             mkv::number(mkv::timestamp, 0),
                             mkv::frame(mkv::simple_block, 1, 0, 0x80, 0, 3),
                             mkv::frame(mkv::simple_block, 1, 10, 0x82, 3, 2),
                             mkv::frame(mkv::simple_block, 1, 20, 0, 5, 4),
                         }),
            mkv::element(mkv::cluster, {mkv::number(mkv::timestamp, 50), field(0x00, 1), words({0})}),
            mkv::element(mkv::cluster,
                         {
                             mkv::frame(mkv::simple_block, 1, 0, 0x80, 9, 2),
                             mkv::number(mkv::timestamp, 100),
                             mkv::frame(mkv::simple_block, 1, 5, 0, 11, 3),
                         }),
            overrun,
            mkv::element(mkv::cluster,
                         {
                             mkv::number(mkv::timestamp, 200),
                             mkv::element(mkv::simple_block, {field(0x81, 1)}),
                         }),
        });
        const auto whole = mkv::file({.body = body});

        auto damaged = video_of<both>(written("damaged.mkv", whole));
        ASSERT_TRUE(damaged) << damaged.error();
        EXPECT_EQ(damaged->read()->value().time, 0);
        EXPECT_TRUE(has_error(damaged->read(), media::error_code::not_supported,
                              "laces several frames of the video track, which rei doesn't read"));
        EXPECT_EQ(damaged->read()->value().time, 20);
        EXPECT_TRUE(
            has_error(damaged->read(), media::error_code::invalid_data, "has an ID longer than 4 bytes"));
        EXPECT_TRUE(has_error(damaged->read(), media::error_code::invalid_data,
                              "comes before its Cluster's Timestamp"));
        EXPECT_EQ(damaged->read()->value().data, field(0x0c0d0e, 3));
        EXPECT_TRUE(has_error(damaged->read(), media::error_code::invalid_data,
                              "is 100 bytes, more than the 4 left in the Cluster"));
        EXPECT_TRUE(has_error(damaged->read(), media::error_code::invalid_data,
                              "is 1 bytes, too few for its header"));
        EXPECT_FALSE(damaged->read()->has_value());

        const auto last_cluster = 39uz;
        auto truncated = video_of<both>(
            written("cut.mkv", std::span{whole}.first(whole.size() - overrun.size() - last_cluster - 2)));
        ASSERT_TRUE(truncated) << truncated.error();
        for (auto i = 0uz; i < 5; i++) {
            EXPECT_EQ(truncated->read().has_value(), i % 2 == 0 && i != 4) << i;
        }
        EXPECT_TRUE(has_error(truncated->read(), media::error_code::truncated,
                              "the file ends inside the SimpleBlock at offset"));
        EXPECT_FALSE(truncated->read()->has_value());

        EXPECT_TRUE(has_error(video_of<both>(written("bare.mkv", std::span{whole}.first(20))),
                              media::error_code::truncated,
                              "the file ends at offset 20, inside the EBML element at offset 0"));
        EXPECT_TRUE(has_error(
            video_of<both>(
                written("loose.mkv", mkv::file({.body = mkv::joined({mkv::unsized(mkv::tags, {}), body})}))),
            media::error_code::invalid_data, "has an unknown size, which only a Cluster may have"));

        auto huge = mkv::file({.tracks = {}, .body = {}, .streamed = true});
        huge.append_range(
            mkv::joined({field(mkv::tracks, 4), field(0x01, 1), field(std::uint64_t{1} << 27, 7)}));
        EXPECT_TRUE(has_error(video_of<both>(written("huge.mkv", huge)), media::error_code::limit_exceeded,
                              "is 134217728 bytes, more than the 67108864 rei reads"));
    }

    TEST(media_muxer, copies_every_fixture_into_matroska_and_reads_back_its_stream_and_packets) {
        const auto rounded = [](media::ticks value, std::uint64_t multiplier,
                                std::uint64_t divisor) -> media::ticks {
            return static_cast<media::ticks>(
                ((2 * static_cast<std::uint64_t>(value) * multiplier) + divisor) / (2 * divisor));
        };

        auto names = fixtures | std::views::transform(&fixture_stream::name) | std::ranges::to<std::vector>();
        names.append_range(
            std::to_array<std::string_view>({"av1_tools.mp4", "av1_hidden_key.mp4", "av1_lost_key.mp4"}));
        for (const auto name : names) {
            SCOPED_TRACE(name);
            auto source = video_of<both>(fixture(name));
            ASSERT_TRUE(source) << source.error();

            const auto original = source->stream();
            const auto packets = drained(*source);
            const auto path = scratch() / "copy.mkv";
            ASSERT_TRUE(muxed(path, original, packets).close());

            auto copy = video_of<both>(path);
            ASSERT_TRUE(copy) << copy.error();
            const auto& video = copy->stream();
            EXPECT_EQ(both::open(path)->format(), "matroska");
            EXPECT_EQ(video.codec, original.codec);
            EXPECT_EQ(video.config, original.config);
            EXPECT_EQ(video.frames.width, original.frames.width);
            EXPECT_EQ(video.frames.height, original.frames.height);
            EXPECT_EQ(video.frames.format, original.frames.format);
            EXPECT_EQ(video.frames.color, original.frames.color);
            EXPECT_EQ(video.frames.matrix, original.frames.matrix);
            EXPECT_EQ(video.frames.range, original.frames.range);
            EXPECT_EQ(video.orientation, original.orientation);
            EXPECT_EQ(video.time_base.numerator, 1U);
            EXPECT_EQ(video.time_base.denominator, 1000U);

            const auto base = original.time_base;
            const auto milliseconds = [&](media::ticks ticks) -> media::ticks {
                return rounded(ticks, base.numerator * std::uint64_t{1000}, base.denominator);
            };
            const auto first = packets.front().duration;
            const auto shared = std::ranges::all_of(
                packets, [&](const media::packet& packet) -> bool { return packet.duration == first; });
            const auto duration = first.and_then([&](media::ticks ticks) -> std::optional<media::ticks> {
                if (!shared) {
                    return std::nullopt;
                }

                return rounded(
                    rounded(ticks, base.numerator * std::uint64_t{1'000'000'000}, base.denominator), 1,
                    1'000'000);
            });
            EXPECT_EQ(rate_text(video.rate), shared ? rate_text(original.rate) : "none");
            const auto end = std::ranges::max(
                packets | std::views::transform([](const media::packet& packet) -> media::ticks {
                    return packet.time + packet.duration.value_or(0);
                }));
            EXPECT_EQ(video.duration, milliseconds(end));

            const auto copied = drained(*copy);
            EXPECT_EQ(timings(copied),
                      packets | std::views::transform([&](const media::packet& packet) -> timing {
                          return {milliseconds(packet.time), std::nullopt, duration, packet.key};
                      }) | std::ranges::to<std::vector>());
            EXPECT_EQ(copied | std::views::transform(&media::packet::data) | std::ranges::to<std::vector>(),
                      packets | std::views::transform(&media::packet::data) | std::ranges::to<std::vector>());
        }

        for (const auto& [frame, lasting, rate] :
             std::to_array<std::tuple<std::uint64_t, media::ticks, std::string_view>>({
                 {33'333'333, 33, "30/1"},
                 {33'366'667, 33, "30000/1001"},
                 {33'333'333, 40, "25/1"},
             })) {
            auto source = video_of<both>(written(
                "source.mkv",
                mkv::file({.tracks = mkv::track({.extra = mkv::number(mkv::default_duration, frame)})})));
            ASSERT_TRUE(source) << source.error();
            auto packets = drained(*source);
            ASSERT_EQ(packets.size(), 1U);
            EXPECT_EQ(packets[0].duration, 33);
            packets[0].duration = lasting;
            const auto path = scratch() / "paced.mkv";
            ASSERT_TRUE(muxed(path, source->stream(), packets).close());
            const auto copy = video_of<both>(path);
            ASSERT_TRUE(copy) << copy.error();
            EXPECT_EQ(rate_text(copy->stream().rate), rate);
        }
    }

    TEST(
        media_matroska,
        leaves_a_file_that_reads_whole_with_the_frame_duration_shared_so_far_until_close_adds_cues_and_sizes) {
        auto source = video_of<both>(fixture("h264_bframes.mp4"));
        ASSERT_TRUE(source) << source.error();
        const auto packets = drained(*source);
        const auto unclosed = scratch() / "unclosed.mkv";
        const auto closed = scratch() / "closed.mkv";
        {
            auto writing = muxed(unclosed, source->stream(), packets);
            auto early = video_of<both>(unclosed);
            ASSERT_TRUE(early) << early.error();
            EXPECT_EQ(drained(*early).size(), packets.size());
        }
        ASSERT_TRUE(muxed(closed, source->stream(), packets).close());

        const auto after =
            [](std::span<const std::byte> file,
               std::span<const std::byte> marker) -> std::optional<std::pair<std::size_t, std::uint64_t>> {
            const auto found = std::ranges::search(file, marker);
            const auto end = static_cast<std::size_t>(found.end() - file.begin());
            if (found.empty() || file.size() - end < 8) {
                return std::nullopt;
            }

            auto value = std::uint64_t{};
            for (const auto byte : file.subspan(end, 8)) {
                value = (value << 8) | std::to_integer<std::uint64_t>(byte);
            }

            return std::pair{end + 8, value};
        };
        const auto cues = field(mkv::cues, 4);
        const auto cues_entry = mkv::joined({
            field(mkv::seek_id, 2),
            field(0x84, 1),
            cues,
            field(mkv::seek_position, 2),
            field(0x88, 1),
        });
        const auto left_bytes = contents(unclosed);
        const auto unsized = after(left_bytes, field(mkv::segment, 4));
        ASSERT_TRUE(unsized.has_value());
        EXPECT_EQ(unsized->second, std::uint64_t{0x01ff'ffff'ffff'ffff});
        EXPECT_FALSE(after(left_bytes, cues_entry).has_value());
        EXPECT_FALSE(std::ranges::contains_subrange(left_bytes, cues));
        const auto empty = scratch() / "empty.mkv";
        ASSERT_TRUE(muxer::create(empty, source->stream())->close());
        EXPECT_FALSE(std::ranges::contains_subrange(contents(empty), cues_entry));

        const auto closed_bytes = contents(closed);
        const auto segment = after(closed_bytes, field(mkv::segment, 4));
        const auto pointed = after(closed_bytes, cues_entry);
        ASSERT_TRUE(segment.has_value());
        ASSERT_TRUE(pointed.has_value());
        EXPECT_EQ(segment->second,
                  std::uint64_t{0x0100'0000'0000'0000} | (closed_bytes.size() - segment->first));
        ASSERT_LT(segment->first + pointed->second, closed_bytes.size());
        EXPECT_TRUE(has_prefix(std::span{closed_bytes}.subspan(segment->first + pointed->second), cues));

        auto left = video_of<both>(unclosed);
        auto finished = video_of<both>(closed);
        ASSERT_TRUE(left) << left.error();
        ASSERT_TRUE(finished) << finished.error();
        EXPECT_FALSE(left->stream().duration.has_value());
        EXPECT_EQ(finished->stream().duration, 801);

        const auto read = drained(*left);
        EXPECT_EQ(timings(read), timings(drained(*finished)));
        EXPECT_EQ(read.size(), packets.size());
        EXPECT_EQ(read.front().duration, 33);
        EXPECT_EQ(read | std::views::filter([](const media::packet& packet) -> bool { return packet.key; }) |
                      std::views::transform(&media::packet::time) | std::ranges::to<std::vector>(),
                  (std::vector<media::ticks>{0, 267, 534}));

        const auto lands = [](both::video_track& opened) -> void {
            for (const auto& [target, landing] : std::to_array<std::pair<media::ticks, media::ticks>>({
                     {800, 534},
                     {533, 267},
                     {267, 267},
                     {266, 0},
                     {-5, 0},
                 })) {
                ASSERT_TRUE(opened.seek(target));
                EXPECT_EQ(opened.read()->value().time, landing) << target;
            }
        };
        lands(*left);
        lands(*finished);

        const auto durations =
            [](const std::filesystem::path& path) -> std::vector<std::optional<media::ticks>> {
            auto opened = video_of<both>(path);
            EXPECT_TRUE(opened) << opened.error();
            if (!opened) {
                return {};
            }

            return drained(*opened) | std::views::transform(&media::packet::duration) |
                   std::ranges::to<std::vector>();
        };
        const auto shared = std::vector<std::optional<media::ticks>>(packets.size(), 33);
        const auto none = std::vector<std::optional<media::ticks>>(packets.size());

        auto varied = packets;
        varied[12].duration = 1000;
        const auto changing = scratch() / "changing.mkv";
        auto writer = muxed(changing, source->stream(), std::span{varied}.first(12));
        EXPECT_EQ(durations(changing), std::span{shared}.first(12) | std::ranges::to<std::vector>());
        for (const auto& packet : std::span{varied}.subspan(12)) {
            ASSERT_TRUE(writer.write(packet));
        }
        EXPECT_EQ(durations(changing), none);
        ASSERT_TRUE(writer.close());
        EXPECT_EQ(durations(changing), none);

        auto late = packets;
        late.front().duration.reset();
        const auto undated = scratch() / "undated.mkv";
        ASSERT_TRUE(muxed(undated, source->stream(), late).close());
        EXPECT_EQ(durations(undated), none);
        EXPECT_EQ(durations(closed), shared);
    }

    TEST(media_matroska,
         starts_a_cluster_at_key_frames_after_a_second_and_past_the_block_offset_and_rounds_times) {
        const auto clusters = [](std::span<const std::byte> file) -> std::vector<media::ticks> {
            const auto head = field(mkv::cluster, 4);
            auto times = std::vector<media::ticks>{};
            for (auto rest = file; !rest.empty();) {
                const auto found = std::ranges::search(rest, head);
                if (found.empty()) {
                    return times;
                }

                const auto timestamp = rest.subspan(static_cast<std::size_t>(found.end() - rest.begin()) + 8);
                const auto width = std::to_integer<std::size_t>(timestamp[1]) & 0x7f;
                auto time = media::ticks{};
                for (const auto byte : timestamp.subspan(2, width)) {
                    time = (time << 8) | std::to_integer<media::ticks>(byte);
                }

                times.push_back(time);
                rest = timestamp.subspan(2 + width);
            }

            return times;
        };
        const auto stream = media::video_stream{
            .codec = "av1",
            .config = words({0x81000c00}),
            .frames = {.width = 64, .height = 48},
            .time_base = {.numerator = 1, .denominator = 2000},
        };
        const auto made =
            [](std::initializer_list<std::pair<media::ticks, bool>> times) -> std::vector<media::packet> {
            return times |
                   std::views::transform([](const std::pair<media::ticks, bool>& time) -> media::packet {
                       return {.data = field(0x0102, 2), .time = time.first, .key = time.second};
                   }) |
                   std::ranges::to<std::vector>();
        };

        const auto path = scratch() / "clusters.mkv";
        auto writer = muxed(path, stream,
                            made({
                                {0, true},
                                {1, false},
                                {3, false},
                                {1998, false},
                                {2000, false},
                                {2100, true},
                                {2050, false},
                                {90000, false},
                                {24464, false},
                            }));
        EXPECT_TRUE(has_error(writer.write(made({{24462, false}}).front()),
                              media::error_code::invalid_argument,
                              "lies 32769 ms before the start of its Cluster"));
        ASSERT_TRUE(writer.write(made({{24463, false}}).front()));
        ASSERT_TRUE(writer.close());
        EXPECT_EQ(clusters(contents(path)), (std::vector<media::ticks>{0, 1000, 1050, 45000}));

        auto opened = video_of<both>(path);
        ASSERT_TRUE(opened) << opened.error();
        EXPECT_EQ(timings(drained(*opened)), (std::vector<timing>{
                                                 {0, std::nullopt, std::nullopt, true},
                                                 {1, std::nullopt, std::nullopt, false},
                                                 {2, std::nullopt, std::nullopt, false},
                                                 {999, std::nullopt, std::nullopt, false},
                                                 {1000, std::nullopt, std::nullopt, false},
                                                 {1050, std::nullopt, std::nullopt, true},
                                                 {1025, std::nullopt, std::nullopt, false},
                                                 {45000, std::nullopt, std::nullopt, false},
                                                 {12232, std::nullopt, std::nullopt, false},
                                                 {12232, std::nullopt, std::nullopt, false},
                                             }));

        auto skewed = stream;
        skewed.time_base = {.numerator = 0xffffffff, .denominator = 0xfffffffb};
        ASSERT_TRUE(muxed(path, skewed, made({{std::int64_t{1} << 32, true}})).close());
        auto far = video_of<both>(path);
        ASSERT_TRUE(far) << far.error();
        EXPECT_EQ(far->read()->value().time, 4'294'967'300'000);
    }

    TEST(media_matroska,
         refuses_streams_and_packets_it_cannot_write_by_name_and_goes_on_after_a_refused_packet) {
        const auto stream = media::video_stream{
            .codec = "av1",
            .config = words({0x81000c00}),
            .frames = {.width = 64, .height = 48},
            .time_base = {.numerator = 1, .denominator = 1000},
        };
        const auto changed = [&](auto change) -> media::video_stream {
            auto altered = stream;
            change(altered);
            return altered;
        };
        const auto path = scratch() / "refused.mkv";
        const auto refusals =
            std::to_array<std::tuple<media::video_stream, media::error_code, std::string_view>>({
                {
                    changed([](media::video_stream& altered) -> void { altered.codec = "vp9"; }),
                    media::error_code::not_supported,
                    "the stream's codec is \"vp9\", rei writes av1, h264 and h265 into Matroska",
                },
                {
                    changed(
                        [](media::video_stream& altered) -> void { altered.config = words({0x81000000}); }),
                    media::error_code::not_supported,
                    "the av1 stream is 4:4:4, rei reads 4:2:0 video only",
                },
                {
                    changed([](media::video_stream& altered) -> void {
                        altered.frames.format = media::frame_format::p010;
                    }),
                    media::error_code::invalid_argument,
                    "the stream's frame format isn't the one its av1 record describes",
                },
                {
                    changed([](media::video_stream& altered) -> void { altered.frames.width = 0; }),
                    media::error_code::invalid_argument,
                    "the stream's frames are 0x48",
                },
                {
                    changed([](media::video_stream& altered) -> void { altered.time_base.denominator = 0; }),
                    media::error_code::invalid_argument,
                    "the stream's time base is 1/0",
                },
                {
                    changed([](media::video_stream& altered) -> void {
                        altered.rate = {.numerator = 0, .denominator = 1};
                    }),
                    media::error_code::invalid_argument,
                    "the stream's frame rate is 0/1",
                },
                {
                    changed([](media::video_stream& altered) -> void {
                        altered.orientation = static_cast<media::orientation>(0);
                    }),
                    media::error_code::invalid_argument,
                    "the stream's orientation is 0, none of the eight rei names",
                },
            });
        for (const auto& [refused, code, mentioned] : refusals) {
            EXPECT_TRUE(has_error(muxer::create(path, refused), code, mentioned));
        }

        const auto garbled = muxer::create(
            path, changed([](media::video_stream& altered) -> void { altered.codec = "\x1b[2J"; }));
        EXPECT_TRUE(has_error(garbled, media::error_code::not_supported, "codec is \"?[2J\""));
        EXPECT_FALSE(garbled.error().detail().contains('\x1b'));

        auto writer = muxer::create(path, stream);
        ASSERT_TRUE(writer) << writer.error();
        const auto key = media::packet{.data = field(0x0102, 2), .time = 40, .key = true};
        EXPECT_TRUE(has_error(writer->write({.time = -1}), media::error_code::invalid_argument,
                              "the packet's time is -1 ticks, before the stream's start"));
        EXPECT_TRUE(has_error(writer->write({.time = 0, .duration = -5}), media::error_code::invalid_argument,
                              "the packet's duration is -5 ticks"));
        EXPECT_TRUE(
            has_error(writer->write({.time = 1, .duration = std::numeric_limits<media::ticks>::max()}),
                      media::error_code::invalid_argument, "past the 292 years rei's times hold"));
        EXPECT_TRUE(has_error(writer->write({.time = std::numeric_limits<media::ticks>::max() / 1000}),
                              media::error_code::invalid_argument, "past the 292 years rei's times hold"));
        ASSERT_TRUE(writer->write(key));
        ASSERT_TRUE(writer->close());
        EXPECT_TRUE(has_error(writer->write(key), media::error_code::invalid_argument,
                              "the Matroska writer is closed"));
        EXPECT_TRUE(
            has_error(writer->close(), media::error_code::invalid_argument, "the Matroska writer is closed"));

        auto opened = video_of<both>(path);
        ASSERT_TRUE(opened) << opened.error();
        EXPECT_EQ(timings(drained(*opened)), (std::vector<timing>{{40, std::nullopt, std::nullopt, true}}));
    }

    TEST(media_matroska, writes_the_chroma_siting_it_can_say_and_nothing_for_the_rest_and_reads_it_back) {
        const auto stream = media::video_stream{
            .codec = "av1",
            .config = words({0x81000c00}),
            .frames =
                {
                    .width = 64,
                    .height = 48,
                    .color = unspecified,
                    .matrix = media::matrix::unspecified,
                },
            .time_base = {.numerator = 1, .denominator = 1000},
        };
        const auto packets = std::to_array<media::packet>(
            {{.data = field(0x0102, 2), .time = 0, .duration = 10, .key = true}});
        const auto written_with = [&](media::chroma_siting siting,
                                      const std::filesystem::path& path) -> std::vector<std::byte> {
            auto sited = stream;
            sited.frames.siting = siting;
            EXPECT_TRUE(muxed(path, sited, packets).close());
            return contents(path);
        };

        const auto bare = written_with(media::chroma_siting::unspecified, scratch() / "unsited.mkv");
        EXPECT_FALSE(std::ranges::contains_subrange(bare, field(mkv::colour, 2)));
        EXPECT_EQ(written_with(media::chroma_siting::bottom_left, scratch() / "bottom_left.mkv"), bare);
        EXPECT_EQ(written_with(media::chroma_siting::bottom, scratch() / "bottom.mkv"), bare);

        for (const auto& [siting, horizontal, vertical] :
             std::to_array<std::tuple<media::chroma_siting, std::uint64_t, std::uint64_t>>({
                 {media::chroma_siting::left, 1, 2},
                 {media::chroma_siting::center, 2, 2},
                 {media::chroma_siting::top_left, 1, 1},
                 {media::chroma_siting::top, 2, 1},
             })) {
            SCOPED_TRACE(std::format("ChromaSitingHorz {}, ChromaSitingVert {}", horizontal, vertical));
            const auto path = scratch() / "sited.mkv";
            const auto bytes = written_with(siting, path);
            EXPECT_TRUE(std::ranges::contains_subrange(bytes, mkv::joined({
                                                                  field(mkv::colour, 2),
                                                                  field(0x88, 1),
                                                                  field(mkv::chroma_siting_horz, 2),
                                                                  field(0x81, 1),
                                                                  field(horizontal, 1),
                                                                  field(mkv::chroma_siting_vert, 2),
                                                                  field(0x81, 1),
                                                                  field(vertical, 1),
                                                              })))
                << "a Colour element that holds the two and nothing else";

            auto opened = video_of<both>(path);
            ASSERT_TRUE(opened) << opened.error();
            EXPECT_EQ(opened->stream().frames.siting, siting);
            ASSERT_TRUE(muxed(scratch() / "copy.mkv", opened->stream(), drained(*opened)).close());
            EXPECT_EQ(contents(scratch() / "copy.mkv"), bytes) << "a copy through rei keeps it";
        }

        auto left = stream;
        left.frames.siting = media::chroma_siting::left;
        ASSERT_TRUE(muxed<mp4_muxer>(scratch() / "unsited.mp4", stream, packets).close());
        ASSERT_TRUE(muxed<mp4_muxer>(scratch() / "sited.mp4", left, packets).close());
        EXPECT_EQ(contents(scratch() / "sited.mp4"), contents(scratch() / "unsited.mp4"))
            << "MP4 has no place for it";
    }

    TEST(media_muxer, writes_its_file_at_positions_as_it_goes_and_names_the_file_in_its_errors) {
        const auto path = written("sink.bin", text("0123456789"));
        {
            auto sink = media::file_sink::create(path);
            ASSERT_TRUE(sink) << sink.error();
            EXPECT_TRUE(contents(path).empty());
            ASSERT_TRUE(sink->write(0, text("abcdef")));
            ASSERT_TRUE(sink->write(2, text("XY")));
            EXPECT_EQ(contents(path), text("abXYef"));
            ASSERT_TRUE(sink->write(6, text("gh")));
        }
        EXPECT_EQ(contents(path), text("abXYefgh"));

        const auto stream = media::video_stream{
            .codec = "av1",
            .config = words({0x81000c00}),
            .frames = {.width = 64, .height = 48},
            .time_base = {.numerator = 1, .denominator = 1000},
        };
        const auto missing = scratch() / "missing" / "copy.mkv";
        EXPECT_TRUE(has_error(media::file_sink::create(scratch()), std::errc::is_a_directory,
                              "failed to create " + scratch().string()));
        EXPECT_TRUE(has_error(muxer::create(missing, stream), std::errc::no_such_file_or_directory,
                              "failed to create " + missing.string()));

        auto vp9 = stream;
        vp9.codec = "vp9";
        EXPECT_TRUE(has_error(muxer::create(scratch() / "vp9.mkv", vp9), media::error_code::not_supported,
                              (scratch() / "vp9.mkv").string() + ": the stream's codec is \"vp9\""));
    }
    TEST(media_muxer, copies_every_fixture_into_mp4_and_reads_back_its_stream_and_packets) {
        auto names = fixtures | std::views::transform(&fixture_stream::name) | std::ranges::to<std::vector>();
        names.append_range(
            std::to_array<std::string_view>({"av1_tools.mp4", "av1_hidden_key.mp4", "av1_lost_key.mp4"}));

        for (const auto name : names) {
            SCOPED_TRACE(name);
            auto source = video_of<both>(fixture(name));
            ASSERT_TRUE(source) << source.error();

            const auto original = source->stream();
            const auto packets = drained(*source);
            const auto path = scratch() / "copy.mp4";
            ASSERT_TRUE(muxed<mp4_muxer>(path, original, packets).close());

            auto copy = video_of<both>(path);
            ASSERT_TRUE(copy) << copy.error();
            const auto& video = copy->stream();
            EXPECT_EQ(both::open(path)->format(), "mp4");
            EXPECT_EQ(video.codec, original.codec);
            EXPECT_EQ(video.config, original.config);
            EXPECT_EQ(video.frames.width, original.frames.width);
            EXPECT_EQ(video.frames.height, original.frames.height);
            EXPECT_EQ(video.frames.format, original.frames.format);
            EXPECT_EQ(video.frames.color, original.frames.color);
            EXPECT_EQ(video.frames.matrix, original.frames.matrix);
            EXPECT_EQ(video.frames.range, original.frames.range);
            EXPECT_EQ(video.orientation, original.orientation);
            EXPECT_EQ(video.time_base.numerator, original.time_base.numerator);
            EXPECT_EQ(video.time_base.denominator, original.time_base.denominator);

            const auto copied = drained(*copy);
            ASSERT_FALSE(copied.empty());
            ASSERT_TRUE(copied.front().decode_time);
            auto shown =
                packets | std::views::transform(&media::packet::time) | std::ranges::to<std::vector>();
            std::ranges::sort(shown);
            const auto amount = shown.front() - *copied.front().decode_time;
            auto decodes = std::vector<media::ticks>{};
            for (auto i = 0uz; i < packets.size(); i++) {
                decodes.push_back(packets[i].decode_time.value_or(shown[i] - amount));
            }
            const auto indices = std::views::iota(0uz, packets.size());
            if (!packets.front().decode_time) {
                EXPECT_TRUE(std::ranges::all_of(indices, [&](std::size_t index) -> bool {
                    return decodes[index] <= packets[index].time;
                }));
                EXPECT_TRUE(std::ranges::any_of(indices, [&](std::size_t index) -> bool {
                    return decodes[index] == packets[index].time;
                }));
            }

            auto durations = std::vector<media::ticks>{};
            for (auto i = 1uz; i < decodes.size(); i++) {
                durations.push_back(decodes[i] - decodes[i - 1]);
            }
            durations.push_back(packets.back().duration.value_or(durations.back()));
            auto order = indices | std::ranges::to<std::vector>();
            std::ranges::stable_sort(order, {},
                                     [&](std::size_t index) -> media::ticks { return packets[index].time; });
            for (auto i = 0uz; i + 1 < order.size(); i++) {
                durations[order[i]] = packets[order[i + 1]].time - packets[order[i]].time;
            }

            EXPECT_EQ(
                video.duration,
                std::ranges::max(indices | std::views::transform([&](std::size_t index) -> media::ticks {
                                     return packets[index].time + durations[index];
                                 })));
            EXPECT_EQ(timings(copied), indices | std::views::transform([&](std::size_t index) -> timing {
                                           return {
                                               packets[index].time,
                                               decodes[index],
                                               durations[index],
                                               packets[index].key,
                                           };
                                       }) | std::ranges::to<std::vector>());
            EXPECT_EQ(copied | std::views::transform(&media::packet::data) | std::ranges::to<std::vector>(),
                      packets | std::views::transform(&media::packet::data) | std::ranges::to<std::vector>());
        }
    }

    TEST(media_mp4, writes_its_front_and_samples_as_it_goes_and_the_moov_then_the_mdat_size_at_close) {
        const auto stream = media::video_stream{
            .codec = "av1",
            .config = words({0x81000c00}),
            .frames = {.width = 64, .height = 48},
            .time_base = {.numerator = 1, .denominator = 1000},
        };
        const auto packets = std::vector<media::packet>{
            {.data = field(0x010203, 3), .time = 0, .duration = 40, .key = true},
            {.data = field(0x0405, 2), .time = 40, .duration = 40, .key = false},
            {.data = field(0x06070809, 4), .time = 80, .duration = 50, .key = true},
        };
        const auto data = mkv::joined({field(0x010203, 3), field(0x0405, 2), field(0x06070809, 4)});
        const auto ftyp = box("ftyp", {text("isom"), words({0x200}), text("isomav01iso2mp41")});
        const auto matrix = words({0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000});
        const auto entry = box("av01", {
                                           field(1, 8),
                                           std::vector<std::byte>(16),
                                           words({0x00400030, 0x480000, 0x480000, 0}),
                                           field(1, 2),
                                           std::vector<std::byte>(32),
                                           field(0x0018ffff, 4),
                                           box("av1C", {words({0x81000c00})}),
                                           box("colr", {text("nclx"), field(0x0001000d0001, 6), field(0, 1)}),
                                       });
        const auto stbl = box("stbl", {
                                          box("stsd", {words({0, 1}), entry}),
                                          box("stts", {words({0, 2, 2, 40, 1, 50})}),
                                          box("stss", {words({0, 2, 1, 3})}),
                                          box("stsc", {words({0, 1, 1, 3, 1})}),
                                          box("stsz", {words({0, 0, 3, 3, 2, 4})}),
                                          box("stco", {words({0, 1, 48})}),
                                      });
        const auto minf =
            box("minf", {
                            box("vmhd", {words({1, 0, 0})}),
                            box("dinf", {box("dref", {words({0, 1}), box("url ", {words({1})})})}),
                            stbl,
                        });
        const auto moov =
            box("moov",
                {
                    box("mvhd",
                        {
                            words({0, 0, 0, 1000, 130, 0x10000}),
                            field(0x0100, 2),
                            std::vector<std::byte>(10),
                            matrix,
                            std::vector<std::byte>(24),
                            words({2}),
                        }),
                    box("trak",
                        {
                            box("tkhd",
                                {
                                    words({3, 0, 0, 1, 0, 130, 0, 0, 0, 0}),
                                    matrix,
                                    words({0x400000, 0x300000}),
                                }),
                            box("mdia",
                                {
                                    box("mdhd", {words({0, 0, 0, 1000, 130, 0x55c40000})}),
                                    box("hdlr", {words({0, 0}), text("vide"), std::vector<std::byte>(13)}),
                                    minf,
                                }),
                        }),
                });

        const auto path = scratch() / "boxes.mp4";
        {
            auto writer = muxed<mp4_muxer>(path, stream, packets);
            EXPECT_EQ(contents(path), mkv::joined({ftyp, box("free", {}), words({0}), text("mdat"), data}));
            EXPECT_TRUE(has_error(video_of<demuxer>(path), media::error_code::invalid_data,
                                  "the file has no moov box"));
            ASSERT_TRUE(writer.close());
        }
        EXPECT_EQ(contents(path), mkv::joined({ftyp, box("free", {}), box("mdat", {data}), moov}));

        const auto empty_copy = [&](const media::video_stream& from) -> std::vector<std::byte> {
            EXPECT_TRUE(muxed<mp4_muxer>(path, from, {}).close());
            auto opened = video_of<demuxer>(path);
            EXPECT_TRUE(opened) << opened.error();
            EXPECT_TRUE(opened && !opened->read()->has_value());
            return contents(path);
        };
        auto untagged = stream;
        untagged.frames.color = unspecified;
        untagged.frames.matrix = media::matrix::unspecified;
        auto avc = untagged;
        avc.codec = "h264";
        avc.config = mkv::joined({field(0x0142001eff, 5), field(0xe000, 2)});
        auto hevc = untagged;
        hevc.codec = "h265";
        hevc.config =
            mkv::joined({std::vector<std::byte>(16), field(0xfdf8f8, 3), std::vector<std::byte>(4)});
        auto full = untagged;
        full.frames.range = media::range::full;

        const auto heads =
            std::to_array<std::tuple<media::video_stream, std::string_view, std::string_view>>({
                {avc, "isomiso2avc1mp41", "avc1"},
                {hevc, "isomiso2mp41", "hvc1"},
                {untagged, "isomav01iso2mp41", "av01"},
            });
        for (const auto& [from, brands, type] : heads) {
            const auto file = empty_copy(from);
            EXPECT_EQ(inside(file, {"ftyp"}), mkv::joined({text("isom"), words({0x200}), text(brands)}))
                << type;
            EXPECT_TRUE(
                begins_with(inside(file, {"moov", "trak", "mdia", "minf", "stbl", "stsd"}),
                            mkv::joined({words({0, 1}), field(from.config.size() + 94, 4), text(type)})))
                << type;
            EXPECT_FALSE(std::ranges::contains_subrange(file, text("colr"))) << type;
        }
        EXPECT_TRUE(std::ranges::contains_subrange(
            empty_copy(full), box("colr", {text("nclx"), field(0x000200020002, 6), field(0x80, 1)})));
    }

    TEST(media_mp4,
         moves_the_start_with_an_edit_list_and_times_samples_by_the_decode_times_given_or_derived) {
        const auto stream = media::video_stream{
            .codec = "h264",
            .config = mkv::joined({field(0x0142001eff, 5), field(0xe000, 2)}),
            .frames = {.width = 64, .height = 48},
            .time_base = {.numerator = 1, .denominator = 90000},
        };
        const auto path = scratch() / "edited.mp4";
        const auto copied = [&](const media::video_stream& from, std::span<const media::packet> packets)
            -> std::pair<std::vector<std::byte>, std::vector<timing>> {
            EXPECT_TRUE(muxed<mp4_muxer>(path, from, packets).close());
            auto opened = video_of<demuxer>(path);
            EXPECT_TRUE(opened) << opened.error();
            if (!opened) {
                return {};
            }

            return {contents(path), timings(drained(*opened))};
        };
        const auto stbl = std::initializer_list<std::string_view>{"moov", "trak", "mdia", "minf", "stbl"};
        const auto in_stbl = [&](std::span<const std::byte> file,
                                 std::string_view type) -> std::optional<std::vector<std::byte>> {
            return inside(file, stbl)
                .and_then([&](const std::vector<std::byte>& table) -> std::optional<std::vector<std::byte>> {
                    return inside(table, {type});
                });
        };

        const auto reordered = std::vector<media::packet>{
            {.data = field(1, 1), .time = 0, .decode_time = -6000, .duration = 1, .key = true},
            {.data = field(2, 1), .time = 9000, .decode_time = -3000, .duration = 1, .key = false},
            {.data = field(3, 1), .time = 3000, .decode_time = 0, .duration = 1, .key = false},
            {.data = field(4, 1), .time = 6000, .decode_time = 3000, .duration = 2500, .key = true},
        };
        const auto [early, early_read] = copied(stream, reordered);
        EXPECT_EQ(inside(early, {"moov", "trak", "edts", "elst"}), words({0, 1, 12000, 6000, 0x10000}));
        EXPECT_EQ(in_stbl(early, "stts"), words({0, 2, 3, 3000, 1, 2500}));
        EXPECT_EQ(in_stbl(early, "ctts"), words({0, 3, 1, 6000, 1, 12000, 2, 3000}));
        EXPECT_TRUE(
            begins_with(inside(early, {"moov", "trak", "mdia", "mdhd"}), words({0, 0, 0, 90000, 11500})));
        EXPECT_TRUE(begins_with(inside(early, {"moov", "mvhd"}), words({0, 0, 0, 90000, 12000})));
        EXPECT_EQ(early_read, (std::vector<timing>{
                                  {0, -6000, 3000, true},
                                  {9000, -3000, 3000, false},
                                  {3000, 0, 3000, false},
                                  {6000, 3000, 3000, true},
                              }));

        auto milliseconds = stream;
        milliseconds.time_base = {.numerator = 1, .denominator = 1000};
        const auto late = std::vector<media::packet>{
            {.data = field(1, 1), .time = 500, .duration = 1, .key = true},
            {.data = field(2, 1), .time = 540, .duration = 1, .key = true},
            {.data = field(3, 1), .time = 580, .duration = 40, .key = true},
        };
        const auto [started, started_read] = copied(milliseconds, late);
        EXPECT_EQ(inside(started, {"moov", "trak", "edts", "elst"}),
                  words({0, 2, 500, 0xffffffff, 0x10000, 120, 0, 0x10000}));
        EXPECT_EQ(in_stbl(started, "stts"), words({0, 1, 3, 40}));
        EXPECT_FALSE(in_stbl(started, "ctts").has_value());
        EXPECT_FALSE(in_stbl(started, "stss").has_value());
        EXPECT_EQ(started_read,
                  (std::vector<timing>{{500, 500, 40, true}, {540, 540, 40, true}, {580, 580, 40, true}}));

        const auto undecoded = std::vector<media::packet>{
            {.data = field(1, 1), .time = 0, .duration = 33, .key = true},
            {.data = field(2, 1), .time = 100, .duration = 33, .key = false},
            {.data = field(3, 1), .time = 33, .duration = 33, .key = false},
            {.data = field(4, 1), .time = 67, .duration = 33, .key = false},
            {.data = field(5, 1), .time = 167, .key = false},
        };
        const auto [derived, derived_read] = copied(milliseconds, undecoded);
        EXPECT_EQ(inside(derived, {"moov", "trak", "edts", "elst"}), words({0, 1, 234, 34, 0x10000}));
        EXPECT_EQ(in_stbl(derived, "stts"), words({0, 4, 1, 33, 1, 34, 1, 33, 2, 67}));
        EXPECT_EQ(in_stbl(derived, "ctts"), words({0, 5, 1, 34, 1, 101, 1, 0, 1, 1, 1, 34}));
        EXPECT_TRUE(
            begins_with(inside(derived, {"moov", "trak", "mdia", "mdhd"}), words({0, 0, 0, 1000, 234})));
        EXPECT_TRUE(begins_with(inside(derived, {"moov", "mvhd"}), words({0, 0, 0, 1000, 234})));
        EXPECT_EQ(derived_read, (std::vector<timing>{
                                    {0, -34, 33, true},
                                    {100, -1, 67, false},
                                    {33, 33, 34, false},
                                    {67, 66, 33, false},
                                    {167, 133, 67, false},
                                }));

        const auto [plain, plain_read] = copied(
            milliseconds, std::vector<media::packet>{{.data = field(1, 1), .time = 0, .duration = 40}});
        EXPECT_FALSE(inside(plain, {"moov", "trak", "edts"}).has_value());
        EXPECT_EQ(in_stbl(plain, "stss"), words({0, 0}));
        EXPECT_EQ(plain_read, (std::vector<timing>{{0, 0, 40, false}}));
    }

    TEST(media_mp4, keeps_the_instants_of_any_time_base_and_widens_its_boxes_past_32_bits) {
        const auto stream = media::video_stream{
            .codec = "av1",
            .config = words({0x81000c00}),
            .frames = {.width = 64, .height = 48},
            .time_base = {.numerator = 1001, .denominator = 30000},
        };
        const auto path = scratch() / "bases.mp4";
        const auto steps = std::vector<media::packet>{
            {.data = field(1, 1), .time = 0, .duration = 1, .key = true},
            {.data = field(2, 1), .time = 1, .duration = 1, .key = false},
            {.data = field(3, 1), .time = 2, .duration = 1, .key = false},
        };
        ASSERT_TRUE(muxed<mp4_muxer>(path, stream, steps).close());
        const auto ntsc = contents(path);
        EXPECT_TRUE(
            begins_with(inside(ntsc, {"moov", "trak", "mdia", "mdhd"}), words({0, 0, 0, 30000, 3003})));
        EXPECT_EQ(inside(ntsc, {"moov", "trak", "mdia", "minf", "stbl", "stts"}), words({0, 1, 3, 1001}));

        auto opened = video_of<demuxer>(path);
        ASSERT_TRUE(opened) << opened.error();
        const auto base = opened->stream().time_base;
        EXPECT_EQ(base.numerator, 1U);
        EXPECT_EQ(base.denominator, 30000U);
        EXPECT_EQ(timings(drained(*opened)), (std::vector<timing>{
                                                 {0, 0, 1001, true},
                                                 {1001, 1001, 1001, false},
                                                 {2002, 2002, 1001, false},
                                             }));
        for (const auto ticks : std::initializer_list<media::ticks>{0, 1, 2}) {
            EXPECT_EQ(base.to_duration(ticks * 1001), stream.time_base.to_duration(ticks));
        }

        auto reordered = stream;
        reordered.codec = "h264";
        reordered.config = mkv::joined({field(0x0142001eff, 5), field(0xe000, 2)});
        const auto pictures = std::vector<media::packet>{
            {.data = field(1, 1), .time = 0, .decode_time = -1, .duration = 1, .key = true},
            {.data = field(2, 1), .time = 2, .decode_time = 0, .duration = 1, .key = false},
            {.data = field(3, 1), .time = 1, .decode_time = 1, .duration = 1, .key = false},
        };
        ASSERT_TRUE(muxed<mp4_muxer>(path, reordered, pictures).close());
        const auto composed = contents(path);
        EXPECT_EQ(inside(composed, {"moov", "trak", "mdia", "minf", "stbl", "ctts"}),
                  words({0, 3, 1, 1001, 1, 2002, 1, 0}));
        EXPECT_EQ(inside(composed, {"moov", "trak", "edts", "elst"}), words({0, 1, 3003, 1001, 0x10000}));
        auto shifted = video_of<demuxer>(path);
        ASSERT_TRUE(shifted) << shifted.error();
        EXPECT_EQ(timings(drained(*shifted)), (std::vector<timing>{
                                                  {0, -1001, 1001, true},
                                                  {2002, 0, 1001, false},
                                                  {1001, 1001, 1001, false},
                                              }));

        const auto late = pictures | std::views::transform([](media::packet packet) -> media::packet {
                              packet.time += 10;
                              packet.decode_time = *packet.decode_time + 10;
                              return packet;
                          }) |
                          std::ranges::to<std::vector>();
        ASSERT_TRUE(muxed<mp4_muxer>(path, reordered, late).close());
        EXPECT_EQ(inside(contents(path), {"moov", "trak", "edts", "elst"}),
                  words({0, 2, 10'010, 0xffffffff, 0x10000, 3003, 1001, 0x10000}));
        auto delayed = video_of<demuxer>(path);
        ASSERT_TRUE(delayed) << delayed.error();
        EXPECT_EQ(timings(drained(*delayed)), (std::vector<timing>{
                                                  {10'010, 9009, 1001, true},
                                                  {12'012, 10'010, 1001, false},
                                                  {11'011, 11'011, 1001, false},
                                              }));

        auto halves = stream;
        halves.time_base = {.numerator = 2, .denominator = 60};
        ASSERT_TRUE(muxed<mp4_muxer>(path, halves, steps).close());
        auto halved = video_of<demuxer>(path);
        ASSERT_TRUE(halved) << halved.error();
        EXPECT_EQ(halved->stream().time_base.denominator, 30U);
        EXPECT_EQ(timings(drained(*halved)),
                  timings(steps | std::views::transform([](media::packet packet) -> media::packet {
                              packet.decode_time = packet.time;
                              return packet;
                          }) |
                          std::ranges::to<std::vector>()));

        auto fine = stream;
        fine.time_base = {.numerator = 1, .denominator = 90000};
        constexpr auto longest = std::int64_t{0xffffffff};
        constexpr auto start = std::int64_t{1} << 32;
        const auto far = std::vector<media::packet>{
            {.data = field(1, 1), .time = start, .duration = longest, .key = true},
            {.data = field(2, 1), .time = start + longest, .duration = longest, .key = true},
            {.data = field(3, 1), .time = start + (2 * longest), .duration = longest, .key = true},
        };
        ASSERT_TRUE(muxed<mp4_muxer>(path, fine, far).close());
        const auto wide = contents(path);
        const auto end = static_cast<std::uint64_t>(start + (3 * longest));
        const auto header = [](std::uint64_t duration) -> std::vector<std::byte> {
            return mkv::joined(
                {words({0x01000000}), std::vector<std::byte>(16), words({90000}), field(duration, 8)});
        };
        EXPECT_TRUE(begins_with(inside(wide, {"moov", "mvhd"}), header(end)));
        EXPECT_TRUE(begins_with(inside(wide, {"moov", "trak", "mdia", "mdhd"}), header(3 * longest)));
        EXPECT_TRUE(begins_with(
            inside(wide, {"moov", "trak", "tkhd"}),
            mkv::joined({words({0x01000003}), std::vector<std::byte>(16), words({1, 0}), field(end, 8)})));
        EXPECT_EQ(inside(wide, {"moov", "trak", "edts", "elst"}), mkv::joined({
                                                                      words({0x01000000, 2}),
                                                                      field(start, 8),
                                                                      field(0xffffffffffffffff, 8),
                                                                      words({0x10000}),
                                                                      field(3 * longest, 8),
                                                                      field(0, 8),
                                                                      words({0x10000}),
                                                                  }));

        auto widened = video_of<demuxer>(path);
        ASSERT_TRUE(widened) << widened.error();
        EXPECT_EQ(widened->stream().duration, static_cast<media::ticks>(end));
        EXPECT_EQ(timings(drained(*widened)),
                  (std::vector<timing>{
                      {start, start, longest, true},
                      {start + longest, start + longest, longest, true},
                      {start + (2 * longest), start + (2 * longest), longest, true},
                  }));
    }

    TEST(media_mp4, refuses_streams_and_packets_it_cannot_write_by_name_and_goes_on_after_a_refused_packet) {
        const auto stream = media::video_stream{
            .codec = "h264",
            .config = mkv::joined({field(0x0142001eff, 5), field(0xe000, 2)}),
            .frames = {.width = 64, .height = 48},
            .time_base = {.numerator = 1, .denominator = 1000},
        };
        const auto changed = [&](auto change) -> media::video_stream {
            auto altered = stream;
            change(altered);
            return altered;
        };
        const auto path = scratch() / "refused.mp4";
        const auto refusals = std::to_array<
            std::tuple<media::video_stream, media::error_code, std::string_view>>({
            {
                changed([](media::video_stream& altered) -> void { altered.codec = "vp9"; }),
                media::error_code::not_supported,
                "the stream's codec is \"vp9\", rei writes av1, h264 and h265 into MP4",
            },
            {
                changed([](media::video_stream& altered) -> void {
                    altered.codec = "av1";
                    altered.config = words({0x81000000});
                }),
                media::error_code::not_supported,
                "the av1 stream is 4:4:4, rei reads 4:2:0 video only",
            },
            {
                changed([](media::video_stream& altered) -> void {
                    altered.frames.format = media::frame_format::p010;
                }),
                media::error_code::invalid_argument,
                "the stream's frame format isn't the one its h264 record describes",
            },
            {
                changed([](media::video_stream& altered) -> void { altered.frames.height = 0; }),
                media::error_code::invalid_argument,
                "the stream's frames are 64x0",
            },
            {
                changed([](media::video_stream& altered) -> void { altered.frames.width = 65536; }),
                media::error_code::limit_exceeded,
                "the stream's frames are 65536x48, larger than the 65535 a side an MP4 sample entry holds",
            },
            {
                changed([](media::video_stream& altered) -> void { altered.time_base.numerator = 0; }),
                media::error_code::invalid_argument,
                "the stream's time base is 0/1000",
            },
            {
                changed([](media::video_stream& altered) -> void {
                    altered.rate = {.numerator = 30, .denominator = 0};
                }),
                media::error_code::invalid_argument,
                "the stream's frame rate is 30/0",
            },
            {
                changed([](media::video_stream& altered) -> void {
                    altered.orientation = static_cast<media::orientation>(0);
                }),
                media::error_code::invalid_argument,
                "the stream's orientation is 0, none of the eight rei names",
            },
            {
                changed([](media::video_stream& altered) -> void {
                    altered.config.resize((std::size_t{1} << 24) + 1);
                }),
                media::error_code::limit_exceeded,
                "the stream's config is 16777217 bytes, more than the 16777216 rei writes into an MP4 sample "
                "entry",
            },
            {
                changed([](media::video_stream& altered) -> void {
                    altered.time_base = {.numerator = 3, .denominator = 2'000'000'000};
                }),
                media::error_code::not_supported,
                "the stream's time base of 3/2000000000 s needs an MP4 timescale of 2000000000 a second, "
                "more than the 1000000000 rei's reader keeps exact",
            },
        });
        for (const auto& [refused, code, mentioned] : refusals) {
            EXPECT_TRUE(has_error(mp4_muxer::create(path, refused), code, mentioned));
        }
        EXPECT_TRUE(has_error(mp4_muxer::create(scratch() / "vp9.mp4", std::get<0>(refusals[0])),
                              media::error_code::not_supported,
                              (scratch() / "vp9.mp4").string() + ": the stream's codec is \"vp9\""));

        auto writer = mp4_muxer::create(path, stream);
        ASSERT_TRUE(writer) << writer.error();
        const auto most = std::numeric_limits<media::ticks>::max();
        const auto packet_refusals = std::to_array<
            std::tuple<media::packet, media::error_code, std::string_view>>({
            {
                {.time = -1, .duration = 1},
                media::error_code::invalid_argument,
                "the packet's time is -1 ticks, before the stream's start, where an MP4 edit list would hide "
                "it",
            },
            {
                {.time = most / 1000},
                media::error_code::invalid_argument,
                "the packet starts 9223372036854775 ticks into the stream, past the 292 years rei's times "
                "hold",
            },
            {
                {.time = 0, .duration = -5},
                media::error_code::invalid_argument,
                "the packet's duration is -5 ticks",
            },
            {
                {.time = 1, .duration = most},
                media::error_code::invalid_argument,
                "the packet ends 1 + 9223372036854775807 ticks into the stream, past the 292 years rei's "
                "times hold",
            },
            {
                {.time = most / 1000, .duration = 0},
                media::error_code::invalid_argument,
                "past the 292 years rei's times hold",
            },
            {
                {.time = 0, .duration = std::int64_t{1} << 32},
                media::error_code::limit_exceeded,
                "the packet lasts 4294967296 ticks, more than the 4294967295 an MP4 sample's duration holds",
            },
            {
                {.time = 4, .decode_time = 5, .duration = 1},
                media::error_code::invalid_argument,
                "the packet's time of 4 ticks is before its decode time of 5",
            },
            {
                {.time = std::int64_t{1} << 31, .decode_time = 0, .duration = 1},
                media::error_code::limit_exceeded,
                "the packet is shown 2147483648 ticks after it is decoded, more than the 2147483647 an MP4 "
                "composition offset holds",
            },
        });
        for (const auto& [packet, code, mentioned] : packet_refusals) {
            EXPECT_TRUE(has_error(writer->write(packet), code, mentioned)) << mentioned;
        }

        const auto first = media::packet{
            .data = field(0x0102, 2),
            .time = 40,
            .decode_time = 10,
            .duration = 30,
            .key = true,
        };
        ASSERT_TRUE(writer->write(first));
        EXPECT_TRUE(
            has_error(writer->write({.data = field(0x0405, 2), .time = 50, .decode_time = 9, .duration = 1}),
                      media::error_code::invalid_argument,
                      "the packet decodes at 9 ticks, before the packet before it at 10"));
        EXPECT_TRUE(
            has_error(writer->write({.data = field(0x0607, 2), .time = 90, .duration = 1}),
                      media::error_code::invalid_argument,
                      "the packet at time 90 has no decode time, but the packets before it have one, and the "
                      "writer takes the decode times of a stream whose packets give them"));
        constexpr auto far_decode = 10 + (std::int64_t{1} << 32);
        EXPECT_TRUE(has_error(
            writer->write(
                {.data = field(0x0809, 2), .time = far_decode, .decode_time = far_decode, .duration = 1}),
            media::error_code::limit_exceeded,
            "the packet decodes 4294967296 ticks after the packet before it, more than the "
            "4294967295 an MP4 sample's duration holds"));
        const auto second =
            media::packet{.data = field(0x03, 1), .time = 60, .decode_time = 60, .duration = 20};
        ASSERT_TRUE(writer->write(second));
        ASSERT_TRUE(writer->close());
        EXPECT_TRUE(has_error(writer->write(second), media::error_code::invalid_argument,
                              "the MP4 writer is closed"));
        EXPECT_TRUE(
            has_error(writer->close(), media::error_code::invalid_argument, "the MP4 writer is closed"));

        auto opened = video_of<demuxer>(path);
        ASSERT_TRUE(opened) << opened.error();
        const auto kept = drained(*opened);
        EXPECT_EQ(timings(kept), (std::vector<timing>{{40, 10, 20, true}, {60, 60, 20, false}}));
        EXPECT_EQ(kept | std::views::transform(&media::packet::data) | std::ranges::to<std::vector>(),
                  (std::vector<std::vector<std::byte>>{first.data, second.data}));
        EXPECT_EQ(contents(path).size(), 48uz + 3 + inside(contents(path), {"moov"})->size() + 8);

        auto av1 = stream;
        av1.codec = "av1";
        av1.config = words({0x81000c00});
        auto unordered = mp4_muxer::create(path, av1);
        ASSERT_TRUE(unordered) << unordered.error();
        EXPECT_TRUE(
            has_error(unordered->write({.time = 3, .decode_time = 0, .duration = 1}),
                      media::error_code::invalid_argument,
                      "the av1 packet's time of 3 ticks isn't its decode time of 0, and AV1 in MP4 has no "
                      "composition offsets"));
        ASSERT_TRUE(unordered->write({.time = 5, .duration = 1}));
        EXPECT_TRUE(
            has_error(unordered->write({.time = 4, .duration = 1}), media::error_code::invalid_argument,
                      "the av1 packet's time of 4 ticks is before the time of the packet before it, 5, "
                      "and AV1 in MP4 has no composition offsets"));
        EXPECT_TRUE(unordered->write({.time = 6, .decode_time = 6, .duration = 1}));

        auto finest = stream;
        finest.time_base = {.numerator = 2, .denominator = 2'000'000'000};
        EXPECT_TRUE(mp4_muxer::create(path, finest));

        constexpr auto widest = std::int64_t{0xffffffff};
        constexpr auto latest = std::int64_t{0x7fffffff};
        const auto edges = std::vector<media::packet>{
            {.data = field(1, 1), .time = latest + 1, .decode_time = 1, .duration = widest, .key = true},
            {.data = field(2, 1), .time = widest + 1, .decode_time = widest + 1, .duration = 1, .key = false},
            {.data = field(3, 1), .time = widest + 1, .decode_time = widest + 1, .duration = 5, .key = false},
        };
        ASSERT_TRUE(muxed<mp4_muxer>(path, stream, edges).close());
        EXPECT_TRUE(begins_with(inside(contents(path), {"moov", "mvhd"}),
                                mkv::joined({words({0x01000000}), std::vector<std::byte>(16), words({1000}),
                                             field(widest + 6, 8)})));
        auto edged = video_of<demuxer>(path);
        ASSERT_TRUE(edged) << edged.error();
        EXPECT_EQ(edged->stream().duration, widest + 6);
        EXPECT_EQ(timings(drained(*edged)), (std::vector<timing>{
                                                {latest + 1, 1, widest - latest, true},
                                                {widest + 1, widest + 1, 0, false},
                                                {widest + 1, widest + 1, 5, false},
                                            }));

        constexpr auto half = (latest + 1) / 2;
        const auto derived_edges = std::vector<media::packet>{
            {.data = field(1, 1), .time = half, .duration = 1, .key = true},
            {.data = field(2, 1), .time = 0, .duration = 1, .key = false},
            {.data = field(3, 1), .time = 1, .duration = 1, .key = false},
            {.data = field(4, 1), .time = half + widest, .duration = 5, .key = false},
        };
        ASSERT_TRUE(muxed<mp4_muxer>(path, stream, derived_edges).close());
        auto derived_edged = video_of<demuxer>(path);
        ASSERT_TRUE(derived_edged) << derived_edged.error();
        EXPECT_EQ(timings(drained(*derived_edged)), (std::vector<timing>{
                                                        {half, 1 - half, widest, true},
                                                        {0, 2 - half, 1, false},
                                                        {1, 1, half - 1, false},
                                                        {half + widest, widest + 1, 5, false},
                                                    }));
        EXPECT_TRUE(
            has_error(muxed<mp4_muxer>(path, stream,
                                       std::vector<media::packet>{
                                           {.time = 0, .duration = 1},
                                           {.time = widest + 1, .duration = 1},
                                       })
                          .close(),
                      media::error_code::limit_exceeded,
                      "the decode times derived for samples 1 and 2 are 4294967296 ticks apart, more than "
                      "the 4294967295 an MP4 sample's duration holds"));
        EXPECT_TRUE(
            has_error(muxed<mp4_muxer>(path, stream,
                                       std::vector<media::packet>{
                                           {.time = half, .duration = 1},
                                           {.time = 0, .duration = 1},
                                           {.time = 0, .duration = 1},
                                       })
                          .close(),
                      media::error_code::limit_exceeded,
                      "sample 1 is shown 2147483648 ticks after the decode time derived for it, more than "
                      "the 2147483647 an MP4 composition offset holds"));
        EXPECT_TRUE(
            has_error(muxed<mp4_muxer>(path, stream, std::vector<media::packet>{{.time = 0}}).close(),
                      media::error_code::invalid_argument,
                      "the track's one sample has no duration, and there is no sample before it to take "
                      "one from"));

        auto ntsc = stream;
        ntsc.time_base = {.numerator = 1001, .denominator = 30000};
        EXPECT_TRUE(
            has_error(muxed<mp4_muxer>(path, ntsc,
                                       std::vector<media::packet>{
                                           {.time = 0, .duration = 1},
                                           {.time = (widest / 1001) + 1, .duration = 1},
                                       })
                          .close(),
                      media::error_code::limit_exceeded,
                      "the decode times derived for samples 1 and 2 are 4290677 ticks apart, more than "
                      "the 4290676 an MP4 sample's duration holds"));
        EXPECT_TRUE(
            has_error(muxed<mp4_muxer>(path, ntsc,
                                       std::vector<media::packet>{
                                           {.time = (latest / 2002) + 1, .duration = 1},
                                           {.time = 0, .duration = 1},
                                           {.time = 0, .duration = 1},
                                       })
                          .close(),
                      media::error_code::limit_exceeded,
                      "sample 1 is shown 2145340 ticks after the decode time derived for it, more than "
                      "the 2145338 an MP4 composition offset holds"));

        auto undecoded = mp4_muxer::create(path, stream);
        ASSERT_TRUE(undecoded) << undecoded.error();
        ASSERT_TRUE(undecoded->write({.data = field(1, 1), .time = 0, .duration = 1, .key = true}));
        EXPECT_TRUE(
            has_error(undecoded->write({.time = 1, .decode_time = 1, .duration = 7}),
                      media::error_code::invalid_argument,
                      "the packet decodes at 1 ticks, but the packets before it have no decode time, and "
                      "the writer derives the decode times of a stream whose packets give none"));
        ASSERT_TRUE(undecoded->close());
        auto undecoded_read = video_of<demuxer>(path);
        ASSERT_TRUE(undecoded_read) << undecoded_read.error();
        EXPECT_EQ(timings(drained(*undecoded_read)), (std::vector<timing>{{0, 0, 1, true}}));

        auto seconds = stream;
        seconds.time_base = {.numerator = 1, .denominator = 1};
        constexpr auto last_second = std::int64_t{9'223'372'037} - 300;
        auto ending = mp4_muxer::create(path, seconds);
        ASSERT_TRUE(ending) << ending.error();
        ASSERT_TRUE(ending->write({.time = last_second + 200, .decode_time = last_second, .duration = 1}));
        ASSERT_TRUE(
            ending->write({.time = last_second + 150, .decode_time = last_second + 100, .duration = 1}));
        EXPECT_TRUE(has_error(ending->close(), media::error_code::invalid_argument,
                              "the frame shown last, at 9223371937 ticks, lasts 100 ticks, past the 292 "
                              "years rei's times hold"));
    }

    TEST(media_muxer,
         copies_every_fixture_with_decode_times_or_no_reordering_into_fragmented_mp4_and_reads_it_back) {
        auto names = fixtures | std::views::transform(&fixture_stream::name) | std::ranges::to<std::vector>();
        names.append_range(
            std::to_array<std::string_view>({"av1_tools.mp4", "av1_hidden_key.mp4", "av1_lost_key.mp4"}));

        for (const auto name : names) {
            SCOPED_TRACE(name);
            auto source = video_of<both>(fixture(name));
            ASSERT_TRUE(source) << source.error();

            const auto original = source->stream();
            const auto packets = drained(*source);
            const auto decodes = packets |
                                 std::views::transform([](const media::packet& packet) -> media::ticks {
                                     return packet.decode_time.value_or(packet.time);
                                 }) |
                                 std::ranges::to<std::vector>();
            const auto path = scratch() / "copy.mp4";
            auto writer = media::basic_muxer<media::fragmented_mp4>::create(path, original);
            ASSERT_TRUE(writer) << writer.error();
            const auto back = std::ranges::adjacent_find(decodes, std::ranges::greater{});
            if (back != decodes.end()) {
                const auto refused = static_cast<std::size_t>(back - decodes.begin()) + 1;
                for (const auto& packet : std::span{packets}.first(refused)) {
                    ASSERT_TRUE(writer->write(packet));
                }
                EXPECT_FALSE(packets[refused].decode_time.has_value());
                EXPECT_TRUE(
                    has_error(writer->write(packets[refused]), media::error_code::invalid_argument,
                              "derives no decode times: plain MP4 derives them at close, and Matroska "
                              "needs none"));
                continue;
            }

            for (const auto& packet : packets) {
                ASSERT_TRUE(writer->write(packet));
            }
            ASSERT_TRUE(writer->close());

            auto copy = video_of<both>(path);
            ASSERT_TRUE(copy) << copy.error();
            const auto& video = copy->stream();
            EXPECT_EQ(both::open(path)->format(), "mp4");
            EXPECT_EQ(video.codec, original.codec);
            EXPECT_EQ(video.config, original.config);
            EXPECT_EQ(video.frames.width, original.frames.width);
            EXPECT_EQ(video.frames.height, original.frames.height);
            EXPECT_EQ(video.frames.format, original.frames.format);
            EXPECT_EQ(video.frames.color, original.frames.color);
            EXPECT_EQ(video.frames.matrix, original.frames.matrix);
            EXPECT_EQ(video.frames.range, original.frames.range);
            EXPECT_EQ(video.orientation, original.orientation);
            EXPECT_EQ(video.time_base.numerator, original.time_base.numerator);
            EXPECT_EQ(video.time_base.denominator, original.time_base.denominator);

            auto durations = std::vector<media::ticks>{};
            for (auto i = 1uz; i < decodes.size(); i++) {
                durations.push_back(decodes[i] - decodes[i - 1]);
            }
            durations.push_back(packets.back().duration.value_or(durations.back()));
            const auto indices = std::views::iota(0uz, packets.size());
            auto order = indices | std::ranges::to<std::vector>();
            std::ranges::stable_sort(order, {},
                                     [&](std::size_t index) -> media::ticks { return packets[index].time; });
            for (auto i = 0uz; i + 1 < order.size(); i++) {
                durations[order[i]] = packets[order[i + 1]].time - packets[order[i]].time;
            }

            EXPECT_EQ(
                video.duration,
                std::ranges::max(indices | std::views::transform([&](std::size_t index) -> media::ticks {
                                     return packets[index].time + durations[index];
                                 })));
            EXPECT_EQ(timings(drained(*copy)),
                      indices | std::views::transform([&](std::size_t index) -> timing {
                          return {
                              packets[index].time,
                              decodes[index],
                              durations[index],
                              packets[index].key,
                          };
                      }) | std::ranges::to<std::vector>());
            ASSERT_TRUE(copy->seek(0));
            EXPECT_EQ(drained(*copy) | std::views::transform(&media::packet::data) |
                          std::ranges::to<std::vector>(),
                      packets | std::views::transform(&media::packet::data) | std::ranges::to<std::vector>());
        }
    }

    TEST(
        media_mp4,
        writes_nothing_until_a_fragment_ends_then_ftyp_moov_and_each_moof_and_mdat_whole_and_the_mfra_at_close) {
        const auto stream = media::video_stream{
            .codec = "av1",
            .config = words({0x81000c00}),
            .frames = {.width = 64, .height = 48},
            .time_base = {.numerator = 1, .denominator = 1000},
        };
        const auto packets = std::vector<media::packet>{
            {.data = field(0x010203, 3), .time = 0, .duration = 40, .key = true},
            {.data = field(0x0405, 2), .time = 40, .duration = 40, .key = false},
            {.data = field(0x06070809, 4), .time = 80, .duration = 50, .key = true},
        };
        const auto matrix = words({0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000});
        const auto entry = box("av01", {
                                           field(1, 8),
                                           std::vector<std::byte>(16),
                                           words({0x00400030, 0x480000, 0x480000, 0}),
                                           field(1, 2),
                                           std::vector<std::byte>(32),
                                           field(0x0018ffff, 4),
                                           box("av1C", {words({0x81000c00})}),
                                           box("colr", {text("nclx"), field(0x0001000d0001, 6), field(0, 1)}),
                                       });
        const auto stbl = box("stbl", {
                                          box("stsd", {words({0, 1}), entry}),
                                          box("stts", {words({0, 0})}),
                                          box("stsc", {words({0, 0})}),
                                          box("stsz", {words({0, 0, 0})}),
                                          box("stco", {words({0, 0})}),
                                      });
        const auto head = mkv::joined({
            box("ftyp", {text("iso5"), words({0x200}), text("iso5iso6av01mp41")}),
            box("moov",
                {
                    box("mvhd",
                        {
                            words({0, 0, 0, 1000, 0, 0x10000}),
                            field(0x0100, 2),
                            std::vector<std::byte>(10),
                            matrix,
                            std::vector<std::byte>(24),
                            words({2}),
                        }),
                    box("trak",
                        {
                            box("tkhd",
                                {words({3, 0, 0, 1, 0, 0, 0, 0, 0, 0}), matrix, words({0x400000, 0x300000})}),
                            box("mdia",
                                {
                                    box("mdhd", {words({0, 0, 0, 1000, 0, 0x55c40000})}),
                                    box("hdlr", {words({0, 0}), text("vide"), std::vector<std::byte>(13)}),
                                    box("minf",
                                        {
                                            box("vmhd", {words({1, 0, 0})}),
                                            box("dinf",
                                                {box("dref", {words({0, 1}), box("url ", {words({1})})})}),
                                            stbl,
                                        }),
                                }),
                        }),
                    box("mvex", {box("trex", {words({0, 1, 1, 0, 0, 0})})}),
                }),
        });
        const auto first = mkv::joined({
            box("moof",
                {
                    box("mfhd", {words({0, 1})}),
                    box("traf",
                        {
                            box("tfhd", {words({0x20000, 1})}),
                            box("tfdt", {words({0x01000000}), field(0, 8)}),
                            box("trun", {words({0x701, 2, 120, 40, 3, 0, 40, 2, 0x10000})}),
                        }),
                }),
            box("mdat", {field(0x010203, 3), field(0x0405, 2)}),
        });
        const auto second = mkv::joined({
            box("moof",
                {
                    box("mfhd", {words({0, 2})}),
                    box("traf",
                        {
                            box("tfhd", {words({0x20000, 1})}),
                            box("tfdt", {words({0x01000000}), field(80, 8)}),
                            box("trun", {words({0x701, 1, 108, 50, 4, 0})}),
                        }),
                }),
            box("mdat", {field(0x06070809, 4)}),
        });
        const auto mfra = box("mfra", {
                                          box("tfra",
                                              {
                                                  words({0x01000000, 1, 0, 2}),
                                                  field(0, 8),
                                                  field(head.size(), 8),
                                                  field(0x010101, 3),
                                                  field(80, 8),
                                                  field(head.size() + first.size(), 8),
                                                  field(0x010101, 3),
                                              }),
                                          box("mfro", {words({0, 86})}),
                                      });

        const auto path = scratch() / "fragments.mp4";
        const auto finished = mkv::joined({head, first, second, mfra});
        auto writer = media::basic_muxer<media::fragmented_mp4>::create(path, stream);
        ASSERT_TRUE(writer) << writer.error();
        EXPECT_TRUE(contents(path).empty());
        ASSERT_TRUE(writer->write(packets[0]));
        ASSERT_TRUE(writer->write(packets[1]));
        EXPECT_TRUE(contents(path).empty());
        ASSERT_TRUE(writer->write(packets[2]));
        EXPECT_EQ(contents(path), mkv::joined({head, first}));
        auto early = video_of<demuxer>(path);
        ASSERT_TRUE(early) << early.error();
        EXPECT_EQ(timings(drained(*early)), (std::vector<timing>{{0, 0, 40, true}, {40, 40, 40, false}}));
        ASSERT_TRUE(writer->close());
        EXPECT_EQ(contents(path), finished);

        auto late = video_of<demuxer>(path);
        ASSERT_TRUE(late) << late.error();
        EXPECT_EQ(timings(drained(*late)),
                  (std::vector<timing>{{0, 0, 40, true}, {40, 40, 40, false}, {80, 80, 50, true}}));

        ASSERT_TRUE(media::basic_muxer<media::fragmented_mp4>::create(path, stream)->close());
        EXPECT_EQ(contents(path), mkv::joined({head, box("mfra", {box("tfra", {words({0x01000000, 1, 0, 0})}),
                                                                  box("mfro", {words({0, 48})})})}));
        auto none = video_of<demuxer>(path);
        ASSERT_TRUE(none) << none.error();
        EXPECT_FALSE(none->read()->has_value());
    }

    TEST(media_mp4,
         cuts_fragments_at_key_frames_and_a_second_after_their_first_decode_and_shifts_the_start_by_an_edit) {
        const auto stream = media::video_stream{
            .codec = "h264",
            .config = mkv::joined({field(0x0142001eff, 5), field(0xe000, 2)}),
            .frames = {.width = 64, .height = 48},
            .time_base = {.numerator = 1, .denominator = 2000},
        };
        const auto fragments =
            [](std::span<const std::byte> file) -> std::vector<std::pair<std::uint64_t, std::uint32_t>> {
            auto found = std::vector<std::pair<std::uint64_t, std::uint32_t>>{};
            for (auto offset = 0uz; offset + 8 <= file.size();) {
                const auto size = media::detail::big_endian<std::uint32_t>(file, offset);
                const auto top = file.subspan(offset, size);
                if (std::ranges::equal(top.subspan(4, 4), text("moof"))) {
                    const auto tfdt = inside(top, {"moof", "traf", "tfdt"});
                    const auto trun = inside(top, {"moof", "traf", "trun"});
                    found.emplace_back(media::detail::big_endian<std::uint64_t>(
                                           tfdt.value_or(std::vector<std::byte>(12)), 4),
                                       media::detail::big_endian<std::uint32_t>(
                                           trun.value_or(std::vector<std::byte>(8)), 4));
                }

                offset += size;
            }

            return found;
        };

        auto packets = std::vector<media::packet>{};
        for (const auto& [time, decode, key] : std::to_array<std::tuple<media::ticks, media::ticks, bool>>({
                 {0, -2, true},
                 {6, -1, false},
                 {2, 0, false},
                 {1999, 1997, false},
                 {2000, 1998, false},
                 {2102, 2100, true},
                 {2101, 2101, false},
                 {4100, 4100, false},
             })) {
            packets.push_back({
                .data = field(packets.size() + 1, 1),
                .time = time,
                .decode_time = decode,
                .duration = 1,
                .key = key,
            });
        }
        const auto path = scratch() / "cut.mp4";
        ASSERT_TRUE(muxed<media::basic_muxer<media::fragmented_mp4>>(path, stream, packets).close());
        const auto file = contents(path);
        ASSERT_EQ(fragments(file), (std::vector<std::pair<std::uint64_t, std::uint32_t>>{
                                       {0, 4},
                                       {2000, 1},
                                       {2102, 2},
                                       {4102, 1},
                                   }));
        EXPECT_EQ(inside(file, {"moov", "trak", "edts", "elst"}), words({0, 1, 0, 2, 0x10000}));
        EXPECT_TRUE(begins_with(inside(file, {"moof", "traf", "trun"}),
                                words({0xf01, 4, 160, 1, 1, 0, 2, 1, 1, 0x10000, 7})));

        auto opened = video_of<demuxer>(path);
        ASSERT_TRUE(opened) << opened.error();
        EXPECT_EQ(timings(drained(*opened)), (std::vector<timing>{
                                                 {0, -2, 2, true},
                                                 {6, -1, 1993, false},
                                                 {2, 0, 4, false},
                                                 {1999, 1997, 1, false},
                                                 {2000, 1998, 101, false},
                                                 {2102, 2100, 1998, true},
                                                 {2101, 2101, 1, false},
                                                 {4100, 4100, 1, false},
                                             }));
        EXPECT_EQ(opened->stream().duration, 4101);

        const auto tfra = inside(file, {"mfra", "tfra"});
        ASSERT_TRUE(tfra.has_value());
        EXPECT_EQ(media::detail::big_endian<std::uint32_t>(*tfra, 12), 2U);
        for (const auto& [entry, time, fragment] :
             std::to_array<std::tuple<std::size_t, std::uint64_t, std::size_t>>({
                 {16, 2, 0},
                 {35, 2104, 2},
             })) {
            EXPECT_EQ(media::detail::big_endian<std::uint64_t>(*tfra, entry), time);
            const auto moof = media::detail::big_endian<std::uint64_t>(*tfra, entry + 8);
            ASSERT_LT(moof, file.size());
            EXPECT_TRUE(
                begins_with(inside(std::span{file}.subspan(moof), {"moof", "traf", "tfdt"}),
                            mkv::joined({words({0x01000000}), field(fragments(file)[fragment].first, 8)})));
        }

        auto late = stream;
        late.codec = "av1";
        late.config = words({0x81000c00});
        ASSERT_TRUE(
            muxed<media::basic_muxer<media::fragmented_mp4>>(
                path, late,
                std::vector<media::packet>{{.data = field(1, 1), .time = 500, .duration = 40, .key = true}})
                .close());
        const auto started = contents(path);
        EXPECT_FALSE(inside(started, {"moov", "trak", "edts"}).has_value());
        EXPECT_EQ(fragments(started), (std::vector<std::pair<std::uint64_t, std::uint32_t>>{{500, 1}}));
        auto starting = video_of<demuxer>(path);
        ASSERT_TRUE(starting) << starting.error();
        EXPECT_EQ(timings(drained(*starting)), (std::vector<timing>{{500, 500, 40, true}}));
    }

    TEST(media_mp4, refuses_in_fragments_what_it_cannot_write_by_name_and_goes_on_after_a_refused_packet) {
        const auto stream = media::video_stream{
            .codec = "h264",
            .config = mkv::joined({field(0x0142001eff, 5), field(0xe000, 2)}),
            .frames = {.width = 64, .height = 48},
            .time_base = {.numerator = 1, .denominator = 1000},
        };
        using fragmented_muxer = media::basic_muxer<media::fragmented_mp4>;
        const auto path = scratch() / "refused.mp4";
        auto vp9 = stream;
        vp9.codec = "vp9";
        EXPECT_TRUE(has_error(fragmented_muxer::create(path, vp9), media::error_code::not_supported,
                              "the stream's codec is \"vp9\", rei writes av1, h264 and h265 into MP4"));

        auto writer = fragmented_muxer::create(path, stream);
        ASSERT_TRUE(writer) << writer.error();
        ASSERT_TRUE(writer->write({.data = field(1, 1), .time = 0, .duration = 33, .key = true}));
        ASSERT_TRUE(writer->write({.data = field(2, 1), .time = 100, .duration = 33}));
        EXPECT_TRUE(
            has_error(writer->write({.data = field(3, 1), .time = 33, .duration = 33}),
                      media::error_code::invalid_argument,
                      "the packet has no decode time and its time of 33 ticks is before the packet before "
                      "it at 100, and a fragmented MP4 is written as it goes and derives no decode times: "
                      "plain MP4 derives them at close, and Matroska needs none"));
        EXPECT_TRUE(
            has_error(writer->write({.data = field(3, 1), .time = 150, .decode_time = 99, .duration = 33}),
                      media::error_code::invalid_argument,
                      "the packet decodes at 99 ticks, before the packet before it at 100"));
        ASSERT_TRUE(writer->write({.data = field(4, 1), .time = 133, .decode_time = 101}));
        ASSERT_TRUE(writer->close());
        EXPECT_TRUE(has_error(writer->write({.time = 200, .duration = 1}),
                              media::error_code::invalid_argument, "the fragmented MP4 writer is closed"));
        EXPECT_TRUE(has_error(writer->close(), media::error_code::invalid_argument,
                              "the fragmented MP4 writer is closed"));
        auto opened = video_of<demuxer>(path);
        ASSERT_TRUE(opened) << opened.error();
        EXPECT_EQ(timings(drained(*opened)),
                  (std::vector<timing>{{0, 0, 100, true}, {100, 100, 33, false}, {133, 101, 1, false}}));

        auto av1 = stream;
        av1.codec = "av1";
        av1.config = words({0x81000c00});
        auto unordered = fragmented_muxer::create(path, av1);
        ASSERT_TRUE(unordered) << unordered.error();
        ASSERT_TRUE(unordered->write({.time = 5, .duration = 1}));
        EXPECT_TRUE(
            has_error(unordered->write({.time = 4, .duration = 1}), media::error_code::invalid_argument,
                      "the av1 packet's time of 4 ticks is before the time of the packet before it, 5, and "
                      "AV1 in MP4 has no composition offsets"));

        EXPECT_TRUE(
            has_error(muxed<fragmented_muxer>(path, stream, std::vector<media::packet>{{.time = 0}}).close(),
                      media::error_code::invalid_argument,
                      "the track's one sample has no duration, and there is no sample before it to take one "
                      "from"));

        auto finest = stream;
        finest.time_base = {.numerator = 1, .denominator = 1'000'000'000};
        constexpr auto farthest = std::int64_t{1} << 62;
        auto far = fragmented_muxer::create(path, finest);
        ASSERT_TRUE(far) << far.error();
        EXPECT_TRUE(
            has_error(far->write({.time = farthest + 1, .duration = 1}), media::error_code::limit_exceeded,
                      "the packet decodes 4611686018427387905 ticks into the track's fragments, past the "
                      "4611686018427387904 rei reads"));
        ASSERT_TRUE(far->write({.time = farthest - 10, .key = true}));
        ASSERT_TRUE(far->write({.time = farthest}));
        EXPECT_TRUE(has_error(
            far->close(), media::error_code::limit_exceeded,
            "the last packet decodes 4611686018427387904 ticks into the track's fragments and lasts 10, "
            "past the 4611686018427387904 rei reads"));

        auto seconds = stream;
        seconds.time_base = {.numerator = 1, .denominator = 1};
        constexpr auto last_second = std::int64_t{9'223'372'037} - 300;
        auto ending = fragmented_muxer::create(path, seconds);
        ASSERT_TRUE(ending) << ending.error();
        ASSERT_TRUE(ending->write({.time = last_second, .key = true}));
        ASSERT_TRUE(ending->write({.time = last_second + 200}));
        EXPECT_TRUE(
            has_error(ending->close(), media::error_code::invalid_argument,
                      "the last packet, at 9223371937 ticks, lasts 200 ticks, past the 292 years rei's times "
                      "hold"));
    }

    TEST(
        media_muxer,
        copies_every_fixture_the_fragmented_writer_takes_into_hybrid_mp4_and_reads_it_back_as_the_plain_copy) {
        auto names = fixtures | std::views::transform(&fixture_stream::name) | std::ranges::to<std::vector>();
        names.append_range(
            std::to_array<std::string_view>({"av1_tools.mp4", "av1_hidden_key.mp4", "av1_lost_key.mp4"}));

        using stream_fields =
            std::tuple<std::string, std::vector<std::byte>, std::uint32_t, std::uint32_t, media::frame_format,
                       media::color_space, media::matrix, media::range, media::orientation, std::uint32_t,
                       std::uint32_t, std::optional<media::ticks>>;
        const auto fields_of = [](const media::video_stream& video) -> stream_fields {
            return {
                video.codec,
                video.config,
                video.frames.width,
                video.frames.height,
                video.frames.format,
                video.frames.color,
                video.frames.matrix,
                video.frames.range,
                video.orientation,
                video.time_base.numerator,
                video.time_base.denominator,
                video.duration,
            };
        };

        auto refused = std::vector<std::string_view>{};
        for (const auto name : names) {
            SCOPED_TRACE(name);
            auto source = video_of<both>(fixture(name));
            ASSERT_TRUE(source) << source.error();

            const auto original = source->stream();
            const auto packets = drained(*source);
            const auto fragmented_path = scratch() / "fragmented.mp4";
            const auto path = scratch() / "hybrid.mp4";
            auto fragmented = fragmented_muxer::create(fragmented_path, original);
            auto hybrid = hybrid_muxer::create(path, original);
            ASSERT_TRUE(fragmented) << fragmented.error();
            ASSERT_TRUE(hybrid) << hybrid.error();
            auto taken = true;
            for (const auto& packet : packets) {
                const auto into_fragments = fragmented->write(packet);
                const auto into_hybrid = hybrid->write(packet);
                if (!into_fragments) {
                    EXPECT_TRUE(has_error(into_hybrid, into_fragments.error().code(),
                                          into_fragments.error().detail()));
                    taken = false;
                    break;
                }

                ASSERT_TRUE(into_hybrid) << into_hybrid.error();
            }
            if (!taken) {
                refused.push_back(name);
                continue;
            }

            ASSERT_TRUE(fragmented->close());
            ASSERT_TRUE(hybrid->close());
            const auto plain_path = scratch() / "plain.mp4";
            ASSERT_TRUE(muxed<mp4_muxer>(plain_path, original, packets).close());

            auto copy = video_of<both>(path);
            auto plain = video_of<both>(plain_path);
            ASSERT_TRUE(copy) << copy.error();
            ASSERT_TRUE(plain) << plain.error();
            EXPECT_EQ(both::open(path)->format(), "mp4");
            EXPECT_EQ(fields_of(copy->stream()), fields_of(plain->stream()));
            const auto copied = drained(*copy);
            const auto expected = drained(*plain);
            EXPECT_EQ(timings(copied), timings(expected));
            EXPECT_EQ(copied | std::views::transform(&media::packet::data) | std::ranges::to<std::vector>(),
                      expected | std::views::transform(&media::packet::data) |
                          std::ranges::to<std::vector>());

            const auto file = contents(path);
            const auto fragments = contents(fragmented_path);
            const auto moov = inside(file, {"moov"});
            const auto plain_moov = inside(contents(plain_path), {"moov"});
            const auto mfra = inside(fragments, {"mfra"});
            ASSERT_TRUE(moov && plain_moov && mfra);
            EXPECT_FALSE(inside(*moov, {"mvex"}).has_value());
            EXPECT_EQ(unchunked(*moov, ""), unchunked(*plain_moov, ""));

            const auto head = std::size_t{media::detail::big_endian<std::uint32_t>(fragments, 0)};
            const auto interior =
                std::span{fragments}.subspan(head, fragments.size() - head - mfra->size() - 8);
            EXPECT_EQ(file, mkv::joined({
                                std::span{fragments}.first(head) | std::ranges::to<std::vector>(),
                                box("free", {}),
                                field(interior.size() + 8, 4),
                                text("mdat"),
                                interior | std::ranges::to<std::vector>(),
                                box("moov", {*moov}),
                            }));
        }

        EXPECT_EQ(refused, (std::vector<std::string_view>{"h264_interleaved.mkv", "h265_pq.mkv"}));
    }

    TEST(media_mp4,
         writes_the_fragmented_file_behind_two_free_boxes_then_the_plain_moov_and_an_mdat_header_over_them) {
        const auto stream = media::video_stream{
            .codec = "av1",
            .config = words({0x81000c00}),
            .frames = {.width = 64, .height = 48},
            .time_base = {.numerator = 1, .denominator = 1000},
        };
        const auto packets = std::vector<media::packet>{
            {.data = field(0x010203, 3), .time = 0, .duration = 40, .key = true},
            {.data = field(0x0405, 2), .time = 40, .duration = 40, .key = false},
            {.data = field(0x06070809, 4), .time = 80, .duration = 50, .key = true},
        };
        const auto ftyp = box("ftyp", {text("iso5"), words({0x200}), text("iso5iso6av01mp41")});
        const auto unclosed = mkv::joined({ftyp, box("free", {}), box("free", {})});
        const auto fragmented_path = scratch() / "fragmented.mp4";
        const auto path = scratch() / "hybrid.mp4";
        const auto plain_path = scratch() / "plain.mp4";
        const auto stbl = std::initializer_list<std::string_view>{"moov", "trak", "mdia", "minf", "stbl"};
        const auto in_stbl = [&](std::span<const std::byte> file,
                                 std::string_view type) -> std::optional<std::vector<std::byte>> {
            return inside(file, stbl)
                .and_then([&](const std::vector<std::byte>& table) -> std::optional<std::vector<std::byte>> {
                    return inside(table, {type});
                });
        };

        auto fragmented = fragmented_muxer::create(fragmented_path, stream);
        auto writer = hybrid_muxer::create(path, stream);
        ASSERT_TRUE(fragmented) << fragmented.error();
        ASSERT_TRUE(writer) << writer.error();
        EXPECT_TRUE(contents(path).empty());
        for (const auto& packet : packets) {
            ASSERT_TRUE(fragmented->write(packet));
            ASSERT_TRUE(writer->write(packet));
            const auto now = contents(fragmented_path);
            EXPECT_EQ(contents(path),
                      now.empty() ? now
                                  : mkv::joined({
                                        unclosed,
                                        std::span{now}.subspan(ftyp.size()) | std::ranges::to<std::vector>(),
                                    }));
        }
        EXPECT_TRUE(has_prefix(contents(path), unclosed));

        ASSERT_TRUE(fragmented->close());
        ASSERT_TRUE(writer->close());
        ASSERT_TRUE(muxed<mp4_muxer>(plain_path, stream, packets).close());
        const auto fragments = contents(fragmented_path);
        const auto initial = inside(fragments, {"moov"});
        const auto mfra = inside(fragments, {"mfra"});
        const auto file = contents(path);
        const auto moov = inside(file, {"moov"});
        ASSERT_TRUE(initial && mfra && moov);
        const auto interior =
            std::span{fragments}.subspan(ftyp.size(), fragments.size() - ftyp.size() - mfra->size() - 8);
        EXPECT_EQ(file, mkv::joined({
                            ftyp,
                            box("free", {}),
                            field(interior.size() + 8, 4),
                            text("mdat"),
                            interior | std::ranges::to<std::vector>(),
                            box("moov", {*moov}),
                        }));
        const auto data = ftyp.size() + 16 + initial->size() + 8 + 120;
        EXPECT_EQ(in_stbl(file, "stsc"), words({0, 2, 1, 2, 1, 2, 1, 1}));
        EXPECT_EQ(in_stbl(file, "stco"), words({0, 2, static_cast<std::uint32_t>(data),
                                                static_cast<std::uint32_t>(data + 5 + 108)}));
        EXPECT_EQ(unchunked(*moov, ""), unchunked(*inside(contents(plain_path), {"moov"}), ""));
        auto opened = video_of<demuxer>(path);
        ASSERT_TRUE(opened) << opened.error();
        EXPECT_EQ(timings(drained(*opened)),
                  (std::vector<timing>{{0, 0, 40, true}, {40, 40, 40, false}, {80, 80, 50, true}}));

        ASSERT_TRUE(hybrid_muxer::create(path, stream)->close());
        ASSERT_TRUE(fragmented_muxer::create(fragmented_path, stream)->close());
        ASSERT_TRUE(mp4_muxer::create(plain_path, stream)->close());
        const auto empty_initial = inside(contents(fragmented_path), {"moov"});
        const auto empty_moov = inside(contents(plain_path), {"moov"});
        ASSERT_TRUE(empty_initial && empty_moov);
        EXPECT_EQ(contents(path), mkv::joined({
                                      ftyp,
                                      box("free", {}),
                                      field(empty_initial->size() + 16, 4),
                                      text("mdat"),
                                      box("moov", {*empty_initial}),
                                      box("moov", {*empty_moov}),
                                  }));
        EXPECT_EQ(in_stbl(contents(path), "stsc"), words({0, 0}));
        EXPECT_EQ(in_stbl(contents(path), "stco"), words({0, 0}));
        auto none = video_of<demuxer>(path);
        ASSERT_TRUE(none) << none.error();
        EXPECT_FALSE(none->read()->has_value());

        const auto late = std::vector<media::packet>{
            {.data = field(1, 1), .time = 500, .duration = 40, .key = true},
            {.data = field(2, 1), .time = 540, .duration = 40, .key = false},
        };
        ASSERT_TRUE(muxed<hybrid_muxer>(path, stream, late).close());
        ASSERT_TRUE(muxed<mp4_muxer>(plain_path, stream, late).close());
        const auto started = contents(path);
        EXPECT_EQ(inside(started, {"moov", "trak", "edts", "elst"}),
                  words({0, 2, 500, 0xffffffff, 0x10000, 80, 0, 0x10000}));
        EXPECT_EQ(unchunked(*inside(started, {"moov"}), ""),
                  unchunked(*inside(contents(plain_path), {"moov"}), ""));
        auto starting = video_of<demuxer>(path);
        ASSERT_TRUE(starting) << starting.error();
        EXPECT_EQ(timings(drained(*starting)),
                  (std::vector<timing>{{500, 500, 40, true}, {540, 540, 40, false}}));
    }

    TEST(
        media_mp4,
        reads_as_the_fragmented_file_after_each_write_and_before_the_front_is_written_then_as_the_plain_one) {
        const auto stream = media::video_stream{
            .codec = "h264",
            .config = mkv::joined({field(0x0142001eff, 5), field(0xe000, 2)}),
            .frames = {.width = 64, .height = 48},
            .time_base = {.numerator = 1, .denominator = 2000},
        };
        auto packets = std::vector<media::packet>{};
        for (const auto& [time, decode, key] : std::to_array<std::tuple<media::ticks, media::ticks, bool>>({
                 {0, -2, true},
                 {6, -1, false},
                 {2, 0, false},
                 {2000, 1998, false},
                 {2102, 2100, true},
                 {2200, 2200, true},
                 {2300, 2300, false},
             })) {
            packets.push_back({
                .data = field(packets.size() + 1, 1),
                .time = time,
                .decode_time = decode,
                .duration = 1,
                .key = key,
            });
        }
        const auto read = [](std::span<const std::byte> bytes) -> std::vector<media::packet> {
            auto opened = video_of<demuxer>(written("state.mp4", bytes));
            EXPECT_TRUE(opened) << opened.error();
            return opened ? drained(*opened) : std::vector<media::packet>{};
        };
        const auto same = [](std::span<const media::packet> left,
                             std::span<const media::packet> right) -> bool {
            return timings(left) == timings(right) &&
                   std::ranges::equal(left | std::views::transform(&media::packet::data),
                                      right | std::views::transform(&media::packet::data));
        };

        const auto fragmented_path = scratch() / "fragmented.mp4";
        const auto path = scratch() / "hybrid.mp4";
        auto fragmented = fragmented_muxer::create(fragmented_path, stream);
        auto writer = hybrid_muxer::create(path, stream);
        ASSERT_TRUE(fragmented) << fragmented.error();
        ASSERT_TRUE(writer) << writer.error();
        auto states = std::vector<std::vector<std::byte>>{};
        for (const auto& packet : packets) {
            ASSERT_TRUE(fragmented->write(packet));
            ASSERT_TRUE(writer->write(packet));
            states.push_back(contents(path));
            const auto now = contents(fragmented_path);
            ASSERT_EQ(states.back().empty(), now.empty());
            if (!now.empty()) {
                EXPECT_TRUE(same(read(states.back()), read(now))) << states.size();
            }
        }
        ASSERT_TRUE(fragmented->close());
        ASSERT_TRUE(writer->close());
        ASSERT_TRUE(muxed<mp4_muxer>(scratch() / "plain.mp4", stream, packets).close());

        const auto file = contents(path);
        const auto moov = inside(file, {"moov"});
        ASSERT_TRUE(moov);
        const auto head = std::size_t{media::detail::big_endian<std::uint32_t>(file, 0)};
        auto before_front = file;
        std::ranges::copy(mkv::joined({box("free", {}), box("free", {})}), before_front.begin() + head);
        const auto before_moov = std::span{before_front}.first(file.size() - moov->size() - 8);
        EXPECT_EQ(std::ranges::count_if(
                      states, [](const std::vector<std::byte>& state) -> bool { return !state.empty(); }),
                  4);
        for (const auto& state : states) {
            EXPECT_TRUE(has_prefix(before_moov, state));
        }

        const auto whole = read(contents(fragmented_path));
        EXPECT_EQ(whole.size(), packets.size());
        EXPECT_TRUE(same(read(before_moov), whole));
        EXPECT_TRUE(same(read(before_front), whole));
        EXPECT_TRUE(inside(before_front, {"moov", "mvex"}).has_value());
        EXPECT_TRUE(same(read(file), read(contents(scratch() / "plain.mp4"))));
        EXPECT_FALSE(inside(file, {"moov", "mvex"}).has_value());
        EXPECT_EQ(inside(file, {"moov", "trak", "mdia", "minf", "stbl", "stsc"}),
                  words({0, 3, 1, 3, 1, 2, 1, 1, 4, 2, 1}));
    }

    TEST(media_mp4,
         refuses_in_hybrid_mp4_what_fragments_refuse_and_leaves_the_fragments_when_close_is_refused) {
        const auto stream = media::video_stream{
            .codec = "h264",
            .config = mkv::joined({field(0x0142001eff, 5), field(0xe000, 2)}),
            .frames = {.width = 64, .height = 48},
            .time_base = {.numerator = 1, .denominator = 1000},
        };
        const auto path = scratch() / "refused.mp4";
        auto vp9 = stream;
        vp9.codec = "vp9";
        EXPECT_TRUE(has_error(hybrid_muxer::create(path, vp9), media::error_code::not_supported,
                              "the stream's codec is \"vp9\", rei writes av1, h264 and h265 into MP4"));

        auto writer = hybrid_muxer::create(path, stream);
        ASSERT_TRUE(writer) << writer.error();
        ASSERT_TRUE(writer->write({.data = field(1, 1), .time = 0, .duration = 33, .key = true}));
        ASSERT_TRUE(writer->write({.data = field(2, 1), .time = 100, .duration = 33}));
        EXPECT_TRUE(
            has_error(writer->write({.data = field(3, 1), .time = 33, .duration = 33}),
                      media::error_code::invalid_argument,
                      "the packet has no decode time and its time of 33 ticks is before the packet before "
                      "it at 100, and a fragmented MP4 is written as it goes and derives no decode times"));
        EXPECT_TRUE(
            has_error(writer->write({.data = field(3, 1), .time = 150, .decode_time = 99, .duration = 33}),
                      media::error_code::invalid_argument,
                      "the packet decodes at 99 ticks, before the packet before it at 100"));
        ASSERT_TRUE(writer->write({.data = field(4, 1), .time = 133, .decode_time = 101}));
        ASSERT_TRUE(writer->close());
        EXPECT_TRUE(has_error(writer->write({.time = 200, .duration = 1}),
                              media::error_code::invalid_argument, "the hybrid MP4 writer is closed"));
        EXPECT_TRUE(has_error(writer->close(), media::error_code::invalid_argument,
                              "the hybrid MP4 writer is closed"));
        auto opened = video_of<demuxer>(path);
        ASSERT_TRUE(opened) << opened.error();
        EXPECT_EQ(timings(drained(*opened)),
                  (std::vector<timing>{{0, 0, 100, true}, {100, 100, 33, false}, {133, 101, 1, false}}));

        auto lone = hybrid_muxer::create(path, stream);
        ASSERT_TRUE(lone) << lone.error();
        ASSERT_TRUE(lone->write({.time = 0}));
        EXPECT_TRUE(
            has_error(lone->close(), media::error_code::invalid_argument,
                      "the track's one sample has no duration, and there is no sample before it to take "
                      "one from"));
        EXPECT_TRUE(has_error(lone->write({.time = 1, .duration = 1}), media::error_code::invalid_argument,
                              "the hybrid MP4 writer is closed"));
        EXPECT_TRUE(contents(path).empty());

        auto seconds = stream;
        seconds.time_base = {.numerator = 1, .denominator = 1};
        constexpr auto last_second = std::int64_t{9'223'372'037} - 300;
        auto ending = hybrid_muxer::create(path, seconds);
        ASSERT_TRUE(ending) << ending.error();
        ASSERT_TRUE(ending->write({
            .data = field(1, 1),
            .time = last_second + 200,
            .decode_time = last_second,
            .duration = 1,
            .key = true,
        }));
        ASSERT_TRUE(ending->write({
            .data = field(2, 1),
            .time = last_second + 150,
            .decode_time = last_second + 100,
            .duration = 1,
        }));
        EXPECT_TRUE(
            has_error(ending->close(), media::error_code::invalid_argument,
                      "the frame shown last, at 9223371937 ticks, lasts 100 ticks, past the 292 years "
                      "rei's times hold"));
        EXPECT_TRUE(has_error(ending->write({.time = last_second + 300, .duration = 1}),
                              media::error_code::invalid_argument, "the hybrid MP4 writer is closed"));
        const auto left = contents(path);
        EXPECT_TRUE(inside(left, {"moov", "mvex"}).has_value());
        EXPECT_TRUE(
            has_prefix(left, mkv::joined({box("ftyp", {text("iso5"), words({0x200}), text("iso5iso6mp41")}),
                                          box("free", {}), box("free", {})})));
        auto fragments = video_of<demuxer>(path);
        ASSERT_TRUE(fragments) << fragments.error();
        EXPECT_EQ(timings(drained(*fragments)), (std::vector<timing>{
                                                    {last_second + 200, last_second, 100, true},
                                                    {last_second + 150, last_second + 100, 50, false},
                                                }));
    }

#if defined(__linux__)
    TEST_F(media_sync,
           syncs_what_a_writer_appended_before_it_rewrites_the_front_and_leaves_the_front_if_that_fails) {
        const auto stream = media::video_stream{
            .codec = "av1",
            .config = words({0x81000c00}),
            .frames = {.width = 64, .height = 48},
            .time_base = {.numerator = 1, .denominator = 1000},
        };
        const auto packets = std::vector<media::packet>{
            {.data = field(0x010203, 3), .time = 0, .duration = 40, .key = true},
            {.data = field(0x0405, 2), .time = 40, .duration = 40, .key = false},
            {.data = field(0x06070809, 4), .time = 80, .duration = 50, .key = true},
        };
        const auto hybrid_path = scratch() / "hybrid.mp4";
        const auto matroska_path = scratch() / "copy.mkv";
        const auto open_files = [] -> std::ptrdiff_t {
            return std::ranges::distance(std::filesystem::directory_iterator{"/proc/self/fd"});
        };
        const auto read_back = [](const std::filesystem::path& path) -> std::vector<media::packet> {
            auto opened = video_of<both>(path);
            EXPECT_TRUE(opened) << opened.error();
            return opened ? drained(*opened) : std::vector<media::packet>{};
        };
        const auto files_before = open_files();

        syncs->failing_with = {EINTR};
        ASSERT_TRUE(muxed<hybrid_muxer>(hybrid_path, stream, packets).close());
        ASSERT_TRUE(muxed<mp4_muxer>(scratch() / "plain.mp4", stream, packets).close());
        ASSERT_TRUE(muxed<fragmented_muxer>(scratch() / "fragmented.mp4", stream, packets).close());
        EXPECT_EQ(open_files(), files_before);
        const auto hybrid = contents(hybrid_path);
        auto hybrid_front = hybrid;
        std::ranges::copy(mkv::joined({box("free", {}), box("free", {})}),
                          hybrid_front.begin() + media::detail::big_endian<std::uint32_t>(hybrid, 0));
        EXPECT_EQ(syncs->files, (std::vector{hybrid_front, hybrid_front}));

        auto matroska = muxer::create(matroska_path, stream);
        ASSERT_TRUE(matroska) << matroska.error();
        const auto header = contents(matroska_path).size();
        for (const auto& packet : packets) {
            ASSERT_TRUE(matroska->write(packet));
        }
        const auto unclosed = contents(matroska_path);
        ASSERT_TRUE(matroska->close());
        auto matroska_front = contents(matroska_path);
        std::ranges::copy(std::span{unclosed}.first(header), matroska_front.begin());
        EXPECT_NE(matroska_front, contents(matroska_path));
        EXPECT_EQ(syncs->files, (std::vector{hybrid_front, hybrid_front, matroska_front}));

        syncs->files.clear();
        syncs->failing_with = {ENOSPC, ENOSPC};
        auto failing_hybrid = muxed<hybrid_muxer>(hybrid_path, stream, packets);
        auto failing_matroska = muxed(matroska_path, stream, packets);
        EXPECT_TRUE(has_error(failing_hybrid.close(), std::errc::no_space_on_device,
                              "failed to sync the file to its storage"));
        EXPECT_TRUE(has_error(failing_matroska.close(), std::errc::no_space_on_device,
                              "failed to sync the file to its storage"));
        EXPECT_TRUE(has_error(failing_hybrid.close(), media::error_code::invalid_argument,
                              "the hybrid MP4 writer is closed"));
        EXPECT_TRUE(has_error(failing_matroska.close(), media::error_code::invalid_argument,
                              "the Matroska writer is closed"));
        EXPECT_EQ(syncs->files, (std::vector{hybrid_front, matroska_front}));
        EXPECT_EQ(contents(hybrid_path), hybrid_front);
        EXPECT_EQ(contents(matroska_path), matroska_front);

        const auto from_hybrid = read_back(hybrid_path);
        const auto from_matroska = read_back(matroska_path);
        EXPECT_EQ(timings(from_hybrid),
                  (std::vector<timing>{{0, 0, 40, true}, {40, 40, 40, false}, {80, 80, 50, true}}));
        EXPECT_EQ(timings(from_matroska), timings(read_back(written("unclosed.mkv", unclosed))));
        for (const auto& copy : {from_hybrid, from_matroska}) {
            EXPECT_TRUE(std::ranges::equal(copy | std::views::transform(&media::packet::data),
                                           packets | std::views::transform(&media::packet::data)));
        }
    }
#endif

    TEST(media_mp4, puts_mdat_sizes_and_chunk_offsets_in_32_bits_and_in_64_bits_past_them) {
        const auto narrow = [](std::uint64_t size) -> std::vector<std::byte> {
            return mkv::joined({box("free", {}), field(size, 4), text("mdat")});
        };
        const auto edge = std::uint64_t{0xffffffff} - 8;
        EXPECT_EQ(media::detail::mdat_front(std::nullopt), narrow(0));
        EXPECT_EQ(media::detail::mdat_front(0), narrow(8));
        EXPECT_EQ(media::detail::mdat_front(edge), narrow(0xffffffff));
        EXPECT_EQ(media::detail::mdat_front(edge + 1),
                  mkv::joined({words({1}), text("mdat"), field(edge + 1 + 16, 8)}));
        EXPECT_EQ(media::detail::mdat_front(std::uint64_t{1} << 40),
                  mkv::joined({words({1}), text("mdat"), field((std::uint64_t{1} << 40) + 16, 8)}));

        EXPECT_EQ(media::detail::mdat_header(0), mkv::joined({words({8}), text("mdat")}));
        EXPECT_EQ(media::detail::mdat_header(edge), mkv::joined({words({0xffffffff}), text("mdat")}));
        EXPECT_EQ(media::detail::mdat_header(edge + 1),
                  mkv::joined({words({1}), text("mdat"), field(edge + 1 + 16, 8)}));

        constexpr auto widest = std::uint64_t{0xffffffff};
        EXPECT_EQ(media::detail::chunk_offsets({}), box("stco", {words({0, 0})}));
        EXPECT_EQ(media::detail::chunk_offsets(std::to_array<std::uint64_t>({48, widest})),
                  box("stco", {words({0, 2, 48, 0xffffffff})}));
        EXPECT_EQ(media::detail::chunk_offsets(std::to_array<std::uint64_t>({48, widest + 1})),
                  box("co64", {words({0, 2}), field(48, 8), field(widest + 1, 8)}));
    }

    TEST(media_video, splits_an_annex_b_stream_at_its_start_codes_and_names_what_isnt_one) {
        const auto stream = mkv::joined({
            field(1, 5),
            field(0x6742, 2),
            field(1, 3),
            field(0x68ce, 2),
            field(0, 2),
            field(1, 4),
            field(0x65, 1),
        });
        const auto units = media::detail::annex_b_units(stream);
        ASSERT_TRUE(units) << units.error();
        EXPECT_EQ(*units | std::views::transform(&media::detail::nal_unit::offset) |
                      std::ranges::to<std::vector>(),
                  (std::vector{5uz, 10uz, 18uz}));
        EXPECT_EQ(
            *units | std::views::transform([](const media::detail::nal_unit& unit) -> std::vector<std::byte> {
                return {unit.bytes.begin(), unit.bytes.end()};
            }) | std::ranges::to<std::vector>(),
            (std::vector{field(0x6742, 2), field(0x68ce, 2), field(0x65, 1)}));

        const auto none = media::detail::annex_b_units(field(0, 3));
        ASSERT_TRUE(none) << none.error();
        EXPECT_TRUE(none->empty());
        EXPECT_TRUE(has_error(media::detail::annex_b_units(field(0x6742, 2)), media::error_code::invalid_data,
                              "the Annex B stream doesn't begin with a start code"));
        EXPECT_TRUE(
            has_error(media::detail::annex_b_units(mkv::joined({field(1, 3), field(1, 4), field(0x65, 1)})),
                      media::error_code::invalid_data, "the NAL unit at offset 3 is empty"));
    }

    TEST(media_muxer, writes_both_records_into_matroska_and_every_mp4_layout_and_reads_them_back_exact) {
        const auto display = media::mastering_display{
            .red = {.x = 0.68, .y = 0.32},
            .green = {.x = 0.265, .y = 0.69},
            .blue = {.x = 0.15, .y = 0.06},
            .white = {.x = 0.3127, .y = 0.329},
            .max_luminance = 1000.0,
            .min_luminance = 0.005,
        };
        const auto light = media::content_light_level{.max_content = 1000, .max_frame_average = 400};
        const auto stream = media::video_stream{
            .codec = "av1",
            .config = words({0x81000c00}),
            .frames =
                {
                    .width = 64,
                    .height = 48,
                    .color = media::rec2020_pq,
                    .matrix = media::matrix::bt2020,
                },
            .time_base = {.numerator = 1, .denominator = 1000},
            .mastering = display,
            .light_level = light,
        };
        const auto packets = std::to_array<media::packet>({
            {.data = field(0x0102, 2), .time = 0, .duration = 10, .key = true},
            {.data = field(0x0304, 2), .time = 10, .duration = 10, .key = false},
        });

        const auto boxes = mkv::joined({
            box("colr", {text("nclx"), field(9, 2), field(16, 2), field(9, 2), field(0, 1)}),
            box("clli", {field(1000, 2), field(400, 2)}),
            box("mdcv",
                {
                    field(13250, 2),
                    field(34500, 2),
                    field(7500, 2),
                    field(3000, 2),
                    field(34000, 2),
                    field(16000, 2),
                    field(15635, 2),
                    field(16450, 2),
                    field(10'000'000, 4),
                    field(50, 4),
                }),
        });
        auto elements = mkv::joined({
            field(mkv::max_cll, 2),
            field(0x82, 1),
            field(1000, 2),
            field(mkv::max_fall, 2),
            field(0x82, 1),
            field(400, 2),
            field(mkv::mastering_metadata, 2),
            field(0xee, 1),
        });
        const auto children = std::to_array<std::pair<std::uint32_t, double>>({
            {0x55D1, 0.68},
            {0x55D2, 0.32},
            {0x55D3, 0.265},
            {0x55D4, 0.69},
            {0x55D5, 0.15},
            {0x55D6, 0.06},
            {0x55D7, 0.3127},
            {0x55D8, 0.329},
            {mkv::luminance_max, 1000.0},
            {mkv::luminance_min, 0.005},
        });
        for (const auto& [identity, value] : children) {
            elements.append_range(mkv::joined(
                {field(identity, 2), field(0x88, 1), field(std::bit_cast<std::uint64_t>(value), 8)}));
        }

        const auto read_back = [&](const std::filesystem::path& path, const media::video_stream& given,
                                   std::span<const std::byte> expected) -> void {
            SCOPED_TRACE(path.filename().string());
            const auto bytes = contents(path);
            EXPECT_FALSE(std::ranges::search(bytes, expected).empty())
                << "the records' bytes as laid out by hand";
            auto opened = video_of<both>(path);
            ASSERT_TRUE(opened) << opened.error();
            EXPECT_EQ(opened->stream().mastering, given.mastering);
            EXPECT_EQ(opened->stream().light_level, given.light_level);
            EXPECT_EQ(opened->stream().frames.color, given.frames.color);
            EXPECT_EQ(opened->stream().frames.matrix, given.frames.matrix);
            EXPECT_EQ(drained(*opened).size(), packets.size());
        };
        ASSERT_TRUE(muxed(scratch() / "records.mkv", stream, packets).close());
        read_back(scratch() / "records.mkv", stream, elements);
        ASSERT_TRUE(muxed<mp4_muxer>(scratch() / "records.mp4", stream, packets).close());
        read_back(scratch() / "records.mp4", stream, boxes);
        ASSERT_TRUE(muxed<fragmented_muxer>(scratch() / "records_fragments.mp4", stream, packets).close());
        read_back(scratch() / "records_fragments.mp4", stream, boxes);
        ASSERT_TRUE(muxed<hybrid_muxer>(scratch() / "records_hybrid.mp4", stream, packets).close());
        read_back(scratch() / "records_hybrid.mp4", stream, boxes);

        auto lit = stream;
        lit.mastering.reset();
        lit.frames.color = {
            .primaries = media::primaries::unspecified,
            .transfer = media::transfer::unspecified,
        };
        lit.frames.matrix = media::matrix::unspecified;
        ASSERT_TRUE(muxed(scratch() / "lit.mkv", lit, packets).close());
        read_back(scratch() / "lit.mkv", lit,
                  mkv::joined({
                      field(mkv::colour, 2),
                      field(0x8a, 1),
                      std::span{elements}.first(10) | std::ranges::to<std::vector>(),
                  }));
        ASSERT_TRUE(muxed<mp4_muxer>(scratch() / "lit.mp4", lit, packets).close());
        read_back(scratch() / "lit.mp4", lit, box("clli", {field(1000, 2), field(400, 2)}));
        const auto lit_bytes = contents(scratch() / "lit.mp4");
        EXPECT_TRUE(std::ranges::search(lit_bytes, text("mdcv")).empty());

        auto unknown = stream;
        unknown.mastering = media::mastering_display{};
        unknown.light_level = media::content_light_level{};
        ASSERT_TRUE(muxed(scratch() / "unknown.mkv", unknown, packets).close());
        read_back(scratch() / "unknown.mkv", unknown, field(mkv::max_cll, 2));
        ASSERT_TRUE(muxed<mp4_muxer>(scratch() / "unknown.mp4", unknown, packets).close());
        read_back(scratch() / "unknown.mp4", unknown, box("clli", {field(0, 4)}));

        const auto changed = [&](auto change) -> media::video_stream {
            auto altered = stream;
            change(*altered.mastering);
            return altered;
        };
        const auto refused =
            std::to_array<std::tuple<media::video_stream, std::string_view, std::string_view>>({
                {
                    changed([](media::mastering_display& given) -> void { given.red.x = 1.2; }),
                    "the stream's mastering display gives Matroska's PrimaryRChromaticityX the value 1.2, "
                    "which it "
                    "holds from 0 to 1",
                    "",
                },
                {
                    changed([](media::mastering_display& given) -> void { given.red.x = 1.4; }),
                    "PrimaryRChromaticityX the value 1.4",
                    "the mastering display's red x of 1.4 doesn't fit the 16 bits in steps of 1/50000 that "
                    "an mdcv "
                    "box and an SEI message give it",
                },
                {
                    changed([](media::mastering_display& given) -> void { given.max_luminance = -1.0; }),
                    "LuminanceMax the value -1, which it holds from 0 up",
                    "max_luminance of -1 doesn't fit the 32 bits in steps of 1/10000",
                },
                {
                    changed([](media::mastering_display& given) -> void {
                        given.min_luminance = std::numeric_limits<double>::infinity();
                    }),
                    "LuminanceMin the value inf",
                    "min_luminance of inf doesn't fit",
                },
                {
                    changed([](media::mastering_display& given) -> void { given.green.y = std::nan(""); }),
                    "PrimaryGChromaticityY the value nan",
                    "green y of nan doesn't fit",
                },
            });
        for (const auto& [given, in_matroska, in_mp4] : refused) {
            EXPECT_TRUE(has_error(muxer::create(scratch() / "refused.mkv", given),
                                  media::error_code::invalid_argument, in_matroska));
            if (!in_mp4.empty()) {
                EXPECT_TRUE(has_error(mp4_muxer::create(scratch() / "refused.mp4", given),
                                      media::error_code::invalid_argument, in_mp4));
                EXPECT_TRUE(has_error(fragmented_muxer::create(scratch() / "refused.mp4", given),
                                      media::error_code::invalid_argument, in_mp4));
                EXPECT_TRUE(has_error(hybrid_muxer::create(scratch() / "refused.mp4", given),
                                      media::error_code::invalid_argument, in_mp4));
            }
        }
        EXPECT_TRUE(
            mp4_muxer::create(scratch() / "wide.mp4",
                              changed([](media::mastering_display& given) -> void { given.red.x = 1.2; })))
            << "an mdcv box holds chromaticities up to 1.3107";
    }

    TEST(media_matroska, reads_a_record_only_whole_and_mp4_reads_the_first_box_of_each) {
        const auto real = [](std::uint32_t identity, float value) -> std::vector<std::byte> {
            return mkv::element(identity, {field(std::bit_cast<std::uint32_t>(value), 4)});
        };
        const auto floats =
            std::to_array({0.68f, 0.32f, 0.265f, 0.69f, 0.15f, 0.06f, 0.3127f, 0.329f, 1000.0f, 0.005f});
        const auto metadata = [&](const std::array<float, 10>& given, std::size_t first,
                                  std::size_t end) -> std::vector<std::byte> {
            auto children = std::vector<std::byte>{};
            for (auto i = first; i < end; i++) {
                children.append_range(real(static_cast<std::uint32_t>(0x55D1 + i), given[i]));
            }
            return mkv::element(mkv::mastering_metadata, {children});
        };
        const auto opened = [](std::string_view name,
                               const std::vector<std::byte>& colour) -> media::video_stream {
            const auto path = written(
                name, mkv::file({.tracks = mkv::track({.video = mkv::element(mkv::colour, {colour})})}));
            auto reader = video_of<both>(path);
            EXPECT_TRUE(reader) << reader.error();
            return reader ? reader->stream() : media::video_stream{};
        };

        const auto whole = opened("whole.mkv", mkv::joined({
                                                   mkv::number(mkv::max_cll, 1000),
                                                   mkv::number(mkv::max_fall, 400),
                                                   metadata(floats, 0, 10),
                                               }));
        ASSERT_TRUE(whole.mastering && whole.light_level);
        EXPECT_EQ(*whole.light_level,
                  (media::content_light_level{.max_content = 1000, .max_frame_average = 400}));
        EXPECT_EQ(whole.mastering->red, (media::chromaticity{.x = double{0.68f}, .y = double{0.32f}}));
        EXPECT_EQ(whole.mastering->white, (media::chromaticity{.x = double{0.3127f}, .y = double{0.329f}}));
        EXPECT_EQ(whole.mastering->min_luminance, double{0.005f})
            << "a 4-byte float read as the value it holds";

        ASSERT_TRUE(muxed(scratch() / "whole_copy.mkv", whole, {}).close());
        const auto copied = contents(scratch() / "whole_copy.mkv");
        EXPECT_FALSE(
            std::ranges::search(copied, mkv::joined({field(0x55D1, 2), field(0x88, 1),
                                                     field(std::bit_cast<std::uint64_t>(double{0.68f}), 8)}))
                .empty())
            << "written back as the 8-byte double of the same value";
        auto again = video_of<both>(scratch() / "whole_copy.mkv");
        ASSERT_TRUE(again) << again.error();
        EXPECT_EQ(again->stream().mastering, whole.mastering);
        EXPECT_EQ(again->stream().light_level, whole.light_level);

        const auto partial = std::to_array<std::pair<std::string_view, std::vector<std::byte>>>({
            {"luminance only", metadata(floats, 8, 10)},
            {"nine of ten", metadata(floats, 0, 9)},
            {"chromaticities only", metadata(floats, 0, 8)},
        });
        for (const auto& [what, colour] : partial) {
            SCOPED_TRACE(what);
            EXPECT_FALSE(opened("partial.mkv", colour).mastering);
        }
        auto with_nan = floats;
        with_nan[9] = std::numeric_limits<float>::quiet_NaN();
        EXPECT_FALSE(opened("nan.mkv", metadata(with_nan, 0, 10)).mastering);
        EXPECT_FALSE(opened("half.mkv", mkv::number(mkv::max_cll, 1000)).light_level)
            << "MaxCLL without MaxFALL";
        EXPECT_FALSE(opened("wide.mkv",
                            mkv::joined({mkv::number(mkv::max_cll, 70000), mkv::number(mkv::max_fall, 400)}))
                         .light_level)
            << "a MaxCLL past the 16 bits every other carriage has";
        EXPECT_TRUE(has_error(
            video_of<both>(written(
                "short.mkv",
                mkv::file({.tracks = mkv::track(
                               {.video = mkv::element(
                                    mkv::colour, {mkv::element(mkv::mastering_metadata,
                                                               {mkv::element(0x55D1, {field(0, 3)})})})})}))),
            media::error_code::invalid_data,
            "the PrimaryRChromaticityX element is 3 bytes, not a 4- or 8-byte float"));

        const auto clli = box("clli", {field(1000, 2), field(400, 2)});
        const auto mdcv = box("mdcv", {
                                          field(13250, 2),
                                          field(34500, 2),
                                          field(7500, 2),
                                          field(3000, 2),
                                          field(34000, 2),
                                          field(16000, 2),
                                          field(15635, 2),
                                          field(16450, 2),
                                          field(10'000'000, 4),
                                          field(50, 4),
                                      });
        const auto entry = [](std::initializer_list<std::vector<std::byte>> extra) -> movie {
            auto made = movie{};
            auto children = std::vector<std::vector<std::byte>>{box("av1C", {words({0x81000c00})})};
            children.append_range(extra);
            auto fields = std::vector<std::byte>(24);
            fields.append_range(field(64, 2));
            fields.append_range(field(48, 2));
            fields.resize(78);
            for (const auto& child : children) {
                fields.append_range(child);
            }
            made.entry = box("av01", {fields});
            return made;
        };
        auto boxed = video_of<both>(written("records.mp4", file(entry({
                                                               clli,
                                                               mdcv,
                                                               box("clli", {field(1, 4)}),
                                                               box("mdcv", {std::vector<std::byte>(24)}),
                                                           }))));
        ASSERT_TRUE(boxed) << boxed.error();
        ASSERT_TRUE(boxed->stream().mastering && boxed->stream().light_level);
        EXPECT_EQ(*boxed->stream().light_level,
                  (media::content_light_level{.max_content = 1000, .max_frame_average = 400}))
            << "the first clli";
        EXPECT_EQ(*boxed->stream().mastering, (media::mastering_display{
                                                  .red = {.x = 0.68, .y = 0.32},
                                                  .green = {.x = 0.265, .y = 0.69},
                                                  .blue = {.x = 0.15, .y = 0.06},
                                                  .white = {.x = 0.3127, .y = 0.329},
                                                  .max_luminance = 1000.0,
                                                  .min_luminance = 0.005,
                                              }))
            << "the first mdcv, green, blue and red in that order";
        EXPECT_TRUE(has_error(
            video_of<both>(written("short.mp4", file(entry({box("mdcv", {std::vector<std::byte>(20)})})))),
            media::error_code::invalid_data, "the mdcv box has 20 bytes, too few for its fields"));
        EXPECT_TRUE(has_error(video_of<both>(written("short.mp4", file(entry({box("clli", {field(0, 2)})})))),
                              media::error_code::invalid_data,
                              "the clli box has 2 bytes, too few for its fields"));
        auto older = video_of<both>(written("older.mp4", file(entry({
                                                             box("SmDm", {std::vector<std::byte>(28)}),
                                                             box("CoLL", {field(0, 8)}),
                                                         }))));
        ASSERT_TRUE(older) << older.error();
        EXPECT_FALSE(older->stream().mastering || older->stream().light_level) << "SmDm and CoLL aren't read";
    }
} // namespace rei::media::tests

#if defined(__linux__)
extern "C" auto fdatasync(std::int32_t descriptor) -> std::int32_t {
    auto& watched = rei::media::tests::syncs;
    if (watched) {
        watched->files.push_back(
            rei::media::tests::contents(std::filesystem::path{"/proc/self/fd"} / std::to_string(descriptor)));
        if (!watched->failing_with.empty()) {
            errno = watched->failing_with.front();
            watched->failing_with.erase(watched->failing_with.begin());
            return -1;
        }
    }

    return static_cast<std::int32_t>(syscall(SYS_fdatasync, descriptor));
}
#endif
