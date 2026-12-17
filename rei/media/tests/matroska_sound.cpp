#include <algorithm>
#include <bit>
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
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/tracks.hpp"
#include "rei/media/video/matroska.hpp"

namespace rei::media::tests {
    namespace {
        using demuxer = media::basic_demuxer<media::matroska>;
        using timing = std::pair<media::ticks, std::optional<media::ticks>>;

        namespace mkv {
            constexpr auto ebml = std::uint32_t{0x1A45DFA3};
            constexpr auto doc_type = std::uint32_t{0x4282};
            constexpr auto segment = std::uint32_t{0x18538067};
            constexpr auto info = std::uint32_t{0x1549A966};
            constexpr auto timestamp_scale = std::uint32_t{0x2AD7B1};
            constexpr auto tracks = std::uint32_t{0x1654AE6B};
            constexpr auto track_entry = std::uint32_t{0xAE};
            constexpr auto track_number = std::uint32_t{0xD7};
            constexpr auto track_type = std::uint32_t{0x83};
            constexpr auto flag_enabled = std::uint32_t{0xB9};
            constexpr auto flag_default = std::uint32_t{0x88};
            constexpr auto name = std::uint32_t{0x536E};
            constexpr auto language = std::uint32_t{0x22B59C};
            constexpr auto language_bcp47 = std::uint32_t{0x22B59D};
            constexpr auto codec_id = std::uint32_t{0x86};
            constexpr auto codec_private = std::uint32_t{0x63A2};
            constexpr auto default_duration = std::uint32_t{0x23E383};
            constexpr auto codec_delay = std::uint32_t{0x56AA};
            constexpr auto seek_pre_roll = std::uint32_t{0x56BB};
            constexpr auto video = std::uint32_t{0xE0};
            constexpr auto pixel_width = std::uint32_t{0xB0};
            constexpr auto pixel_height = std::uint32_t{0xBA};
            constexpr auto audio = std::uint32_t{0xE1};
            constexpr auto sampling_frequency = std::uint32_t{0xB5};
            constexpr auto channels = std::uint32_t{0x9F};
            constexpr auto bit_depth = std::uint32_t{0x6264};
            constexpr auto output_sampling_frequency = std::uint32_t{0x78B5};
            constexpr auto cluster = std::uint32_t{0x1F43B675};
            constexpr auto timestamp = std::uint32_t{0xE7};
            constexpr auto simple_block = std::uint32_t{0xA3};
            constexpr auto block_group = std::uint32_t{0xA0};
            constexpr auto block = std::uint32_t{0xA1};
            constexpr auto discard_padding = std::uint32_t{0x75A2};
            constexpr auto cues = std::uint32_t{0x1C53BB6B};
            constexpr auto cue_point = std::uint32_t{0xBB};
            constexpr auto cue_time = std::uint32_t{0xB3};
            constexpr auto cue_track_positions = std::uint32_t{0xB7};
            constexpr auto cue_track = std::uint32_t{0xF7};
            constexpr auto cue_cluster_position = std::uint32_t{0xF1};

            constexpr auto xiph = std::uint8_t{0x82};
            constexpr auto fixed = std::uint8_t{0x84};
            constexpr auto laced = std::uint8_t{0x86};

            auto field(std::uint64_t value, std::size_t width) -> std::vector<std::byte> {
                auto bytes = std::vector<std::byte>(width);
                for (auto i = 0uz; i < width; i++) {
                    bytes[width - 1 - i] = static_cast<std::byte>((value >> (8 * i)) & 0xff);
                }

                return bytes;
            }

            auto little(std::uint64_t value, std::size_t width) -> std::vector<std::byte> {
                auto bytes = field(value, width);
                std::ranges::reverse(bytes);
                return bytes;
            }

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
                    field(identity, static_cast<std::size_t>(std::bit_width(identity) + 7) / 8),
                    field(0x01, 1),
                    field(payload.size(), 7),
                    payload,
                });
            }

            auto number(std::uint32_t identity, std::uint64_t value) -> std::vector<std::byte> {
                return element(identity, {field(value, 8)});
            }

            auto real(std::uint32_t identity, double value) -> std::vector<std::byte> {
                return element(identity, {field(std::bit_cast<std::uint64_t>(value), 8)});
            }

            auto text(std::uint32_t identity, std::string_view value) -> std::vector<std::byte> {
                return element(identity, {std::as_bytes(std::span{value}) | std::ranges::to<std::vector>()});
            }

            auto track(std::uint64_t number_of, std::uint64_t type, std::string_view codec,
                       std::initializer_list<std::vector<std::byte>> extra) -> std::vector<std::byte> {
                return element(track_entry, {
                                                number(track_number, number_of),
                                                number(track_type, type),
                                                text(codec_id, codec),
                                                joined(extra),
                                            });
            }

            auto sound(double rate, std::uint64_t count,
                       std::initializer_list<std::vector<std::byte>> extra = {}) -> std::vector<std::byte> {
                return element(audio,
                               {real(sampling_frequency, rate), number(channels, count), joined(extra)});
            }

            auto picture(std::uint64_t number_of, std::initializer_list<std::vector<std::byte>> extra = {})
                -> std::vector<std::byte> {
                return track(number_of, 1, "V_AV1",
                             {
                                 element(codec_private, {field(0x81000c00, 4)}),
                                 element(video, {number(pixel_width, 64), number(pixel_height, 48)}),
                                 joined(extra),
                             });
            }

            auto frame(std::uint32_t identity, std::uint8_t track_of, std::int16_t offset, std::uint8_t flags,
                       std::initializer_list<std::vector<std::byte>> payload) -> std::vector<std::byte> {
                return element(identity, {
                                             field(0x80U | track_of, 1),
                                             field(static_cast<std::uint16_t>(offset), 2),
                                             field(flags, 1),
                                             joined(payload),
                                         });
            }

            auto file(std::initializer_list<std::vector<std::byte>> entries,
                      std::initializer_list<std::vector<std::byte>> body) -> std::vector<std::byte> {
                return joined({
                    element(ebml, {text(doc_type, "matroska")}),
                    element(segment,
                            {
                                element(info, {number(timestamp_scale, 1'000'000)}),
                                element(tracks, {joined(entries)}),
                                joined(body),
                            }),
                });
            }

            auto opus(std::uint8_t toc, std::size_t size = 1) -> std::vector<std::byte> {
                auto bytes = std::vector<std::byte>(size);
                bytes[0] = static_cast<std::byte>(toc);
                return bytes;
            }
        } // namespace mkv

        auto opened(std::span<const std::byte> bytes) -> media::matroska::file {
            auto file = media::matroska::open(media::file_source{bytes | std::ranges::to<std::vector>()});
            EXPECT_TRUE(file) << file.error();
            return *std::move(file);
        }

        auto written(std::string_view name, std::span<const std::byte> bytes) -> std::filesystem::path {
            const auto path = scratch() / name;
            auto output = std::ofstream{path, std::ios::binary | std::ios::trunc};
            output.write(reinterpret_cast<const char*>(bytes.data()),
                         static_cast<std::streamsize>(bytes.size()));
            EXPECT_TRUE(output.good()) << path;

            return path;
        }

        template <typename ReaderType> auto drained(ReaderType& reader) -> std::vector<media::packet> {
            auto packets = std::vector<media::packet>{};
            while (true) {
                auto packet = reader.read();
                EXPECT_TRUE(packet) << packet.error();
                if (!packet || !*packet) {
                    return packets;
                }

                packets.push_back(std::move(**packet));
            }
        }

        auto timings(std::span<const media::packet> packets) -> std::vector<timing> {
            return packets | std::views::transform([](const media::packet& packet) -> timing {
                       return {packet.time, packet.duration};
                   }) |
                   std::ranges::to<std::vector>();
        }

        auto sound_of(const media::matroska::file& file, std::size_t track) -> const media::audio_stream& {
            return std::get<media::audio_stream>(file.tracks()[track].stream);
        }

        using muxer = media::basic_muxer<media::matroska>;
        using packet_fields =
            std::tuple<std::vector<std::byte>, media::ticks, std::optional<media::ticks>, bool>;

        auto fields(std::span<const media::packet> packets) -> std::vector<packet_fields> {
            return packets | std::views::transform([](const media::packet& packet) -> packet_fields {
                       return {packet.data, packet.time, packet.duration, packet.key};
                   }) |
                   std::ranges::to<std::vector>();
        }

        auto everything(const demuxer& file, std::size_t track) -> std::vector<media::packet> {
            if (std::holds_alternative<media::audio_stream>(file.tracks()[track].stream)) {
                auto reader = file.audio(track);
                EXPECT_TRUE(reader) << reader.error();
                return reader ? drained(*reader) : std::vector<media::packet>{};
            }

            auto reader = file.video(track);
            EXPECT_TRUE(reader) << reader.error();
            return reader ? drained(*reader) : std::vector<media::packet>{};
        }

        auto contents(const std::filesystem::path& path) -> std::vector<std::byte> {
            auto input = std::ifstream{path, std::ios::binary};
            const auto bytes = std::vector<char>{std::istreambuf_iterator<char>{input}, {}};
            return std::as_bytes(std::span{bytes}) | std::ranges::to<std::vector>();
        }

        auto value_of(std::span<const std::byte> bytes) -> std::uint64_t {
            auto value = std::uint64_t{};
            for (const auto byte : bytes) {
                value = (value << 8) | std::to_integer<std::uint64_t>(byte);
            }

            return value;
        }

        auto children(std::span<const std::byte> bytes)
            -> std::vector<std::pair<std::uint32_t, std::span<const std::byte>>> {
            auto found = std::vector<std::pair<std::uint32_t, std::span<const std::byte>>>{};
            while (bytes.size() >= 2) {
                const auto id_length =
                    static_cast<std::size_t>(std::countl_zero(std::to_integer<std::uint8_t>(bytes[0]))) + 1;
                const auto size_length = static_cast<std::size_t>(std::countl_zero(
                                             std::to_integer<std::uint8_t>(bytes[id_length]))) +
                                         1;
                const auto start = id_length + size_length;
                const auto size = value_of(bytes.subspan(id_length, size_length)) &
                                  ((std::uint64_t{1} << (7 * size_length)) - 1);
                const auto length = std::min<std::uint64_t>(size, bytes.size() - start);
                found.emplace_back(static_cast<std::uint32_t>(value_of(bytes.first(id_length))),
                                   bytes.subspan(start, static_cast<std::size_t>(length)));
                bytes = bytes.subspan(start + static_cast<std::size_t>(length));
            }

            return found;
        }

        struct block_view {
            std::uint64_t track;
            media::ticks time;

            auto operator==(const block_view& other) const -> bool = default;
        };

        struct file_view {
            std::vector<media::ticks> clusters;
            std::vector<block_view> openers;
            std::vector<std::uint64_t> cued;
        };

        auto view_of(std::span<const std::byte> file) -> file_view {
            auto seen = file_view{};
            for (const auto& [identity, segment] : children(file)) {
                if (identity != mkv::segment) {
                    continue;
                }

                for (const auto& [kind, element] : children(segment)) {
                    if (kind == mkv::cluster) {
                        auto time = media::ticks{};
                        auto first = std::optional<block_view>{};
                        for (auto [inner, data] : children(element)) {
                            if (inner == mkv::timestamp) {
                                time = static_cast<media::ticks>(value_of(data));
                            }
                            if (inner == mkv::block_group) {
                                data = children(data).front().second;
                            }
                            if (!first && (inner == mkv::simple_block || inner == mkv::block_group)) {
                                first = block_view{
                                    .track = std::to_integer<std::uint64_t>(data[0]) & 0x7f,
                                    .time = time + static_cast<std::int16_t>(value_of(data.subspan(1, 2))),
                                };
                            }
                        }
                        seen.clusters.push_back(time);
                        seen.openers.push_back(first.value_or(block_view{}));
                    }
                    if (kind == mkv::cues) {
                        for (const auto& [point_id, point] : children(element)) {
                            for (const auto& [part_id, part] : children(point)) {
                                if (part_id == mkv::cue_track_positions) {
                                    seen.cued.push_back(value_of(children(part).front().second));
                                }
                            }
                        }
                    }
                }
            }

            return seen;
        }

        auto opus_stream(std::uint16_t pre_skip) -> media::audio_stream {
            return {
                .codec = "opus",
                .config = media::detail::write_opus_head({.channels = 1, .pre_skip = pre_skip}),
                .sound = {.rate = 48'000, .channels = media::mono},
                .time_base = {.numerator = 1, .denominator = 48'000},
                .priming = pre_skip,
                .preroll = 3'840,
            };
        }

        auto opus_packets(media::ticks first, std::size_t count) -> std::vector<media::packet> {
            return std::views::iota(0uz, count) |
                   std::views::transform([&](std::size_t index) -> media::packet {
                       return {
                           .data = mkv::opus(0xf8, 2),
                           .time = first + (static_cast<media::ticks>(index) * 960),
                           .duration = 960,
                           .key = true,
                       };
                   }) |
                   std::ranges::to<std::vector>();
        }
    } // namespace

    TEST(media_matroska_sound,
         lists_every_picture_and_sound_track_in_order_and_names_what_is_wrong_when_asked) {
        const auto head = media::detail::write_opus_head({.channels = 2, .pre_skip = 312});
        const auto bytes = mkv::file(
            {
                mkv::track(1, 2, "A_OPUS",
                           {
                               mkv::element(mkv::codec_private, {head}),
                               mkv::text(mkv::language_bcp47, "de"),
                               mkv::text(mkv::language, "ger"),
                               mkv::text(mkv::name, "Kommentar"),
                           }),
                mkv::picture(2, {mkv::number(mkv::flag_default, 0)}),
                mkv::track(3, 17, "S_TEXT/UTF8", {}),
                mkv::track(4, 2, "A_DTS", {mkv::sound(48'000, 6)}),
                mkv::track(5, 2, "A_PCM/INT/LIT", {mkv::sound(48'000, 2), mkv::number(mkv::flag_enabled, 0)}),
                mkv::track(4, 2, "A_MPEG/L3", {mkv::sound(44'100, 2), mkv::text(mkv::language, "und")}),
            },
            {});
        const auto file = opened(bytes);
        const auto tracks = file.tracks();
        ASSERT_EQ(tracks.size(), 5uz);
        EXPECT_EQ(tracks | std::views::transform([](const media::track_info& track) -> std::string {
                      return std::visit([](const auto& stream) -> std::string { return stream.codec; },
                                        track.stream);
                  }) | std::ranges::to<std::vector>(),
                  (std::vector<std::string>{"opus", "av1", "A_DTS", "A_PCM/INT/LIT", "mp3"}));
        EXPECT_EQ(tracks[0].name, "Kommentar");
        EXPECT_EQ(tracks[0].language, "de");
        EXPECT_EQ(tracks[1].language, "eng");
        EXPECT_EQ(tracks[4].language, std::nullopt);
        EXPECT_EQ(tracks | std::views::transform(&media::track_info::preferred) |
                      std::ranges::to<std::vector>(),
                  (std::vector{true, false, true, false, true}));
        EXPECT_EQ(sound_of(file, 0).sound, (media::sound_info{.rate = 48'000, .channels = media::stereo}));

        EXPECT_TRUE(file.track(0));
        EXPECT_TRUE(file.track(1));
        EXPECT_TRUE(has_error(file.track(2), media::error_code::not_supported,
                              "the codec of the A_DTS track isn't one rei reads"));
        EXPECT_TRUE(has_error(file.track(3), media::error_code::invalid_data,
                              "the A_PCM/INT/LIT track has no BitDepth"));
        EXPECT_TRUE(
            has_error(file.track(4), media::error_code::invalid_data, "track 4 has the number 4 of track 2"));
        EXPECT_TRUE(has_error(file.track(5), media::error_code::invalid_argument,
                              "there is no track 5, the file has 5"));

        const auto alone = demuxer::open(written(
            "alone.mka",
            mkv::file({mkv::track(1, 2, "A_OPUS", {mkv::element(mkv::codec_private, {head})})},
                      {
                          mkv::element(mkv::cluster,
                                       {
                                           mkv::number(mkv::timestamp, 0),
                                           mkv::frame(mkv::simple_block, 1, 0, 0x80, {mkv::opus(0xf8)}),
                                       }),
                      })));
        ASSERT_TRUE(alone) << alone.error();
        EXPECT_TRUE(
            has_error(alone->video(), media::error_code::not_supported, "the file has no video track"));
        auto sound = alone->audio();
        ASSERT_TRUE(sound) << sound.error();
        EXPECT_EQ(timings(drained(*sound)), (std::vector<timing>{{-312, 960}}));
    }

    TEST(media_matroska_sound, describes_each_codec_from_its_record_or_the_audio_element_with_its_warm_up) {
        auto streaminfo = media::detail::write_flac_info({
            .smallest_block = 4096,
            .largest_block = 4096,
            .rate = 44'100,
            .channels = 6,
            .depth = 24,
        });
        const auto alac = mkv::joined({
            mkv::field(4096, 4),
            mkv::field(0x0010280a0e02, 6),
            std::vector<std::byte>(10),
            mkv::field(44'100, 4),
        });
        const auto vorbis = mkv::joined({mkv::field(0x021e00, 3), std::vector<std::byte>(30)});
        const auto wave = [](std::uint64_t tag, std::uint64_t channels, std::uint64_t rate,
                             std::uint64_t block, std::uint64_t bits,
                             const std::vector<std::byte>& extension) -> std::vector<std::byte> {
            return mkv::element(mkv::codec_private, {
                                                        mkv::little(tag, 2),
                                                        mkv::little(channels, 2),
                                                        mkv::little(rate, 4),
                                                        mkv::little(rate * block, 4),
                                                        mkv::little(block, 2),
                                                        mkv::little(bits, 2),
                                                        mkv::little(extension.size(), 2),
                                                        extension,
                                                    });
        };
        const auto extensible = mkv::joined({
            mkv::little(24, 2),
            mkv::little(0x3, 4),
            mkv::little(0x1, 4),
            mkv::field(0x000010008000, 6),
            mkv::field(0x00aa00389b71, 6),
        });
        struct expected_stream {
            std::string_view codec_id;
            std::vector<std::byte> entry;
            std::string_view codec;
            std::vector<std::byte> config;
            media::sound_info sound;
            std::optional<std::uint8_t> depth;
            media::ticks priming;
            media::ticks preroll;
            media::ticks rounding;
        };
        const auto cases = std::to_array<expected_stream>({
            {
                .codec_id = "A_AAC",
                .entry = mkv::joined({
                    mkv::element(mkv::codec_private, {mkv::field(0x1210, 2)}),
                    mkv::number(mkv::codec_delay, 23'219'955),
                }),
                .codec = "aac",
                .config = mkv::field(0x1210, 2),
                .sound = {.rate = 44'100, .channels = media::stereo},
                .depth = std::nullopt,
                .priming = 1'024,
                .preroll = 1'024,
                .rounding = 45,
            },
            {
                .codec_id = "A_AAC/MPEG4/LC/SBR",
                .entry = mkv::sound(22'050, 2, {mkv::real(mkv::output_sampling_frequency, 44'100)}),
                .codec = "aac",
                .config = mkv::field(0x2b920800, 4),
                .sound = {.rate = 44'100, .channels = media::stereo},
                .depth = std::nullopt,
                .priming = 0,
                .preroll = 2'048,
                .rounding = 45,
            },
            {
                .codec_id = "A_AAC/MPEG2/LC",
                .entry = mkv::sound(48'000, 6),
                .codec = "aac",
                .config = mkv::field(0x11b0, 2),
                .sound = {.rate = 48'000, .channels = media::surround_5_1},
                .depth = std::nullopt,
                .priming = 0,
                .preroll = 1'024,
                .rounding = 48,
            },
            {
                .codec_id = "A_MS/ACM",
                .entry = wave(0xfffe, 2, 48'000, 8, 32, extensible),
                .codec = "pcm_s32le",
                .config = {},
                .sound = {.rate = 48'000, .channels = media::stereo},
                .depth = 24,
                .priming = 0,
                .preroll = 0,
                .rounding = 48,
            },
            {
                .codec_id = "A_MS/ACM",
                .entry = mkv::joined({wave(0xff, 2, 44'100, 0, 0, {}), mkv::sound(44'100, 2)}),
                .codec = "aac",
                .config = mkv::field(0x1210, 2),
                .sound = {.rate = 44'100, .channels = media::stereo},
                .depth = std::nullopt,
                .priming = 0,
                .preroll = 1'024,
                .rounding = 45,
            },
            {
                .codec_id = "A_MS/ACM",
                .entry = mkv::joined({wave(0x55, 1, 22'050, 1, 0, {}), mkv::sound(22'050, 1)}),
                .codec = "mp3",
                .config = {},
                .sound = {.rate = 22'050, .channels = media::mono},
                .depth = std::nullopt,
                .priming = 0,
                .preroll = 11'520,
                .rounding = 23,
            },
            {
                .codec_id = "A_OPUS",
                .entry = mkv::joined({
                    mkv::element(mkv::codec_private, {media::detail::write_opus_head({.pre_skip = 312})}),
                    mkv::number(mkv::codec_delay, 6'500'000),
                    mkv::number(mkv::seek_pre_roll, 80'000'000),
                }),
                .codec = "opus",
                .config = media::detail::write_opus_head({.pre_skip = 312}),
                .sound = {.rate = 48'000, .channels = media::stereo},
                .depth = std::nullopt,
                .priming = 312,
                .preroll = 3'840,
                .rounding = 48,
            },
            {
                .codec_id = "A_OPUS",
                .entry = mkv::element(mkv::codec_private,
                                      {media::detail::write_opus_head({.channels = 1, .pre_skip = 3'840})}),
                .codec = "opus",
                .config = media::detail::write_opus_head({.channels = 1, .pre_skip = 3'840}),
                .sound = {.rate = 48'000, .channels = media::mono},
                .depth = std::nullopt,
                .priming = 3'840,
                .preroll = 3'840,
                .rounding = 48,
            },
            {
                .codec_id = "A_FLAC",
                .entry = mkv::element(mkv::codec_private, {mkv::field(0x664c614380000022, 8), streaminfo}),
                .codec = "flac",
                .config = streaminfo,
                .sound = {.rate = 44'100, .channels = media::surround_5_1},
                .depth = 24,
                .priming = 0,
                .preroll = 0,
                .rounding = 45,
            },
            {
                .codec_id = "A_MPEG/L3",
                .entry = mkv::sound(32'000, 2),
                .codec = "mp3",
                .config = {},
                .sound = {.rate = 32'000, .channels = media::stereo},
                .depth = std::nullopt,
                .priming = 0,
                .preroll = 11'520,
                .rounding = 32,
            },
            {
                .codec_id = "A_PCM/INT/BIG",
                .entry = mkv::sound(96'000, 1, {mkv::number(mkv::bit_depth, 24)}),
                .codec = "pcm_s24be",
                .config = {},
                .sound = {.rate = 96'000, .channels = media::mono},
                .depth = 24,
                .priming = 0,
                .preroll = 0,
                .rounding = 96,
            },
            {
                .codec_id = "A_PCM/INT/LIT",
                .entry = mkv::sound(8'000, 2, {mkv::number(mkv::bit_depth, 8)}),
                .codec = "pcm_u8",
                .config = {},
                .sound = {.rate = 8'000, .channels = media::stereo},
                .depth = 8,
                .priming = 0,
                .preroll = 0,
                .rounding = 8,
            },
            {
                .codec_id = "A_PCM/FLOAT/IEEE",
                .entry = mkv::sound(48'000, 2, {mkv::number(mkv::bit_depth, 64)}),
                .codec = "pcm_f64le",
                .config = {},
                .sound = {.rate = 48'000, .channels = media::stereo},
                .depth = 64,
                .priming = 0,
                .preroll = 0,
                .rounding = 48,
            },
            {
                .codec_id = "A_ALAC",
                .entry = mkv::element(mkv::codec_private, {alac}),
                .codec = "alac",
                .config = alac,
                .sound = {.rate = 44'100, .channels = media::stereo},
                .depth = 16,
                .priming = 0,
                .preroll = 0,
                .rounding = 45,
            },
            {
                .codec_id = "A_VORBIS",
                .entry = mkv::joined({mkv::element(mkv::codec_private, {vorbis}), mkv::sound(22'050, 2)}),
                .codec = "vorbis",
                .config = vorbis,
                .sound = {.rate = 22'050, .channels = media::stereo},
                .depth = std::nullopt,
                .priming = 0,
                .preroll = 0,
                .rounding = 23,
            },
        });
        for (const auto& expected : cases) {
            SCOPED_TRACE(expected.codec);
            const auto file = opened(mkv::file({mkv::track(1, 2, expected.codec_id, {expected.entry})}, {}));
            const auto& stream = sound_of(file, 0);
            EXPECT_EQ(stream.codec, expected.codec);
            EXPECT_EQ(stream.config, expected.config);
            EXPECT_EQ(stream.sound, expected.sound);
            EXPECT_EQ(stream.depth, expected.depth);
            EXPECT_EQ(stream.time_base.numerator, 1U);
            EXPECT_EQ(stream.time_base.denominator, expected.sound.rate);
            EXPECT_EQ(stream.priming, expected.priming);
            EXPECT_EQ(stream.preroll, expected.preroll);

            const auto reader = file.track(0);
            ASSERT_TRUE(reader) << reader.error();
            EXPECT_EQ(reader->rounding(), expected.rounding);
        }

        for (const auto& [codec_id, entry, code, mentioned] : std::to_array<
                 std::tuple<std::string_view, std::vector<std::byte>, media::error_code, std::string_view>>({
                 {
                     "A_PCM/FLOAT/IEEE",
                     mkv::sound(48'000, 2, {mkv::number(mkv::bit_depth, 24)}),
                     media::error_code::not_supported,
                     "the A_PCM/FLOAT/IEEE track has samples of 24 bits",
                 },
                 {
                     "A_MPEG/L3",
                     mkv::sound(44'100.5, 2),
                     media::error_code::invalid_data,
                     "SamplingFrequency of 44100.5 Hz isn't a whole number",
                 },
                 {
                     "A_MPEG/L3",
                     mkv::sound(44'100, 0),
                     media::error_code::invalid_data,
                     "the A_MPEG/L3 track has 0 channels",
                 },
                 {
                     "A_FLAC",
                     mkv::element(mkv::codec_private, {streaminfo}),
                     media::error_code::invalid_data,
                     "doesn't start with fLaC and a STREAMINFO block",
                 },
                 {"A_AAC", {}, media::error_code::invalid_data, "the A_AAC track has no CodecPrivate"},
                 {
                     "A_AAC/MPEG4/SSR",
                     mkv::sound(48'000, 2),
                     media::error_code::not_supported,
                     "the A_AAC/MPEG4/SSR track is AAC SSR, which rei doesn't read",
                 },
                 {
                     "A_MS/ACM",
                     wave(0x2, 2, 44'100, 1024, 4, {}),
                     media::error_code::not_supported,
                     "the A_MS/ACM track's WAVEFORMATEX has the format tag 0x0002",
                 },
                 {
                     "A_OPUS",
                     mkv::element(mkv::codec_private, {mkv::field(0, 4)}),
                     media::error_code::invalid_data,
                     "the OpusHead record is damaged",
                 },
             })) {
            const auto file = opened(mkv::file({mkv::track(1, 2, codec_id, {entry})}, {}));
            EXPECT_TRUE(has_error(file.track(0), code, mentioned));
        }
    }

    TEST(media_matroska_sound, reads_each_frame_of_a_lace_as_a_packet_timed_by_the_lengths_before_it) {
        const auto head = media::detail::write_opus_head({.pre_skip = 0});
        const auto long_frame = mkv::opus(0xf8, 300);
        const auto body = mkv::element(
            mkv::cluster,
            {
                mkv::number(mkv::timestamp, 1'000),
                mkv::frame(mkv::simple_block, 1, 0, mkv::xiph,
                           {mkv::field(0x02ff2d01, 4), long_frame, mkv::opus(0xf0), mkv::opus(0xe8, 2)}),
                mkv::frame(mkv::simple_block, 1, 35, mkv::laced,
                           {mkv::field(0x02826129, 4), mkv::opus(0xe8, 2), long_frame, mkv::opus(0xf0)}),
                mkv::frame(mkv::simple_block, 1, 70, mkv::fixed,
                           {mkv::field(0x02, 1), mkv::opus(0xf8, 2), mkv::opus(0xf8, 2), mkv::opus(0xf8, 2)}),
                mkv::frame(mkv::simple_block, 1, 130, mkv::xiph, {mkv::field(0x02ff, 2)}),
                mkv::frame(mkv::simple_block, 1, 140, mkv::fixed, {mkv::field(0x01, 1), mkv::opus(0xf8, 3)}),
                mkv::frame(mkv::simple_block, 1, 150, 0x80, {mkv::opus(0xf8)}),
                mkv::frame(mkv::simple_block, 2, 0, mkv::xiph,
                           {mkv::field(0x0101, 2), mkv::field(0x0203, 2)}),
                mkv::frame(mkv::simple_block, 3, 0, mkv::xiph,
                           {mkv::field(0x0101, 2), mkv::field(0x0203, 2)}),
                mkv::frame(mkv::simple_block, 3, 50, 0x80, {mkv::field(0x04, 1)}),
                mkv::frame(mkv::simple_block, 4, 0, 0x80, {std::vector<std::byte>(10'000)}),
                mkv::frame(mkv::simple_block, 4, 400, 0x80, {std::vector<std::byte>(10'001)}),
            });
        const auto vorbis = mkv::element(mkv::codec_private, {mkv::field(0x020000, 3)});
        const auto file = opened(mkv::file(
            {
                mkv::track(1, 2, "A_OPUS", {mkv::element(mkv::codec_private, {head})}),
                mkv::track(2, 2, "A_VORBIS", {vorbis, mkv::sound(48'000, 2)}),
                mkv::track(3, 2, "A_VORBIS",
                           {vorbis, mkv::sound(48'000, 2), mkv::number(mkv::default_duration, 20'000'000)}),
                mkv::track(4, 2, "A_PCM/INT/LIT", {mkv::sound(8'000, 2, {mkv::number(mkv::bit_depth, 16)})}),
            },
            {body}));

        auto opus = file.track(0);
        ASSERT_TRUE(opus) << opus.error();
        const auto sizes = [](std::span<const media::packet> packets) -> std::vector<std::size_t> {
            return packets | std::views::transform([](const media::packet& packet) -> std::size_t {
                       return packet.data.size();
                   }) |
                   std::ranges::to<std::vector>();
        };
        auto packets = std::vector<media::packet>{};
        for (auto i = 0uz; i < 9; i++) {
            packets.push_back(opus->read()->value());
        }
        EXPECT_EQ(sizes(packets), (std::vector<std::size_t>{300, 1, 2, 2, 300, 1, 2, 2, 2}));
        EXPECT_EQ(timings(packets), (std::vector<timing>{
                                        {48'000, std::nullopt},
                                        {48'960, std::nullopt},
                                        {49'440, std::nullopt},
                                        {49'680, std::nullopt},
                                        {49'920, std::nullopt},
                                        {50'880, std::nullopt},
                                        {51'360, std::nullopt},
                                        {52'320, std::nullopt},
                                        {53'280, std::nullopt},
                                    }));
        EXPECT_TRUE(has_error(opus->read(), media::error_code::invalid_data, "ends inside its frame sizes"));
        EXPECT_TRUE(
            has_error(opus->read(), media::error_code::invalid_data, "splits 3 bytes into 2 equal frames"));
        EXPECT_EQ(opus->read()->value().time, 55'200);
        EXPECT_FALSE(opus->read()->has_value());

        auto unknown = file.track(1);
        ASSERT_TRUE(unknown) << unknown.error();
        EXPECT_TRUE(
            has_error(unknown->read(), media::error_code::not_supported,
                      "laces 2 frames of vorbis, whose lengths rei doesn't know without a DefaultDuration"));

        auto stepped = file.track(2);
        ASSERT_TRUE(stepped) << stepped.error();
        EXPECT_EQ(timings(drained(*stepped)),
                  (std::vector<timing>{{48'000, 960}, {48'960, 960}, {50'400, 960}}));

        auto pcm = file.track(3);
        ASSERT_TRUE(pcm) << pcm.error();
        const auto split = std::vector{pcm->read()->value(), pcm->read()->value(), pcm->read()->value()};
        EXPECT_EQ(sizes(split), (std::vector<std::size_t>{4'096, 4'096, 1'808}));
        EXPECT_EQ(timings(split), (std::vector<timing>{
                                      {8'000, std::nullopt}, {9'024, std::nullopt}, {10'048, std::nullopt}}));
        EXPECT_TRUE(has_error(pcm->read(), media::error_code::invalid_data,
                              "holds a frame of 10001 bytes, not a whole number of 4-byte samples"));
    }

    TEST(media_matroska_sound, takes_the_codec_delay_off_and_cuts_the_end_by_its_discard_padding) {
        constexpr auto frames = 40;
        auto blocks = std::vector<std::byte>{mkv::number(mkv::timestamp, 0)};
        for (auto i = 0; i < frames; i++) {
            const auto stored = static_cast<std::int16_t>(((i * 1'024 * 1'000) + 22'050) / 44'100);
            if (i + 1 < frames) {
                blocks.append_range(mkv::frame(mkv::simple_block, 1, stored, 0x80, {mkv::field(0x21, 1)}));
            } else {
                blocks.append_range(mkv::element(
                    mkv::block_group, {
                                          mkv::frame(mkv::block, 1, stored, 0, {mkv::field(0x21, 1)}),
                                          mkv::number(mkv::discard_padding, 13'605'442),
                                      }));
            }
        }

        const auto head = media::detail::write_opus_head({.pre_skip = 312});
        const auto bytes = mkv::file(
            {
                mkv::track(1, 2, "A_AAC",
                           {
                               mkv::element(mkv::codec_private, {mkv::field(0x1210, 2)}),
                               mkv::number(mkv::codec_delay, 23'219'955),
                           }),
                mkv::track(
                    2, 2, "A_OPUS",
                    {mkv::element(mkv::codec_private, {head}), mkv::number(mkv::codec_delay, 6'500'000)}),
            },
            {
                mkv::element(mkv::cluster, {blocks}),
                mkv::element(mkv::cluster,
                             {
                                 mkv::number(mkv::timestamp, 2'000),
                                 mkv::element(mkv::block_group,
                                              {
                                                  mkv::frame(mkv::block, 2, 0, mkv::fixed,
                                                             {
                                                                 mkv::field(0x02, 1),
                                                                 mkv::opus(0xf8),
                                                                 mkv::opus(0xf8),
                                                                 mkv::opus(0xf8),
                                                             }),
                                                  mkv::number(mkv::discard_padding, 20'833'333),
                                              }),
                                 mkv::element(mkv::block_group,
                                              {
                                                  mkv::frame(mkv::block, 2, 60, 0, {mkv::opus(0xf8)}),
                                                  mkv::number(mkv::discard_padding, 20'000'000),
                                              }),
                                 mkv::element(mkv::block_group,
                                              {
                                                  mkv::frame(mkv::block, 2, 80, 0, {mkv::opus(0xf8)}),
                                                  mkv::element(mkv::discard_padding, {mkv::field(0xfe, 1)}),
                                              }),
                                 mkv::frame(mkv::simple_block, 2, 100, 0x80, {mkv::opus(0xf8)}),
                             }),
            });

        const auto file = opened(bytes);
        auto raw = file.track(0);
        ASSERT_TRUE(raw) << raw.error();
        EXPECT_EQ(raw->rounding(), 45);
        const auto stored = drained(*raw);
        ASSERT_EQ(stored.size(), static_cast<std::size_t>(frames));
        EXPECT_EQ(stored[1].time, -10);
        EXPECT_EQ(stored.back().duration, 424);

        const auto opened_file = demuxer::open(written("delayed.mka", bytes));
        ASSERT_TRUE(opened_file) << opened_file.error();
        auto aac = opened_file->audio(0);
        ASSERT_TRUE(aac) << aac.error();
        const auto counted = drained(*aac);
        ASSERT_EQ(counted.size(), static_cast<std::size_t>(frames));
        for (auto i = 0uz; i < counted.size(); i++) {
            EXPECT_EQ(counted[i].time, (static_cast<media::ticks>(i) * 1'024) - 1'024) << i;
            EXPECT_EQ(counted[i].duration, i + 1 < counted.size() ? 1'024 : 424) << i;
        }

        auto opus = file.track(1);
        ASSERT_TRUE(opus) << opus.error();
        EXPECT_EQ(timings(std::vector{opus->read()->value(), opus->read()->value()}),
                  (std::vector<timing>{{95'688, std::nullopt}, {96'648, 920}}));
        EXPECT_TRUE(has_error(opus->read(), media::error_code::not_supported,
                              "has a DiscardPadding of -2 ns, which cuts its start"));
        EXPECT_EQ(opus->read()->value().time, 100'488);
        EXPECT_FALSE(opus->read()->has_value());
    }

    TEST(media_matroska_sound,
         seeks_sound_through_the_pictures_cues_to_the_last_packet_at_or_before_the_target) {
        const auto head = media::detail::write_opus_head({.pre_skip = 0});
        const auto sound = [](std::int16_t offset, std::size_t count) -> std::vector<std::byte> {
            auto frames = std::vector<std::byte>{};
            for (auto i = 0uz; i < count; i++) {
                frames.append_range(mkv::opus(0xf8));
            }

            return count == 1 ? mkv::frame(mkv::simple_block, 2, offset, 0x80, {frames})
                              : mkv::frame(mkv::simple_block, 2, offset, mkv::fixed,
                                           {mkv::field(count - 1, 1), frames});
        };
        const auto picture = [](std::int16_t offset, bool key) -> std::vector<std::byte> {
            return mkv::frame(mkv::simple_block, 1, offset, key ? 0x80 : 0x00, {mkv::field(0x0a0b, 2)});
        };
        const auto clusters = std::array{
            mkv::element(mkv::cluster,
                         {
                             mkv::number(mkv::timestamp, 0),
                             picture(0, true),
                             sound(0, 3),
                             picture(40, false),
                             sound(60, 1),
                             sound(80, 1),
                             picture(80, false),
                         }),
            mkv::element(mkv::cluster,
                         {
                             mkv::number(mkv::timestamp, 100),
                             picture(0, true),
                             sound(10, 3),
                             picture(40, false),
                             picture(80, false),
                         }),
            mkv::element(mkv::cluster,
                         {mkv::number(mkv::timestamp, 200), sound(-30, 2), picture(0, true), sound(10, 1)}),
        };
        const auto cue = [](std::uint64_t time, std::uint64_t position) -> std::vector<std::byte> {
            return mkv::element(mkv::cue_point,
                                {
                                    mkv::number(mkv::cue_time, time),
                                    mkv::element(mkv::cue_track_positions,
                                                 {
                                                     mkv::number(mkv::cue_track, 1),
                                                     mkv::number(mkv::cue_cluster_position, position),
                                                 }),
                                });
        };
        const auto tracks = mkv::joined({
            mkv::picture(1, {mkv::number(mkv::default_duration, 40'000'000)}),
            mkv::track(2, 2, "A_OPUS", {mkv::element(mkv::codec_private, {head})}),
        });
        const auto index = [&](std::uint64_t front) -> std::vector<std::byte> {
            return mkv::element(mkv::cues, {
                                               cue(0, front),
                                               cue(100, front + clusters[0].size()),
                                               cue(200, front + clusters[0].size() + clusters[1].size()),
                                           });
        };
        const auto front = mkv::element(mkv::info, {mkv::number(mkv::timestamp_scale, 1'000'000)}).size() +
                           mkv::element(mkv::tracks, {tracks}).size() + index(0).size();
        const auto bytes = mkv::joined({
            mkv::element(mkv::ebml, {mkv::text(mkv::doc_type, "matroska")}),
            mkv::element(mkv::segment,
                         {
                             mkv::element(mkv::info, {mkv::number(mkv::timestamp_scale, 1'000'000)}),
                             mkv::element(mkv::tracks, {tracks}),
                             index(front),
                             clusters[0],
                             clusters[1],
                             clusters[2],
                         }),
        });

        const auto file = opened(bytes);
        auto reader = file.track(1);
        ASSERT_TRUE(reader) << reader.error();
        for (const auto& [target, landing] : std::to_array<std::pair<media::ticks, media::ticks>>({
                 {4'800, 3'840},
                 {6'479, 6'240},
                 {5'280, 5'280},
                 {8'159, 7'200},
                 {9'600, 9'120},
                 {1'919, 960},
                 {0, 0},
                 {-1, 0},
                 {std::numeric_limits<media::ticks>::max(), 10'080},
                 {std::numeric_limits<media::ticks>::min(), 0},
             })) {
            ASSERT_TRUE(reader->seek(target)) << target;
            EXPECT_EQ(reader->read()->value().time, landing) << target;
        }
        ASSERT_TRUE(reader->seek(6'479));
        EXPECT_EQ(timings(drained(*reader)), (std::vector<timing>{{6'240, std::nullopt},
                                                                  {7'200, std::nullopt},
                                                                  {8'160, std::nullopt},
                                                                  {9'120, std::nullopt},
                                                                  {10'080, std::nullopt}}));

        auto video = file.track(0);
        ASSERT_TRUE(video) << video.error();
        ASSERT_TRUE(video->seek(199));
        EXPECT_EQ(video->read()->value().time, 100);
    }

    TEST(media_matroska_sound, reads_the_same_sound_from_mkvmerges_laces_as_from_ffmpegs_blocks) {
        const auto ffmpeg = demuxer::open(sound_fixture("matroska_ffmpeg.mkv"));
        const auto mkvmerge = demuxer::open(sound_fixture("matroska_mkvmerge.mkv"));
        ASSERT_TRUE(ffmpeg) << ffmpeg.error();
        ASSERT_TRUE(mkvmerge) << mkvmerge.error();
        ASSERT_EQ(ffmpeg->tracks().size(), 11uz);
        ASSERT_EQ(mkvmerge->tracks().size(), 11uz);

        const auto ends = std::to_array<std::pair<std::string_view, media::ticks>>({
            {"opus", 19'200},
            {"aac", 19'200},
            {"flac", 19'200},
            {"mp3", 19'200},
            {"ac3", 19'200},
            {"eac3", 19'200},
            {"pcm_s16le", 3'200},
            {"alac", 3'200},
            {"mp2", 6'400},
        });
        for (auto i = 1uz; i < ffmpeg->tracks().size(); i++) {
            auto from_ffmpeg = ffmpeg->audio(i);
            auto from_mkvmerge = mkvmerge->audio(i);
            ASSERT_TRUE(from_ffmpeg) << from_ffmpeg.error();
            ASSERT_TRUE(from_mkvmerge) << from_mkvmerge.error();

            const auto& stream = from_ffmpeg->stream();
            SCOPED_TRACE(stream.codec);
            EXPECT_EQ(stream.priming, from_mkvmerge->stream().priming);
            if (stream.codec == "vorbis") {
                EXPECT_TRUE(has_error(from_mkvmerge->read(), media::error_code::not_supported,
                                      "whose lengths rei doesn't know without a DefaultDuration"));
                continue;
            }

            EXPECT_EQ(stream.config, from_mkvmerge->stream().config);

            const auto packets = drained(*from_ffmpeg);
            const auto laced = drained(*from_mkvmerge);
            ASSERT_FALSE(packets.empty());
            ASSERT_FALSE(laced.empty());
            EXPECT_EQ(packets.front().time, -stream.priming);
            const auto joined = [](std::span<const media::packet> all) -> std::vector<std::byte> {
                return all | std::views::transform(&media::packet::data) | std::views::join |
                       std::ranges::to<std::vector>();
            };
            EXPECT_EQ(joined(packets), joined(laced));
            if (stream.codec.starts_with("pcm")) {
                EXPECT_EQ(laced.back().time + *laced.back().duration,
                          packets.back().time + *packets.back().duration);
                continue;
            }

            EXPECT_EQ(timings(packets).size(), timings(laced).size());
            const auto end = std::ranges::find(ends, std::string_view{stream.codec},
                                               &std::pair<std::string_view, media::ticks>::first);
            ASSERT_NE(end, ends.end());
            EXPECT_EQ(packets.back().time + *packets.back().duration, end->second);
            const auto cut = stream.codec == "ac3" || stream.codec == "eac3" ? 1uz : 0uz;
            EXPECT_TRUE(std::ranges::equal(timings(packets) | std::views::take(packets.size() - cut),
                                           timings(laced) | std::views::take(laced.size() - cut)));
        }
    }

    TEST(media_matroska_sound,
         copies_every_codec_through_the_writer_with_the_same_packets_alone_and_beside_a_picture) {
        const auto source = demuxer::open(sound_fixture("matroska_ffmpeg.mkv"));
        ASSERT_TRUE(source) << source.error();

        const auto copied = [&](std::string_view name, std::span<const std::size_t> chosen) -> void {
            SCOPED_TRACE(name);
            const auto infos = chosen | std::views::transform([&](std::size_t track) -> media::track_info {
                                   return source->tracks()[track];
                               }) |
                               std::ranges::to<std::vector>();
            const auto path = scratch() / name;
            auto writer = muxer::create(path, infos);
            ASSERT_TRUE(writer) << writer.error();

            auto given = std::vector<std::vector<media::packet>>{};
            for (auto i = 0uz; i < chosen.size(); i++) {
                given.push_back(everything(*source, chosen[i]));
                for (const auto& packet : given.back()) {
                    ASSERT_TRUE(writer->write(packet, i));
                }
                ASSERT_TRUE(writer->finish(i));
            }
            ASSERT_TRUE(writer->close());

            const auto copy = demuxer::open(path);
            ASSERT_TRUE(copy) << copy.error();
            for (auto i = 0uz; i < chosen.size(); i++) {
                const auto& was = infos[i];
                const auto& read_back = copy->tracks()[i];
                EXPECT_EQ(fields(everything(*copy, i)), fields(given[i])) << i;
                EXPECT_EQ(std::tie(read_back.name, read_back.language, read_back.preferred),
                          std::tie(was.name, was.language, was.preferred));
                if (const auto* sound = std::get_if<media::audio_stream>(&was.stream)) {
                    const auto& read = std::get<media::audio_stream>(read_back.stream);
                    EXPECT_EQ(
                        std::tie(read.codec, read.config, read.sound, read.depth, read.priming, read.preroll),
                        std::tie(sound->codec, sound->config, sound->sound, sound->depth, sound->priming,
                                 sound->preroll));
                }
            }
        };

        const auto all = std::views::iota(0uz, source->tracks().size()) | std::ranges::to<std::vector>();
        copied("beside.mkv", all);
        for (const auto track : std::span{all}.subspan(1)) {
            copied(std::format("alone_{}.mka", track), std::array{track});
        }
    }

    TEST(media_matroska_sound,
         opens_each_cluster_with_the_sound_heard_at_its_key_frame_and_cues_only_the_picture) {
        const auto picture = media::video_stream{
            .codec = "av1",
            .config = mkv::field(0x81000c00, 4),
            .frames = {.width = 64, .height = 48},
            .time_base = {.numerator = 1, .denominator = 1'000},
        };
        const auto frames = std::views::iota(0, 15) | std::views::transform([](int index) -> media::packet {
                                return {
                                    .data = mkv::field(0x0a0b, 2),
                                    .time = index * 40,
                                    .duration = 40,
                                    .key = index % 5 == 0,
                                };
                            }) |
                            std::ranges::to<std::vector>();
        auto sound = opus_packets(-312, 31);
        sound.back().duration = 600;

        const auto path = scratch() / "opened.mkv";
        auto writer = muxer::create(path, std::array{
                                              media::track_info{.stream = picture},
                                              media::track_info{.stream = opus_stream(312)},
                                          });
        ASSERT_TRUE(writer) << writer.error();
        for (auto i = 0uz; i < sound.size(); i++) {
            if (i < frames.size()) {
                ASSERT_TRUE(writer->write(frames[i], 0));
            }
            ASSERT_TRUE(writer->write(sound[i], 1));
        }
        ASSERT_TRUE(writer->close());

        const auto seen = view_of(contents(path));
        EXPECT_EQ(seen.clusters, (std::vector<media::ticks>{0, 200, 400}));
        EXPECT_EQ(seen.openers,
                  (std::vector<block_view>{
                      {.track = 2, .time = 0}, {.track = 2, .time = 200}, {.track = 2, .time = 400}}));
        EXPECT_EQ(seen.cued, (std::vector<std::uint64_t>{1, 1, 1}));

        const auto copy = demuxer::open(path);
        ASSERT_TRUE(copy) << copy.error();
        EXPECT_EQ(fields(everything(*copy, 0)), fields(frames));
        EXPECT_EQ(fields(everything(*copy, 1)), fields(sound));
    }

    TEST(media_matroska_sound,
         opens_a_cluster_each_second_of_sound_alone_cues_it_and_refuses_a_packet_too_late) {
        const auto path = scratch() / "seconds.mka";
        auto writer = muxer::create(path, media::audio_stream{opus_stream(312)});
        ASSERT_TRUE(writer) << writer.error();
        for (const auto& packet : opus_packets(-312, 150)) {
            ASSERT_TRUE(writer->write(packet));
        }
        ASSERT_TRUE(writer->write(opus_packets(48'000 * 40, 1).front()));
        EXPECT_TRUE(has_error(writer->write(opus_packets(48'000 * 5, 1).front()),
                              media::error_code::invalid_argument,
                              "lies 35000 ms before the start of its Cluster"));
        ASSERT_TRUE(writer->close());

        const auto bytes = contents(path);
        const auto seen = view_of(bytes);
        EXPECT_EQ(seen.clusters, (std::vector<media::ticks>{0, 1'000, 2'000, 40'007}));
        EXPECT_EQ(seen.cued, (std::vector<std::uint64_t>{1, 1, 1, 1}));

        auto reader = opened(bytes).track(0);
        ASSERT_TRUE(reader) << reader.error();
        ASSERT_TRUE(reader->seek((48'000 * 2) + 5'000));
        EXPECT_EQ(reader->read()->value().time, 100'488);
    }

    TEST(media_matroska_sound, copies_sound_that_starts_without_its_warm_up_or_says_no_lengths) {
        auto trimmed = opus_stream(312);
        trimmed.priming = 0;
        const auto path = scratch() / "trimmed.mka";
        auto opus = muxer::create(path, trimmed);
        ASSERT_TRUE(opus) << opus.error();
        for (const auto& packet : opus_packets(0, 4)) {
            ASSERT_TRUE(opus->write(packet));
        }
        ASSERT_TRUE(opus->close());

        const auto copy = demuxer::open(path);
        ASSERT_TRUE(copy) << copy.error();
        const auto read = everything(*copy, 0);
        ASSERT_EQ(read.size(), 4uz);
        for (auto i = 0uz; i < read.size(); i++) {
            EXPECT_NEAR(static_cast<double>(read[i].time), static_cast<double>(i * 960), 24.0);
        }

        const auto vorbis = mkv::file(
            {mkv::track(1, 2, "A_VORBIS",
                        {mkv::element(mkv::codec_private, {mkv::field(1, 1)}), mkv::sound(48'000, 2)})},
            {mkv::element(mkv::cluster,
                          {
                              mkv::number(mkv::timestamp, 0),
                              mkv::frame(mkv::simple_block, 1, 0, 0x80, {mkv::field(1, 4)}),
                              mkv::element(mkv::block_group,
                                           {
                                               mkv::frame(mkv::block, 1, 10, 0, {mkv::field(2, 4)}),
                                               mkv::number(mkv::discard_padding, 1'000'000),
                                           }),
                          })});
        const auto source = demuxer::open(media::file_source{vorbis});
        ASSERT_TRUE(source) << source.error();
        const auto unknown = std::vector<timing>{{0, std::nullopt}, {480, std::nullopt}};
        EXPECT_EQ(timings(everything(*source, 0)), unknown);

        auto writer = muxer::create(path, source->tracks());
        ASSERT_TRUE(writer) << writer.error();
        for (const auto& packet : everything(*source, 0)) {
            const auto put = writer->write(packet);
            ASSERT_TRUE(put) << put.error();
        }
        ASSERT_TRUE(writer->close());
        const auto again = demuxer::open(path);
        ASSERT_TRUE(again) << again.error();
        EXPECT_EQ(timings(everything(*again, 0)), unknown);
    }

    TEST(media_matroska_sound, opens_a_file_that_was_cut_off_before_the_cues_it_points_at) {
        const auto whole = contents(sound_fixture("matroska_ffmpeg.mkv"));
        const auto full = demuxer::open(media::file_source{whole});
        ASSERT_TRUE(full) << full.error();
        const auto cut = demuxer::open(media::file_source{
            std::vector(whole.begin(), whole.begin() + static_cast<std::ptrdiff_t>(whole.size() / 2))});
        ASSERT_TRUE(cut) << cut.error();
        ASSERT_EQ(cut->tracks().size(), full->tracks().size());

        auto track = cut->audio();
        ASSERT_TRUE(track) << track.error();
        auto packet = track->read();
        EXPECT_TRUE(packet && *packet);
        while (packet && *packet) {
            packet = track->read();
        }
        EXPECT_TRUE(has_error(packet, media::error_code::truncated, "the file ends"));
    }

    TEST(media_matroska_sound, keeps_the_speakers_of_samples_matroska_has_no_usual_order_for) {
        const auto samples = [](std::string codec, media::channel_layout channels) -> media::audio_stream {
            return {
                .codec = std::move(codec),
                .sound = {.rate = 48'000, .channels = channels},
                .depth = 20,
                .time_base = {.numerator = 1, .denominator = 48'000},
            };
        };
        for (const auto channels : std::to_array<media::channel_layout>({
                 {.count = 6, .speakers = 0x60f},
                 {.count = 4, .speakers = 0x107},
                 {.count = 2, .speakers = 0},
             })) {
            const auto path = scratch() / "speakers.mka";
            const auto stream = samples("pcm_s24le", channels);
            auto writer = muxer::create(path, stream);
            ASSERT_TRUE(writer) << writer.error();
            const auto data = std::vector<std::byte>(std::size_t{3} * channels.count * 480, std::byte{7});
            ASSERT_TRUE(writer->write({.data = data, .key = true}));
            ASSERT_TRUE(writer->close());

            const auto copy = demuxer::open(path);
            ASSERT_TRUE(copy) << copy.error();
            const auto& read = std::get<media::audio_stream>(copy->tracks()[0].stream);
            EXPECT_EQ(read.codec, stream.codec);
            EXPECT_EQ(read.sound, stream.sound);
            EXPECT_EQ(read.depth, stream.depth);
            const auto packets = everything(*copy, 0);
            ASSERT_EQ(packets.size(), 1uz);
            EXPECT_EQ(packets.front().data, data);
        }

        EXPECT_TRUE(has_error(
            muxer::create(scratch() / "refused.mka", samples("pcm_s24be", {.count = 6, .speakers = 0x60f})),
            media::error_code::not_supported,
            "Matroska names the speakers of little-endian samples only, and pcm_s24be has 6 channels"));
    }

    TEST(media_matroska_sound, refuses_what_matroska_cant_hold_and_writes_the_final_streaminfo_at_close) {
        const auto source = demuxer::open(sound_fixture("matroska_ffmpeg.mkv"));
        ASSERT_TRUE(source) << source.error();

        const auto refused = [](const media::audio_stream& stream, media::error_code code,
                                std::string_view mentioned) -> void {
            EXPECT_TRUE(has_error(muxer::create(scratch() / "refused.mka", stream), code, mentioned))
                << mentioned;
        };
        const auto pcm = [](std::string codec) -> media::audio_stream {
            return {.codec = std::move(codec), .time_base = {.numerator = 1, .denominator = 48'000}};
        };
        refused(pcm("pcm_s8"), media::error_code::not_supported,
                "Matroska holds 8-bit samples unsigned only, not pcm_s8");
        refused(pcm("pcm_f64be"), media::error_code::not_supported,
                "Matroska holds floating-point samples little-endian only, not pcm_f64be");
        refused(pcm("speex"), media::error_code::not_supported,
                "the sound stream's codec is \"speex\", which rei doesn't write into Matroska");
        refused(
            media::audio_stream{.codec = "pcm_s16le", .time_base = {.numerator = 1, .denominator = 1'000}},
            media::error_code::invalid_argument,
            "the pcm_s16le stream's time base is 1/1000, rei writes sound timed in its samples, 1/48000");
        auto skipped = opus_stream(312);
        skipped.priming = 313;
        refused(skipped, media::error_code::invalid_argument,
                "the opus stream's warm-up is 313 samples, but its OpusHead's pre-skip is 312");
        EXPECT_TRUE(has_error(muxer::create(scratch() / "refused.mka", std::span<const media::track_info>{}),
                              media::error_code::invalid_argument, "at least one track"));

        auto opus = muxer::create(scratch() / "unwritten.mka", media::audio_stream{opus_stream(312)});
        ASSERT_TRUE(opus) << opus.error();
        auto longer = opus_packets(0, 1).front();
        longer.duration = 961;
        EXPECT_TRUE(has_error(opus->write(longer), media::error_code::invalid_argument,
                              "the opus packet's duration is 961 samples, longer than its frame of 960"));
        EXPECT_TRUE(has_error(opus->write(opus_packets(-313, 1).front()), media::error_code::invalid_argument,
                              "the opus packet's time is -313 samples, before its warm-up of 312 begins"));

        const auto& flac = std::get<media::audio_stream>(source->tracks()[3].stream);
        auto unknown = flac;
        auto info = media::detail::read_flac_info(flac.config);
        ASSERT_TRUE(info) << info.error();
        info->samples = 0;
        info->md5 = {};
        unknown.config = media::detail::write_flac_info(*info);
        ASSERT_NE(unknown.config, flac.config);

        const auto path = scratch() / "described.mka";
        auto described = muxer::create(path, unknown);
        ASSERT_TRUE(described) << described.error();
        for (const auto& packet : everything(*source, 3)) {
            ASSERT_TRUE(described->write(packet));
        }
        ASSERT_TRUE(described->finish(0, flac));
        ASSERT_TRUE(described->close());

        const auto copy = demuxer::open(path);
        ASSERT_TRUE(copy) << copy.error();
        EXPECT_EQ(std::get<media::audio_stream>(copy->tracks()[0].stream).config, flac.config);
    }
} // namespace rei::media::tests
