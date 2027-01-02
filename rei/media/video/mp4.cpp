#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/tracks.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/detail.hpp"
#include "rei/media/video/mp4.hpp"

namespace rei::media {
    namespace {
        constexpr auto largest_moov = std::uint64_t{1} << 30;
        constexpr auto small_moov = std::uint64_t{1} << 28;
        constexpr auto most_samples = std::uint64_t{1} << 26;
        constexpr auto few_samples = std::uint64_t{1} << 22;
        constexpr auto most_tracks = std::size_t{1'024};
        constexpr auto largest_record = std::uint64_t{1} << 24;
        constexpr auto widest_field = std::uint64_t{std::numeric_limits<std::uint32_t>::max()};
        constexpr auto latest_offset = std::uint64_t{std::numeric_limits<std::int32_t>::max()};
        constexpr auto widest_side = std::uint32_t{std::numeric_limits<std::uint16_t>::max()};
        constexpr auto finest_timescale = std::uint32_t{1'000'000'000};
        constexpr auto front_length = std::uint64_t{16};
        constexpr auto major_brand = std::string_view{"isom"};
        constexpr auto minor_version = std::uint64_t{0x200};
        constexpr auto unity = std::uint64_t{0x10000};
        constexpr auto unity_corner = std::uint64_t{0x40000000};
        constexpr auto unity_volume = std::uint64_t{0x100};
        constexpr auto resolution = std::uint64_t{72} << 16;
        constexpr auto colour_depth = std::uint64_t{24};
        constexpr auto undetermined_language = std::uint64_t{0x55c4};
        constexpr auto track_in_movie = std::uint64_t{2};
        constexpr auto track_enabled = std::uint64_t{1};
        constexpr auto version_1 = std::uint64_t{1} << 24;
        constexpr auto largest_moof = std::uint64_t{1} << 27;
        constexpr auto most_fragments = std::size_t{1} << 22;
        constexpr auto farthest = media::ticks{1} << 62;
        constexpr auto fragmented_brand = std::string_view{"iso5"};
        constexpr auto tfhd_base_offset = std::uint32_t{0x000001};
        constexpr auto tfhd_description = std::uint32_t{0x000002};
        constexpr auto tfhd_duration = std::uint32_t{0x000008};
        constexpr auto tfhd_size = std::uint32_t{0x000010};
        constexpr auto tfhd_flags = std::uint32_t{0x000020};
        constexpr auto tfhd_empty = std::uint32_t{0x010000};
        constexpr auto tfhd_base_is_moof = std::uint32_t{0x020000};
        constexpr auto trun_data_offset = std::uint32_t{0x000001};
        constexpr auto trun_first_flags = std::uint32_t{0x000004};
        constexpr auto trun_durations = std::uint32_t{0x000100};
        constexpr auto trun_sizes = std::uint32_t{0x000200};
        constexpr auto trun_flags = std::uint32_t{0x000400};
        constexpr auto trun_offsets = std::uint32_t{0x000800};
        constexpr auto sample_non_sync = std::uint32_t{0x00010000};
        constexpr auto first_run_and_sample = std::uint64_t{0x0101};
        constexpr auto local_group = std::uint64_t{0x10000};
        constexpr auto largest_fragment = std::uint64_t{1} << 30;
        constexpr auto mfro_length = std::uint64_t{16};

        constexpr auto pcm_packet = std::uint64_t{1024};
        constexpr auto normal_rate = std::int32_t{0x10000};
        constexpr auto empty_edit = media::ticks{-1};
        constexpr auto macintosh_languages = std::uint32_t{0x400};
        constexpr auto unspecified_language = std::uint32_t{0x7fff};
        constexpr auto opus_rate = std::uint32_t{48'000};
        constexpr auto first_bytes = std::size_t{16};
        constexpr auto most_first_packets = 16uz;
        constexpr auto widest_rate = std::uint32_t{std::numeric_limits<std::uint16_t>::max()};
        constexpr auto sound_brands = std::string_view{"isomiso2mp41"};
        constexpr auto fragmented_sound_brands = std::string_view{"iso5iso6mp41"};
        constexpr auto audio_stream_type = std::uint64_t{0x15};
        constexpr auto mpeg1_audio = std::uint64_t{0x6b};
        constexpr auto mpeg2_audio = std::uint64_t{0x69};
        constexpr auto mpeg4_audio = std::uint64_t{0x40};
        constexpr auto mpeg1_lowest_rate = std::uint32_t{32'000};
        constexpr auto predefined_sl = std::uint64_t{2};
        constexpr auto last_streaminfo = std::uint64_t{0x80000022};
        constexpr auto streaminfo_length = std::size_t{34};
        constexpr auto alac_length = std::size_t{24};
        constexpr auto dec3_length = std::size_t{5};
        constexpr auto dac3_length = std::size_t{3};
        constexpr auto demixing_family = std::uint8_t{3};
        constexpr auto farthest_roll = std::uint64_t{std::numeric_limits<std::int16_t>::max()};
        constexpr auto entry_sample_size = std::uint64_t{16};
        constexpr auto most_channels = std::uint32_t{std::numeric_limits<std::uint16_t>::max()};
        constexpr auto largest_tag = std::size_t{255};
        constexpr auto no_flags = std::array<std::byte, 4>{};
        constexpr auto terminator = std::array<std::byte, 1>{};
        constexpr auto pcm_entries = std::to_array<std::string_view>(
            {"ipcm", "fpcm", "sowt", "twos", "in24", "in32", "fl32", "fl64", "raw ", "lpcm", "NONE"});
        constexpr auto names_of_programs = std::to_array<std::string_view>(
            {"SoundHandler", "VideoHandler", "Core Media Audio", "Core Media Video"});
        constexpr auto speaker_positions =
            std::to_array<std::uint32_t>({0x1, 0x2, 0x4, 0x8, 0x200, 0x400, 0x40, 0x80, 0x10, 0x20, 0x100});
        constexpr auto ac3_speakers =
            std::to_array<std::uint32_t>({0x3, 0x4, 0x3, 0x7, 0x103, 0x107, 0x603, 0x607});
        constexpr auto ac3_rates = std::to_array<std::uint32_t>({48'000, 44'100, 32'000});
        constexpr auto largest_frame = std::uint64_t{1} << 16;

        struct box {
            std::string type;
            std::span<const std::byte> data;
        };

        auto sample_limit(std::uint64_t file_size) noexcept -> std::size_t {
            return static_cast<std::size_t>(std::clamp(file_size / 16, few_samples, most_samples));
        }

        auto moov_limit(std::uint64_t file_size) noexcept -> std::uint64_t {
            return std::clamp(file_size / 4, small_moov, largest_moov);
        }

        struct header {
            std::string type;
            std::uint64_t size;
            std::uint64_t length;
        };

        struct sample_entry {
            std::string_view type;
            std::string_view codec;
            std::string_view config;
        };

        struct sample {
            std::uint64_t offset;
            media::ticks decode_time;
            media::ticks time;
            media::ticks duration;
            std::uint32_t size;
            bool key;
        };

        struct table_index {
            std::vector<sample> samples;
            media::ticks behind;
        };

        struct track_defaults {
            std::uint32_t duration;
            std::uint32_t size;
            std::uint32_t flags;
        };

        struct trex_entry {
            std::uint32_t track_id;
            std::uint32_t description;
            track_defaults defaults;
        };

        struct edit_entry {
            std::uint64_t duration;
            media::ticks start;
            std::int32_t rate;
        };

        struct timeline {
            media::ticks delay;
            media::ticks start;
            std::optional<media::ticks> end;
        };

        struct stored_chunk {
            std::uint64_t offset;
            std::uint64_t count;
        };

        struct pcm_chunk {
            std::uint64_t offset;
            media::ticks time;
            std::uint64_t frames;
        };

        enum class first_packet : std::uint8_t { none, mpeg_layer, ac3_record };

        struct sound_entry {
            media::audio_stream stream;
            std::uint64_t frame_bytes;
            first_packet needs;
        };

        struct listed_track {
            std::uint32_t track_id{};
            std::uint32_t timescale{};
            std::optional<track_defaults> fragments;
            std::vector<sample> samples;
            std::vector<pcm_chunk> chunks;
            std::uint64_t frame_bytes{};
            std::uint64_t ticks_per_frame{};
            media::ticks clock{};
            media::ticks behind{};
            media::ticks shift{};
            timeline edit{};
            media::ticks rounding{};
            first_packet needs{first_packet::none};
            std::optional<rei::error> failure;
            std::optional<rei::error> damage;
        };

        struct track_clock {
            media::ticks next;
            std::optional<media::ticks> last;
        };

        struct traf_part {
            std::size_t track;
            std::vector<sample> samples;
            std::vector<pcm_chunk> chunks;
            media::ticks behind;
        };

        struct traf_place {
            std::uint64_t moof;
            std::uint64_t size;
            std::optional<std::uint64_t> data_end;
            std::uint32_t previous;
            std::size_t room;
        };

        struct parsed_movie {
            std::vector<media::track_info> tracks;
            std::vector<listed_track> listed;
            std::vector<trex_entry> extends;
        };

        struct descriptor {
            std::uint8_t tag;
            std::span<const std::byte> payload;
            std::span<const std::byte> rest;
        };

        struct decoder_config {
            std::uint8_t object;
            std::optional<std::span<const std::byte>> specific;
        };

        struct movie_data {
            std::vector<std::byte> moov;
            std::uint64_t after;
        };

        struct written_codec {
            std::string_view codec;
            std::string_view entry;
            std::string_view record;
            std::string_view brands;
            std::string_view fragmented_brands;
        };

        struct written_track {
            written_codec kind;
            media::time_base base;
            std::uint64_t timescale;
            std::uint64_t unit;
            std::uint32_t width;
            std::uint32_t height;
            std::array<std::int32_t, 4> turn;
            std::vector<std::byte> entry;
            std::optional<media::audio_stream> sound;
            std::uint64_t frame_bytes;
            std::string name;
            std::optional<std::string> language;
            bool enabled;
            std::uint64_t group;
        };

        struct written_sample {
            std::optional<media::ticks> decode_time;
            media::ticks time;
            std::uint32_t size;
            bool key;
        };

        struct edit {
            std::uint64_t duration;
            std::optional<std::uint64_t> start;
        };

        struct pending_sample {
            media::ticks decode_time;
            media::ticks time;
            std::uint32_t size;
            bool key;
        };

        struct chunk {
            std::uint64_t offset;
            std::size_t count;
        };

        struct stored_track {
            written_track track;
            std::vector<written_sample> samples;
            std::vector<chunk> chunks;
            std::optional<media::ticks> last_duration;
            std::optional<media::ticks> first;
            media::ticks last_time;
            media::ticks length;
            media::ticks end;
            std::uint64_t frames;
            bool cut;
        };

        struct sound_packet {
            media::ticks length;
            media::ticks heard;
            std::uint64_t frames;
        };

        struct trak_parts {
            std::vector<std::byte> tables;
            std::vector<edit> edits;
            std::uint64_t media_duration;
            std::uint64_t presentation;
        };

        struct placed_fragment {
            std::uint64_t moof;
            std::uint64_t data;
            media::ticks time;
            std::uint64_t count;
            std::uint64_t traf;
            bool key;
        };

        constexpr auto sample_entries = std::to_array<sample_entry>({
            {.type = "avc1", .codec = "h264", .config = "avcC"},
            {.type = "avc3", .codec = "h264", .config = "avcC"},
            {.type = "hvc1", .codec = "h265", .config = "hvcC"},
            {.type = "hev1", .codec = "h265", .config = "hvcC"},
            {.type = "av01", .codec = "av1", .config = "av1C"},
        });

        constexpr auto written_codecs = std::to_array<written_codec>({
            {
                .codec = "av1",
                .entry = "av01",
                .record = "av1C",
                .brands = "isomav01iso2mp41",
                .fragmented_brands = "iso5iso6av01mp41",
            },
            {
                .codec = "h264",
                .entry = "avc1",
                .record = "avcC",
                .brands = "isomiso2avc1mp41",
                .fragmented_brands = "iso5iso6mp41",
            },
            {
                .codec = "h265",
                .entry = "hvc1",
                .record = "hvcC",
                .brands = "isomiso2mp41",
                .fragmented_brands = "iso5iso6mp41",
            },
        });

        constexpr auto written_sounds = std::to_array<written_codec>({
            {
                .codec = "aac",
                .entry = "mp4a",
                .record = "esds",
                .brands = sound_brands,
                .fragmented_brands = fragmented_sound_brands,
            },
            {
                .codec = "mp3",
                .entry = "mp4a",
                .record = "esds",
                .brands = sound_brands,
                .fragmented_brands = fragmented_sound_brands,
            },
            {
                .codec = "mp2",
                .entry = "mp4a",
                .record = "esds",
                .brands = sound_brands,
                .fragmented_brands = fragmented_sound_brands,
            },
            {
                .codec = "mp1",
                .entry = "mp4a",
                .record = "esds",
                .brands = sound_brands,
                .fragmented_brands = fragmented_sound_brands,
            },
            {
                .codec = "opus",
                .entry = "Opus",
                .record = "dOps",
                .brands = sound_brands,
                .fragmented_brands = fragmented_sound_brands,
            },
            {
                .codec = "flac",
                .entry = "fLaC",
                .record = "dfLa",
                .brands = sound_brands,
                .fragmented_brands = fragmented_sound_brands,
            },
            {
                .codec = "ac3",
                .entry = "ac-3",
                .record = "dac3",
                .brands = sound_brands,
                .fragmented_brands = fragmented_sound_brands,
            },
            {
                .codec = "eac3",
                .entry = "ec-3",
                .record = "dec3",
                .brands = sound_brands,
                .fragmented_brands = fragmented_sound_brands,
            },
            {
                .codec = "alac",
                .entry = "alac",
                .record = "alac",
                .brands = sound_brands,
                .fragmented_brands = fragmented_sound_brands,
            },
            {
                .codec = "pcm",
                .entry = "ipcm",
                .record = "pcmC",
                .brands = sound_brands,
                .fragmented_brands = fragmented_sound_brands,
            },
            {
                .codec = "pcm",
                .entry = "fpcm",
                .record = "pcmC",
                .brands = sound_brands,
                .fragmented_brands = fragmented_sound_brands,
            },
        });

        constexpr auto turns = std::to_array<std::pair<std::array<std::int32_t, 4>, media::orientation>>({
            {{1, 0, 0, 1}, media::orientation::upright},
            {{-1, 0, 0, 1}, media::orientation::mirrored},
            {{-1, 0, 0, -1}, media::orientation::rotated_180},
            {{1, 0, 0, -1}, media::orientation::flipped},
            {{0, 1, 1, 0}, media::orientation::transposed},
            {{0, 1, -1, 0}, media::orientation::rotated_90},
            {{0, -1, -1, 0}, media::orientation::transversed},
            {{0, -1, 1, 0}, media::orientation::rotated_270},
        });

        auto read_header(std::span<const std::byte> bytes, std::uint64_t left, std::string_view where,
                         media::error_code past) -> std::expected<header, rei::error> {
            auto head = header{
                .type = detail::printable(bytes.subspan(4, 4)),
                .size = detail::big_endian<std::uint32_t>(bytes, 0),
                .length = 8,
            };
            if (head.size == 1 && left < 16) {
                return std::unexpected(rei::error{
                    past,
                    std::format("the {} box {} has a 64-bit size but only {} bytes", head.type, where, left),
                });
            }

            if (head.size == 1) {
                head.size = detail::big_endian<std::uint64_t>(bytes, 8);
                head.length = 16;
            } else if (head.size == 0) {
                head.size = left;
            }

            if (head.size < head.length) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} box {} says it is {} bytes, less than its header", head.type, where,
                                head.size),
                });
            }
            if (head.size > left) {
                return std::unexpected(rei::error{
                    past,
                    std::format("the {} box {} is {} bytes, more than the {} left", head.type, where,
                                head.size, left),
                });
            }

            return head;
        }

        auto fields(const box& item, std::size_t size) -> std::expected<void, rei::error> {
            if (item.data.size() < size) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} box has {} bytes, too few for its fields", item.type,
                                item.data.size()),
                });
            }

            return {};
        }

        auto children(const box& parent, std::size_t skip) -> std::expected<std::vector<box>, rei::error> {
            if (auto checked = fields(parent, skip); !checked) {
                return std::unexpected(checked.error());
            }

            const auto where = std::format("in the {} box", parent.type);
            auto found = std::vector<box>{};
            for (auto rest = parent.data.subspan(skip); rest.size() >= 8;) {
                const auto head = read_header(rest, rest.size(), where, media::error_code::invalid_data);
                if (!head) {
                    return std::unexpected(head.error());
                }

                found.push_back(
                    {.type = head->type, .data = rest.subspan(head->length, head->size - head->length)});
                rest = rest.subspan(head->size);
            }

            return found;
        }

        auto child(std::span<const box> boxes, std::string_view type, std::string_view parent)
            -> std::expected<box, rei::error> {
            const auto found = std::ranges::find(boxes, type, &box::type);
            if (found == boxes.end()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} box has no {} box", parent, type),
                });
            }

            return *found;
        }

        auto entries(const box& table, std::size_t offset, std::size_t width)
            -> std::expected<std::span<const std::byte>, rei::error> {
            if (auto checked = fields(table, offset + 4); !checked) {
                return std::unexpected(checked.error());
            }

            const auto count = std::size_t{detail::big_endian<std::uint32_t>(table.data, offset)};
            const auto rest = table.data.subspan(offset + 4);
            if (count > rest.size() / width) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} box lists {} entries of {} bytes, more than its {} bytes hold",
                                table.type, count, width, rest.size()),
                });
            }

            return rest.first(count * width);
        }

        auto read_moov(const media::file_source& source, std::uint64_t size)
            -> std::expected<movie_data, rei::error> {
            auto offset = std::uint64_t{};
            while (size - offset >= 8) {
                auto bytes = std::array<std::byte, 16>{};
                const auto wanted =
                    std::span{bytes}.first(std::min<std::size_t>(bytes.size(), size - offset));
                const auto got = source.read(offset, wanted);
                if (!got) {
                    return std::unexpected(got.error());
                }
                if (*got < wanted.size()) {
                    return std::unexpected(rei::error{
                        media::error_code::truncated,
                        std::format("the file ended at offset {}, before its size of {}", offset + *got,
                                    size),
                    });
                }

                const auto head = read_header(wanted, size - offset, std::format("at offset {}", offset),
                                              media::error_code::truncated);
                if (!head) {
                    return std::unexpected(head.error());
                }
                if (head->type != "moov") {
                    offset += head->size;
                    continue;
                }

                const auto length = head->size - head->length;
                if (length > moov_limit(size)) {
                    return std::unexpected(rei::error{
                        media::error_code::limit_exceeded,
                        std::format("the moov box at offset {} is {} bytes, more than the {} rei reads",
                                    offset, length, moov_limit(size)),
                    });
                }

                auto moov = std::vector<std::byte>(length);
                const auto read = source.read(offset + head->length, moov);
                if (!read) {
                    return std::unexpected(read.error());
                }
                if (*read < moov.size()) {
                    return std::unexpected(rei::error{
                        media::error_code::truncated,
                        std::format("the file ended inside the moov box at offset {}", offset),
                    });
                }

                return movie_data{.moov = std::move(moov), .after = offset + head->size};
            }

            return std::unexpected(rei::error{media::error_code::invalid_data, "the file has no moov box"});
        }

        auto describe(const box& entry, const sample_entry& kind)
            -> std::expected<media::video_stream, rei::error> {
            const auto boxes = children(entry, 78);
            if (!boxes) {
                return std::unexpected(boxes.error());
            }

            const auto config = child(*boxes, kind.config, entry.type);
            if (!config) {
                return std::unexpected(config.error());
            }

            const auto width = detail::big_endian<std::uint16_t>(entry.data, 24);
            const auto height = detail::big_endian<std::uint16_t>(entry.data, 26);
            if (width == 0 || height == 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} sample entry describes {}x{} frames", entry.type, width, height),
                });
            }

            const auto format = detail::frame_format_of(kind.codec, config->data);
            if (!format) {
                return std::unexpected(format.error());
            }

            auto frames = media::frame_info{
                .width = width,
                .height = height,
                .format = *format,
                .color =
                    {
                        .primaries = media::primaries::unspecified,
                        .transfer = media::transfer::unspecified,
                    },
                .matrix = media::matrix::unspecified,
                .range = media::range::limited,
            };
            for (const auto& colr : *boxes) {
                if (colr.type != "colr") {
                    continue;
                }
                if (auto checked = fields(colr, 4); !checked) {
                    return std::unexpected(checked.error());
                }

                const auto colour_type = detail::printable(colr.data.first(4));
                if (colour_type != "nclx" && colour_type != "nclc") {
                    continue;
                }
                if (auto checked = fields(colr, colour_type == "nclx" ? 11 : 10); !checked) {
                    return std::unexpected(checked.error());
                }

                const auto full =
                    colour_type == "nclx" && (std::to_integer<std::uint32_t>(colr.data[10]) & 0x80) != 0;
                const auto coloured = detail::with_colour(frames,
                                                          {
                                                              detail::big_endian<std::uint16_t>(colr.data, 4),
                                                              detail::big_endian<std::uint16_t>(colr.data, 6),
                                                              detail::big_endian<std::uint16_t>(colr.data, 8),
                                                          },
                                                          full);
                if (coloured) {
                    frames = *coloured;
                    break;
                }
            }

            auto mastering = std::optional<media::mastering_display>{};
            auto light_level = std::optional<media::content_light_level>{};
            for (const auto& item : *boxes) {
                if (item.type == "clli" && !light_level) {
                    if (auto checked = fields(item, 4); !checked) {
                        return std::unexpected(checked.error());
                    }

                    light_level = media::content_light_level{
                        .max_content = detail::big_endian<std::uint16_t>(item.data, 0),
                        .max_frame_average = detail::big_endian<std::uint16_t>(item.data, 2),
                    };
                } else if (item.type == "mdcv" && !mastering) {
                    if (auto checked = fields(item, 24); !checked) {
                        return std::unexpected(checked.error());
                    }

                    const auto point = [&](std::size_t offset) -> media::chromaticity {
                        return {
                            .x = detail::big_endian<std::uint16_t>(item.data, offset) /
                                 detail::chromaticity_steps,
                            .y = detail::big_endian<std::uint16_t>(item.data, offset + 2) /
                                 detail::chromaticity_steps,
                        };
                    };
                    mastering = media::mastering_display{
                        .red = point(8),
                        .green = point(0),
                        .blue = point(4),
                        .white = point(12),
                        .max_luminance =
                            detail::big_endian<std::uint32_t>(item.data, 16) / detail::luminance_steps,
                        .min_luminance =
                            detail::big_endian<std::uint32_t>(item.data, 20) / detail::luminance_steps,
                    };
                }
            }

            return media::video_stream{
                .codec = std::string{kind.codec},
                .config = config->data | std::ranges::to<std::vector>(),
                .frames = frames,
                .mastering = mastering,
                .light_level = light_level,
            };
        }

        auto orientation_of(const box& tkhd) -> std::expected<media::orientation, rei::error> {
            const auto wide = !tkhd.data.empty() && tkhd.data[0] == std::byte{1};
            if (auto checked = fields(tkhd, wide ? 88 : 76); !checked) {
                return std::unexpected(checked.error());
            }

            const auto matrix = wide ? 52uz : 40uz;
            const auto positions = std::array{0uz, 1uz, 3uz, 4uz};
            auto signs = std::array<std::int32_t, 4>{};
            for (auto i = 0uz; i < signs.size(); i++) {
                const auto value = static_cast<std::int32_t>(
                    detail::big_endian<std::uint32_t>(tkhd.data, matrix + (positions[i] * 4)));
                signs[i] = (value > 0 ? 1 : 0) - (value < 0 ? 1 : 0);
            }

            for (const auto& [pattern, orientation] : turns) {
                if (pattern == signs) {
                    return orientation;
                }
            }

            return media::orientation::upright;
        }

        auto edit_table(std::span<const box> trak) -> std::expected<std::vector<edit_entry>, rei::error> {
            const auto edts = std::ranges::find(trak, "edts", &box::type);
            if (edts == trak.end()) {
                return std::vector<edit_entry>{};
            }

            const auto edits = children(*edts, 0);
            if (!edits) {
                return std::unexpected(edits.error());
            }

            const auto elst = std::ranges::find(*edits, "elst", &box::type);
            if (elst == edits->end()) {
                return std::vector<edit_entry>{};
            }

            const auto wide = !elst->data.empty() && elst->data[0] == std::byte{1};
            const auto width = wide ? 20uz : 12uz;
            const auto table = entries(*elst, 4, width);
            if (!table) {
                return std::unexpected(table.error());
            }

            auto found = std::vector<edit_entry>{};
            for (auto at = 0uz; at < table->size(); at += width) {
                found.push_back({
                    .duration = wide ? detail::big_endian<std::uint64_t>(*table, at)
                                     : detail::big_endian<std::uint32_t>(*table, at),
                    .start =
                        wide ? static_cast<media::ticks>(detail::big_endian<std::uint64_t>(*table, at + 8))
                             : static_cast<std::int32_t>(detail::big_endian<std::uint32_t>(*table, at + 4)),
                    .rate =
                        static_cast<std::int32_t>(detail::big_endian<std::uint32_t>(*table, at + width - 4)),
                });
            }

            return found;
        }

        auto edit_of(std::span<const box> trak, std::uint32_t movie_scale, std::uint32_t media_scale)
            -> std::expected<media::ticks, rei::error> {
            const auto edits = edit_table(trak);
            if (!edits) {
                return std::unexpected(edits.error());
            }

            auto empty = media::ticks{};
            auto first = 0uz;
            if (!edits->empty() && edits->front().start == empty_edit) {
                const auto duration = edits->front().duration;
                if (duration > std::uint64_t{std::numeric_limits<media::ticks>::max()}) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the elst box has an empty edit of {} ticks", duration),
                    });
                }

                const auto movie_base = media::time_base{.numerator = 1, .denominator = movie_scale};
                const auto media_base = media::time_base{.numerator = 1, .denominator = media_scale};
                empty = media_base.to_ticks(movie_base.to_duration(static_cast<media::ticks>(duration)));
                first = 1;
            }

            const auto start = edits->size() > first ? (*edits)[first].start : media::ticks{};
            if (start < empty_edit) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the elst box has an edit at media time {}", start),
                });
            }

            return empty - std::max(start, media::ticks{});
        }

        auto sound_timeline(std::span<const box> trak, std::uint32_t movie_scale, std::uint32_t media_scale,
                            std::uint32_t rate) -> std::expected<timeline, rei::error> {
            const auto edits = edit_table(trak);
            if (!edits) {
                return std::unexpected(edits.error());
            }

            const auto movie_ticks = [](std::uint64_t duration) -> media::ticks {
                return static_cast<media::ticks>(std::min(duration, static_cast<std::uint64_t>(farthest)));
            };

            auto next = 0uz;
            auto delay = media::ticks{};
            for (; next < edits->size() && (*edits)[next].start == empty_edit; next++) {
                delay += std::min(movie_ticks((*edits)[next].duration), farthest - delay);
            }

            auto found = timeline{
                .delay = detail::scale(delay, rate, movie_scale, detail::rounding::nearest),
                .start = 0,
                .end = std::nullopt,
            };
            if (found.delay > farthest / 4) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the elst box delays the sound by {} samples, past the {} rei reads",
                                found.delay, farthest / 4),
                });
            }
            if (next == edits->size()) {
                return found;
            }

            const auto first = (*edits)[next].start;
            if (first < 0 || first > farthest / 4) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the elst box has an edit at media time {}", first),
                });
            }

            const auto tolerance = static_cast<media::ticks>((media_scale + movie_scale - 1) / movie_scale);
            auto reach = first;
            auto length = media::ticks{};
            auto open = false;
            auto ended = false;
            for (; next < edits->size(); next++) {
                const auto& item = (*edits)[next];
                if (item.start == empty_edit) {
                    ended = true;
                    continue;
                }
                if (item.rate != normal_rate) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format("the elst box plays the sound at {}/65536 of its speed, rei reads sound "
                                    "at its own speed only",
                                    item.rate),
                    });
                }
                if (ended || item.start < reach - tolerance || item.start > reach + tolerance) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format("the elst box jumps from media time {} to {}, rei follows such edits in "
                                    "pictures only",
                                    reach, item.start),
                    });
                }

                const auto duration = movie_ticks(item.duration);
                open = open || duration == 0;
                length += std::min(duration, farthest - length);
                reach = std::min(item.start + std::min(detail::scale(duration, media_scale, movie_scale,
                                                                     detail::rounding::nearest),
                                                       farthest / 2),
                                 farthest);
            }

            found.start = first;
            if (!open) {
                found.end = found.delay +
                            std::min(detail::scale(length, rate, movie_scale, detail::rounding::nearest),
                                     farthest / 4);
            }

            return found;
        }

        auto chunk_table(std::span<const box> stbl, std::size_t room)
            -> std::expected<std::vector<stored_chunk>, rei::error> {
            const auto stsc =
                child(stbl, "stsc", "stbl")
                    .and_then([](const box& found) -> std::expected<std::span<const std::byte>, rei::error> {
                        return entries(found, 4, 12);
                    });
            if (!stsc) {
                return std::unexpected(stsc.error());
            }

            const auto stco = std::ranges::find(stbl, "stco", &box::type);
            const auto co64 = std::ranges::find(stbl, "co64", &box::type);
            const auto chunks = stco != stbl.end() ? stco : co64;
            if (chunks == stbl.end()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    "the stbl box has neither an stco nor a co64 box",
                });
            }

            const auto width = chunks == co64 ? 8uz : 4uz;
            const auto starts = entries(*chunks, 4, width);
            if (!starts) {
                return std::unexpected(starts.error());
            }

            const auto chunk_count = starts->size() / width;
            if (chunk_count > room) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the {} box lists {} chunks, more than the {} rei indexes", chunks->type,
                                chunk_count, room),
                });
            }

            auto found = std::vector<stored_chunk>{};
            const auto run_count = stsc->size() / 12;
            for (auto run = 0uz; run < run_count; run++) {
                const auto first = std::size_t{detail::big_endian<std::uint32_t>(*stsc, run * 12)};
                const auto per_chunk =
                    std::uint64_t{detail::big_endian<std::uint32_t>(*stsc, (run * 12) + 4)};
                const auto description = detail::big_endian<std::uint32_t>(*stsc, (run * 12) + 8);
                const auto last = run + 1 < run_count
                                      ? std::size_t{detail::big_endian<std::uint32_t>(*stsc, (run + 1) * 12)}
                                      : chunk_count + 1;
                if ((run == 0 && first != 1) || first >= last || last > chunk_count + 1) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the stsc box's runs don't rise from chunk 1 through the {} chunks",
                                    chunk_count),
                    });
                }
                if (description != 1) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format("samples use sample description {}, rei reads the first only",
                                    description),
                    });
                }

                for (auto chunk = first - 1; chunk < last - 1; chunk++) {
                    found.push_back({
                        .offset = width == 8 ? detail::big_endian<std::uint64_t>(*starts, chunk * 8)
                                             : detail::big_endian<std::uint32_t>(*starts, chunk * 4),
                        .count = per_chunk,
                    });
                }
            }

            return found;
        }

        auto index(std::span<const box> stbl, std::string_view kind, std::size_t room,
                   std::uint64_t file_size) -> std::expected<table_index, rei::error> {
            const auto stsz = std::ranges::find(stbl, "stsz", &box::type);
            const auto stz2 = std::ranges::find(stbl, "stz2", &box::type);
            const auto sizes = stsz != stbl.end() ? stsz : stz2;
            if (sizes == stbl.end()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    "the stbl box has neither an stsz nor an stz2 box",
                });
            }
            if (auto checked = fields(*sizes, 12); !checked) {
                return std::unexpected(checked.error());
            }

            const auto count = std::size_t{detail::big_endian<std::uint32_t>(sizes->data, 8)};
            if (count > room) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the {} track has {} samples, more than the {} rei indexes{}", kind, count,
                                room,
                                room < sample_limit(file_size) ? " beside the file's other tracks" : ""),
                });
            }

            const auto constant = detail::big_endian<std::uint32_t>(sizes->data, 4);
            auto bits = std::to_integer<std::size_t>(sizes->data[7]);
            if (sizes != stz2) {
                bits = constant == 0 ? 32 : 0;
            }

            const auto table = sizes->data.subspan(12);
            if (sizes == stz2 && bits != 4 && bits != 8 && bits != 16) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the stz2 box has {}-bit sizes, not 4, 8 or 16", bits),
                });
            }
            if (((count * bits) + 7) / 8 > table.size()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} box lists {} sizes, more than its {} bytes hold", sizes->type, count,
                                sizes->data.size()),
                });
            }
            if (bits == 0 && count > file_size / std::max(constant, std::uint32_t{1})) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format(
                        "the stsz box lists {} samples of {} bytes, more than the file's {} bytes hold",
                        count, constant, file_size),
                });
            }

            auto samples = std::vector<sample>(count);
            for (auto i = 0uz; i < count; i++) {
                switch (bits) {
                case 0:
                    samples[i].size = constant;
                    break;
                case 4:
                    samples[i].size =
                        (std::to_integer<std::uint32_t>(table[i / 2]) >> (i % 2 == 0 ? 4 : 0)) & 0x0f;
                    break;
                case 8:
                    samples[i].size = std::to_integer<std::uint32_t>(table[i]);
                    break;
                case 16:
                    samples[i].size = detail::big_endian<std::uint16_t>(table, i * 2);
                    break;
                default:
                    samples[i].size = detail::big_endian<std::uint32_t>(table, i * 4);
                    break;
                }
            }

            const auto stts =
                child(stbl, "stts", "stbl")
                    .and_then([](const box& found) -> std::expected<std::span<const std::byte>, rei::error> {
                        return entries(found, 4, 8);
                    });
            if (!stts) {
                return std::unexpected(stts.error());
            }

            auto next = 0uz;
            auto clock = media::ticks{};
            for (auto run = 0uz; run < stts->size() / 8; run++) {
                const auto length = std::size_t{detail::big_endian<std::uint32_t>(*stts, run * 8)};
                const auto delta = detail::big_endian<std::uint32_t>(*stts, (run * 8) + 4);
                if (length > count - next) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the stts box times more than the {} samples", count),
                    });
                }

                for (auto i = 0uz; i < length; i++) {
                    samples[next].decode_time = clock;
                    samples[next].time = clock;
                    samples[next].duration = delta;
                    clock += delta;
                    next++;
                }
            }
            if (next != count) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the stts box times {} of the {} samples", next, count),
                });
            }

            auto behind = media::ticks{};
            if (const auto ctts = std::ranges::find(stbl, "ctts", &box::type); ctts != stbl.end()) {
                const auto offsets = entries(*ctts, 4, 8);
                if (!offsets) {
                    return std::unexpected(offsets.error());
                }

                next = 0;
                for (auto run = 0uz; run < offsets->size() / 8; run++) {
                    const auto length = std::size_t{detail::big_endian<std::uint32_t>(*offsets, run * 8)};
                    const auto offset =
                        static_cast<std::int32_t>(detail::big_endian<std::uint32_t>(*offsets, (run * 8) + 4));
                    if (length > count - next) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("the ctts box offsets more than the {} samples", count),
                        });
                    }

                    behind = std::max(behind, -media::ticks{offset});
                    for (auto i = 0uz; i < length; i++) {
                        samples[next].time += offset;
                        next++;
                    }
                }
                if (next != count) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the ctts box offsets {} of the {} samples", next, count),
                    });
                }
            }

            const auto chunks = chunk_table(stbl, sample_limit(file_size));
            if (!chunks) {
                return std::unexpected(chunks.error());
            }

            next = 0;
            for (const auto& chunk : *chunks) {
                auto offset = chunk.offset;
                for (auto i = std::uint64_t{}; i < chunk.count; i++) {
                    if (next == count) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("the chunks hold more than the {} samples", count),
                        });
                    }
                    if (samples[next].size > std::numeric_limits<std::uint64_t>::max() - offset) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("sample {} ends past 2^64 bytes", next + 1),
                        });
                    }

                    samples[next].offset = offset;
                    offset += samples[next].size;
                    next++;
                }
            }
            if (next != count) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the chunks hold {} of the {} samples", next, count),
                });
            }

            const auto stss = std::ranges::find(stbl, "stss", &box::type);
            if (stss == stbl.end()) {
                for (auto& item : samples) {
                    item.key = true;
                }
            } else {
                const auto keys = entries(*stss, 4, 4);
                if (!keys) {
                    return std::unexpected(keys.error());
                }

                for (auto i = 0uz; i < keys->size() / 4; i++) {
                    const auto number = std::size_t{detail::big_endian<std::uint32_t>(*keys, i * 4)};
                    if (number == 0 || number > count) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("the stss box names sample {} of {}", number, count),
                        });
                    }

                    samples[number - 1].key = true;
                }
            }

            return table_index{.samples = std::move(samples), .behind = behind};
        }

        auto pcm_index(std::span<const box> stbl, const listed_track& listed, std::size_t room,
                       std::uint64_t file_size) -> std::expected<std::vector<pcm_chunk>, rei::error> {
            const auto sizes = std::ranges::find_if(
                stbl, [](const box& item) -> bool { return item.type == "stsz" || item.type == "stz2"; });
            if (sizes == stbl.end()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    "the stbl box has neither an stsz nor an stz2 box",
                });
            }
            if (auto checked = fields(*sizes, 12); !checked) {
                return std::unexpected(checked.error());
            }

            const auto stts =
                child(stbl, "stts", "stbl")
                    .and_then([](const box& found) -> std::expected<std::span<const std::byte>, rei::error> {
                        return entries(found, 4, 8);
                    });
            if (!stts) {
                return std::unexpected(stts.error());
            }

            const auto count = std::uint64_t{detail::big_endian<std::uint32_t>(sizes->data, 8)};
            auto timed = std::uint64_t{};
            auto delta = std::optional<std::uint64_t>{};
            for (auto run = 0uz; run < stts->size() / 8; run++) {
                const auto length = detail::big_endian<std::uint32_t>(*stts, run * 8);
                const auto each = std::uint64_t{detail::big_endian<std::uint32_t>(*stts, (run * 8) + 4)};
                if (length == 0) {
                    continue;
                }
                if ((delta && *delta != each) || each == 0 || each % listed.ticks_per_frame != 0) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format(
                            "the PCM track's samples last {} ticks, not a whole number of frames of {} "
                            "ticks alike",
                            each, listed.ticks_per_frame),
                    });
                }

                delta = each;
                timed += length;
            }
            if (count != 0 && timed != count) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the stts box times {} of the {} samples", timed, count),
                });
            }

            const auto chunks = chunk_table(stbl, room);
            if (!chunks) {
                return std::unexpected(chunks.error());
            }

            const auto frames_per_sample = delta.value_or(listed.ticks_per_frame) / listed.ticks_per_frame;
            if (count > 0 && frames_per_sample > static_cast<std::uint64_t>(farthest / 4) / count) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the PCM track's {} samples of {} frames reach past the {} frames rei reads",
                                count, frames_per_sample, farthest / 4),
                });
            }

            auto found = std::vector<pcm_chunk>{};
            auto taken = std::uint64_t{};
            for (const auto& chunk : *chunks) {
                if (chunk.count > count - taken) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the chunks hold more than the {} samples", count),
                    });
                }
                if (chunk.count * frames_per_sample > file_size / listed.frame_bytes) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format(
                            "the PCM chunk at offset {} holds {} frames of {} bytes, more than the file's "
                            "{} bytes",
                            chunk.offset, chunk.count * frames_per_sample, listed.frame_bytes, file_size),
                    });
                }
                if (chunk.count != 0) {
                    found.push_back({
                        .offset = chunk.offset,
                        .time = static_cast<media::ticks>(taken * frames_per_sample),
                        .frames = chunk.count * frames_per_sample,
                    });
                }

                taken += chunk.count;
            }
            if (taken != count) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the chunks hold {} of the {} samples", taken, count),
                });
            }

            return found;
        }

        auto read_descriptor(std::span<const std::byte> bytes) -> std::expected<descriptor, rei::error> {
            if (bytes.size() < 2) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    "the esds box ends inside a descriptor's header",
                });
            }

            auto length = std::size_t{};
            auto position = 1uz;
            for (auto more = true; more; position++) {
                if (position == bytes.size() || position > 4) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        "the esds box has a descriptor whose length runs past four bytes or its box",
                    });
                }

                const auto part = std::to_integer<std::size_t>(bytes[position]);
                length = (length << 7) | (part & 0x7f);
                more = (part & 0x80) != 0;
            }
            if (length > bytes.size() - position) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the esds box has a descriptor of tag {} that says it is {} bytes, more than "
                                "the {} left",
                                std::to_integer<std::uint32_t>(bytes[0]), length, bytes.size() - position),
                });
            }

            return descriptor{
                .tag = std::to_integer<std::uint8_t>(bytes[0]),
                .payload = bytes.subspan(position, length),
                .rest = bytes.subspan(position + length),
            };
        }

        auto find_descriptor(std::span<const std::byte> bytes, std::uint8_t tag)
            -> std::expected<std::optional<std::span<const std::byte>>, rei::error> {
            while (!bytes.empty()) {
                const auto read = read_descriptor(bytes);
                if (!read) {
                    return std::unexpected(read.error());
                }
                if (read->tag == tag) {
                    return read->payload;
                }

                bytes = read->rest;
            }

            return std::nullopt;
        }

        auto read_esds(const box& esds) -> std::expected<decoder_config, rei::error> {
            if (auto checked = fields(esds, 4); !checked) {
                return std::unexpected(checked.error());
            }

            const auto outer = read_descriptor(esds.data.subspan(4));
            if (!outer) {
                return std::unexpected(outer.error());
            }

            auto config = std::optional<std::span<const std::byte>>{};
            if (outer->tag == 4) {
                config = outer->payload;
            } else if (outer->tag == 3) {
                const auto stream = outer->payload;
                const auto flags = stream.size() >= 3 ? std::to_integer<std::uint32_t>(stream[2]) : 0;
                auto skip = 3uz + ((flags & 0x80) != 0 ? 2 : 0);
                if ((flags & 0x40) != 0) {
                    skip += 1 + (skip < stream.size() ? std::to_integer<std::size_t>(stream[skip]) : 0);
                }

                skip += (flags & 0x20) != 0 ? 2 : 0;
                if (skip > stream.size()) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        "the esds box's ES_Descriptor ends inside its fields",
                    });
                }

                const auto found = find_descriptor(stream.subspan(skip), 4);
                if (!found) {
                    return std::unexpected(found.error());
                }

                config = *found;
            }
            if (!config) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    "the esds box has no DecoderConfigDescriptor",
                });
            }
            if (config->size() < 13) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    "the esds box's DecoderConfigDescriptor ends inside its fields",
                });
            }

            const auto specific = find_descriptor(config->subspan(13), 5);
            if (!specific) {
                return std::unexpected(specific.error());
            }

            return decoder_config{
                .object = std::to_integer<std::uint8_t>((*config)[0]),
                .specific = *specific,
            };
        }

        auto ac3_layout(std::uint32_t mode, bool low_frequency) noexcept -> media::channel_layout {
            const auto speakers = ac3_speakers[mode & 7] | (low_frequency ? 0x8U : 0U);
            return {.count = static_cast<std::uint32_t>(std::popcount(speakers)), .speakers = speakers};
        }

        auto ac3_record(std::span<const std::byte> frame) -> std::optional<std::vector<std::byte>> {
            if (frame.size() < 8 || frame[0] != std::byte{0x0b} || frame[1] != std::byte{0x77}) {
                return std::nullopt;
            }

            auto bits = detail::bit_reader{frame.subspan(4)};
            const auto rate = bits.bits(2);
            const auto size = bits.bits(6);
            const auto version = bits.bits(5);
            const auto service = bits.bits(3);
            const auto mode = bits.bits(3);
            if ((mode & 1) != 0 && mode != 1) {
                bits.bits(2);
            }
            if ((mode & 4) != 0) {
                bits.bits(2);
            }
            if (mode == 2) {
                bits.bits(2);
            }

            const auto low_frequency = bits.bits(1);
            if (rate == 3 || version > 8 || size > 37) {
                return std::nullopt;
            }

            const auto packed = (rate << 22) | (version << 17) | (service << 14) | (mode << 11) |
                                (low_frequency << 10) | ((size >> 1) << 5);
            auto record = std::vector<std::byte>{};
            detail::append_big_endian(record, packed, 3);
            return record;
        }

        auto ac3_sound(const media::audio_stream& stream)
            -> std::pair<std::optional<std::uint32_t>, std::optional<media::channel_layout>> {
            const auto& config = stream.config;
            if (stream.codec == "ac3" && config.size() >= 3) {
                const auto packed = (std::uint32_t{detail::big_endian<std::uint16_t>(config, 0)} << 8) |
                                    std::to_integer<std::uint32_t>(config[2]);
                const auto code = packed >> 22;
                return {
                    code < ac3_rates.size() ? std::optional{ac3_rates[code]} : std::nullopt,
                    ac3_layout((packed >> 11) & 7, ((packed >> 10) & 1) != 0),
                };
            }
            if (stream.codec == "eac3" && config.size() >= 5) {
                const auto independent = std::to_integer<std::uint32_t>(config[1]) & 7;
                const auto code = std::to_integer<std::uint32_t>(config[2]) >> 6;
                const auto mode = (std::to_integer<std::uint32_t>(config[3]) >> 1) & 7;
                const auto low_frequency = (config[3] & std::byte{1}) != std::byte{};
                const auto dependent = (std::to_integer<std::uint32_t>(config[4]) >> 1) & 0xf;
                return {
                    code < ac3_rates.size() ? std::optional{ac3_rates[code]} : std::nullopt,
                    independent == 0 && dependent == 0 ? std::optional{ac3_layout(mode, low_frequency)}
                                                       : std::nullopt,
                };
            }

            return {std::nullopt, std::nullopt};
        }

        auto read_chnl(const box& chnl, std::uint32_t channels) -> std::optional<media::channel_layout> {
            const auto& data = chnl.data;
            if (data.size() < 6 || data[0] != std::byte{} || (data[4] & std::byte{1}) == std::byte{}) {
                return std::nullopt;
            }

            const auto unnamed = media::channel_layout{.count = channels, .speakers = 0};
            const auto defined = std::to_integer<std::uint32_t>(data[5]);
            if (defined != 0) {
                const auto omitted = data.size() >= 14 ? detail::big_endian<std::uint64_t>(data, 6) : 0;
                auto layout = std::optional<media::channel_layout>{};
                switch (defined) {
                case 1:
                    layout = media::mono;
                    break;
                case 2:
                    layout = media::stereo;
                    break;
                case 9:
                    layout = media::channel_layout{.count = 3, .speakers = 0x103};
                    break;
                case 10:
                    layout = media::channel_layout{.count = 4, .speakers = 0x603};
                    break;
                default:
                    break;
                }

                return layout && omitted == 0 && layout->count == channels ? *layout : unnamed;
            }
            if (data.size() < 6 + std::size_t{channels}) {
                return unnamed;
            }

            auto speakers = std::uint32_t{};
            for (auto i = 0uz; i < channels; i++) {
                const auto code = std::to_integer<std::size_t>(data[6 + i]);
                if (code >= speaker_positions.size() || speaker_positions[code] <= speakers) {
                    return unnamed;
                }

                speakers |= speaker_positions[code];
            }

            return media::channel_layout{.count = channels, .speakers = speakers};
        }

        auto pcm_format(const box& entry, std::uint32_t bits, std::uint32_t channels,
                        std::optional<std::uint32_t> flags, std::span<const box> inner)
            -> std::expected<std::pair<std::string_view, std::uint32_t>, rei::error> {
            const auto type = std::string_view{entry.type};
            const auto little = std::ranges::any_of(inner, [](const box& item) -> bool {
                return item.type == "enda" && item.data.size() >= 2 &&
                       detail::big_endian<std::uint16_t>(item.data, 0) != 0;
            });

            auto floating = false;
            auto big = !little;
            auto sign = true;
            if (type == "raw ") {
                bits = 8;
                sign = false;
            } else if (type == "NONE") {
                sign = bits != 8;
                big = true;
            } else if (type == "twos") {
                big = true;
            } else if (type == "sowt") {
                big = false;
            } else if (type == "in24" || type == "in32") {
                bits = type == "in24" ? 24 : 32;
            } else if (type == "fl32" || type == "fl64") {
                bits = type == "fl32" ? 32 : 64;
                floating = true;
            } else if (type == "lpcm") {
                if (!flags) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        "the lpcm sample entry isn't version 2 of QuickTime's sound description",
                    });
                }

                const auto format = *flags;
                if ((format & 0x20) != 0) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        "the lpcm sample entry keeps its channels apart, rei reads interleaved PCM only",
                    });
                }

                const auto packet_bytes = detail::big_endian<std::uint32_t>(entry.data, 56);
                const auto packet_frames = detail::big_endian<std::uint32_t>(entry.data, 60);
                if (packet_frames != 1 || bits % 8 != 0 || packet_bytes != channels * (bits / 8)) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format(
                            "the lpcm sample entry packs {} frames of {}-bit samples in {} bytes, rei "
                            "reads whole bytes a sample, one frame a packet",
                            packet_frames, bits, packet_bytes),
                    });
                }

                floating = (format & 1) != 0;
                big = (format & 2) != 0;
                sign = floating || (format & 4) != 0;
            } else if (type == "ipcm" || type == "fpcm") {
                const auto config = child(inner, "pcmC", entry.type);
                if (!config) {
                    return std::unexpected(config.error());
                }
                if (auto checked = fields(*config, 6); !checked) {
                    return std::unexpected(checked.error());
                }

                bits = std::to_integer<std::uint32_t>(config->data[5]);
                big = (config->data[4] & std::byte{1}) == std::byte{};
                floating = type == "fpcm";
            }

            const auto codec = bits % 8 == 0 ? detail::pcm_codec(bits, floating, big, sign) : std::nullopt;
            if (!codec) {
                auto kind = std::string_view{sign ? "signed" : "unsigned"};
                if (floating) {
                    kind = "floating-point";
                }

                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("the {} sample entry holds {} {}-bit samples, which rei doesn't read",
                                entry.type, kind, bits),
                });
            }

            return std::pair{*codec, bits};
        }

        auto describe_sound(const box& entry, bool iso, std::uint32_t timescale)
            -> std::expected<sound_entry, rei::error> {
            if (auto checked = fields(entry, 28); !checked) {
                return std::unexpected(checked.error());
            }

            const auto version = detail::big_endian<std::uint16_t>(entry.data, 8);
            auto channels = std::uint32_t{detail::big_endian<std::uint16_t>(entry.data, 16)};
            auto bits = std::uint32_t{detail::big_endian<std::uint16_t>(entry.data, 18)};
            auto rate = static_cast<double>(detail::big_endian<std::uint32_t>(entry.data, 24) >> 16);
            auto flags = std::optional<std::uint32_t>{};
            auto skip = 28uz;
            if (!iso && version == 1) {
                skip = 44;
            } else if (!iso && version == 2) {
                if (auto checked = fields(entry, 64); !checked) {
                    return std::unexpected(checked.error());
                }

                rate = std::bit_cast<double>(detail::big_endian<std::uint64_t>(entry.data, 32));
                channels = detail::big_endian<std::uint32_t>(entry.data, 40);
                bits = detail::big_endian<std::uint32_t>(entry.data, 48);
                flags = detail::big_endian<std::uint32_t>(entry.data, 52);
                skip = 64;
            } else if (!iso && version > 2) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "the {} sample entry is version {} of QuickTime's sound description, rei reads 0 "
                        "to 2",
                        entry.type, version),
                });
            }

            const auto outer = children(entry, skip);
            if (!outer) {
                return std::unexpected(outer.error());
            }

            auto inner = *outer;
            if (const auto wave = std::ranges::find(*outer, "wave", &box::type); wave != outer->end()) {
                const auto wrapped = children(*wave, 0);
                if (!wrapped) {
                    return std::unexpected(wrapped.error());
                }

                inner.append_range(*wrapped);
            }
            if (const auto srat = std::ranges::find(inner, "srat", &box::type); iso && srat != inner.end()) {
                if (auto checked = fields(*srat, 8); !checked) {
                    return std::unexpected(checked.error());
                }

                rate = detail::big_endian<std::uint32_t>(srat->data, 4);
            }

            const auto type = std::string_view{entry.type};
            auto found = sound_entry{.stream = {}, .frame_bytes = 0, .needs = first_packet::none};
            auto& stream = found.stream;
            stream.codec = entry.type;
            auto layout = std::optional<media::channel_layout>{};
            if (type == "mp4a") {
                const auto config = child(inner, "esds", entry.type).and_then(read_esds);
                if (!config) {
                    return std::unexpected(config.error());
                }

                const auto object = config->object;
                const auto& specific = config->specific;
                if (object == 0x40 || (object >= 0x66 && object <= 0x68)) {
                    stream.codec = "aac";
                    if (!specific) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            "the esds box of the AAC track has no AudioSpecificConfig",
                        });
                    }

                    const auto aac = detail::read_aac_config(*specific);
                    if (!aac) {
                        return std::unexpected(aac.error());
                    }

                    stream.config = *specific | std::ranges::to<std::vector>();
                    rate = aac->extended_rate.value_or(aac->rate);
                    layout = detail::aac_layout(aac->channels);
                    if (aac->channels == 0) {
                        layout = detail::aac_program_layout(*specific);
                    }
                    if (aac->object_type == 29 && aac->channels == 1) {
                        layout = media::stereo;
                    }
                } else if (object == 0x69 || object == 0x6b) {
                    stream.codec = "mp3";
                    found.needs = first_packet::mpeg_layer;
                } else if (object == 0xa5 || object == 0xa6) {
                    stream.codec = object == 0xa5 ? "ac3" : "eac3";
                    if (specific) {
                        stream.config = *specific | std::ranges::to<std::vector>();
                    } else if (object == 0xa5) {
                        found.needs = first_packet::ac3_record;
                    } else {
                        return std::unexpected(rei::error{
                            media::error_code::not_supported,
                            "the esds box of the E-AC-3 track has no dec3 record to tell its streams",
                        });
                    }
                } else if (object == 0xad) {
                    stream.codec = "opus";
                    if (!specific) {
                        return std::unexpected(rei::error{
                            media::error_code::not_supported,
                            "the esds box of the Opus track has no OpusHead record",
                        });
                    }

                    const auto head = detail::read_opus_head(*specific);
                    if (!head) {
                        return std::unexpected(head.error());
                    }

                    stream.config = *specific | std::ranges::to<std::vector>();
                    rate = opus_rate;
                    layout = detail::opus_layout(*head);
                } else if (object == 0xdd) {
                    stream.codec = "vorbis";
                    if (!specific) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            "the esds box of the Vorbis track has no headers",
                        });
                    }

                    stream.config = *specific | std::ranges::to<std::vector>();
                } else {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format(
                            "the mp4a sample entry holds object type 0x{:02x}, which rei doesn't read",
                            object),
                    });
                }
            } else if (type == ".mp3") {
                stream.codec = "mp3";
                found.needs = first_packet::mpeg_layer;
            } else if (type == "Opus") {
                stream.codec = "opus";
                const auto dops = child(inner, "dOps", entry.type);
                if (!dops) {
                    return std::unexpected(dops.error());
                }
                if (auto checked = fields(*dops, 11); !checked) {
                    return std::unexpected(checked.error());
                }
                if (dops->data[0] != std::byte{}) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format("the dOps box is version {}, rei reads version 0",
                                    std::to_integer<std::uint32_t>(dops->data[0])),
                    });
                }

                const auto bytes = std::as_bytes(std::span{std::string_view{"OpusHead"}});
                stream.config.append_range(bytes);
                stream.config.push_back(std::byte{1});
                stream.config.push_back(dops->data[1]);
                for (const auto [offset, width] :
                     std::to_array<std::pair<std::size_t, std::size_t>>({{2, 2}, {4, 4}, {8, 2}})) {
                    for (auto i = width; i > 0; i--) {
                        stream.config.push_back(dops->data[offset + i - 1]);
                    }
                }
                stream.config.append_range(dops->data.subspan(10));

                const auto head = detail::read_opus_head(stream.config);
                if (!head) {
                    return std::unexpected(head.error());
                }

                rate = opus_rate;
                layout = detail::opus_layout(*head);
            } else if (type == "fLaC") {
                stream.codec = "flac";
                const auto dfla = child(inner, "dfLa", entry.type);
                if (!dfla) {
                    return std::unexpected(dfla.error());
                }
                if (dfla->data.size() < 42 || (std::to_integer<std::uint32_t>(dfla->data[4]) & 0x7f) != 0 ||
                    (detail::big_endian<std::uint32_t>(dfla->data, 4) & 0xffffff) < 34) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        "the dfLa box doesn't begin with a whole STREAMINFO block",
                    });
                }

                stream.config = dfla->data.subspan(8, 34) | std::ranges::to<std::vector>();
                const auto info = detail::read_flac_info(stream.config);
                if (!info) {
                    return std::unexpected(info.error());
                }

                rate = info->rate;
                channels = info->channels;
                stream.depth = info->depth;
            } else if (type == "ac-3" || type == "ec-3") {
                const auto enhanced = type == "ec-3";
                stream.codec = enhanced ? "eac3" : "ac3";
                const auto record = child(inner, enhanced ? "dec3" : "dac3", entry.type);
                if (!record) {
                    return std::unexpected(record.error());
                }
                if (auto checked = fields(*record, enhanced ? 5 : 3); !checked) {
                    return std::unexpected(checked.error());
                }

                stream.config = record->data | std::ranges::to<std::vector>();
            } else if (type == "alac") {
                stream.codec = "alac";
                const auto cookie = child(inner, "alac", entry.type);
                if (!cookie) {
                    return std::unexpected(cookie.error());
                }

                auto config = cookie->data;
                if (config.size() >= 28 && detail::big_endian<std::uint32_t>(config, 0) == 0) {
                    config = config.subspan(4);
                }
                if (config.size() < 24) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the alac box holds {} bytes, too few for an ALACSpecificConfig",
                                    config.size()),
                    });
                }

                stream.config = config | std::ranges::to<std::vector>();
                stream.depth = std::to_integer<std::uint8_t>(config[5]);
                channels = std::to_integer<std::uint32_t>(config[9]);
                rate = detail::big_endian<std::uint32_t>(config, 20);
                if (channels > 0) {
                    layout = detail::alac_layout(channels);
                }
            } else if (std::ranges::contains(pcm_entries, type)) {
                const auto format = pcm_format(entry, bits, channels, flags, inner);
                if (!format) {
                    return std::unexpected(format.error());
                }

                stream.codec = format->first;
                stream.depth = static_cast<std::uint8_t>(format->second);
                found.frame_bytes = std::uint64_t{channels} * (format->second / 8);
                if (const auto chnl = std::ranges::find(inner, "chnl", &box::type); chnl != inner.end()) {
                    layout = read_chnl(*chnl, channels);
                }
            } else {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("the sound track's sample entry is {}, which rei doesn't read", entry.type),
                });
            }

            if (const auto [given, named] = ac3_sound(stream); given || named) {
                rate = given.value_or(rate);
                layout = named ? named : layout;
            }
            if (rate == 0) {
                rate = timescale;
            }
            if (!(rate >= 1) || rate > static_cast<double>(std::numeric_limits<std::uint32_t>::max()) ||
                rate != static_cast<double>(static_cast<std::uint32_t>(rate))) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} sample entry gives a sample rate of {}", entry.type, rate),
                });
            }
            if (channels == 0 && !layout) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} sample entry has no channels", entry.type),
                });
            }
            if (std::ranges::contains(pcm_entries, type) &&
                (found.frame_bytes == 0 || found.frame_bytes > largest_frame)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("the {} sample entry has frames of {} bytes, rei reads 1 to {}", entry.type,
                                found.frame_bytes, largest_frame),
                });
            }

            stream.sound = {
                .rate = static_cast<std::uint32_t>(rate),
                .channels = layout.value_or(detail::named_layout(channels)),
            };
            stream.time_base = {.numerator = 1, .denominator = stream.sound.rate};
            return found;
        }

        auto handler_name(const box& hdlr) -> std::string {
            if (hdlr.data.size() <= 24) {
                return {};
            }

            auto name = hdlr.data.subspan(24);
            if (detail::printable(hdlr.data.subspan(4, 4)) == "mhlr") {
                name = name.subspan(1, std::min(std::to_integer<std::size_t>(name[0]), name.size() - 1));
            }

            auto text =
                std::ranges::subrange(name.begin(), std::ranges::find(name, std::byte{})) |
                std::views::transform([](std::byte value) -> char { return static_cast<char>(value); }) |
                std::ranges::to<std::string>();
            return std::ranges::contains(names_of_programs, text) ? std::string{} : std::move(text);
        }

        auto language_of(std::span<const box> mdia, const box& mdhd) -> std::optional<std::string> {
            auto language = std::string{};
            if (const auto elng = std::ranges::find(mdia, "elng", &box::type); elng != mdia.end()) {
                const auto text = elng->data.subspan(std::min(elng->data.size(), 4uz));
                language =
                    std::ranges::subrange(text.begin(), std::ranges::find(text, std::byte{})) |
                    std::views::transform([](std::byte value) -> char { return static_cast<char>(value); }) |
                    std::ranges::to<std::string>();
            } else {
                const auto language_at = !mdhd.data.empty() && mdhd.data[0] == std::byte{1} ? 32uz : 20uz;
                const auto packed =
                    mdhd.data.size() >= language_at + 2
                        ? std::uint32_t{detail::big_endian<std::uint16_t>(mdhd.data, language_at)} & 0x7fff
                        : unspecified_language;
                if (packed < macintosh_languages || packed == unspecified_language) {
                    return std::nullopt;
                }

                for (const auto shift : {10U, 5U, 0U}) {
                    const auto letter = ((packed >> shift) & 0x1f) + 0x60;
                    if (letter < 'a' || letter > 'z') {
                        return std::nullopt;
                    }

                    language.push_back(static_cast<char>(letter));
                }
            }
            if (language.empty() || language == "und") {
                return std::nullopt;
            }

            return language;
        }

        auto fill_track(listed_track& listed, media::track_info& info, std::span<const box> trak,
                        std::span<const box> mdia, std::span<const trex_entry> extends, bool fragmented,
                        std::uint32_t movie_scale, std::uint64_t file_size, std::size_t room)
            -> std::expected<void, rei::error> {
            const auto inside = [](const box& found) -> std::expected<std::vector<box>, rei::error> {
                return children(found, 0);
            };

            const auto tkhd = child(trak, "tkhd", "trak");
            if (!tkhd) {
                return std::unexpected(tkhd.error());
            }

            const auto track_wide = !tkhd->data.empty() && tkhd->data[0] == std::byte{1};
            if (auto checked = fields(*tkhd, track_wide ? 24 : 16); !checked) {
                return std::unexpected(checked.error());
            }

            info.preferred = (detail::big_endian<std::uint32_t>(tkhd->data, 0) & 1) != 0;
            listed.track_id = detail::big_endian<std::uint32_t>(tkhd->data, track_wide ? 20 : 12);

            const auto stbl =
                child(mdia, "minf", "mdia")
                    .and_then(inside)
                    .and_then([](const std::vector<box>& minf) -> std::expected<box, rei::error> {
                        return child(minf, "stbl", "minf");
                    })
                    .and_then(inside);
            if (!stbl) {
                return std::unexpected(stbl.error());
            }

            const auto stsd = child(*stbl, "stsd", "stbl");
            if (!stsd) {
                return std::unexpected(stsd.error());
            }

            const auto descriptions = children(*stsd, 8);
            if (!descriptions) {
                return std::unexpected(descriptions.error());
            }
            if (descriptions->empty()) {
                return std::unexpected(
                    rei::error{media::error_code::invalid_data, "the stsd box describes no samples"});
            }

            const auto& entry = descriptions->front();
            const auto sound = std::holds_alternative<media::audio_stream>(info.stream);
            const auto kind = std::ranges::find(sample_entries, entry.type, &sample_entry::type);
            if (sound) {
                std::get<media::audio_stream>(info.stream).codec = entry.type;
            } else {
                std::get<media::video_stream>(info.stream).codec =
                    kind != sample_entries.end() ? std::string{kind->codec} : entry.type;
                if (kind == sample_entries.end()) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format("the video track's sample entry is {}, which rei doesn't read",
                                    entry.type),
                    });
                }
            }

            const auto mdhd = child(mdia, "mdhd", "mdia");
            if (!mdhd) {
                return std::unexpected(mdhd.error());
            }

            const auto media_wide = !mdhd->data.empty() && mdhd->data[0] == std::byte{1};
            if (auto checked = fields(*mdhd, media_wide ? 24 : 16); !checked) {
                return std::unexpected(checked.error());
            }

            const auto media_scale = detail::big_endian<std::uint32_t>(mdhd->data, media_wide ? 20 : 12);
            info.language = language_of(mdia, *mdhd);
            if (media_scale == 0) {
                return std::unexpected(
                    rei::error{media::error_code::invalid_data, "the mdhd box has a timescale of 0"});
            }

            listed.timescale = media_scale;
            if (sound) {
                auto& stream = std::get<media::audio_stream>(info.stream);
                auto described = describe_sound(entry, stsd->data[0] != std::byte{}, media_scale);
                if (!described) {
                    return std::unexpected(described.error());
                }

                stream = std::move(described->stream);
                listed.frame_bytes = described->frame_bytes;
                listed.needs = described->needs;
                const auto rate = stream.sound.rate;
                if (listed.frame_bytes != 0 && media_scale % rate != 0) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format("the PCM track's timescale of {} isn't a whole number of its {} Hz",
                                    media_scale, rate),
                    });
                }

                const auto timing = sound_timeline(trak, movie_scale, media_scale, rate);
                if (!timing) {
                    return std::unexpected(timing.error());
                }

                listed.edit = *timing;
                listed.ticks_per_frame = media_scale / rate;
                listed.rounding = listed.frame_bytes != 0 || media_scale == rate
                                      ? 0
                                      : std::max<media::ticks>(1, (rate + media_scale - 1) / media_scale);
            } else {
                const auto orientation = orientation_of(*tkhd);
                if (!orientation) {
                    return std::unexpected(orientation.error());
                }

                auto video = describe(entry, *kind);
                if (!video) {
                    return std::unexpected(video.error());
                }

                const auto shift = edit_of(trak, movie_scale, media_scale);
                if (!shift) {
                    return std::unexpected(shift.error());
                }

                video->orientation = *orientation;
                video->time_base = {.numerator = 1, .denominator = media_scale};
                info.stream = std::move(*video);
                listed.shift = *shift;
            }

            if (listed.frame_bytes != 0) {
                auto chunks = pcm_index(*stbl, listed, room, file_size);
                if (!chunks) {
                    return std::unexpected(chunks.error());
                }

                listed.chunks = *std::move(chunks);
                listed.clock =
                    listed.chunks.empty()
                        ? 0
                        : static_cast<media::ticks>((static_cast<std::uint64_t>(listed.chunks.back().time) +
                                                     listed.chunks.back().frames) *
                                                    listed.ticks_per_frame);
            } else {
                auto table = index(*stbl, sound ? "sound" : "video", room, file_size);
                if (!table) {
                    return std::unexpected(table.error());
                }

                listed.samples = std::move(table->samples);
                listed.behind = table->behind;
                listed.clock = listed.samples.empty()
                                   ? 0
                                   : listed.samples.back().decode_time + listed.samples.back().duration;
            }

            if (fragmented) {
                const auto found = std::ranges::find(extends, listed.track_id, &trex_entry::track_id);
                if (found == extends.end()) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the mvex box has no trex box for track {}", listed.track_id),
                    });
                }
                if (found->description != 1) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format("samples use sample description {}, rei reads the first only",
                                    found->description),
                    });
                }

                listed.fragments = found->defaults;
            }

            return {};
        }

        auto add_chunk(std::vector<pcm_chunk>& chunks, const pcm_chunk& chunk, std::uint64_t frame_bytes)
            -> void {
            if (!chunks.empty()) {
                auto& last = chunks.back();
                if (last.offset + (last.frames * frame_bytes) == chunk.offset &&
                    last.time + static_cast<media::ticks>(last.frames) == chunk.time) {
                    last.frames += chunk.frames;
                    return;
                }
            }

            chunks.push_back(chunk);
        }

        auto advance(std::optional<std::uint64_t> position, std::uint64_t bytes, std::uint64_t size)
            -> std::optional<std::uint64_t> {
            if (!position || *position > size || bytes > size - *position) {
                return std::nullopt;
            }

            return *position + bytes;
        }

        auto read_traf(std::span<const box> inner, const box& tfhd,
                       const std::optional<track_defaults>& defaults, std::span<const listed_track> listed,
                       const traf_place& place, track_clock& clock, traf_part& part)
            -> std::expected<std::optional<std::uint64_t>, rei::error> {
            const auto flags = detail::big_endian<std::uint32_t>(tfhd.data, 0) & 0xffffff;
            const auto track_id = detail::big_endian<std::uint32_t>(tfhd.data, 4);
            const auto given = (flags & tfhd_base_offset) != 0 ? 8uz : 0uz;
            const auto words =
                std::popcount(flags & (tfhd_description | tfhd_duration | tfhd_size | tfhd_flags));
            if (auto checked = fields(tfhd, 8 + given + (4 * static_cast<std::size_t>(words))); !checked) {
                return std::unexpected(checked.error());
            }

            const auto ours = part.track < listed.size();
            const auto frame_bytes = ours ? listed[part.track].frame_bytes : 0;
            const auto ticks_per_frame =
                ours ? std::max<std::uint64_t>(listed[part.track].ticks_per_frame, 1) : 1;
            const auto pcm = frame_bytes != 0;

            auto reading = 8uz;
            const auto field = [&](std::uint32_t flag, std::size_t width) -> std::optional<std::uint64_t> {
                if ((flags & flag) == 0) {
                    return std::nullopt;
                }

                const auto value = width == 8 ? detail::big_endian<std::uint64_t>(tfhd.data, reading)
                                              : detail::big_endian<std::uint32_t>(tfhd.data, reading);
                reading += width;
                return value;
            };
            const auto base_offset = field(tfhd_base_offset, 8);
            const auto description = field(tfhd_description, 4);
            const auto duration = field(tfhd_duration, 4).value_or(defaults ? defaults->duration : 0);
            auto sample_size = field(tfhd_size, 4);
            if (!sample_size && defaults) {
                sample_size = defaults->size;
            }

            const auto sample_flags = field(tfhd_flags, 4).value_or(defaults ? defaults->flags : 0);
            if (ours && (flags & tfhd_empty) != 0) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("the traf box of track {} says its fragment holds no samples, which rei "
                                "doesn't read",
                                track_id),
                });
            }
            if (ours && description && *description != 1) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("samples use sample description {}, rei reads the first only", *description),
                });
            }
            if (!base_offset && (flags & tfhd_base_is_moof) == 0 && !place.data_end) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("the traf box of track {} takes its data from where track {}'s data end, "
                                "which rei can't tell",
                                track_id, place.previous),
                });
            }

            const auto origin = base_offset.value_or(
                (flags & tfhd_base_is_moof) != 0 ? place.moof : place.data_end.value_or(0));
            auto position = std::optional{origin};
            if (const auto tfdt = std::ranges::find(inner, "tfdt", &box::type); ours && tfdt != inner.end()) {
                const auto wide = !tfdt->data.empty() && tfdt->data[0] == std::byte{1};
                if (auto checked = fields(*tfdt, wide ? 12 : 8); !checked) {
                    return std::unexpected(checked.error());
                }

                const auto decoded = wide ? detail::big_endian<std::uint64_t>(tfdt->data, 4)
                                          : detail::big_endian<std::uint32_t>(tfdt->data, 4);
                if (decoded > static_cast<std::uint64_t>(farthest)) {
                    return std::unexpected(rei::error{
                        media::error_code::limit_exceeded,
                        std::format("the tfdt box decodes at {} ticks, past the {} rei reads", decoded,
                                    farthest),
                    });
                }
                if (clock.last && std::cmp_less(decoded, *clock.last)) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the tfdt box decodes at {} ticks, before the sample before it at {}",
                                    decoded, *clock.last),
                    });
                }
                if (decoded % ticks_per_frame != 0) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the tfdt box decodes at {} ticks, between two of the PCM track's frames",
                                    decoded),
                    });
                }

                clock.next = static_cast<media::ticks>(decoded);
            }

            for (const auto& trun : inner) {
                if (trun.type != "trun") {
                    continue;
                }
                if (auto checked = fields(trun, 8); !checked) {
                    return std::unexpected(checked.error());
                }

                const auto run_flags = detail::big_endian<std::uint32_t>(trun.data, 0) & 0xffffff;
                const auto count = std::size_t{detail::big_endian<std::uint32_t>(trun.data, 4)};
                const auto header = 8uz + ((run_flags & trun_data_offset) != 0 ? 4 : 0) +
                                    ((run_flags & trun_first_flags) != 0 ? 4 : 0);
                const auto width =
                    4uz * static_cast<std::size_t>(std::popcount(
                              run_flags & (trun_durations | trun_sizes | trun_flags | trun_offsets)));
                if (auto checked = fields(trun, header); !checked) {
                    return std::unexpected(checked.error());
                }
                if (width != 0 && count > (trun.data.size() - header) / width) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the trun box lists {} samples of {} bytes, more than its {} bytes hold",
                                    count, width, trun.data.size()),
                    });
                }

                const auto columns = run_flags & (trun_durations | trun_sizes);
                const auto even = pcm && columns == 0 && duration % ticks_per_frame == 0 &&
                                  sample_size == duration / ticks_per_frame * frame_bytes;
                if (ours && !even && (!pcm || columns == 0) &&
                    count > place.room - part.samples.size() - part.chunks.size()) {
                    return std::unexpected(rei::error{
                        media::error_code::limit_exceeded,
                        std::format("the fragments hold more than the {} samples rei indexes",
                                    sample_limit(place.size)),
                    });
                }

                auto cursor = 8uz;
                if ((run_flags & trun_data_offset) != 0) {
                    const auto offset =
                        static_cast<std::int32_t>(detail::big_endian<std::uint32_t>(trun.data, 8));
                    const auto magnitude = static_cast<std::uint64_t>(std::abs(std::int64_t{offset}));
                    if ((offset < 0 && magnitude > origin) ||
                        (offset > 0 && origin > std::numeric_limits<std::uint64_t>::max() - magnitude)) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format(
                                "the trun box's data offset of {} from offset {} falls outside what a "
                                "64-bit file offset holds",
                                offset, origin),
                        });
                    }

                    position = offset < 0 ? origin - magnitude : origin + magnitude;
                    cursor += 4;
                }

                const auto first_flags =
                    (run_flags & trun_first_flags) != 0
                        ? std::optional{detail::big_endian<std::uint32_t>(trun.data, cursor)}
                        : std::nullopt;
                const auto sized = (run_flags & trun_sizes) != 0 || sample_size.has_value();
                if (!sized && ours) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the traf box of track {} gives its samples no size", track_id),
                    });
                }
                if (!ours && (!sized || !position)) {
                    position.reset();
                    continue;
                }
                if (!ours && (run_flags & trun_sizes) == 0) {
                    position = advance(position, std::uint64_t{count} * *sample_size, place.size);
                    continue;
                }

                if (even && count != 0) {
                    const auto frames = static_cast<std::uint64_t>(duration) / ticks_per_frame;
                    const auto reach = static_cast<std::uint64_t>(farthest - clock.next);
                    const auto lasting = duration == 0 || count <= reach / duration
                                             ? static_cast<media::ticks>(duration * count)
                                             : farthest;
                    const auto placed = *position;
                    position = advance(position, std::uint64_t{count} * *sample_size, place.size);
                    if (duration != 0 && count > reach / duration) {
                        return std::unexpected(rei::error{
                            media::error_code::limit_exceeded,
                            std::format("the trun box decodes past the {} ticks rei reads", farthest),
                        });
                    }
                    if (!position) {
                        return std::unexpected(rei::error{
                            media::error_code::truncated,
                            std::format("the trun box's {} samples of {} bytes at offset {} run past the end "
                                        "of the file at {}",
                                        count, *sample_size, placed, place.size),
                        });
                    }
                    if (frames != 0 && part.chunks.size() == place.room) {
                        return std::unexpected(rei::error{
                            media::error_code::limit_exceeded,
                            std::format("the fragments hold more than the {} chunks rei indexes",
                                        sample_limit(place.size)),
                        });
                    }
                    if (frames != 0) {
                        add_chunk(part.chunks,
                                  {
                                      .offset = placed,
                                      .time = clock.next / static_cast<media::ticks>(ticks_per_frame),
                                      .frames = frames * count,
                                  },
                                  frame_bytes);
                    }

                    clock.last = clock.next + lasting - static_cast<media::ticks>(duration);
                    clock.next += lasting;
                    continue;
                }

                cursor = header;
                for (auto i = 0uz; i < count; i++) {
                    const auto column = [&](std::uint32_t flag, std::uint64_t otherwise) -> std::uint64_t {
                        if ((run_flags & flag) == 0) {
                            return otherwise;
                        }

                        cursor += 4;
                        return detail::big_endian<std::uint32_t>(trun.data, cursor - 4);
                    };
                    const auto lasting = static_cast<media::ticks>(column(trun_durations, duration));
                    const auto bytes = column(trun_sizes, sample_size.value_or(0));
                    const auto marks =
                        column(trun_flags, i == 0 && first_flags ? *first_flags : sample_flags);
                    const auto composed = static_cast<std::int32_t>(column(trun_offsets, 0));
                    if (!ours) {
                        position = advance(position, bytes, place.size);
                        continue;
                    }
                    if (lasting > farthest - clock.next) {
                        return std::unexpected(rei::error{
                            media::error_code::limit_exceeded,
                            std::format("sample {} of the trun box decodes past the {} ticks rei reads",
                                        i + 1, farthest),
                        });
                    }

                    const auto placed = *position;
                    position = advance(position, bytes, place.size);
                    if (!position) {
                        return std::unexpected(rei::error{
                            media::error_code::truncated,
                            std::format("sample {} of the trun box is {} bytes at offset {}, past the end of "
                                        "the file at {}",
                                        i + 1, bytes, placed, place.size),
                        });
                    }

                    if (pcm) {
                        const auto frames = bytes / frame_bytes;
                        const auto room = static_cast<std::uint64_t>(lasting) / ticks_per_frame;
                        if (static_cast<std::uint64_t>(lasting) % ticks_per_frame != 0 ||
                            bytes % frame_bytes != 0 || frames > room || (frames == 0 && room != 0)) {
                            return std::unexpected(rei::error{
                                media::error_code::invalid_data,
                                std::format("sample {} of the trun box lasts {} ticks in {} bytes, not whole "
                                            "frames of {} ticks and {} bytes",
                                            i + 1, lasting, bytes, ticks_per_frame, frame_bytes),
                            });
                        }
                        if (frames != 0 && part.chunks.size() == place.room) {
                            return std::unexpected(rei::error{
                                media::error_code::limit_exceeded,
                                std::format("the fragments hold more than the {} chunks rei indexes",
                                            sample_limit(place.size)),
                            });
                        }
                        if (frames != 0) {
                            add_chunk(part.chunks,
                                      {
                                          .offset = placed,
                                          .time = clock.next / static_cast<media::ticks>(ticks_per_frame),
                                          .frames = frames,
                                      },
                                      frame_bytes);
                        }
                    } else {
                        part.samples.push_back({
                            .offset = placed,
                            .decode_time = clock.next,
                            .time = clock.next + composed,
                            .duration = lasting,
                            .size = static_cast<std::uint32_t>(bytes),
                            .key = (marks & sample_non_sync) == 0,
                        });
                        part.behind = std::max(part.behind, -media::ticks{composed});
                    }

                    clock.last = clock.next;
                    clock.next += lasting;
                }
            }

            return position;
        }

        auto fragment(std::span<const std::byte> moof, std::uint64_t moof_offset, std::uint64_t size,
                      std::span<listed_track> listed, std::span<const trex_entry> extends,
                      std::vector<track_clock>& clocks, std::size_t room)
            -> std::expected<std::vector<traf_part>, rei::error> {
            const auto parts = children({.type = "moof", .data = moof}, 0);
            if (!parts) {
                return std::unexpected(parts.error());
            }

            auto found = std::vector<traf_part>{};
            auto place = traf_place{
                .moof = moof_offset,
                .size = size,
                .data_end = moof_offset,
                .previous = 0,
                .room = room,
            };
            for (const auto& traf : *parts) {
                if (traf.type != "traf") {
                    continue;
                }

                const auto inner = children(traf, 0);
                if (!inner) {
                    return std::unexpected(inner.error());
                }

                const auto tfhd = child(*inner, "tfhd", "traf");
                if (!tfhd) {
                    return std::unexpected(tfhd.error());
                }
                if (auto checked = fields(*tfhd, 8); !checked) {
                    return std::unexpected(checked.error());
                }

                const auto track_id = detail::big_endian<std::uint32_t>(tfhd->data, 4);
                const auto number =
                    static_cast<std::size_t>(std::ranges::find_if(listed,
                                                                  [&](const listed_track& item) -> bool {
                                                                      return item.track_id == track_id &&
                                                                             !item.failure && !item.damage;
                                                                  }) -
                                             listed.begin());
                const auto trex = std::ranges::find(extends, track_id, &trex_entry::track_id);
                const auto defaults = trex != extends.end() ? std::optional{trex->defaults} : std::nullopt;
                const auto ours = number < listed.size();

                auto part = traf_part{.track = number, .samples = {}, .chunks = {}, .behind = 0};
                auto clock = ours ? clocks[number] : track_clock{.next = 0, .last = std::nullopt};
                const auto end = read_traf(*inner, *tfhd, defaults, listed, place, clock, part);
                place.data_end = end.value_or(std::nullopt);
                place.previous = track_id;
                if (!ours) {
                    continue;
                }
                if (!end) {
                    listed[number].damage = rei::error{
                        end.error().code(),
                        std::format("in the moof box at offset {}, {}", moof_offset, end.error().detail()),
                    };
                }

                clocks[number] = clock;
                place.room -= part.samples.size() + part.chunks.size();
                found.push_back(std::move(part));
            }

            return found;
        }

        auto walk(const media::file_source& source, std::uint64_t size, std::uint64_t from,
                  std::vector<listed_track>& listed, std::span<const trex_entry> extends)
            -> std::optional<rei::error> {
            auto clocks = std::vector<track_clock>{};
            auto room = sample_limit(size);
            for (const auto& track : listed) {
                auto last = std::optional<media::ticks>{};
                if (!track.samples.empty()) {
                    last = track.samples.back().decode_time;
                } else if (!track.chunks.empty()) {
                    last = track.chunks.back().time * static_cast<media::ticks>(track.ticks_per_frame);
                }

                clocks.push_back({.next = track.clock, .last = last});
                room -= std::min(room, track.samples.size() + track.chunks.size());
            }

            auto count = 0uz;
            auto offset = from;
            while (size - offset >= 8) {
                auto bytes = std::array<std::byte, 16>{};
                const auto wanted =
                    std::span{bytes}.first(std::min<std::size_t>(bytes.size(), size - offset));
                const auto got = source.read(offset, wanted);
                if (!got) {
                    return got.error();
                }
                if (*got < wanted.size()) {
                    return rei::error{
                        media::error_code::truncated,
                        std::format("the file ended at offset {}, before its size of {}", offset + *got,
                                    size),
                    };
                }

                const auto head = read_header(wanted, size - offset, std::format("at offset {}", offset),
                                              media::error_code::truncated);
                if (!head) {
                    return head.error();
                }
                if (head->type != "moof") {
                    offset += head->size;
                    continue;
                }

                count++;
                if (count > most_fragments) {
                    return rei::error{
                        media::error_code::limit_exceeded,
                        std::format("the file has more than the {} fragments rei reads", most_fragments),
                    };
                }

                const auto length = head->size - head->length;
                if (length > largest_moof) {
                    return rei::error{
                        media::error_code::limit_exceeded,
                        std::format("the moof box at offset {} is {} bytes, more than the {} rei reads",
                                    offset, length, largest_moof),
                    };
                }

                auto moof = std::vector<std::byte>(length);
                const auto read = source.read(offset + head->length, moof);
                if (!read) {
                    return read.error();
                }
                if (*read < moof.size()) {
                    return rei::error{
                        media::error_code::truncated,
                        std::format("the file ended inside the moof box at offset {}", offset),
                    };
                }

                const auto taken = fragment(moof, offset, size, listed, extends, clocks, room);
                if (!taken) {
                    return rei::error{
                        taken.error().code(),
                        std::format("in the moof box at offset {}, {}", offset, taken.error().detail()),
                    };
                }

                for (const auto& part : *taken) {
                    auto& track = listed[part.track];
                    room -= part.samples.size() + part.chunks.size();
                    track.behind = std::max(track.behind, part.behind);
                    track.samples.append_range(part.samples);
                    for (const auto& chunk : part.chunks) {
                        add_chunk(track.chunks, chunk, track.frame_bytes);
                    }
                }

                offset += head->size;
            }
            if (offset < size) {
                return rei::error{
                    media::error_code::truncated,
                    std::format("the file ends {} bytes into the box at offset {}", size - offset, offset),
                };
            }

            return std::nullopt;
        }

        auto settle(listed_track& track, media::video_stream& video) -> std::expected<void, rei::error> {
            auto& samples = track.samples;
            const auto behind = track.behind;
            const auto shift = track.shift;
            auto order = std::views::iota(0uz, samples.size()) | std::ranges::to<std::vector>();
            std::ranges::stable_sort(order, {},
                                     [&](std::size_t item) -> media::ticks { return samples[item].time; });
            for (auto i = 0uz; i + 1 < order.size(); i++) {
                samples[order[i]].duration = samples[order[i + 1]].time - samples[order[i]].time;
            }

            const auto uneven =
                std::ranges::adjacent_find(samples, std::ranges::not_equal_to{}, &sample::duration);
            if (!samples.empty() && uneven == samples.end()) {
                video.rate = detail::frame_rate_of(track.timescale,
                                                   static_cast<std::uint64_t>(samples.front().duration));
            }

            auto lowest = media::ticks{};
            auto highest = media::ticks{};
            for (const auto& item : samples) {
                lowest = std::min({lowest, item.time, item.decode_time - behind});
                highest = std::max(highest, item.time + item.duration);
            }
            if ((shift > 0 && highest > std::numeric_limits<media::ticks>::max() - shift) ||
                (shift < 0 && lowest < std::numeric_limits<media::ticks>::min() - shift)) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the edit list moves the track by {} ticks, past what 64 bits hold", shift),
                });
            }

            auto end = media::ticks{};
            for (auto& item : samples) {
                item.time += shift;
                item.decode_time = item.decode_time - behind + shift;
                end = std::max(end, item.time + item.duration);
            }

            video.duration = end;
            return {};
        }

        auto take_first(const media::file_source& source, listed_track& track, media::audio_stream& stream)
            -> std::expected<void, rei::error> {
            if (track.needs == first_packet::none || track.samples.empty()) {
                if (track.needs == first_packet::ac3_record) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        "the AC-3 track has no dac3 record and no packet to take one from",
                    });
                }

                return {};
            }

            for (const auto& item : track.samples | std::views::take(most_first_packets)) {
                auto bytes = std::vector<std::byte>(std::min<std::size_t>(item.size, first_bytes));
                const auto got = source.read(item.offset, bytes);
                if (!got) {
                    return std::unexpected(got.error());
                }

                bytes.resize(*got);
                if (track.needs == first_packet::ac3_record) {
                    if (auto record = ac3_record(bytes)) {
                        stream.config = *std::move(record);
                        stream.sound.channels = ac3_sound(stream).second.value_or(stream.sound.channels);
                        return {};
                    }
                } else if (const auto header = detail::read_mp3_header(bytes)) {
                    constexpr auto layers = std::to_array<std::string_view>({"mp1", "mp2", "mp3"});
                    stream.codec = layers[std::clamp<std::size_t>(header->layer, 1, layers.size()) - 1];
                    stream.sound.channels = detail::named_layout(header->channels);
                    return {};
                }
            }

            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                track.needs == first_packet::ac3_record
                    ? "the AC-3 track has no dac3 record, and none of its first packets is an AC-3 frame to "
                      "take one from"
                    : "none of the first packets of the MPEG audio track is an MPEG audio frame",
            });
        }

        auto place_sound(listed_track& track, media::audio_stream& stream)
            -> std::expected<void, rei::error> {
            const auto rate = stream.sound.rate;
            const auto& edit = track.edit;
            stream.preroll = detail::preroll_of(stream);
            if (track.frame_bytes != 0) {
                const auto start =
                    detail::scale(edit.start, rate, track.timescale, detail::rounding::nearest);
                const auto frames =
                    track.chunks.empty()
                        ? media::ticks{}
                        : track.chunks.back().time + static_cast<media::ticks>(track.chunks.back().frames);
                const auto heard = edit.delay + std::max(frames - start, media::ticks{});
                track.shift = edit.delay - start;
                stream.duration = edit.end ? std::min(heard, *edit.end) : heard;
                return {};
            }

            const auto common = std::gcd(std::uint64_t{rate}, track.timescale);
            const auto multiplier = std::uint64_t{rate} / common;
            const auto divisor = track.timescale / common;
            auto end = media::ticks{};
            for (auto& item : track.samples) {
                const auto time =
                    detail::scale(item.time - edit.start, multiplier, divisor, detail::rounding::nearest);
                const auto duration =
                    detail::scale(item.duration, multiplier, divisor, detail::rounding::nearest);
                if (time < -farthest || time > farthest || duration > farthest / 4) {
                    return std::unexpected(rei::error{
                        media::error_code::limit_exceeded,
                        std::format("the sound track times a sample at {} ticks of {} a second, past the {} "
                                    "samples rei reads",
                                    item.time, track.timescale, farthest),
                    });
                }

                item.time = time + edit.delay;
                item.duration = duration;
                end = std::max(end, item.time + duration);
            }

            const auto earliest = edit.delay > 0 ? edit.delay : -stream.preroll;
            std::erase_if(track.samples, [&](const sample& item) -> bool {
                return (edit.end && item.time >= *edit.end) || item.time + item.duration <= earliest;
            });

            auto first = edit.delay;
            for (const auto& item : track.samples) {
                first = std::min(first, item.time);
            }

            stream.priming = std::max(media::ticks{}, -first);
            stream.duration = edit.end ? std::min(end, *edit.end) : end;
            return {};
        }

        auto parse(std::span<const std::byte> moov, std::uint64_t file_size)
            -> std::expected<parsed_movie, rei::error> {
            const auto inside = [](const box& found) -> std::expected<std::vector<box>, rei::error> {
                return children(found, 0);
            };

            const auto movie = inside({.type = "moov", .data = moov});
            if (!movie) {
                return std::unexpected(movie.error());
            }
            const auto mvhd = child(*movie, "mvhd", "moov");
            if (!mvhd) {
                return std::unexpected(mvhd.error());
            }

            const auto movie_wide = !mvhd->data.empty() && mvhd->data[0] == std::byte{1};
            if (auto checked = fields(*mvhd, movie_wide ? 24 : 16); !checked) {
                return std::unexpected(checked.error());
            }

            const auto movie_scale = detail::big_endian<std::uint32_t>(mvhd->data, movie_wide ? 20 : 12);
            if (movie_scale == 0) {
                return std::unexpected(
                    rei::error{media::error_code::invalid_data, "the mvhd box has a timescale of 0"});
            }

            auto parsed = parsed_movie{};
            const auto mvex = std::ranges::find(*movie, "mvex", &box::type);
            if (mvex != movie->end()) {
                const auto extensions = inside(*mvex);
                if (!extensions) {
                    return std::unexpected(extensions.error());
                }

                for (const auto& trex : *extensions) {
                    if (trex.type != "trex") {
                        continue;
                    }
                    if (auto checked = fields(trex, 24); !checked) {
                        return std::unexpected(checked.error());
                    }
                    if (parsed.extends.size() == most_tracks) {
                        return std::unexpected(rei::error{
                            media::error_code::limit_exceeded,
                            std::format("the mvex box has more than the {} trex boxes rei reads",
                                        most_tracks),
                        });
                    }

                    parsed.extends.push_back({
                        .track_id = detail::big_endian<std::uint32_t>(trex.data, 4),
                        .description = detail::big_endian<std::uint32_t>(trex.data, 8),
                        .defaults =
                            {
                                .duration = detail::big_endian<std::uint32_t>(trex.data, 12),
                                .size = detail::big_endian<std::uint32_t>(trex.data, 16),
                                .flags = detail::big_endian<std::uint32_t>(trex.data, 20),
                            },
                    });
                }
            }

            auto used = 0uz;
            for (const auto& track : *movie) {
                if (track.type != "trak") {
                    continue;
                }

                const auto trak = inside(track);
                if (!trak) {
                    return std::unexpected(trak.error());
                }

                const auto mdia = child(*trak, "mdia", "trak").and_then(inside);
                if (!mdia) {
                    return std::unexpected(mdia.error());
                }

                const auto hdlr = child(*mdia, "hdlr", "mdia");
                if (!hdlr) {
                    return std::unexpected(hdlr.error());
                }
                if (auto checked = fields(*hdlr, 12); !checked) {
                    return std::unexpected(checked.error());
                }

                const auto handler = detail::printable(hdlr->data.subspan(8, 4));
                if (handler != "vide" && handler != "soun") {
                    continue;
                }
                if (parsed.tracks.size() == most_tracks) {
                    return std::unexpected(rei::error{
                        media::error_code::limit_exceeded,
                        std::format("the moov box has more than the {} tracks rei reads", most_tracks),
                    });
                }

                auto info = media::track_info{
                    .stream = handler == "soun" ? media::stream{media::audio_stream{}}
                                                : media::stream{media::video_stream{}},
                    .name = handler_name(*hdlr),
                };
                auto listed = listed_track{};
                const auto filled =
                    fill_track(listed, info, *trak, *mdia, parsed.extends, mvex != movie->end(), movie_scale,
                               file_size, sample_limit(file_size) - used);
                if (!filled) {
                    listed.failure = filled.error();
                    listed.samples.clear();
                    listed.chunks.clear();
                }

                used += listed.samples.size() + listed.chunks.size();
                parsed.tracks.push_back(std::move(info));
                parsed.listed.push_back(std::move(listed));
            }

            return parsed;
        }

        auto boxed(std::string_view type, std::initializer_list<std::span<const std::byte>> parts)
            -> std::vector<std::byte> {
            auto size = std::uint64_t{8};
            for (const auto part : parts) {
                size += part.size();
            }

            auto bytes = std::vector<std::byte>{};
            detail::append_big_endian(bytes, size, 4);
            bytes.append_range(std::as_bytes(std::span{type}));
            for (const auto part : parts) {
                bytes.append_range(part);
            }

            return bytes;
        }

        auto run_table(std::span<const std::uint64_t> values) -> std::vector<std::byte> {
            auto runs = values | std::views::chunk_by(std::ranges::equal_to{});
            auto table = std::vector<std::byte>{};
            detail::append_big_endian(table, 0, 4);
            detail::append_big_endian(table, static_cast<std::uint64_t>(std::ranges::distance(runs)), 4);
            for (const auto run : runs) {
                detail::append_big_endian(table, std::ranges::size(run), 4);
                detail::append_big_endian(table, run.front(), 4);
            }

            return table;
        }

        auto file_type(std::string_view major, std::string_view compatible) -> std::vector<std::byte> {
            auto brands = std::vector<std::byte>{};
            brands.append_range(std::as_bytes(std::span{major}));
            detail::append_big_endian(brands, minor_version, 4);
            brands.append_range(std::as_bytes(std::span{compatible}));
            return boxed("ftyp", {brands});
        }

        auto track_of(const media::video_stream& stream) -> std::expected<written_track, rei::error> {
            const auto kind = std::ranges::find(written_codecs, stream.codec, &written_codec::codec);
            if (kind == written_codecs.end()) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("the stream's codec is \"{}\", rei writes av1, h264 and h265 into MP4",
                                detail::printable(std::as_bytes(std::span{stream.codec}))),
                });
            }

            const auto format = detail::frame_format_of(kind->codec, stream.config);
            if (!format) {
                return std::unexpected(format.error());
            }

            const auto& frames = stream.frames;
            if (*format != frames.format) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the stream's frame format isn't the one its {} record describes",
                                kind->codec),
                });
            }
            if (frames.width == 0 || frames.height == 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the stream's frames are {}x{}", frames.width, frames.height),
                });
            }
            if (frames.width > widest_side || frames.height > widest_side) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format(
                        "the stream's frames are {}x{}, larger than the {} a side an MP4 sample entry holds",
                        frames.width, frames.height, widest_side),
                });
            }

            const auto& base = stream.time_base;
            if (base.numerator == 0 || base.denominator == 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the stream's time base is {}/{}", base.numerator, base.denominator),
                });
            }
            if (stream.rate && (stream.rate->numerator == 0 || stream.rate->denominator == 0)) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the stream's frame rate is {}/{}", stream.rate->numerator,
                                stream.rate->denominator),
                });
            }

            const auto common = std::gcd(base.numerator, base.denominator);
            if (base.denominator / common > finest_timescale) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "the stream's time base of {}/{} s needs an MP4 timescale of {} a second, more than "
                        "the {} rei's reader keeps exact",
                        base.numerator, base.denominator, base.denominator / common, finest_timescale),
                });
            }

            const auto turn =
                std::ranges::find(turns, stream.orientation,
                                  &std::pair<std::array<std::int32_t, 4>, media::orientation>::second);
            if (turn == turns.end()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the stream's orientation is {}, none of the eight rei names",
                                std::to_underlying(stream.orientation)),
                });
            }
            if (stream.config.size() > largest_record) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the stream's config is {} bytes, more than the {} rei writes into an MP4 "
                                "sample entry",
                                stream.config.size(), largest_record),
                });
            }

            auto visual = std::vector<std::byte>(6);
            detail::append_big_endian(visual, 1, 2);
            visual.resize(visual.size() + 16);
            detail::append_big_endian(visual, frames.width, 2);
            detail::append_big_endian(visual, frames.height, 2);
            detail::append_big_endian(visual, resolution, 4);
            detail::append_big_endian(visual, resolution, 4);
            detail::append_big_endian(visual, 0, 4);
            detail::append_big_endian(visual, 1, 2);
            visual.resize(visual.size() + 32);
            detail::append_big_endian(visual, colour_depth, 2);
            detail::append_big_endian(visual, std::numeric_limits<std::uint16_t>::max(), 2);

            auto colour = std::vector<std::byte>{};
            if (frames.color.primaries != media::primaries::unspecified ||
                frames.color.transfer != media::transfer::unspecified ||
                frames.matrix != media::matrix::unspecified || frames.range == media::range::full) {
                colour.append_range(std::as_bytes(std::span{std::string_view{"nclx"}}));
                detail::append_big_endian(colour, std::to_underlying(frames.color.primaries), 2);
                detail::append_big_endian(colour, std::to_underlying(frames.color.transfer), 2);
                detail::append_big_endian(colour, std::to_underlying(frames.matrix), 2);
                detail::append_big_endian(colour, frames.range == media::range::full ? 0x80 : 0, 1);
            }

            auto light = std::vector<std::byte>{};
            if (stream.light_level) {
                auto levels = std::vector<std::byte>{};
                detail::append_big_endian(levels, stream.light_level->max_content, 2);
                detail::append_big_endian(levels, stream.light_level->max_frame_average, 2);
                light = boxed("clli", {levels});
            }

            auto mastering = std::vector<std::byte>{};
            if (stream.mastering) {
                const auto payload = detail::mastering_payload(*stream.mastering);
                if (!payload) {
                    return std::unexpected(payload.error());
                }

                mastering = boxed("mdcv", {*payload});
            }

            return written_track{
                .kind = *kind,
                .base = base,
                .timescale = base.denominator / common,
                .unit = base.numerator / common,
                .width = frames.width,
                .height = frames.height,
                .turn = turn->first,
                .entry = boxed(kind->entry,
                               {
                                   visual,
                                   boxed(kind->record, {stream.config}),
                                   colour.empty() ? std::vector<std::byte>{} : boxed("colr", {colour}),
                                   light,
                                   mastering,
                               }),
                .sound = std::nullopt,
                .frame_bytes = 0,
                .name = {},
                .language = std::nullopt,
                .enabled = true,
                .group = 0,
            };
        }

        auto in_track(const rei::error& error, std::size_t track, std::size_t count) -> rei::error {
            if (count == 1) {
                return error;
            }

            return rei::error{error.code(), std::format("in track {}, {}", track, error.detail())};
        }

        auto descriptor_of(std::uint64_t tag, std::initializer_list<std::span<const std::byte>> parts)
            -> std::vector<std::byte> {
            auto length = std::uint64_t{};
            for (const auto part : parts) {
                length += part.size();
            }

            auto groups = 1uz;
            while ((length >> (7 * groups)) != 0) {
                groups++;
            }

            auto bytes = std::vector<std::byte>{};
            detail::append_big_endian(bytes, tag, 1);
            for (auto group = groups; group > 0; group--) {
                const auto more = group > 1 ? std::uint64_t{0x80} : std::uint64_t{};
                detail::append_big_endian(bytes, ((length >> (7 * (group - 1))) & 0x7f) | more, 1);
            }
            for (const auto part : parts) {
                bytes.append_range(part);
            }

            return bytes;
        }

        auto esds_of(std::uint64_t object, std::span<const std::byte> specific, std::uint64_t number)
            -> std::vector<std::byte> {
            auto stream = std::vector<std::byte>{};
            detail::append_big_endian(stream, number, 2);
            detail::append_big_endian(stream, 0, 1);

            auto config = std::vector<std::byte>{};
            detail::append_big_endian(config, object, 1);
            detail::append_big_endian(config, audio_stream_type, 1);
            config.resize(config.size() + 11);

            auto sync_layer = std::vector<std::byte>{};
            detail::append_big_endian(sync_layer, predefined_sl, 1);

            const auto decoder = descriptor_of(
                4, {config, specific.empty() ? std::vector<std::byte>{} : descriptor_of(5, {specific})});
            return boxed("esds",
                         {no_flags, descriptor_of(3, {stream, decoder, descriptor_of(6, {sync_layer})})});
        }

        auto chnl_of(const media::channel_layout& layout) -> std::vector<std::byte> {
            if (layout.speakers == 0 || std::cmp_not_equal(std::popcount(layout.speakers), layout.count)) {
                return {};
            }

            auto positions = std::vector<std::byte>{};
            detail::append_big_endian(positions, 1, 1);
            detail::append_big_endian(positions, 0, 1);
            for (auto bit = 0U; bit < 32; bit++) {
                const auto speaker = std::uint32_t{1} << bit;
                if ((layout.speakers & speaker) == 0) {
                    continue;
                }

                const auto position = std::ranges::find(speaker_positions, speaker);
                if (position == speaker_positions.end()) {
                    return {};
                }

                detail::append_big_endian(
                    positions, static_cast<std::uint64_t>(position - speaker_positions.begin()), 1);
            }

            return boxed("chnl", {no_flags, positions});
        }

        auto sound_description(std::string_view type, std::uint64_t channels, std::uint64_t sample_size,
                               std::uint32_t rate, std::span<const std::byte> children)
            -> std::vector<std::byte> {
            const auto wide = rate > widest_rate;
            auto shown = rate;
            while (shown > widest_rate) {
                shown >>= 1;
            }

            auto fields = std::vector<std::byte>(6);
            detail::append_big_endian(fields, 1, 2);
            detail::append_big_endian(fields, wide ? 1 : 0, 2);
            fields.resize(fields.size() + 6);
            detail::append_big_endian(fields, channels, 2);
            detail::append_big_endian(fields, sample_size, 2);
            fields.resize(fields.size() + 4);
            detail::append_big_endian(fields, std::uint64_t{shown} << 16, 4);

            auto srat = std::vector<std::byte>{};
            if (wide) {
                auto exact = std::vector<std::byte>{};
                detail::append_big_endian(exact, rate, 4);
                srat = boxed("srat", {no_flags, exact});
            }

            return boxed(type, {fields, srat, children});
        }

        auto sound_track_of(const media::audio_stream& stream, std::uint64_t number)
            -> std::expected<written_track, rei::error> {
            const auto rate = stream.sound.rate;
            const auto channels = stream.sound.channels.count;
            const auto& base = stream.time_base;
            if (rate == 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    "the stream's rate is 0 samples a second",
                });
            }
            if (base.numerator != 1 || base.denominator != rate) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format(
                        "the stream's time base is {}/{}, and a sound stream counts its samples, 1/{}",
                        base.numerator, base.denominator, rate),
                });
            }
            if (channels == 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    "the stream has 0 channels",
                });
            }
            if (channels > most_channels) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the stream has {} channels, more than the {} an MP4 sample entry holds",
                                channels, most_channels),
                });
            }
            if (stream.config.size() > largest_record) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the stream's config is {} bytes, more than the {} rei writes into an MP4 "
                                "sample entry",
                                stream.config.size(), largest_record),
                });
            }

            const auto pcm = detail::pcm_kind_of(stream.codec);
            if (pcm && pcm->bytes == 1) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "the stream's codec is {}, and MP4's ipcm holds signed samples of 16, 24 or 32 "
                        "bits",
                        stream.codec),
                });
            }

            const auto kind = std::ranges::find_if(written_sounds, [&](const written_codec& item) -> bool {
                if (pcm) {
                    return item.entry == (pcm->floating ? "fpcm" : "ipcm");
                }

                return item.codec == stream.codec;
            });
            if (kind == written_sounds.end()) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "the stream's codec is \"{}\", rei writes aac, mp3, mp2, mp1, opus, flac, ac3, "
                        "eac3, alac and PCM into MP4",
                        detail::printable(std::as_bytes(std::span{stream.codec}))),
                });
            }

            const auto config = std::span<const std::byte>{stream.config};
            auto children = std::vector<std::byte>{};
            auto shown = std::uint64_t{channels};
            auto sample_size = entry_sample_size;
            auto frame_bytes = std::uint64_t{};
            if (kind->entry == "mp4a") {
                if (kind->codec == "aac" && config.size() < 2) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format(
                            "the aac stream's config is {} bytes, shorter than an AudioSpecificConfig",
                            config.size()),
                    });
                }

                auto object = mpeg4_audio;
                if (kind->codec != "aac") {
                    object = rate >= mpeg1_lowest_rate ? mpeg1_audio : mpeg2_audio;
                }

                children =
                    esds_of(object, kind->codec == "aac" ? config : std::span<const std::byte>{}, number);
            } else if (kind->codec == "opus") {
                const auto head = detail::read_opus_head(config);
                if (!head) {
                    return std::unexpected(head.error());
                }
                if (head->family == demixing_family) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        "the opus stream's channel mapping family is 3, and a dOps box has no room for its "
                        "demixing matrix",
                    });
                }
                if (rate != opus_rate) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format(
                            "the opus stream's rate is {}, and Opus in MP4 counts 48000 samples a second",
                            rate),
                    });
                }

                auto dops = std::vector<std::byte>{};
                detail::append_big_endian(dops, 0, 1);
                detail::append_big_endian(dops, head->channels, 1);
                detail::append_big_endian(dops, head->pre_skip, 2);
                detail::append_big_endian(dops, head->input_rate, 4);
                detail::append_big_endian(dops, static_cast<std::uint16_t>(head->gain), 2);
                detail::append_big_endian(dops, head->family, 1);
                if (head->family != 0) {
                    detail::append_big_endian(dops, head->streams, 1);
                    detail::append_big_endian(dops, head->coupled, 1);
                    for (const auto channel : std::span{head->mapping}.first(head->channels)) {
                        detail::append_big_endian(dops, channel, 1);
                    }
                }

                children = boxed("dOps", {dops});
                shown = head->channels;
            } else if (kind->codec == "flac") {
                const auto info = detail::read_flac_info(config);
                if (!info) {
                    return std::unexpected(info.error());
                }

                sample_size = info->depth;
                auto header = std::vector<std::byte>{};
                detail::append_big_endian(header, last_streaminfo, 4);
                children = boxed("dfLa", {no_flags, header, config.first(streaminfo_length)});
            } else if (kind->codec == "ac3" && !config.empty() && config.size() != dac3_length) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the ac3 stream's config is {} bytes, and a dac3 box holds {}", config.size(),
                                dac3_length),
                });
            } else if (kind->codec == "eac3" && config.size() < dec3_length) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format(
                        "the eac3 stream's config is {} bytes, shorter than the {} of a dec3 box with "
                        "one substream",
                        config.size(), dec3_length),
                });
            } else if (kind->codec == "ac3" && config.empty()) {
                children = boxed(kind->record, {std::vector<std::byte>(dac3_length)});
            } else if (kind->codec == "ac3" || kind->codec == "eac3") {
                children = boxed(kind->record, {config});
            } else if (kind->codec == "alac") {
                if (config.size() < alac_length) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format("the alac stream's config is {} bytes, shorter than the {} of an "
                                    "ALACSpecificConfig",
                                    config.size(), alac_length),
                    });
                }

                children = boxed("alac", {no_flags, config});
            } else {
                auto format = std::vector<std::byte>{};
                detail::append_big_endian(format, pcm->big ? 0 : 1, 1);
                detail::append_big_endian(format, std::uint64_t{pcm->bytes} * 8, 1);
                children = chnl_of(stream.sound.channels);
                children.append_range(boxed("pcmC", {no_flags, format}));
                frame_bytes = std::uint64_t{pcm->bytes} * channels;
            }

            return written_track{
                .kind = *kind,
                .base = base,
                .timescale = rate,
                .unit = 1,
                .width = 0,
                .height = 0,
                .turn = turns.front().first,
                .entry = sound_description(kind->entry, shown, sample_size, rate, children),
                .sound = stream,
                .frame_bytes = frame_bytes,
                .name = {},
                .language = std::nullopt,
                .enabled = true,
                .group = 0,
            };
        }

        auto tracks_of(std::span<const media::track_info> tracks)
            -> std::expected<std::vector<written_track>, rei::error> {
            if (tracks.empty()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    "an MP4 file needs a track, and none was given",
                });
            }
            if (tracks.size() > most_tracks) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the file would have {} tracks, more than the {} rei reads", tracks.size(),
                                most_tracks),
                });
            }

            const auto pictures = static_cast<std::size_t>(
                std::ranges::count_if(tracks, [](const media::track_info& info) -> bool {
                    return std::holds_alternative<media::video_stream>(info.stream);
                }));
            auto written = std::vector<written_track>{};
            for (auto i = 0uz; i < tracks.size(); i++) {
                const auto& info = tracks[i];
                const auto picture = std::holds_alternative<media::video_stream>(info.stream);
                auto made = picture ? track_of(std::get<media::video_stream>(info.stream))
                                    : sound_track_of(std::get<media::audio_stream>(info.stream), i + 1);
                if (!made) {
                    return std::unexpected(in_track(made.error(), i, tracks.size()));
                }
                if (info.name.contains('\0')) {
                    return std::unexpected(in_track(
                        rei::error{
                            media::error_code::invalid_argument,
                            "the track's name holds a NUL byte, which ends an MP4 handler's name",
                        },
                        i, tracks.size()));
                }
                if (info.name.size() > largest_record) {
                    return std::unexpected(in_track(
                        rei::error{
                            media::error_code::limit_exceeded,
                            std::format(
                                "the track's name is {} bytes, more than the {} rei writes into an MP4 "
                                "handler box",
                                info.name.size(), largest_record),
                        },
                        i, tracks.size()));
                }

                const auto tag_letter = [](char letter) -> bool {
                    return (letter >= 'a' && letter <= 'z') || (letter >= 'A' && letter <= 'Z') ||
                           (letter >= '0' && letter <= '9') || letter == '-';
                };
                if (info.language && (info.language->empty() || info.language->size() > largest_tag ||
                                      !std::ranges::all_of(*info.language, tag_letter))) {
                    return std::unexpected(in_track(
                        rei::error{
                            media::error_code::invalid_argument,
                            std::format(
                                "the track's language \"{}\" isn't a tag of up to {} letters, digits and "
                                "hyphens",
                                detail::printable(std::as_bytes(std::span{*info.language})), largest_tag),
                        },
                        i, tracks.size()));
                }

                const auto alike = picture ? pictures : tracks.size() - pictures;
                made->name = info.name;
                made->language = info.language;
                made->enabled = info.preferred;
                if (alike > 1) {
                    made->group = picture ? 1 : 2;
                }

                written.push_back(*std::move(made));
            }

            return written;
        }

        auto brands_of(std::span<const written_track> tracks) -> const written_codec& {
            const auto picture = std::ranges::find_if(
                tracks, [](const written_track& track) -> bool { return !track.sound.has_value(); });
            return picture == tracks.end() ? tracks.front().kind : picture->kind;
        }

        auto awaits_record(const written_track& track) -> bool {
            return track.sound && track.sound->codec == "ac3" && track.sound->config.empty();
        }

        auto record_of(const written_track& track, std::span<const std::byte> first)
            -> std::expected<std::optional<std::vector<std::byte>>, rei::error> {
            if (!awaits_record(track)) {
                return std::nullopt;
            }

            auto record = ac3_record(first);
            if (!record) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    "the ac3 stream has no config, and its first packet isn't an AC-3 frame to make the dac3 "
                    "record from",
                });
            }

            return record;
        }

        auto recorded(written_track& track, std::size_t index, std::vector<std::byte> record) -> void {
            auto filled = *track.sound;
            filled.config = std::move(record);
            if (auto made = sound_track_of(filled, index + 1)) {
                track.entry = std::move(made->entry);
                track.sound = std::move(filled);
            }
        }

        auto noted(stored_track& stored, const media::packet& packet, std::optional<media::ticks> decode_time,
                   const std::optional<sound_packet>& sound, bool keep) -> void {
            if (keep && (!sound || stored.track.frame_bytes == 0)) {
                stored.samples.push_back({
                    .decode_time = decode_time,
                    .time = packet.time,
                    .size = static_cast<std::uint32_t>(packet.data.size()),
                    .key = packet.key || sound.has_value(),
                });
            }
            if (!sound) {
                stored.last_duration = packet.duration;
                return;
            }

            stored.first = stored.first.value_or(packet.time);
            stored.last_time = packet.time;
            stored.length = sound->length;
            stored.end = packet.time + sound->heard;
            stored.frames += stored.track.frame_bytes != 0 ? sound->frames : 0;
            stored.cut = sound->heard < sound->length;
        }

        auto described(written_track& track, std::size_t index, const media::stream& stream) -> void {
            if (!track.sound || track.sound->codec != "flac" ||
                !std::holds_alternative<media::audio_stream>(stream)) {
                return;
            }

            const auto& given = std::get<media::audio_stream>(stream);
            if (given.codec != track.sound->codec || given.sound != track.sound->sound ||
                given.time_base.denominator != track.sound->time_base.denominator) {
                return;
            }

            auto final = sound_track_of(given, index + 1);
            if (final && final->entry.size() == track.entry.size()) {
                track.entry = std::move(final->entry);
                track.sound = given;
            }
        }

        auto append_matrix(std::vector<std::byte>& into, const std::array<std::int32_t, 4>& signs) -> void {
            for (const auto sign : {
                     signs[0],
                     signs[1],
                     std::int32_t{},
                     signs[2],
                     signs[3],
                     std::int32_t{},
                     std::int32_t{},
                     std::int32_t{},
                 }) {
                detail::append_big_endian(
                    into, static_cast<std::uint64_t>(std::int64_t{sign} * static_cast<std::int64_t>(unity)),
                    4);
            }
            detail::append_big_endian(into, unity_corner, 4);
        }

        auto in_movie(const written_track& track, std::uint64_t movie_scale, std::uint64_t duration)
            -> std::uint64_t {
            return static_cast<std::uint64_t>(detail::scale(static_cast<std::int64_t>(duration), movie_scale,
                                                            track.timescale, detail::rounding::nearest));
        }

        auto movie_scale_of(std::span<const written_track> tracks) -> std::uint64_t {
            const auto largest = std::ranges::max(tracks | std::views::transform(&written_track::timescale));
            auto common = std::uint64_t{1};
            for (const auto& track : tracks) {
                common = common / std::gcd(common, track.timescale) * track.timescale;
                if (common > widest_field) {
                    return largest;
                }
            }

            return common;
        }

        auto trak_box(const written_track& track, std::uint64_t number, std::uint64_t movie_scale,
                      const trak_parts& parts) -> std::vector<std::byte> {
            const auto duration = in_movie(track, movie_scale, parts.presentation);
            const auto width = duration > widest_field ? 8uz : 4uz;
            auto tkhd = std::vector<std::byte>{};
            detail::append_big_endian(
                tkhd, (width == 8 ? version_1 : 0) | track_in_movie | (track.enabled ? track_enabled : 0), 4);
            tkhd.resize(tkhd.size() + (width * 2));
            detail::append_big_endian(tkhd, number, 4);
            detail::append_big_endian(tkhd, 0, 4);
            detail::append_big_endian(tkhd, duration, width);
            tkhd.resize(tkhd.size() + 10);
            detail::append_big_endian(tkhd, track.group, 2);
            detail::append_big_endian(tkhd, track.sound ? unity_volume : 0, 2);
            tkhd.resize(tkhd.size() + 2);
            append_matrix(tkhd, track.turn);
            detail::append_big_endian(tkhd, std::uint64_t{track.width} << 16, 4);
            detail::append_big_endian(tkhd, std::uint64_t{track.height} << 16, 4);

            const auto edit_wide = std::ranges::any_of(parts.edits, [&](const edit& entry) -> bool {
                return in_movie(track, movie_scale, entry.duration) > widest_field ||
                       (entry.start && *entry.start > latest_offset);
            });
            const auto edit_width = edit_wide ? 8uz : 4uz;
            auto elst = std::vector<std::byte>{};
            detail::append_big_endian(elst, edit_width == 8 ? version_1 : 0, 4);
            detail::append_big_endian(elst, parts.edits.size(), 4);
            for (const auto& entry : parts.edits) {
                detail::append_big_endian(elst, in_movie(track, movie_scale, entry.duration), edit_width);
                detail::append_big_endian(
                    elst, entry.start ? *entry.start : std::numeric_limits<std::uint64_t>::max(), edit_width);
                detail::append_big_endian(elst, unity, 4);
            }

            auto language = undetermined_language;
            auto elng = std::vector<std::byte>{};
            if (track.language) {
                const auto& tag = *track.language;
                const auto lower = [](char letter) -> bool { return letter >= 'a' && letter <= 'z'; };
                if (tag.size() == 3 && std::ranges::all_of(tag, lower)) {
                    language = 0;
                    for (const auto letter : tag) {
                        language = (language << 5) | static_cast<std::uint64_t>(letter - 0x60);
                    }
                } else {
                    elng = boxed("elng", {no_flags, std::as_bytes(std::span{tag}), terminator});
                }
            }

            const auto media_width = parts.media_duration > widest_field ? 8uz : 4uz;
            auto mdhd = std::vector<std::byte>{};
            detail::append_big_endian(mdhd, media_width == 8 ? version_1 : 0, 4);
            mdhd.resize(mdhd.size() + (media_width * 2));
            detail::append_big_endian(mdhd, track.timescale, 4);
            detail::append_big_endian(mdhd, parts.media_duration, media_width);
            detail::append_big_endian(mdhd, language, 2);
            detail::append_big_endian(mdhd, 0, 2);

            auto hdlr = std::vector<std::byte>(8);
            hdlr.append_range(std::as_bytes(std::span{std::string_view{track.sound ? "soun" : "vide"}}));
            hdlr.resize(hdlr.size() + 12);
            hdlr.append_range(std::as_bytes(std::span{track.name}));
            hdlr.append_range(terminator);

            auto header = std::vector<std::byte>{};
            if (track.sound) {
                header = boxed("smhd", {no_flags, no_flags});
            } else {
                auto vmhd = std::vector<std::byte>{};
                detail::append_big_endian(vmhd, 1, 4);
                vmhd.resize(vmhd.size() + 8);
                header = boxed("vmhd", {vmhd});
            }

            auto url = std::vector<std::byte>{};
            detail::append_big_endian(url, 1, 4);
            auto dref = std::vector<std::byte>{};
            detail::append_big_endian(dref, 0, 4);
            detail::append_big_endian(dref, 1, 4);

            auto stsd = std::vector<std::byte>{};
            detail::append_big_endian(
                stsd, track.sound && track.sound->sound.rate > widest_rate ? version_1 : 0, 4);
            detail::append_big_endian(stsd, 1, 4);

            const auto minf =
                boxed("minf", {
                                  header,
                                  boxed("dinf", {boxed("dref", {dref, boxed("url ", {url})})}),
                                  boxed("stbl", {boxed("stsd", {stsd, track.entry}), parts.tables}),
                              });
            return boxed(
                "trak",
                {
                    boxed("tkhd", {tkhd}),
                    parts.edits.empty() ? std::vector<std::byte>{} : boxed("edts", {boxed("elst", {elst})}),
                    boxed("mdia", {boxed("mdhd", {mdhd}), boxed("hdlr", {hdlr}), elng, minf}),
                });
        }

        auto movie_box(std::uint64_t movie_scale, std::uint64_t duration,
                       std::span<const std::vector<std::byte>> traks, std::span<const std::byte> extension)
            -> std::vector<std::byte> {
            const auto width = duration > widest_field ? 8uz : 4uz;
            auto mvhd = std::vector<std::byte>{};
            detail::append_big_endian(mvhd, width == 8 ? version_1 : 0, 4);
            mvhd.resize(mvhd.size() + (width * 2));
            detail::append_big_endian(mvhd, movie_scale, 4);
            detail::append_big_endian(mvhd, duration, width);
            detail::append_big_endian(mvhd, unity, 4);
            detail::append_big_endian(mvhd, unity_volume, 2);
            mvhd.resize(mvhd.size() + 10);
            append_matrix(mvhd, turns.front().first);
            mvhd.resize(mvhd.size() + 24);
            detail::append_big_endian(mvhd, traks.size() + 1, 4);

            auto body = boxed("mvhd", {mvhd});
            for (const auto& trak : traks) {
                body.append_range(trak);
            }
            body.append_range(extension);
            return boxed("moov", {body});
        }

        auto chunk_runs(std::span<const chunk> chunks) -> std::vector<std::byte> {
            auto runs = chunks | std::views::chunk_by([](const chunk& left, const chunk& right) -> bool {
                            return left.count == right.count;
                        });
            auto stsc = std::vector<std::byte>{};
            detail::append_big_endian(stsc, 0, 4);
            detail::append_big_endian(stsc, static_cast<std::uint64_t>(std::ranges::distance(runs)), 4);
            auto first_chunk = 1uz;
            for (const auto run : runs) {
                detail::append_big_endian(stsc, first_chunk, 4);
                detail::append_big_endian(stsc, run.front().count, 4);
                detail::append_big_endian(stsc, 1, 4);
                first_chunk += std::ranges::size(run);
            }

            return boxed("stsc", {stsc});
        }

        auto chunk_table(std::span<const chunk> chunks) -> std::vector<std::byte> {
            return detail::chunk_offsets(chunks | std::views::transform(&chunk::offset) |
                                         std::ranges::to<std::vector>());
        }

        auto video_parts(const written_track& track, std::span<const written_sample> samples,
                         std::optional<media::ticks> last_duration, std::span<const chunk> chunks)
            -> std::expected<trak_parts, rei::error> {
            const auto unit = track.unit;
            if (samples.size() == 1 && !last_duration) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    "the track's one sample has no duration, and there is no sample before it to take one "
                    "from",
                });
            }

            auto decodes = std::vector<media::ticks>{};
            if (samples.empty() || samples.front().decode_time) {
                decodes = samples | std::views::transform([](const written_sample& item) -> media::ticks {
                              return *item.decode_time;
                          }) |
                          std::ranges::to<std::vector>();
            } else {
                auto shown =
                    samples | std::views::transform(&written_sample::time) | std::ranges::to<std::vector>();
                std::ranges::sort(shown);
                auto amount = media::ticks{};
                for (auto i = 0uz; i < samples.size(); i++) {
                    amount = std::max(amount, shown[i] - samples[i].time);
                }
                decodes =
                    shown |
                    std::views::transform([&](media::ticks time) -> media::ticks { return time - amount; }) |
                    std::ranges::to<std::vector>();
            }

            auto deltas = std::vector<std::uint64_t>{};
            auto offsets = std::vector<std::uint64_t>{};
            auto sizes = std::vector<std::byte>{};
            auto keys = std::vector<std::byte>{};
            auto key_count = 0uz;
            auto latest = 0uz;
            for (auto i = 0uz; i < samples.size(); i++) {
                const auto& item = samples[i];
                if (i + 1 < samples.size()) {
                    const auto apart = static_cast<std::uint64_t>(decodes[i + 1] - decodes[i]);
                    if (apart > widest_field / unit) {
                        return std::unexpected(rei::error{
                            media::error_code::limit_exceeded,
                            std::format("the decode times derived for samples {} and {} are {} ticks apart, "
                                        "more than the {} an MP4 sample's duration holds",
                                        i + 1, i + 2, apart, widest_field / unit),
                        });
                    }

                    deltas.push_back(apart * unit);
                } else {
                    deltas.push_back(last_duration ? static_cast<std::uint64_t>(*last_duration) * unit
                                                   : deltas.back());
                }

                const auto shown_after = static_cast<std::uint64_t>(item.time - decodes[i]);
                if (shown_after > latest_offset / unit) {
                    return std::unexpected(rei::error{
                        media::error_code::limit_exceeded,
                        std::format("sample {} is shown {} ticks after the decode time derived for it, more "
                                    "than the {} an MP4 composition offset holds",
                                    i + 1, shown_after, latest_offset / unit),
                    });
                }

                offsets.push_back(shown_after * unit);
                detail::append_big_endian(sizes, item.size, 4);
                if (item.key) {
                    detail::append_big_endian(keys, i + 1, 4);
                    key_count++;
                }
                if (item.time >= samples[latest].time) {
                    latest = i;
                }
            }

            const auto end = samples.empty()
                                 ? std::uint64_t{}
                                 : (static_cast<std::uint64_t>(samples[latest].time) * unit) + deltas[latest];
            if (end > static_cast<std::uint64_t>(std::numeric_limits<media::ticks>::max()) ||
                media::time_base{
                    .numerator = 1,
                    .denominator = static_cast<std::uint32_t>(track.timescale),
                }
                        .to_duration(static_cast<media::ticks>(end)) == std::chrono::nanoseconds::max()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the frame shown last, at {} ticks, lasts {} ticks, past the 292 years rei's "
                                "times hold",
                                samples[latest].time, deltas[latest] / unit),
                });
            }

            auto edits = std::vector<edit>{};
            auto media_duration = std::uint64_t{};
            if (!samples.empty()) {
                const auto first = decodes.front() * static_cast<media::ticks>(unit);
                media_duration = ((static_cast<std::uint64_t>(decodes.back()) -
                                   static_cast<std::uint64_t>(decodes.front())) *
                                  unit) +
                                 deltas.back();
                if (first < 0) {
                    edits.push_back(
                        {.duration = end, .start = std::uint64_t{} - static_cast<std::uint64_t>(first)});
                } else if (first > 0) {
                    const auto shown = static_cast<std::uint64_t>(
                                           std::ranges::min(samples, {}, &written_sample::time).time) *
                                       unit;
                    edits.push_back({.duration = shown, .start = std::nullopt});
                    edits.push_back(
                        {.duration = end - shown, .start = shown - static_cast<std::uint64_t>(first)});
                }
            }

            const auto movie_duration = edits.empty() ? media_duration : end;
            auto stss = std::vector<std::byte>{};
            if (key_count != samples.size()) {
                detail::append_big_endian(stss, 0, 4);
                detail::append_big_endian(stss, key_count, 4);
                stss.append_range(keys);
            }

            auto stsz = std::vector<std::byte>{};
            detail::append_big_endian(stsz, 0, 8);
            detail::append_big_endian(stsz, samples.size(), 4);
            stsz.append_range(sizes);

            const auto composed =
                std::ranges::any_of(offsets, [](std::uint64_t offset) -> bool { return offset != 0; });
            auto tables = boxed("stts", {run_table(deltas)});
            tables.append_range(stss.empty() ? std::vector<std::byte>{} : boxed("stss", {stss}));
            tables.append_range(composed ? boxed("ctts", {run_table(offsets)}) : std::vector<std::byte>{});
            tables.append_range(chunk_runs(chunks));
            tables.append_range(boxed("stsz", {stsz}));
            tables.append_range(chunk_table(chunks));
            return trak_parts{
                .tables = std::move(tables),
                .edits = std::move(edits),
                .media_duration = media_duration,
                .presentation = movie_duration,
            };
        }

        auto roll_tables(std::span<const std::uint64_t> lengths, std::uint64_t preroll, std::size_t before,
                         std::uint64_t local) -> std::vector<std::byte> {
            if (preroll == 0) {
                return {};
            }

            auto distances = std::vector<std::uint64_t>(lengths.size());
            auto start = 0uz;
            auto covered = std::uint64_t{};
            for (auto i = 1uz; i < lengths.size(); i++) {
                covered += lengths[i - 1];
                while (start + 1 < i && covered - lengths[start] >= preroll) {
                    covered -= lengths[start];
                    start++;
                }
                if (covered >= preroll && i - start <= farthest_roll) {
                    distances[i] = i - start;
                }
            }

            auto rolls = std::vector<std::uint64_t>{};
            auto members = std::vector<std::byte>{};
            auto runs = std::span{distances}.subspan(before) | std::views::chunk_by(std::ranges::equal_to{});
            for (const auto run : runs) {
                auto group = std::uint64_t{};
                if (run.front() != 0) {
                    auto known = std::ranges::find(rolls, run.front());
                    if (known == rolls.end()) {
                        rolls.push_back(run.front());
                        known = std::prev(rolls.end());
                    }

                    group = local + static_cast<std::uint64_t>(known - rolls.begin()) + 1;
                }

                detail::append_big_endian(members, std::ranges::size(run), 4);
                detail::append_big_endian(members, group, 4);
            }
            if (rolls.empty()) {
                return {};
            }

            auto descriptions = std::vector<std::byte>{};
            detail::append_big_endian(descriptions, version_1, 4);
            descriptions.append_range(std::as_bytes(std::span{std::string_view{"roll"}}));
            detail::append_big_endian(descriptions, 2, 4);
            detail::append_big_endian(descriptions, rolls.size(), 4);
            for (const auto roll : rolls) {
                detail::append_big_endian(descriptions, (std::uint64_t{1} << 16) - roll, 2);
            }

            auto grouping = std::vector<std::byte>{};
            detail::append_big_endian(grouping, 0, 4);
            grouping.append_range(std::as_bytes(std::span{std::string_view{"roll"}}));
            detail::append_big_endian(grouping, static_cast<std::uint64_t>(std::ranges::distance(runs)), 4);
            grouping.append_range(members);

            auto tables = boxed("sgpd", {descriptions});
            tables.append_range(boxed("sbgp", {grouping}));
            return tables;
        }

        auto sound_parts(const stored_track& stored) -> std::expected<trak_parts, rei::error> {
            const auto& track = stored.track;
            if (awaits_record(track)) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    "the ac3 track has no config and no packet, and its dac3 record is made from the first "
                    "packet",
                });
            }

            auto stts = std::vector<std::byte>{};
            auto stsz = std::vector<std::byte>{};
            auto groups = std::vector<std::byte>{};
            auto media_duration = std::uint64_t{};
            if (track.frame_bytes != 0) {
                detail::append_big_endian(stts, 0, 4);
                detail::append_big_endian(stts, stored.frames == 0 ? 0 : 1, 4);
                if (stored.frames != 0) {
                    detail::append_big_endian(stts, stored.frames, 4);
                    detail::append_big_endian(stts, 1, 4);
                }

                detail::append_big_endian(stsz, 0, 4);
                detail::append_big_endian(stsz, track.frame_bytes, 4);
                detail::append_big_endian(stsz, stored.frames, 4);
                media_duration = stored.frames;
            } else {
                const auto& samples = stored.samples;
                auto deltas = std::vector<std::uint64_t>{};
                detail::append_big_endian(stsz, 0, 8);
                detail::append_big_endian(stsz, samples.size(), 4);
                for (auto i = 0uz; i < samples.size(); i++) {
                    deltas.push_back(i + 1 < samples.size()
                                         ? static_cast<std::uint64_t>(samples[i + 1].time - samples[i].time)
                                         : static_cast<std::uint64_t>(stored.length));
                    media_duration += deltas.back();
                    detail::append_big_endian(stsz, samples[i].size, 4);
                }

                stts = run_table(deltas);
                if (track.kind.codec == "aac" || track.kind.codec == "opus") {
                    groups = roll_tables(deltas, static_cast<std::uint64_t>(detail::preroll_of(*track.sound)),
                                         0, 0);
                }
            }

            auto edits = std::vector<edit>{};
            auto presentation = std::uint64_t{};
            if (stored.first) {
                const auto first = *stored.first;
                const auto end = static_cast<std::uint64_t>(std::max(stored.end, media::ticks{}));
                if (first < 0) {
                    edits.push_back(
                        {.duration = end, .start = std::uint64_t{} - static_cast<std::uint64_t>(first)});
                } else if (first > 0) {
                    edits.push_back({.duration = static_cast<std::uint64_t>(first), .start = std::nullopt});
                    edits.push_back({.duration = end - static_cast<std::uint64_t>(first), .start = 0});
                } else if (end != media_duration) {
                    edits.push_back({.duration = end, .start = 0});
                }

                presentation = end;
            }

            auto tables = boxed("stts", {stts});
            tables.append_range(chunk_runs(stored.chunks));
            tables.append_range(boxed("stsz", {stsz}));
            tables.append_range(chunk_table(stored.chunks));
            tables.append_range(groups);
            return trak_parts{
                .tables = std::move(tables),
                .edits = std::move(edits),
                .media_duration = media_duration,
                .presentation = presentation,
            };
        }

        auto plain_movie(std::span<const stored_track> tracks, std::uint64_t file_size)
            -> std::expected<std::vector<std::byte>, rei::error> {
            const auto written =
                tracks | std::views::transform(&stored_track::track) | std::ranges::to<std::vector>();
            const auto movie_scale = movie_scale_of(written);
            auto traks = std::vector<std::vector<std::byte>>{};
            auto duration = std::uint64_t{};
            for (auto i = 0uz; i < tracks.size(); i++) {
                const auto& stored = tracks[i];
                const auto& track = stored.track;
                const auto parts =
                    track.sound ? sound_parts(stored)
                                : video_parts(track, stored.samples, stored.last_duration, stored.chunks);
                if (!parts) {
                    return std::unexpected(in_track(parts.error(), i, tracks.size()));
                }

                traks.push_back(trak_box(track, i + 1, movie_scale, *parts));
                duration = std::max(duration, in_movie(track, movie_scale, parts->presentation));
            }

            auto moov = movie_box(movie_scale, duration, traks, {});
            if (moov.size() - 8 > moov_limit(file_size)) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the moov box would hold {} bytes, more than the {} rei reads",
                                moov.size() - 8, moov_limit(file_size)),
                });
            }

            return moov;
        }

        auto check_picture(const stored_track& stored, const media::packet& packet)
            -> std::expected<std::optional<media::ticks>, rei::error> {
            if (packet.time < 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the packet's time is {} ticks, before the stream's start, where an MP4 edit "
                                "list would "
                                "hide it",
                                packet.time),
                });
            }
            if (packet.duration) {
                const auto length = *packet.duration;
                if (length < 0) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format("the packet's duration is {} ticks", length),
                    });
                }
                if (length > std::numeric_limits<media::ticks>::max() - packet.time ||
                    stored.track.base.to_duration(packet.time + length) == std::chrono::nanoseconds::max()) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format("the packet ends {} + {} ticks into the stream, past the 292 years rei's "
                                    "times hold",
                                    packet.time, length),
                    });
                }
                if (std::cmp_greater(length, widest_field / stored.track.unit)) {
                    return std::unexpected(rei::error{
                        media::error_code::limit_exceeded,
                        std::format(
                            "the packet lasts {} ticks, more than the {} an MP4 sample's duration holds",
                            length, widest_field / stored.track.unit),
                    });
                }
            } else if (stored.track.base.to_duration(packet.time) == std::chrono::nanoseconds::max()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format(
                        "the packet starts {} ticks into the stream, past the 292 years rei's times hold",
                        packet.time),
                });
            }

            auto decode_time = packet.decode_time;
            if (!decode_time && stored.track.kind.codec == "av1") {
                decode_time = packet.time;
            }
            if (!stored.samples.empty() &&
                stored.samples.back().decode_time.has_value() != decode_time.has_value()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    decode_time
                        ? std::format(
                              "the packet decodes at {} ticks, but the packets before it have no decode "
                              "time, "
                              "and the writer derives the decode times of a stream whose packets give none",
                              *decode_time)
                        : std::format(
                              "the packet at time {} has no decode time, but the packets before it have one, "
                              "and the writer takes the decode times of a stream whose packets give them",
                              packet.time),
                });
            }

            if (decode_time) {
                const auto decode = *decode_time;
                if (decode > packet.time) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format("the packet's time of {} ticks is before its decode time of {}",
                                    packet.time, decode),
                    });
                }

                const auto shown_after =
                    static_cast<std::uint64_t>(packet.time) - static_cast<std::uint64_t>(decode);
                if (stored.track.kind.codec == "av1" && shown_after != 0) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format(
                            "the av1 packet's time of {} ticks isn't its decode time of {}, and AV1 in "
                            "MP4 has no composition offsets",
                            packet.time, decode),
                    });
                }
                if (shown_after > latest_offset / stored.track.unit) {
                    return std::unexpected(rei::error{
                        media::error_code::limit_exceeded,
                        std::format(
                            "the packet is shown {} ticks after it is decoded, more than the {} an MP4 "
                            "composition offset holds",
                            shown_after, latest_offset / stored.track.unit),
                    });
                }

                if (!stored.samples.empty()) {
                    const auto before = *stored.samples.back().decode_time;
                    if (decode < before) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_argument,
                            packet.decode_time
                                ? std::format(
                                      "the packet decodes at {} ticks, before the packet before it at {}",
                                      decode, before)
                                : std::format(
                                      "the av1 packet's time of {} ticks is before the time of the packet "
                                      "before it, {}, and AV1 in MP4 has no composition offsets",
                                      decode, before),
                        });
                    }

                    const auto after =
                        static_cast<std::uint64_t>(decode) - static_cast<std::uint64_t>(before);
                    if (after > widest_field / stored.track.unit) {
                        return std::unexpected(rei::error{
                            media::error_code::limit_exceeded,
                            std::format("the packet decodes {} ticks after the packet before it, more than "
                                        "the {} an MP4 "
                                        "sample's duration holds",
                                        after, widest_field / stored.track.unit),
                        });
                    }
                }
            }

            if (packet.data.size() > widest_field) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the packet holds {} bytes, more than the {} an MP4 sample holds",
                                packet.data.size(), widest_field),
                });
            }

            return decode_time;
        }

        auto check_sound(const stored_track& stored, const media::packet& packet)
            -> std::expected<sound_packet, rei::error> {
            const auto& track = stored.track;
            const auto starts = track.base.to_duration(packet.time);
            if (starts == std::chrono::nanoseconds::max() || starts == std::chrono::nanoseconds::min()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format(
                        "the packet starts {} ticks into the stream, past the 292 years rei's times hold",
                        packet.time),
                });
            }
            if (packet.data.size() > widest_field) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the packet holds {} bytes, more than the {} an MP4 sample holds",
                                packet.data.size(), widest_field),
                });
            }

            auto frames = std::uint64_t{1};
            auto length = detail::packet_length(*track.sound, packet.data);
            if (track.frame_bytes != 0) {
                if (packet.data.empty() || packet.data.size() % track.frame_bytes != 0) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format(
                            "the packet holds {} bytes, not a whole number of {}-byte frames, one or more",
                            packet.data.size(), track.frame_bytes),
                    });
                }

                frames = packet.data.size() / track.frame_bytes;
                length = static_cast<media::ticks>(frames);
            }

            const auto heard = packet.duration ? packet.duration : length;
            if (!heard) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the packet has no duration, and rei can't tell how long a {} packet is",
                                track.sound->codec),
                });
            }
            if (*heard < 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the packet's duration is {} ticks", *heard),
                });
            }

            const auto full = length.value_or(*heard);
            if (*heard > full) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the packet lasts {} samples, more than the {} it decodes to", *heard, full),
                });
            }
            if (track.frame_bytes == 0 && std::cmp_greater(full, widest_field)) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format(
                        "the packet decodes to {} samples, more than the {} an MP4 sample's duration holds",
                        full, widest_field),
                });
            }
            if ((packet.time > 0 && *heard > std::numeric_limits<media::ticks>::max() - packet.time) ||
                track.base.to_duration(packet.time + *heard) == std::chrono::nanoseconds::max()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format(
                        "the packet ends {} + {} ticks into the stream, past the 292 years rei's times hold",
                        packet.time, *heard),
                });
            }

            if (stored.first) {
                const auto before = stored.last_time;
                if (stored.cut) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format(
                            "the packet before it, at {} samples, is heard for less than it decodes to, "
                            "and MP4 cuts a track's last packet only",
                            before),
                    });
                }
                if (packet.time < before) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format("the packet starts at {} samples, before the packet before it at {}",
                                    packet.time, before),
                    });
                }
                if (track.frame_bytes != 0 && packet.time != stored.end) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format(
                            "the packet starts at {} samples, where the PCM packet before it ends at {}, and "
                            "MP4 holds PCM frames back to back",
                            packet.time, stored.end),
                    });
                }

                const auto apart = packet.time - before;
                if (std::cmp_greater(apart, widest_field)) {
                    return std::unexpected(rei::error{
                        media::error_code::limit_exceeded,
                        std::format(
                            "the packet starts {} samples after the sample before it, more than the {} an "
                            "MP4 sample's duration holds",
                            apart, widest_field),
                    });
                }
            }
            if (track.frame_bytes != 0 && frames > widest_field - stored.frames) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format(
                        "the track holds {} PCM frames already, and an MP4 sample table counts {} at most",
                        stored.frames, widest_field),
                });
            }

            return sound_packet{
                .length = full,
                .heard = *heard,
                .frames = frames,
            };
        }

        struct fragment_track {
            stored_track stored;
            media::ticks shift;
            std::vector<pending_sample> pending;
            std::vector<std::byte> payload;
            std::optional<media::ticks> last_decode;
            std::optional<media::ticks> last_delta;
            std::vector<std::uint64_t> rolled;
            std::vector<placed_fragment> placed;
        };

        auto check_fragment_picture(const fragment_track& current, const media::packet& packet)
            -> std::expected<media::ticks, rei::error> {
            const auto& track = current.stored.track;
            const auto unit = track.unit;
            if (packet.time < 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the packet's time is {} ticks, before the stream's start, where an MP4 edit "
                                "list would hide it",
                                packet.time),
                });
            }
            if (packet.data.size() > widest_field) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the packet holds {} bytes, more than the {} an MP4 sample holds",
                                packet.data.size(), widest_field),
                });
            }
            if (packet.duration) {
                const auto length = *packet.duration;
                if (length < 0) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format("the packet's duration is {} ticks", length),
                    });
                }
                if (length > std::numeric_limits<media::ticks>::max() - packet.time ||
                    track.base.to_duration(packet.time + length) == std::chrono::nanoseconds::max()) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format("the packet ends {} + {} ticks into the stream, past the 292 years rei's "
                                    "times hold",
                                    packet.time, length),
                    });
                }
                if (std::cmp_greater(length, widest_field / unit)) {
                    return std::unexpected(rei::error{
                        media::error_code::limit_exceeded,
                        std::format("the packet lasts {} ticks, more than the {} an MP4 sample's duration "
                                    "holds",
                                    length, widest_field / unit),
                    });
                }
            } else if (track.base.to_duration(packet.time) == std::chrono::nanoseconds::max()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the packet starts {} ticks into the stream, past the 292 years rei's times "
                                "hold",
                                packet.time),
                });
            }

            const auto decode = packet.decode_time.value_or(packet.time);
            if (decode > packet.time) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the packet's time of {} ticks is before its decode time of {}", packet.time,
                                decode),
                });
            }

            const auto shown_after =
                static_cast<std::uint64_t>(packet.time) - static_cast<std::uint64_t>(decode);
            if (track.kind.codec == "av1" && shown_after != 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the av1 packet's time of {} ticks isn't its decode time of {}, and AV1 in "
                                "MP4 has no composition offsets",
                                packet.time, decode),
                });
            }
            if (shown_after > latest_offset / unit) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the packet is shown {} ticks after it is decoded, more than the {} an MP4 "
                                "composition offset holds",
                                shown_after, latest_offset / unit),
                });
            }

            if (current.last_decode) {
                const auto before = *current.last_decode;
                if (decode < before && packet.decode_time) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format("the packet decodes at {} ticks, before the packet before it at {}",
                                    decode, before),
                    });
                }
                if (decode < before && track.kind.codec == "av1") {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format("the av1 packet's time of {} ticks is before the time of the packet "
                                    "before it, {}, and AV1 in MP4 has no composition offsets",
                                    decode, before),
                    });
                }
                if (decode < before) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format("the packet has no decode time and its time of {} ticks is before the "
                                    "packet before it at {}, and a fragmented MP4 is written as it goes and "
                                    "derives no decode times: plain MP4 derives them at close, and "
                                    "Matroska needs none",
                                    decode, before),
                    });
                }

                const auto after = static_cast<std::uint64_t>(decode) - static_cast<std::uint64_t>(before);
                if (after > widest_field / unit) {
                    return std::unexpected(rei::error{
                        media::error_code::limit_exceeded,
                        std::format("the packet decodes {} ticks after the packet before it, more than the "
                                    "{} an MP4 sample's duration holds",
                                    after, widest_field / unit),
                    });
                }
            }

            return decode;
        }

        struct fragment_writer {
            media::file_sink sink;
            std::vector<fragment_track> tracks;
            std::vector<std::byte> head;
            std::optional<std::size_t> leading;
            std::optional<std::chrono::nanoseconds> due;
            std::uint64_t held;
            std::uint64_t end;
            std::uint64_t moofs;
            std::size_t indexed;
            bool keep;
            bool restate;

            [[nodiscard]] auto header() const -> std::vector<std::byte> {
                const auto written = tracks |
                                     std::views::transform([](const fragment_track& item) -> written_track {
                                         return item.stored.track;
                                     }) |
                                     std::ranges::to<std::vector>();
                const auto movie_scale = movie_scale_of(written);
                auto traks = std::vector<std::vector<std::byte>>{};
                auto extensions = std::vector<std::byte>{};
                for (auto i = 0uz; i < tracks.size(); i++) {
                    const auto& item = tracks[i];
                    const auto& track = item.stored.track;
                    auto edits = std::vector<edit>{};
                    if (item.shift > 0) {
                        edits.push_back(
                            {.duration = 0, .start = static_cast<std::uint64_t>(item.shift) * track.unit});
                    }

                    auto tables = boxed("stts", {run_table({})});
                    tables.append_range(boxed("stsc", {run_table({})}));
                    tables.append_range(boxed("stsz", {std::vector<std::byte>(12)}));
                    tables.append_range(boxed("stco", {run_table({})}));
                    traks.push_back(trak_box(track, i + 1, movie_scale,
                                             {
                                                 .tables = std::move(tables),
                                                 .edits = std::move(edits),
                                                 .media_duration = 0,
                                                 .presentation = 0,
                                             }));

                    auto trex = std::vector<std::byte>{};
                    detail::append_big_endian(trex, 0, 4);
                    detail::append_big_endian(trex, i + 1, 4);
                    detail::append_big_endian(trex, 1, 4);
                    trex.resize(trex.size() + 12);
                    extensions.append_range(boxed("trex", {trex}));
                }

                auto bytes = head;
                bytes.append_range(movie_box(movie_scale, 0, traks, boxed("mvex", {extensions})));
                return bytes;
            }

            auto write_fragment(std::span<const media::ticks> closings) -> std::expected<void, rei::error> {
                auto bytes = end == 0 ? header() : std::vector<std::byte>{};
                const auto filled = std::views::iota(0uz, tracks.size()) |
                                    std::views::filter([&](std::size_t index) -> bool {
                                        return !tracks[index].pending.empty();
                                    }) |
                                    std::ranges::to<std::vector>();
                auto runs = std::vector<std::vector<std::byte>>{};
                auto rolls = std::vector<std::vector<std::byte>>{};
                auto histories = std::vector<std::vector<std::uint64_t>>{};
                for (const auto index : filled) {
                    const auto& item = tracks[index];
                    const auto& track = item.stored.track;
                    const auto& pending = item.pending;
                    const auto unit = track.unit;
                    const auto composed =
                        std::ranges::any_of(pending, [](const pending_sample& sample) -> bool {
                            return sample.time != sample.decode_time;
                        });
                    const auto rolling = track.kind.codec == "aac" || track.kind.codec == "opus";
                    auto rows = std::vector<std::byte>{};
                    auto lengths = item.rolled;
                    for (auto i = 0uz; i < pending.size(); i++) {
                        const auto& sample = pending[i];
                        const auto delta = i + 1 < pending.size()
                                               ? pending[i + 1].decode_time - sample.decode_time
                                               : closings[index];
                        detail::append_big_endian(rows, static_cast<std::uint64_t>(delta) * unit, 4);
                        detail::append_big_endian(rows, sample.size, 4);
                        if (!track.sound) {
                            detail::append_big_endian(rows, sample.key ? 0 : sample_non_sync, 4);
                        }
                        if (composed) {
                            detail::append_big_endian(
                                rows, static_cast<std::uint64_t>(sample.time - sample.decode_time) * unit, 4);
                        }
                        if (rolling) {
                            lengths.push_back(static_cast<std::uint64_t>(delta));
                        }
                    }

                    auto run = std::vector<std::byte>{};
                    const auto columns = track.sound ? trun_durations | trun_sizes
                                                     : trun_durations | trun_sizes | trun_flags |
                                                           (composed ? trun_offsets : 0);
                    detail::append_big_endian(run, trun_data_offset | columns, 4);
                    detail::append_big_endian(run, pending.size(), 4);
                    runs.push_back(std::move(run));
                    runs.push_back(std::move(rows));

                    auto roll = std::vector<std::byte>{};
                    if (rolling) {
                        const auto preroll = static_cast<std::uint64_t>(detail::preroll_of(*track.sound));
                        roll = roll_tables(lengths, preroll, item.rolled.size(), local_group);
                        auto kept = 0uz;
                        auto covered = std::uint64_t{};
                        while (kept < lengths.size() && kept < farthest_roll && covered < preroll) {
                            covered += lengths[lengths.size() - 1 - kept];
                            kept++;
                        }

                        lengths.erase(lengths.begin(), lengths.end() - static_cast<std::ptrdiff_t>(kept));
                    }

                    rolls.push_back(std::move(roll));
                    histories.push_back(std::move(lengths));
                }

                const auto moof_with = [&](std::span<const std::uint64_t> offsets) -> std::vector<std::byte> {
                    auto mfhd = std::vector<std::byte>{};
                    detail::append_big_endian(mfhd, 0, 4);
                    detail::append_big_endian(mfhd, moofs + 1, 4);
                    auto parts = std::vector<std::vector<std::byte>>{boxed("mfhd", {mfhd})};
                    for (auto k = 0uz; k < filled.size(); k++) {
                        const auto& item = tracks[filled[k]];
                        auto tfhd = std::vector<std::byte>{};
                        detail::append_big_endian(tfhd, tfhd_base_is_moof, 4);
                        detail::append_big_endian(tfhd, filled[k] + 1, 4);
                        auto tfdt = std::vector<std::byte>{};
                        detail::append_big_endian(tfdt, version_1, 4);
                        detail::append_big_endian(
                            tfdt,
                            static_cast<std::uint64_t>(item.pending.front().decode_time + item.shift) *
                                item.stored.track.unit,
                            8);
                        auto offset = std::vector<std::byte>{};
                        detail::append_big_endian(offset, offsets[k], 4);
                        parts.push_back(
                            boxed("traf", {
                                              boxed("tfhd", {tfhd}),
                                              boxed("tfdt", {tfdt}),
                                              boxed("trun", {runs[2 * k], offset, runs[(2 * k) + 1]}),
                                              rolls[k],
                                          }));
                    }

                    auto moof = std::vector<std::byte>{};
                    for (const auto& part : parts) {
                        moof.append_range(part);
                    }

                    return boxed("moof", {moof});
                };

                if (!filled.empty()) {
                    const auto header = detail::mdat_header(held);
                    auto offsets = std::vector<std::uint64_t>(filled.size());
                    auto data = moof_with(offsets).size() + header.size();
                    for (auto k = 0uz; k < filled.size(); k++) {
                        offsets[k] = data;
                        data += tracks[filled[k]].payload.size();
                    }

                    const auto moof = moof_with(offsets);
                    const auto placed_at = end + bytes.size();
                    bytes.append_range(moof);
                    bytes.append_range(header);
                    for (const auto index : filled) {
                        bytes.append_range(tracks[index].payload);
                    }
                    if (auto written = sink.write(end, bytes); !written) {
                        return written;
                    }

                    for (auto k = 0uz; k < filled.size(); k++) {
                        auto& item = tracks[filled[k]];
                        const auto pcm = item.stored.track.frame_bytes != 0;
                        item.placed.push_back({
                            .moof = placed_at,
                            .data = placed_at + offsets[k],
                            .time = item.pending.front().time,
                            .count = pcm ? item.payload.size() / item.stored.track.frame_bytes
                                         : item.pending.size(),
                            .traf = k + 1,
                            .key = item.pending.front().key,
                        });
                        item.rolled = std::move(histories[k]);
                        item.pending.clear();
                        item.payload.clear();
                    }

                    moofs++;
                } else if (auto written = sink.write(end, bytes); !written) {
                    return written;
                }

                held = 0;
                due.reset();
                end += bytes.size();
                return {};
            }

            [[nodiscard]] auto closings_at(std::chrono::nanoseconds cut) const -> std::vector<media::ticks> {
                return tracks | std::views::transform([&](const fragment_track& item) -> media::ticks {
                           const auto& stored = item.stored;
                           const auto& track = stored.track;
                           if (item.pending.empty()) {
                               return 0;
                           }
                           if (track.sound) {
                               return track.frame_bytes != 0
                                          ? static_cast<media::ticks>(item.pending.back().size /
                                                                      track.frame_bytes)
                                          : stored.end - stored.last_time;
                           }

                           const auto known = stored.last_duration.or_else(
                               [&] -> std::optional<media::ticks> { return item.last_delta; });
                           const auto left = track.base.to_ticks(cut) - item.pending.back().decode_time;
                           return std::clamp(known.value_or(left), media::ticks{},
                                             static_cast<media::ticks>(widest_field / track.unit));
                       }) |
                       std::ranges::to<std::vector>();
            }

            auto take(const media::packet& packet, std::size_t index) -> std::expected<void, rei::error> {
                auto& current = tracks[index];
                auto& stored = current.stored;
                const auto& track = stored.track;
                const auto pcm = track.frame_bytes != 0;
                auto sound = std::optional<sound_packet>{};
                auto decode = packet.time;
                if (track.sound) {
                    auto checked = check_sound(stored, packet);
                    if (!checked) {
                        return std::unexpected(in_track(checked.error(), index, tracks.size()));
                    }

                    sound = *checked;
                } else {
                    auto checked = check_fragment_picture(current, packet);
                    if (!checked) {
                        return std::unexpected(in_track(checked.error(), index, tracks.size()));
                    }

                    decode = *checked;
                }

                auto record = record_of(track, packet.data);
                if (!record) {
                    return std::unexpected(in_track(record.error(), index, tracks.size()));
                }

                const auto start = current.last_decode ? current.shift : std::max(media::ticks{}, -decode);
                if (start > 0 && !current.last_decode && end != 0) {
                    return std::unexpected(in_track(
                        rei::error{
                            media::error_code::invalid_argument,
                            std::format(
                                "the track's first packet decodes at {} ticks, before its start, and the "
                                "file's header, out with the first fragment, shifts only the tracks "
                                "that have a packet in it",
                                decode),
                        },
                        index, tracks.size()));
                }

                const auto reach = farthest / static_cast<media::ticks>(track.unit);
                if (decode + start > reach) {
                    return std::unexpected(in_track(
                        rei::error{
                            media::error_code::limit_exceeded,
                            std::format(
                                "the packet decodes {} ticks into the track's fragments, past the {} rei "
                                "reads",
                                decode + start, reach),
                        },
                        index, tracks.size()));
                }

                const auto kept = pcm ? static_cast<std::uint64_t>(sound->heard) * track.frame_bytes
                                      : std::uint64_t{packet.data.size()};
                const auto starts = track.base.to_duration(decode);
                const auto cut = due && ((leading == index && packet.key && !current.pending.empty()) ||
                                         starts >= *due || held + kept > largest_fragment);
                const auto adds = !pcm || (kept != 0 && (cut || current.pending.empty())) ? 1uz : 0uz;
                if (indexed + adds > sample_limit(end)) {
                    return std::unexpected(rei::error{
                        media::error_code::limit_exceeded,
                        std::format("the file holds {} samples already, as many as rei reads", indexed),
                    });
                }

                if (cut) {
                    auto closings = closings_at(starts);
                    if (!current.pending.empty()) {
                        closings[index] = decode - current.pending.back().decode_time;
                    }
                    if (auto written = write_fragment(closings); !written) {
                        return std::unexpected(written.error());
                    }
                }

                if (*record) {
                    recorded(stored.track, index, **std::move(record));
                    restate = restate || end != 0;
                }
                if (!pcm || kept != 0) {
                    current.pending.push_back({
                        .decode_time = decode,
                        .time = packet.time,
                        .size = static_cast<std::uint32_t>(kept),
                        .key = packet.key || sound.has_value(),
                    });
                    current.payload.append_range(std::span{packet.data}.first(kept));
                    held += kept;
                    due = due.value_or(
                        std::min(starts, std::chrono::nanoseconds::max() - std::chrono::seconds{1}) +
                        std::chrono::seconds{1});
                }
                if (pcm) {
                    sound->frames = kept / track.frame_bytes;
                }

                current.shift = start;
                current.last_delta = current.last_decode.transform(
                    [&](media::ticks before) -> media::ticks { return decode - before; });
                current.last_decode = decode;
                indexed += adds;
                noted(stored, packet, sound ? std::nullopt : std::optional{decode}, sound, keep);
                return {};
            }

            auto finish() -> std::expected<void, rei::error> {
                auto closings = std::vector<media::ticks>(tracks.size());
                for (auto i = 0uz; i < tracks.size(); i++) {
                    const auto& item = tracks[i];
                    const auto& stored = item.stored;
                    const auto& track = stored.track;
                    if (awaits_record(track)) {
                        return std::unexpected(in_track(
                            rei::error{
                                media::error_code::invalid_argument,
                                "the ac3 track has no config and no packet, and its dac3 record is made from "
                                "the first packet",
                            },
                            i, tracks.size()));
                    }
                    if (item.pending.empty()) {
                        continue;
                    }

                    auto last = std::optional{
                        track.frame_bytes != 0
                            ? static_cast<media::ticks>(item.pending.back().size / track.frame_bytes)
                            : stored.end - stored.last_time};
                    if (!track.sound) {
                        last = stored.last_duration.or_else(
                            [&] -> std::optional<media::ticks> { return item.last_delta; });
                    }
                    if (!last) {
                        return std::unexpected(in_track(
                            rei::error{
                                media::error_code::invalid_argument,
                                "the track's one sample has no duration, and there is no sample before it to "
                                "take one from",
                            },
                            i, tracks.size()));
                    }

                    const auto& sample = item.pending.back();
                    const auto reach = farthest / static_cast<media::ticks>(track.unit);
                    if (sample.decode_time + item.shift + *last > reach) {
                        return std::unexpected(in_track(
                            rei::error{
                                media::error_code::limit_exceeded,
                                std::format("the last packet decodes {} ticks into the track's fragments and "
                                            "lasts {}, past the {} rei reads",
                                            sample.decode_time + item.shift, *last, reach),
                            },
                            i, tracks.size()));
                    }
                    if (track.base.to_duration(sample.time + *last) == std::chrono::nanoseconds::max()) {
                        return std::unexpected(in_track(
                            rei::error{
                                media::error_code::invalid_argument,
                                std::format(
                                    "the last packet, at {} ticks, lasts {} ticks, past the 292 years "
                                    "rei's times hold",
                                    sample.time, *last),
                            },
                            i, tracks.size()));
                    }

                    closings[i] = *last;
                }

                if (auto written = write_fragment(closings); !written) {
                    return written;
                }
                if (restate) {
                    return sink.write(0, header());
                }

                return {};
            }
        };

        auto fragments_of(media::file_sink sink, std::span<const media::track_info> tracks, bool hybrid)
            -> std::expected<fragment_writer, rei::error> {
            auto written = tracks_of(tracks);
            if (!written) {
                return std::unexpected(written.error());
            }

            auto head = file_type(fragmented_brand, brands_of(*written).fragmented_brands);
            if (hybrid) {
                head.append_range(boxed("free", {}));
                head.append_range(boxed("free", {}));
            }

            const auto picture = std::ranges::find_if(
                *written, [](const written_track& track) -> bool { return !track.sound.has_value(); });
            const auto leading = picture == written->end()
                                     ? std::nullopt
                                     : std::optional{static_cast<std::size_t>(picture - written->begin())};
            auto fragments = *std::move(written) | std::views::as_rvalue |
                             std::views::transform([](written_track&& track) -> fragment_track {
                                 return {
                                     .stored =
                                         {
                                             .track = std::move(track),
                                             .samples = {},
                                             .chunks = {},
                                             .last_duration = std::nullopt,
                                             .first = std::nullopt,
                                             .last_time = 0,
                                             .length = 0,
                                             .end = 0,
                                             .frames = 0,
                                             .cut = false,
                                         },
                                     .shift = 0,
                                     .pending = {},
                                     .payload = {},
                                     .last_decode = std::nullopt,
                                     .last_delta = std::nullopt,
                                     .rolled = {},
                                     .placed = {},
                                 };
                             }) |
                             std::ranges::to<std::vector>();
            return fragment_writer{
                .sink = std::move(sink),
                .tracks = std::move(fragments),
                .head = std::move(head),
                .leading = leading,
                .due = std::nullopt,
                .held = 0,
                .end = 0,
                .moofs = 0,
                .indexed = 0,
                .keep = hybrid,
                .restate = false,
            };
        }
    } // namespace

    struct mp4::file::state {
        media::file_source source;
        std::uint64_t size;
        std::vector<media::track_info> tracks;
        std::vector<listed_track> listed;
        std::optional<rei::error> damage;
    };

    struct mp4::reader::state {
        std::shared_ptr<const file::state> opened;
        std::size_t track;
        std::size_t next;
        std::uint64_t frame;
    };

    mp4::file::file(std::shared_ptr<const file::state> state) noexcept : m_state(std::move(state)) {}

    auto mp4::file::tracks() const noexcept -> std::span<const media::track_info> {
        return m_state->tracks;
    }

    auto mp4::file::track(std::size_t track) const -> std::expected<mp4::reader, rei::error> {
        if (track >= m_state->tracks.size()) {
            return std::unexpected(detail::wrong_track("listed", track, m_state->tracks));
        }
        if (const auto& failure = m_state->listed[track].failure) {
            return std::unexpected(
                rei::error{failure->code(), std::format("in track {}, {}", track, failure->detail())});
        }

        auto opened = mp4::reader{std::make_unique<reader::state>(
            reader::state{.opened = m_state, .track = track, .next = 0, .frame = 0})};
        if (m_state->listed[track].frame_bytes != 0) {
            if (auto started = opened.seek(m_state->listed[track].edit.delay); !started) {
                return std::unexpected(started.error());
            }
        }

        return opened;
    }

    mp4::reader::reader(std::unique_ptr<reader::state> state) noexcept : m_state(std::move(state)) {}
    mp4::reader::reader(reader&& other) noexcept = default;
    auto mp4::reader::operator=(reader&& other) noexcept -> reader& = default;
    mp4::reader::~reader() = default;

    auto mp4::reader::rounding() const noexcept -> media::ticks {
        return m_state->opened->listed[m_state->track].rounding;
    }

    auto mp4::reader::read() -> std::expected<std::optional<media::packet>, rei::error> {
        auto& next = m_state->next;
        const auto& file = *m_state->opened;
        const auto& track = file.listed[m_state->track];
        const auto pieces = track.frame_bytes != 0 ? track.chunks.size() : track.samples.size();
        if (track.frame_bytes != 0) {
            auto& frame = m_state->frame;
            const auto delay = track.edit.delay;
            const auto end = track.edit.end;
            while (next < track.chunks.size()) {
                const auto& chunk = track.chunks[next];
                if (frame >= chunk.frames) {
                    next++;
                    frame = 0;
                    continue;
                }

                const auto from = frame;
                const auto stop = std::min(chunk.frames, ((frame / pcm_packet) + 1) * pcm_packet);
                const auto first = chunk.time + static_cast<media::ticks>(from) + track.shift;
                const auto last = chunk.time + static_cast<media::ticks>(stop) + track.shift;
                frame = stop;
                if (last <= delay) {
                    continue;
                }
                if (end && first >= *end) {
                    next = track.chunks.size();
                    break;
                }

                const auto skipped = static_cast<std::uint64_t>(std::max(delay - first, media::ticks{}));
                const auto cut = end ? static_cast<std::uint64_t>(std::max(last - *end, media::ticks{})) : 0;
                const auto offset = chunk.offset + ((from + skipped) * track.frame_bytes);
                const auto length = (stop - from - skipped - cut) * track.frame_bytes;
                if (offset > file.size || length > file.size - offset) {
                    return std::unexpected(rei::error{
                        media::error_code::truncated,
                        std::format("chunk {} of the PCM track runs past the end of the file at {}", next + 1,
                                    file.size),
                    });
                }

                auto data = std::vector<std::byte>(length);
                const auto got = file.source.read(offset, data);
                if (!got) {
                    return std::unexpected(got.error());
                }
                if (*got < data.size()) {
                    return std::unexpected(rei::error{
                        media::error_code::truncated,
                        std::format("the file ended inside chunk {} of the PCM track at offset {}", next + 1,
                                    offset),
                    });
                }

                return media::packet{
                    .data = std::move(data),
                    .time = first + static_cast<media::ticks>(skipped),
                    .decode_time = std::nullopt,
                    .duration = std::nullopt,
                    .key = true,
                };
            }
        }
        if (next >= pieces) {
            const auto& damage = track.damage ? track.damage : file.damage;
            if (next == pieces && damage) {
                next++;
                return std::unexpected(*damage);
            }

            return std::nullopt;
        }

        const auto& item = track.samples[next];
        const auto number = next + 1;
        next++;
        if (item.offset > file.size || item.size > file.size - item.offset) {
            return std::unexpected(rei::error{
                media::error_code::truncated,
                std::format("sample {} at offset {} is {} bytes, past the end of the file at {}", number,
                            item.offset, item.size, file.size),
            });
        }

        auto data = std::vector<std::byte>(item.size);
        const auto got = file.source.read(item.offset, data);
        if (!got) {
            return std::unexpected(got.error());
        }
        if (*got < data.size()) {
            return std::unexpected(rei::error{
                media::error_code::truncated,
                std::format("the file ended inside sample {} at offset {}", number, item.offset),
            });
        }

        const auto& stream = file.tracks[m_state->track].stream;
        if (!std::holds_alternative<media::audio_stream>(stream)) {
            return media::packet{
                .data = std::move(data),
                .time = item.time,
                .decode_time = item.decode_time,
                .duration = item.duration,
                .key = item.key,
            };
        }

        const auto length = detail::packet_length(std::get<media::audio_stream>(stream), data);
        auto heard = length.value_or(item.duration);
        if (length && number == track.samples.size() && item.duration + track.rounding < *length) {
            heard = item.duration;
        }
        if (track.edit.end) {
            heard = std::min(heard, *track.edit.end - item.time);
        }

        return media::packet{
            .data = std::move(data),
            .time = item.time,
            .decode_time = std::nullopt,
            .duration = !length || heard < *length ? std::optional{heard} : std::nullopt,
            .key = true,
        };
    }

    auto mp4::reader::seek(media::ticks time) -> std::expected<void, rei::error> {
        auto& next = m_state->next;
        const auto& track = m_state->opened->listed[m_state->track];
        if (track.frame_bytes != 0) {
            const auto wanted = std::clamp(time, track.edit.delay, farthest) - track.shift;
            const auto& chunks = track.chunks;
            const auto found = std::ranges::partition_point(chunks, [&](const pcm_chunk& chunk) -> bool {
                return chunk.time + static_cast<media::ticks>(chunk.frames) <= wanted;
            });
            next = static_cast<std::size_t>(found - chunks.begin());
            m_state->frame = 0;
            if (found == chunks.end() && !chunks.empty()) {
                next--;
                m_state->frame = ((chunks.back().frames - 1) / pcm_packet) * pcm_packet;
            } else if (found != chunks.end() && wanted > found->time) {
                m_state->frame = (static_cast<std::uint64_t>(wanted - found->time) / pcm_packet) * pcm_packet;
            }

            return {};
        }

        auto chosen = std::optional<std::size_t>{};
        for (auto i = 0uz; i < track.samples.size(); i++) {
            const auto& item = track.samples[i];
            if (item.key && item.time <= time && (!chosen || item.time > track.samples[*chosen].time)) {
                chosen = i;
            }
        }

        next = chosen.value_or(0);
        return {};
    }

    auto mp4::name() noexcept -> std::string_view {
        return "mp4";
    }

    auto mp4::matches(std::span<const std::byte> head) noexcept -> bool {
        constexpr auto first_boxes =
            std::to_array<std::string_view>({"ftyp", "moov", "mdat", "free", "skip", "wide"});
        constexpr auto pictures =
            std::to_array<std::string_view>({"ftypavif", "ftypheic", "ftypheix", "ftypmif1"});
        const auto begins = [&](std::string_view front) -> bool {
            return detail::begins_with(head.subspan(4), front);
        };

        return head.size() >= 8 && std::ranges::any_of(first_boxes, begins) &&
               std::ranges::none_of(pictures, begins);
    }

    auto mp4::open(media::file_source source) -> std::expected<mp4::file, rei::error> {
        const auto size = source.size();
        if (!size) {
            return std::unexpected(size.error());
        }

        const auto movie = read_moov(source, *size);
        if (!movie) {
            return std::unexpected(movie.error());
        }

        auto parsed = parse(movie->moov, *size);
        if (!parsed) {
            return std::unexpected(parsed.error());
        }

        auto damage = std::optional<rei::error>{};
        if (std::ranges::any_of(parsed->listed, [](const listed_track& track) -> bool {
                return track.fragments.has_value();
            })) {
            damage = walk(source, *size, movie->after, parsed->listed, parsed->extends);
        }

        for (auto i = 0uz; i < parsed->listed.size(); i++) {
            auto& track = parsed->listed[i];
            if (track.failure) {
                continue;
            }

            auto& stream = parsed->tracks[i].stream;
            auto placed = std::expected<void, rei::error>{};
            if (std::holds_alternative<media::video_stream>(stream)) {
                placed = settle(track, std::get<media::video_stream>(stream));
            } else {
                auto& sound = std::get<media::audio_stream>(stream);
                placed = take_first(source, track, sound);
                if (placed) {
                    placed = place_sound(track, sound);
                }
            }
            if (!placed) {
                track.failure = std::move(placed).error();
                track.samples.clear();
                track.chunks.clear();
            }
        }

        return mp4::file{std::make_shared<const file::state>(file::state{
            .source = std::move(source),
            .size = *size,
            .tracks = std::move(parsed->tracks),
            .listed = std::move(parsed->listed),
            .damage = std::move(damage),
        })};
    }

    struct mp4::writer::state {
        media::file_sink sink;
        std::vector<stored_track> tracks;
        std::uint64_t data;
        std::uint64_t end;
        std::optional<std::size_t> current;
        std::size_t indexed;
        bool closed;
    };

    mp4::writer::writer(std::unique_ptr<writer::state> state) noexcept : m_state(std::move(state)) {}
    mp4::writer::writer(writer&& other) noexcept = default;
    auto mp4::writer::operator=(writer&& other) noexcept -> writer& = default;
    mp4::writer::~writer() = default;

    auto mp4::writer::write(const media::packet& packet, std::size_t track)
        -> std::expected<void, rei::error> {
        auto& current = *m_state;
        if (current.closed) {
            return std::unexpected(
                rei::error{media::error_code::invalid_argument, "the MP4 writer is closed"});
        }
        if (track >= current.tracks.size()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the packet is for track {}, and the file has {}", track, current.tracks.size()),
            });
        }

        auto& stored = current.tracks[track];
        const auto pcm = stored.track.frame_bytes != 0;
        const auto fresh = current.current != track;
        const auto adds = pcm ? std::size_t{fresh} : 1uz;
        auto sound = std::optional<sound_packet>{};
        auto decode_time = std::optional<media::ticks>{};
        if (stored.track.sound) {
            auto checked = check_sound(stored, packet);
            if (!checked) {
                return std::unexpected(in_track(checked.error(), track, current.tracks.size()));
            }

            sound = *checked;
        } else {
            auto checked = check_picture(stored, packet);
            if (!checked) {
                return std::unexpected(in_track(checked.error(), track, current.tracks.size()));
            }

            decode_time = *checked;
        }

        auto record = record_of(stored.track, packet.data);
        if (!record) {
            return std::unexpected(in_track(record.error(), track, current.tracks.size()));
        }
        if (current.indexed + adds > sample_limit(current.end)) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format("the file holds {} samples already, as many as rei reads", current.indexed),
            });
        }

        if (auto written = current.sink.write(current.end, packet.data); !written) {
            return written;
        }

        const auto count = sound ? sound->frames : 1;
        if (fresh) {
            stored.chunks.push_back({.offset = current.end, .count = count});
        } else {
            stored.chunks.back().count += count;
        }
        if (*record) {
            recorded(stored.track, track, **std::move(record));
        }

        noted(stored, packet, decode_time, sound, true);
        current.current = track;
        current.indexed += adds;
        current.end += packet.data.size();
        return {};
    }

    auto mp4::writer::describe(std::size_t track, const media::stream& stream) -> void {
        auto& current = *m_state;
        if (track < current.tracks.size()) {
            described(current.tracks[track].track, track, stream);
        }
    }

    auto mp4::writer::close() -> std::expected<void, rei::error> {
        auto& current = *m_state;
        if (current.closed) {
            return std::unexpected(
                rei::error{media::error_code::invalid_argument, "the MP4 writer is closed"});
        }

        current.closed = true;
        const auto moov = plain_movie(current.tracks, current.end);
        if (!moov) {
            return std::unexpected(moov.error());
        }
        if (auto written = current.sink.write(current.end, *moov); !written) {
            return written;
        }

        return current.sink.write(current.data - front_length,
                                  detail::mdat_front(current.end - current.data));
    }

    auto mp4::create(media::file_sink sink, std::span<const media::track_info> tracks)
        -> std::expected<mp4::writer, rei::error> {
        auto written = tracks_of(tracks);
        if (!written) {
            return std::unexpected(written.error());
        }

        auto head = file_type(major_brand, brands_of(*written).brands);
        head.append_range(detail::mdat_front(std::nullopt));
        if (auto put = sink.write(0, head); !put) {
            return std::unexpected(put.error());
        }

        auto stored = *std::move(written) | std::views::as_rvalue |
                      std::views::transform([](written_track&& track) -> stored_track {
                          return {
                              .track = std::move(track),
                              .samples = {},
                              .chunks = {},
                              .last_duration = std::nullopt,
                              .first = std::nullopt,
                              .last_time = 0,
                              .length = 0,
                              .end = 0,
                              .frames = 0,
                              .cut = false,
                          };
                      }) |
                      std::ranges::to<std::vector>();
        auto state = std::make_unique<mp4::writer::state>(mp4::writer::state{
            .sink = std::move(sink),
            .tracks = std::move(stored),
            .data = head.size(),
            .end = head.size(),
            .current = std::nullopt,
            .indexed = 0,
            .closed = false,
        });
        return mp4::writer{std::move(state)};
    }

    struct fragmented_mp4::writer::state {
        fragment_writer fragments;
        bool closed;
    };

    fragmented_mp4::writer::writer(std::unique_ptr<writer::state> state) noexcept
        : m_state(std::move(state)) {}
    fragmented_mp4::writer::writer(writer&& other) noexcept = default;
    auto fragmented_mp4::writer::operator=(writer&& other) noexcept -> writer& = default;
    fragmented_mp4::writer::~writer() = default;

    auto fragmented_mp4::writer::write(const media::packet& packet, std::size_t track)
        -> std::expected<void, rei::error> {
        auto& current = *m_state;
        if (current.closed) {
            return std::unexpected(
                rei::error{media::error_code::invalid_argument, "the fragmented MP4 writer is closed"});
        }
        if (track >= current.fragments.tracks.size()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the packet is for track {}, and the file has {}", track,
                            current.fragments.tracks.size()),
            });
        }

        return current.fragments.take(packet, track);
    }

    auto fragmented_mp4::writer::describe(std::size_t track, const media::stream& stream) -> void {
        auto& fragments = m_state->fragments;
        if (track < fragments.tracks.size()) {
            described(fragments.tracks[track].stored.track, track, stream);
            fragments.restate = fragments.restate || fragments.end != 0;
        }
    }

    auto fragmented_mp4::writer::close() -> std::expected<void, rei::error> {
        auto& current = *m_state;
        if (current.closed) {
            return std::unexpected(
                rei::error{media::error_code::invalid_argument, "the fragmented MP4 writer is closed"});
        }

        current.closed = true;
        auto& fragments = current.fragments;
        if (auto finished = fragments.finish(); !finished) {
            return finished;
        }

        const auto traf_bytes = fragments.tracks.size() > 255 ? 2uz : 1uz;
        auto tables = std::vector<std::byte>{};
        for (auto i = 0uz; i < fragments.tracks.size(); i++) {
            const auto& item = fragments.tracks[i];
            auto tfra = std::vector<std::byte>{};
            detail::append_big_endian(tfra, version_1, 4);
            detail::append_big_endian(tfra, i + 1, 4);
            detail::append_big_endian(tfra, (traf_bytes - 1) << 4, 4);
            detail::append_big_endian(
                tfra, static_cast<std::uint64_t>(std::ranges::count_if(item.placed, &placed_fragment::key)),
                4);
            for (const auto& fragment : item.placed) {
                if (fragment.key) {
                    detail::append_big_endian(
                        tfra, static_cast<std::uint64_t>(fragment.time + item.shift) * item.stored.track.unit,
                        8);
                    detail::append_big_endian(tfra, fragment.moof, 8);
                    detail::append_big_endian(tfra, fragment.traf, traf_bytes);
                    detail::append_big_endian(tfra, first_run_and_sample, 2);
                }
            }

            tables.append_range(boxed("tfra", {tfra}));
        }

        auto mfro = std::vector<std::byte>{};
        detail::append_big_endian(mfro, 0, 4);
        detail::append_big_endian(mfro, 8 + tables.size() + mfro_length, 4);
        return fragments.sink.write(fragments.end, boxed("mfra", {tables, boxed("mfro", {mfro})}));
    }

    auto fragmented_mp4::create(media::file_sink sink, std::span<const media::track_info> tracks)
        -> std::expected<fragmented_mp4::writer, rei::error> {
        return fragments_of(std::move(sink), tracks, false)
            .transform([](fragment_writer&& fragments) -> fragmented_mp4::writer {
                return fragmented_mp4::writer{std::make_unique<fragmented_mp4::writer::state>(
                    fragmented_mp4::writer::state{.fragments = std::move(fragments), .closed = false})};
            });
    }

    struct hybrid_mp4::writer::state {
        fragment_writer fragments;
        std::uint64_t front;
        bool closed;
    };

    hybrid_mp4::writer::writer(std::unique_ptr<writer::state> state) noexcept : m_state(std::move(state)) {}
    hybrid_mp4::writer::writer(writer&& other) noexcept = default;
    auto hybrid_mp4::writer::operator=(writer&& other) noexcept -> writer& = default;
    hybrid_mp4::writer::~writer() = default;

    auto hybrid_mp4::writer::write(const media::packet& packet, std::size_t track)
        -> std::expected<void, rei::error> {
        auto& current = *m_state;
        if (current.closed) {
            return std::unexpected(
                rei::error{media::error_code::invalid_argument, "the hybrid MP4 writer is closed"});
        }
        if (track >= current.fragments.tracks.size()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the packet is for track {}, and the file has {}", track,
                            current.fragments.tracks.size()),
            });
        }

        return current.fragments.take(packet, track);
    }

    auto hybrid_mp4::writer::describe(std::size_t track, const media::stream& stream) -> void {
        auto& fragments = m_state->fragments;
        if (track < fragments.tracks.size()) {
            described(fragments.tracks[track].stored.track, track, stream);
            fragments.restate = fragments.restate || fragments.end != 0;
        }
    }

    auto hybrid_mp4::writer::close() -> std::expected<void, rei::error> {
        auto& current = *m_state;
        if (current.closed) {
            return std::unexpected(
                rei::error{media::error_code::invalid_argument, "the hybrid MP4 writer is closed"});
        }

        current.closed = true;
        auto& fragments = current.fragments;
        if (auto finished = fragments.finish(); !finished) {
            return finished;
        }

        auto stored = std::vector<stored_track>{};
        for (auto& item : fragments.tracks) {
            item.stored.chunks =
                item.placed | std::views::transform([](const placed_fragment& fragment) -> chunk {
                    return {.offset = fragment.data, .count = static_cast<std::size_t>(fragment.count)};
                }) |
                std::ranges::to<std::vector>();
            stored.push_back(std::move(item.stored));
        }

        const auto moov = plain_movie(stored, fragments.end);
        if (!moov) {
            return std::unexpected(moov.error());
        }
        if (auto written = fragments.sink.write(fragments.end, *moov); !written) {
            return written;
        }
        if (auto synced = fragments.sink.sync(); !synced) {
            return synced;
        }

        const auto data = current.front + front_length;
        return fragments.sink.write(current.front, detail::mdat_front(fragments.end - data));
    }

    auto hybrid_mp4::create(media::file_sink sink, std::span<const media::track_info> tracks)
        -> std::expected<hybrid_mp4::writer, rei::error> {
        return fragments_of(std::move(sink), tracks, true)
            .transform([](fragment_writer&& fragments) -> hybrid_mp4::writer {
                const auto front = fragments.head.size() - front_length;
                return hybrid_mp4::writer{
                    std::make_unique<hybrid_mp4::writer::state>(hybrid_mp4::writer::state{
                        .fragments = std::move(fragments),
                        .front = front,
                        .closed = false,
                    })};
            });
    }
} // namespace rei::media
