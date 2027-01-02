#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <format>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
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
#include "rei/media/video/matroska.hpp"

namespace rei::media {
    namespace {
        constexpr auto largest_element = std::uint64_t{1} << 26;
        constexpr auto largest_frame = std::uint64_t{1} << 28;
        constexpr auto most_cues = std::size_t{1} << 22;
        constexpr auto most_listed = 1'024uz;
        constexpr auto farthest = std::uint64_t{1} << 62;
        constexpr auto farthest_tick = static_cast<std::int64_t>(farthest);
        constexpr auto nanoseconds_per_second = std::uint64_t{1'000'000'000};
        constexpr auto tick = std::uint64_t{1'000'000};
        constexpr auto ticks_per_second = nanoseconds_per_second / tick;
        constexpr auto long_size = std::uint64_t{1} << 56;
        constexpr auto unknown_size = long_size | (long_size - 1);
        constexpr auto cluster_id_length = std::uint64_t{4};
        constexpr auto long_size_length = 8uz;
        constexpr auto application = std::string_view{"rei"};
        constexpr auto document_type = std::string_view{"matroska"};
        constexpr auto most_rate = 1'048'575.0;
        constexpr auto most_channels = std::uint64_t{255};
        constexpr auto default_rate = std::uint32_t{8'000};
        constexpr auto opus_rate = std::uint32_t{48'000};
        constexpr auto flac_front = 8uz;
        constexpr auto flac_info_length = 34uz;
        constexpr auto alac_config_length = 24uz;
        constexpr auto alac_depth_offset = 5uz;
        constexpr auto alac_channels_offset = 9uz;
        constexpr auto alac_rate_offset = 20uz;
        constexpr auto most_pcm_samples = 1'024uz;
        constexpr auto xiph_lacing = std::uint32_t{1};
        constexpr auto fixed_lacing = std::uint32_t{2};
        constexpr auto most_tracks = 126uz;

        enum class element_id : std::uint32_t {
            void_element = 0xEC,
            ebml = 0x1A45DFA3,
            ebml_version = 0x4286,
            ebml_read_version = 0x42F7,
            max_id_length = 0x42F2,
            max_size_length = 0x42F3,
            doc_type = 0x4282,
            doc_type_version = 0x4287,
            doc_type_read_version = 0x4285,
            segment = 0x18538067,
            seek_head = 0x114D9B74,
            seek = 0x4DBB,
            seek_id = 0x53AB,
            seek_position = 0x53AC,
            info = 0x1549A966,
            timestamp_scale = 0x2AD7B1,
            duration = 0x4489,
            muxing_app = 0x4D80,
            writing_app = 0x5741,
            tracks = 0x1654AE6B,
            track_entry = 0xAE,
            track_number = 0xD7,
            track_uid = 0x73C5,
            track_type = 0x83,
            flag_enabled = 0xB9,
            flag_default = 0x88,
            name = 0x536E,
            language = 0x22B59C,
            language_bcp47 = 0x22B59D,
            codec_id = 0x86,
            codec_private = 0x63A2,
            default_duration = 0x23E383,
            track_timestamp_scale = 0x23314F,
            codec_delay = 0x56AA,
            seek_pre_roll = 0x56BB,
            content_encodings = 0x6D80,
            audio = 0xE1,
            sampling_frequency = 0xB5,
            output_sampling_frequency = 0x78B5,
            channels = 0x9F,
            bit_depth = 0x6264,
            video = 0xE0,
            pixel_width = 0xB0,
            pixel_height = 0xBA,
            colour = 0x55B0,
            matrix_coefficients = 0x55B1,
            chroma_siting_horz = 0x55B7,
            chroma_siting_vert = 0x55B8,
            range = 0x55B9,
            transfer_characteristics = 0x55BA,
            primaries = 0x55BB,
            max_cll = 0x55BC,
            max_fall = 0x55BD,
            mastering_metadata = 0x55D0,
            primary_r_x = 0x55D1,
            primary_r_y = 0x55D2,
            primary_g_x = 0x55D3,
            primary_g_y = 0x55D4,
            primary_b_x = 0x55D5,
            primary_b_y = 0x55D6,
            white_point_x = 0x55D7,
            white_point_y = 0x55D8,
            luminance_max = 0x55D9,
            luminance_min = 0x55DA,
            projection = 0x7670,
            projection_type = 0x7671,
            projection_pose_yaw = 0x7673,
            projection_pose_pitch = 0x7674,
            projection_pose_roll = 0x7675,
            cluster = 0x1F43B675,
            timestamp = 0xE7,
            simple_block = 0xA3,
            block_group = 0xA0,
            block = 0xA1,
            block_duration = 0x9B,
            reference_block = 0xFB,
            discard_padding = 0x75A2,
            cues = 0x1C53BB6B,
            cue_point = 0xBB,
            cue_time = 0xB3,
            cue_track_positions = 0xB7,
            cue_track = 0xF7,
            cue_cluster_position = 0xF1,
            attachments = 0x1941A469,
            chapters = 0x1043A770,
            tags = 0x1254C367,
        };

        constexpr auto element_names = std::to_array<std::pair<element_id, std::string_view>>({
            {element_id::ebml, "EBML"},
            {element_id::segment, "Segment"},
            {element_id::seek_head, "SeekHead"},
            {element_id::info, "Info"},
            {element_id::tracks, "Tracks"},
            {element_id::cluster, "Cluster"},
            {element_id::cues, "Cues"},
            {element_id::attachments, "Attachments"},
            {element_id::chapters, "Chapters"},
            {element_id::tags, "Tags"},
            {element_id::timestamp, "Timestamp"},
            {element_id::simple_block, "SimpleBlock"},
            {element_id::block_group, "BlockGroup"},
            {element_id::block, "Block"},
            {element_id::block_duration, "BlockDuration"},
            {element_id::reference_block, "ReferenceBlock"},
        });

        constexpr auto cluster_ends = std::to_array<element_id>({
            element_id::ebml,
            element_id::segment,
            element_id::seek_head,
            element_id::info,
            element_id::tracks,
            element_id::cluster,
            element_id::cues,
            element_id::attachments,
            element_id::chapters,
            element_id::tags,
        });

        struct codec_entry {
            std::string_view id;
            std::string_view codec;
        };

        constexpr auto codecs = std::to_array<codec_entry>({
            {.id = "V_AV1", .codec = "av1"},
            {.id = "V_MPEG4/ISO/AVC", .codec = "h264"},
            {.id = "V_MPEGH/ISO/HEVC", .codec = "h265"},
        });

        constexpr auto sound_codecs = std::to_array<codec_entry>({
            {.id = "A_AAC", .codec = "aac"},
            {.id = "A_OPUS", .codec = "opus"},
            {.id = "A_FLAC", .codec = "flac"},
            {.id = "A_MPEG/L3", .codec = "mp3"},
            {.id = "A_MPEG/L2", .codec = "mp2"},
            {.id = "A_MPEG/L1", .codec = "mp1"},
            {.id = "A_AC3", .codec = "ac3"},
            {.id = "A_EAC3", .codec = "eac3"},
            {.id = "A_ALAC", .codec = "alac"},
            {.id = "A_VORBIS", .codec = "vorbis"},
            {.id = "A_AC3/BSID9", .codec = "ac3"},
            {.id = "A_AC3/BSID10", .codec = "ac3"},
        });

        struct pcm_entry {
            std::string_view id;
            bool floating;
            bool big;
        };

        constexpr auto pcm_ids = std::to_array<pcm_entry>({
            {.id = "A_PCM/INT/LIT", .floating = false, .big = false},
            {.id = "A_PCM/INT/BIG", .floating = false, .big = true},
            {.id = "A_PCM/FLOAT/IEEE", .floating = true, .big = false},
        });

        struct old_aac_entry {
            std::string_view id;
            std::string_view profile;
            bool sbr;
        };

        constexpr auto old_aac_ids = std::to_array<old_aac_entry>({
            {.id = "A_AAC/MPEG2/MAIN", .profile = "Main", .sbr = false},
            {.id = "A_AAC/MPEG2/LC", .profile = "LC", .sbr = false},
            {.id = "A_AAC/MPEG2/LC/SBR", .profile = "LC", .sbr = true},
            {.id = "A_AAC/MPEG2/SSR", .profile = "SSR", .sbr = false},
            {.id = "A_AAC/MPEG4/MAIN", .profile = "Main", .sbr = false},
            {.id = "A_AAC/MPEG4/LC", .profile = "LC", .sbr = false},
            {.id = "A_AAC/MPEG4/LC/SBR", .profile = "LC", .sbr = true},
            {.id = "A_AAC/MPEG4/SSR", .profile = "SSR", .sbr = false},
            {.id = "A_AAC/MPEG4/LTP", .profile = "LTP", .sbr = false},
        });

        constexpr auto acm_id = std::string_view{"A_MS/ACM"};

        struct siting_entry {
            media::chroma_siting siting;
            std::uint64_t horizontal;
            std::uint64_t vertical;
        };

        constexpr auto sitings = std::to_array<siting_entry>({
            {.siting = media::chroma_siting::left, .horizontal = 1, .vertical = 2},
            {.siting = media::chroma_siting::center, .horizontal = 2, .vertical = 2},
            {.siting = media::chroma_siting::top_left, .horizontal = 1, .vertical = 1},
            {.siting = media::chroma_siting::top, .horizontal = 2, .vertical = 1},
        });

        constexpr auto mastering_elements = std::to_array<std::pair<element_id, std::string_view>>({
            {element_id::primary_r_x, "PrimaryRChromaticityX"},
            {element_id::primary_r_y, "PrimaryRChromaticityY"},
            {element_id::primary_g_x, "PrimaryGChromaticityX"},
            {element_id::primary_g_y, "PrimaryGChromaticityY"},
            {element_id::primary_b_x, "PrimaryBChromaticityX"},
            {element_id::primary_b_y, "PrimaryBChromaticityY"},
            {element_id::white_point_x, "WhitePointChromaticityX"},
            {element_id::white_point_y, "WhitePointChromaticityY"},
            {element_id::luminance_max, "LuminanceMax"},
            {element_id::luminance_min, "LuminanceMin"},
        });
        constexpr auto chromaticity_elements = 8uz;

        constexpr auto poses = std::to_array<std::tuple<double, double, media::orientation>>({
            {0.0, 0.0, media::orientation::upright},
            {0.0, 90.0, media::orientation::rotated_270},
            {0.0, 180.0, media::orientation::rotated_180},
            {0.0, -90.0, media::orientation::rotated_90},
            {180.0, 0.0, media::orientation::mirrored},
            {180.0, 90.0, media::orientation::transposed},
            {180.0, 180.0, media::orientation::flipped},
            {180.0, -90.0, media::orientation::transversed},
        });

        struct head {
            element_id id;
            std::size_t length;
            std::optional<std::uint64_t> size;
        };

        struct element {
            element_id id;
            std::uint64_t offset;
            std::uint64_t data;
            std::optional<std::uint64_t> size;
        };

        struct child {
            element_id id;
            std::span<const std::byte> data;
        };

        struct cue {
            media::ticks time;
            std::uint64_t offset;
        };

        struct cluster_state {
            std::optional<std::uint64_t> end;
            std::optional<media::ticks> time;
        };

        struct cursor {
            std::uint64_t offset;
            std::optional<cluster_state> cluster;
        };

        struct layout {
            std::uint64_t size;
            std::optional<std::uint64_t> segment_end;
            std::uint64_t end;
        };

        struct block {
            element_id kind;
            std::uint64_t element;
            std::uint64_t offset;
            std::uint64_t size;
            media::ticks time;
            std::optional<media::ticks> duration;
            std::optional<std::int64_t> padding;
            std::uint32_t lacing;
            bool key;
        };

        struct entry_fields {
            std::uint64_t number{};
            std::uint64_t type{};
            std::span<const std::byte> codec_id;
            std::optional<std::span<const std::byte>> codec_private;
            std::optional<std::uint64_t> default_duration;
            double track_scale{1.0};
            std::optional<std::uint64_t> delay;
            std::uint64_t pre_roll{};
            bool encoded{};
            std::optional<std::span<const std::byte>> video;
            std::optional<std::span<const std::byte>> audio;
            std::span<const std::byte> name;
            std::optional<std::span<const std::byte>> language;
            std::optional<std::span<const std::byte>> language_bcp47;
            std::uint64_t flag_default{1};
            std::uint64_t flag_enabled{1};
        };

        struct sound_fields {
            double rate{8'000.0};
            std::optional<double> output_rate;
            std::uint64_t channels{1};
            std::optional<std::uint64_t> depth;
        };

        struct track_clock {
            std::uint64_t number;
            std::optional<rei::error> problem;
            bool sound;
            std::uint64_t multiplier;
            std::uint64_t divisor;
            media::ticks delay;
            std::optional<media::ticks> frame;
            media::ticks rounding;
        };

        struct listing {
            std::vector<media::track_info> tracks;
            std::vector<track_clock> clocks;
        };

        auto name_of(element_id identity) -> std::string {
            const auto known =
                std::ranges::find(element_names, identity, &std::pair<element_id, std::string_view>::first);
            return known != element_names.end() ? std::string{known->second}
                                                : std::format("0x{:X}", std::to_underlying(identity));
        }

        auto length_of(std::byte first) noexcept -> std::size_t {
            return static_cast<std::size_t>(std::countl_zero(std::to_integer<std::uint8_t>(first))) + 1;
        }

        auto head_of(std::span<const std::byte> bytes, std::string_view where)
            -> std::expected<std::optional<head>, rei::error> {
            if (bytes.empty()) {
                return std::nullopt;
            }

            const auto id_length = length_of(bytes[0]);
            if (id_length > 4) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the element {} has an ID longer than 4 bytes", where),
                });
            }
            if (bytes.size() <= id_length) {
                return std::nullopt;
            }

            const auto size_length = length_of(bytes[id_length]);
            if (size_length > 8) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the element {} has a size longer than 8 bytes", where),
                });
            }
            if (bytes.size() < id_length + size_length) {
                return std::nullopt;
            }

            auto identity = std::uint32_t{};
            for (const auto byte : bytes.first(id_length)) {
                identity = (identity << 8) | std::to_integer<std::uint32_t>(byte);
            }

            const auto id_bits = (std::uint32_t{1} << (7 * id_length)) - 1;
            if ((identity & id_bits) == 0 || (identity & id_bits) == id_bits) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the element {} has a reserved ID", where),
                });
            }

            auto size = std::to_integer<std::uint64_t>(bytes[id_length]) & (0xffU >> size_length);
            for (const auto byte : bytes.subspan(id_length + 1, size_length - 1)) {
                size = (size << 8) | std::to_integer<std::uint64_t>(byte);
            }

            const auto unknown = size == (std::uint64_t{1} << (7 * size_length)) - 1;
            return head{
                .id = static_cast<element_id>(identity),
                .length = id_length + size_length,
                .size = unknown ? std::nullopt : std::optional{size},
            };
        }

        auto read_element(const media::file_source& source, std::uint64_t offset,
                          std::optional<std::uint64_t> end, std::string_view parent)
            -> std::expected<element, rei::error> {
            auto bytes = std::array<std::byte, 12>{};
            const auto room = end ? std::min<std::uint64_t>(bytes.size(), *end - offset) : bytes.size();
            const auto wanted = std::span{bytes}.first(static_cast<std::size_t>(room));
            const auto got = source.read(offset, wanted);
            if (!got) {
                return std::unexpected(got.error());
            }

            const auto parsed = head_of(wanted.first(*got), std::format("at offset {}", offset));
            if (!parsed) {
                return std::unexpected(parsed.error());
            }
            if (!*parsed && *got < wanted.size()) {
                const auto size = source.size();
                if (!size) {
                    return std::unexpected(size.error());
                }

                return std::unexpected(rei::error{
                    media::error_code::truncated,
                    std::format("the file ends at offset {}, {} the element at offset {}", *size,
                                *got == 0 ? "before" : "inside the header of", offset),
                });
            }
            if (!*parsed) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the element header at offset {} runs past the end of the {} at offset {}",
                                offset, parent, end.value_or(offset)),
                });
            }

            const auto& found = **parsed;
            const auto data = offset + found.length;
            if (end && found.size && *found.size > *end - data) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} element at offset {} is {} bytes, more than the {} left in the {}",
                                name_of(found.id), offset, *found.size, *end - data, parent),
                });
            }

            return element{.id = found.id, .offset = offset, .data = data, .size = found.size};
        }

        auto read_whole(const media::file_source& source, const element& found)
            -> std::expected<std::vector<std::byte>, rei::error> {
            if (!found.size) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} element at offset {} has an unknown size", name_of(found.id),
                                found.offset),
                });
            }
            if (*found.size > largest_element) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the {} element at offset {} is {} bytes, more than the {} rei reads",
                                name_of(found.id), found.offset, *found.size, largest_element),
                });
            }

            const auto size = source.size();
            if (!size) {
                return std::unexpected(size.error());
            }

            const auto present =
                found.data > *size ? std::uint64_t{} : std::min(*found.size, *size - found.data);
            auto bytes = std::vector<std::byte>(static_cast<std::size_t>(present));
            const auto got = source.read(found.data, bytes);
            if (!got) {
                return std::unexpected(got.error());
            }
            if (*got < *found.size) {
                return std::unexpected(rei::error{
                    media::error_code::truncated,
                    std::format("the file ends at offset {}, inside the {} element at offset {}",
                                found.data + *got, name_of(found.id), found.offset),
                });
            }

            return bytes;
        }

        template <typename VisitorType>
        auto each_child(std::span<const std::byte> data, std::string_view parent, VisitorType visit)
            -> std::expected<void, rei::error> {
            const auto where = std::format("in the {} element", parent);
            for (auto rest = data; !rest.empty();) {
                const auto parsed = head_of(rest, where);
                if (!parsed) {
                    return std::unexpected(parsed.error());
                }
                if (!*parsed) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("an element header {} runs past its end", where),
                    });
                }

                const auto& found = **parsed;
                if (!found.size) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the {} element {} has an unknown size", name_of(found.id), where),
                    });
                }
                if (*found.size > rest.size() - found.length) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the {} element {} is {} bytes, more than the {} left", name_of(found.id),
                                    where, *found.size, rest.size() - found.length),
                    });
                }

                const auto size = static_cast<std::size_t>(*found.size);
                if (auto visited = visit(child{.id = found.id, .data = rest.subspan(found.length, size)});
                    !visited) {
                    return visited;
                }

                rest = rest.subspan(found.length + size);
            }

            return {};
        }

        auto unsigned_of(std::span<const std::byte> bytes, std::string_view name)
            -> std::expected<std::uint64_t, rei::error> {
            if (bytes.size() > 8) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} element is {} bytes, more than an integer's 8", name, bytes.size()),
                });
            }

            auto value = std::uint64_t{};
            for (const auto byte : bytes) {
                value = (value << 8) | std::to_integer<std::uint64_t>(byte);
            }

            return value;
        }

        template <typename FieldType>
        auto read_into(FieldType& field, std::span<const std::byte> bytes, std::string_view name)
            -> std::expected<void, rei::error> {
            if constexpr (std::same_as<FieldType, double> || std::same_as<FieldType, std::optional<double>>) {
                switch (bytes.size()) {
                case 0:
                    field = 0.0;
                    return {};
                case 4:
                    field = static_cast<double>(
                        std::bit_cast<float>(detail::big_endian<std::uint32_t>(bytes, 0)));
                    return {};
                case 8:
                    field = std::bit_cast<double>(detail::big_endian<std::uint64_t>(bytes, 0));
                    return {};
                default:
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the {} element is {} bytes, not a 4- or 8-byte float", name,
                                    bytes.size()),
                    });
                }
            } else {
                return unsigned_of(bytes, name).transform([&](std::uint64_t value) -> void {
                    field = value;
                });
            }
        }

        auto text_of(std::span<const std::byte> bytes) -> std::span<const std::byte> {
            while (!bytes.empty() && bytes.back() == std::byte{}) {
                bytes = bytes.first(bytes.size() - 1);
            }

            return bytes;
        }

        auto is_text(std::span<const std::byte> bytes, std::string_view text) -> bool {
            return std::ranges::equal(text_of(bytes), std::as_bytes(std::span{text}));
        }

        auto string_of(std::span<const std::byte> bytes) -> std::string {
            return text_of(bytes) |
                   std::views::transform([](std::byte value) -> char { return static_cast<char>(value); }) |
                   std::ranges::to<std::string>();
        }

        auto ticks_of(std::uint64_t nanoseconds, std::uint64_t scale, std::string_view what)
            -> std::expected<media::ticks, rei::error> {
            const auto remainder = nanoseconds % scale;
            const auto ticks = (nanoseconds / scale) + (remainder >= scale - remainder ? 1 : 0);
            if (ticks > farthest) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} of {} ns is past what rei's ticks hold", what, nanoseconds),
                });
            }

            return static_cast<media::ticks>(ticks);
        }

        auto check_header(std::span<const std::byte> header) -> std::expected<void, rei::error> {
            auto read_version = std::uint64_t{1};
            auto id_length = std::uint64_t{4};
            auto size_length = std::uint64_t{8};
            auto doc_type = std::optional<std::span<const std::byte>>{};
            auto doc_read_version = std::uint64_t{1};
            const auto walked =
                each_child(header, "EBML", [&](const child& item) -> std::expected<void, rei::error> {
                    switch (item.id) {
                    case element_id::ebml_read_version:
                        return read_into(read_version, item.data, "EBMLReadVersion");
                    case element_id::max_id_length:
                        return read_into(id_length, item.data, "EBMLMaxIDLength");
                    case element_id::max_size_length:
                        return read_into(size_length, item.data, "EBMLMaxSizeLength");
                    case element_id::doc_type_read_version:
                        return read_into(doc_read_version, item.data, "DocTypeReadVersion");
                    case element_id::doc_type:
                        doc_type = item.data;
                        return {};
                    default:
                        return {};
                    }
                });
            if (!walked) {
                return walked;
            }

            if (!doc_type) {
                return std::unexpected(
                    rei::error{media::error_code::invalid_data, "the EBML header has no DocType"});
            }
            if (!is_text(*doc_type, "matroska") && !is_text(*doc_type, "webm")) {
                return std::unexpected(rei::error{
                    media::error_code::unknown_format,
                    std::format("the EBML document is a \"{}\", not matroska or webm",
                                detail::printable(*doc_type)),
                });
            }
            if (read_version > 1 || id_length > 4 || size_length > 8) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "the EBML header asks for reader version {} with {}-byte IDs and {}-byte sizes, rei "
                        "reads version 1 with up to 4 and 8",
                        read_version, id_length, size_length),
                });
            }
            if (doc_read_version > 4) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("the file needs a Matroska reader of version {}, rei reads up to version 4",
                                doc_read_version),
                });
            }

            return {};
        }

        auto describe_video(std::span<const std::byte> video, media::frame_format format)
            -> std::expected<media::video_stream, rei::error> {
            auto width = std::uint64_t{};
            auto height = std::uint64_t{};
            auto colour = std::optional<std::span<const std::byte>>{};
            auto projection = std::optional<std::span<const std::byte>>{};
            const auto walked =
                each_child(video, "Video", [&](const child& item) -> std::expected<void, rei::error> {
                    switch (item.id) {
                    case element_id::pixel_width:
                        return read_into(width, item.data, "PixelWidth");
                    case element_id::pixel_height:
                        return read_into(height, item.data, "PixelHeight");
                    case element_id::colour:
                        colour = item.data;
                        return {};
                    case element_id::projection:
                        projection = item.data;
                        return {};
                    default:
                        return {};
                    }
                });
            if (!walked) {
                return std::unexpected(walked.error());
            }

            constexpr auto widest = std::uint64_t{std::numeric_limits<std::uint32_t>::max()};
            if (width == 0 || height == 0 || width > widest || height > widest) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the Video element describes {}x{} frames", width, height),
                });
            }

            auto frames = media::frame_info{
                .width = static_cast<std::uint32_t>(width),
                .height = static_cast<std::uint32_t>(height),
                .format = format,
                .color =
                    {
                        .primaries = media::primaries::unspecified,
                        .transfer = media::transfer::unspecified,
                    },
                .matrix = media::matrix::unspecified,
                .range = media::range::limited,
            };
            auto mastering = std::optional<media::mastering_display>{};
            auto light_level = std::optional<media::content_light_level>{};
            if (colour) {
                auto points = std::array<std::uint64_t, 3>{2, 2, 2};
                auto range = std::uint64_t{};
                auto horizontal = std::uint64_t{};
                auto vertical = std::uint64_t{};
                auto most_content = std::optional<std::uint64_t>{};
                auto most_average = std::optional<std::uint64_t>{};
                auto metadata = std::optional<std::span<const std::byte>>{};
                const auto read =
                    each_child(*colour, "Colour", [&](const child& item) -> std::expected<void, rei::error> {
                        switch (item.id) {
                        case element_id::primaries:
                            return read_into(points[0], item.data, "Primaries");
                        case element_id::transfer_characteristics:
                            return read_into(points[1], item.data, "TransferCharacteristics");
                        case element_id::matrix_coefficients:
                            return read_into(points[2], item.data, "MatrixCoefficients");
                        case element_id::range:
                            return read_into(range, item.data, "Range");
                        case element_id::chroma_siting_horz:
                            return read_into(horizontal, item.data, "ChromaSitingHorz");
                        case element_id::chroma_siting_vert:
                            return read_into(vertical, item.data, "ChromaSitingVert");
                        case element_id::max_cll:
                            return read_into(most_content, item.data, "MaxCLL");
                        case element_id::max_fall:
                            return read_into(most_average, item.data, "MaxFALL");
                        case element_id::mastering_metadata:
                            metadata = item.data;
                            return {};
                        default:
                            return {};
                        }
                    });
                if (!read) {
                    return std::unexpected(read.error());
                }

                frames = detail::with_colour(frames, points, range == 2).value_or(frames);
                if (const auto sited = std::ranges::find_if(sitings,
                                                            [&](const siting_entry& entry) -> bool {
                                                                return entry.horizontal == horizontal &&
                                                                       entry.vertical == vertical;
                                                            });
                    sited != sitings.end()) {
                    frames.siting = sited->siting;
                }

                constexpr auto widest_level = std::uint64_t{std::numeric_limits<std::uint16_t>::max()};
                if (most_content && most_average && *most_content <= widest_level &&
                    *most_average <= widest_level) {
                    light_level = media::content_light_level{
                        .max_content = static_cast<std::uint16_t>(*most_content),
                        .max_frame_average = static_cast<std::uint16_t>(*most_average),
                    };
                }

                auto values = std::array<std::optional<double>, mastering_elements.size()>{};
                if (metadata) {
                    const auto measured = each_child(
                        *metadata, "MasteringMetadata",
                        [&](const child& item) -> std::expected<void, rei::error> {
                            const auto known = std::ranges::find(
                                mastering_elements, item.id, &std::pair<element_id, std::string_view>::first);
                            if (known == mastering_elements.end()) {
                                return {};
                            }

                            const auto index = static_cast<std::size_t>(known - mastering_elements.begin());
                            return read_into(values[index], item.data, known->second);
                        });
                    if (!measured) {
                        return std::unexpected(measured.error());
                    }
                }
                if (std::ranges::all_of(values, [](std::optional<double> value) -> bool {
                        return value && std::isfinite(*value);
                    })) {
                    mastering = media::mastering_display{
                        .red = {.x = *values[0], .y = *values[1]},
                        .green = {.x = *values[2], .y = *values[3]},
                        .blue = {.x = *values[4], .y = *values[5]},
                        .white = {.x = *values[6], .y = *values[7]},
                        .max_luminance = *values[8],
                        .min_luminance = *values[9],
                    };
                }
            }

            auto orientation = media::orientation::upright;
            if (projection) {
                auto type = std::uint64_t{};
                auto angles = std::array<double, 3>{};
                const auto read = each_child(
                    *projection, "Projection", [&](const child& item) -> std::expected<void, rei::error> {
                        switch (item.id) {
                        case element_id::projection_type:
                            return read_into(type, item.data, "ProjectionType");
                        case element_id::projection_pose_yaw:
                            return read_into(angles[0], item.data, "ProjectionPoseYaw");
                        case element_id::projection_pose_pitch:
                            return read_into(angles[1], item.data, "ProjectionPosePitch");
                        case element_id::projection_pose_roll:
                            return read_into(angles[2], item.data, "ProjectionPoseRoll");
                        default:
                            return {};
                        }
                    });
                if (!read) {
                    return std::unexpected(read.error());
                }

                const auto yaw = angles[0] == -180.0 ? 180.0 : angles[0];
                const auto roll = angles[2] == -180.0 ? 180.0 : angles[2];
                const auto pose = std::ranges::find_if(poses, [&](const auto& entry) -> bool {
                    return std::get<0>(entry) == yaw && std::get<1>(entry) == roll;
                });
                if (type == 0 && angles[1] == 0.0 && pose != poses.end()) {
                    orientation = std::get<2>(*pose);
                }
            }

            return media::video_stream{
                .codec = {},
                .config = {},
                .frames = frames,
                .orientation = orientation,
                .mastering = mastering,
                .light_level = light_level,
            };
        }

        auto read_entry(std::span<const std::byte> data, entry_fields& fields)
            -> std::expected<void, rei::error> {
            return each_child(data, "TrackEntry", [&](const child& item) -> std::expected<void, rei::error> {
                switch (item.id) {
                case element_id::track_number:
                    return read_into(fields.number, item.data, "TrackNumber");
                case element_id::track_type:
                    return read_into(fields.type, item.data, "TrackType");
                case element_id::codec_id:
                    fields.codec_id = item.data;
                    return {};
                case element_id::codec_private:
                    fields.codec_private = item.data;
                    return {};
                case element_id::default_duration:
                    return read_into(fields.default_duration, item.data, "DefaultDuration");
                case element_id::track_timestamp_scale:
                    return read_into(fields.track_scale, item.data, "TrackTimestampScale");
                case element_id::codec_delay:
                    return read_into(fields.delay, item.data, "CodecDelay");
                case element_id::seek_pre_roll:
                    return read_into(fields.pre_roll, item.data, "SeekPreRoll");
                case element_id::content_encodings:
                    fields.encoded = true;
                    return {};
                case element_id::video:
                    fields.video = item.data;
                    return {};
                case element_id::audio:
                    fields.audio = item.data;
                    return {};
                case element_id::name:
                    fields.name = item.data;
                    return {};
                case element_id::language:
                    fields.language = item.data;
                    return {};
                case element_id::language_bcp47:
                    fields.language_bcp47 = item.data;
                    return {};
                case element_id::flag_default:
                    return read_into(fields.flag_default, item.data, "FlagDefault");
                case element_id::flag_enabled:
                    return read_into(fields.flag_enabled, item.data, "FlagEnabled");
                default:
                    return {};
                }
            });
        }

        auto read_sound(std::span<const std::byte> data) -> std::expected<sound_fields, rei::error> {
            auto fields = sound_fields{};
            return each_child(data, "Audio",
                              [&](const child& item) -> std::expected<void, rei::error> {
                                  switch (item.id) {
                                  case element_id::sampling_frequency:
                                      return read_into(fields.rate, item.data, "SamplingFrequency");
                                  case element_id::output_sampling_frequency:
                                      return read_into(fields.output_rate, item.data,
                                                       "OutputSamplingFrequency");
                                  case element_id::channels:
                                      return read_into(fields.channels, item.data, "Channels");
                                  case element_id::bit_depth:
                                      return read_into(fields.depth, item.data, "BitDepth");
                                  default:
                                      return {};
                                  }
                              })
                .transform([&] -> sound_fields { return fields; });
        }

        auto whole_rate(double rate, std::string_view track) -> std::expected<std::uint32_t, rei::error> {
            if (!std::isfinite(rate) || rate < 1.0 || rate > most_rate || std::floor(rate) != rate) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} track's SamplingFrequency of {} Hz isn't a whole number from 1 to {}",
                                track, rate, most_rate),
                });
            }

            return static_cast<std::uint32_t>(rate);
        }

        auto counted_channels(std::uint64_t channels, std::string_view track)
            -> std::expected<std::uint32_t, rei::error> {
            if (channels == 0 || channels > most_channels) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} track has {} channels, rei reads 1 to {}", track, channels,
                                most_channels),
                });
            }

            return static_cast<std::uint32_t>(channels);
        }

        auto picture_codec_of(std::span<const std::byte> codec_id) -> std::optional<std::string_view> {
            const auto kind = std::ranges::find_if(
                codecs, [&](const codec_entry& known) -> bool { return is_text(codec_id, known.id); });
            return kind != codecs.end() ? std::optional{kind->codec} : std::nullopt;
        }

        auto old_aac_of(std::span<const std::byte> codec_id) -> std::optional<old_aac_entry> {
            const auto kind = std::ranges::find_if(
                old_aac_ids, [&](const old_aac_entry& known) -> bool { return is_text(codec_id, known.id); });
            return kind != old_aac_ids.end() ? std::optional{*kind} : std::nullopt;
        }

        auto sound_codec_of(std::span<const std::byte> codec_id) -> std::optional<std::string_view> {
            if (const auto kind = std::ranges::find_if(
                    sound_codecs,
                    [&](const codec_entry& known) -> bool { return is_text(codec_id, known.id); });
                kind != sound_codecs.end()) {
                return kind->codec;
            }
            if (std::ranges::any_of(
                    pcm_ids, [&](const pcm_entry& known) -> bool { return is_text(codec_id, known.id); })) {
                return "pcm";
            }
            if (old_aac_of(codec_id)) {
                return "aac";
            }
            if (is_text(codec_id, acm_id)) {
                return "acm";
            }

            return std::nullopt;
        }

        auto aac_config_of(const sound_fields& sound, bool sbr, std::string_view track)
            -> std::expected<std::vector<std::byte>, rei::error> {
            const auto rate = whole_rate(sound.rate, track);
            if (!rate) {
                return std::unexpected(rate.error());
            }
            const auto channels = counted_channels(sound.channels, track);
            if (!channels) {
                return std::unexpected(channels.error());
            }
            const auto output = whole_rate(sound.output_rate.value_or(2.0 * *rate), track);
            if (!output) {
                return std::unexpected(output.error());
            }

            auto config = std::vector<std::byte>{};
            auto bits = detail::bit_writer{config};
            const auto put_rate = [&](std::uint32_t value) -> void {
                const auto index = std::ranges::find(detail::aac_rates, value);
                if (index != detail::aac_rates.end()) {
                    bits.bits(static_cast<std::uint32_t>(index - detail::aac_rates.begin()), 4);
                    return;
                }

                bits.bits(15, 4);
                bits.bits(value, 24);
            };
            auto configuration = *channels <= 6 ? *channels : 0U;
            if (*channels == 8) {
                configuration = 7;
            }

            bits.bits(sbr ? 5 : 2, 5);
            put_rate(*rate);
            bits.bits(configuration, 4);
            if (sbr) {
                put_rate(*output);
                bits.bits(2, 5);
            }
            bits.bits(0, 3);
            bits.align();
            return config;
        }

        struct acm_format {
            std::string_view codec;
            std::vector<std::byte> config;
            std::optional<media::sound_info> sound;
            std::optional<std::uint8_t> depth;
        };

        auto read_acm(std::span<const std::byte> record, std::string_view track)
            -> std::expected<acm_format, rei::error> {
            const auto format =
                detail::read_wave_format(record, false, std::format("{} track's WAVEFORMATEX", track));
            if (!format) {
                return std::unexpected(format.error());
            }

            const auto [rate, layout] = format->sound;
            if (layout.count > most_channels || rate > most_rate) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} track's WAVEFORMATEX says {} channels at {} Hz", track, layout.count,
                                rate),
                });
            }

            switch (format->tag) {
            case 0x1:
            case 0x3:
                return acm_format{
                    .codec = *format->codec,
                    .config = {},
                    .sound = format->sound,
                    .depth = format->depth,
                };
            case 0x55:
                return acm_format{.codec = "mp3", .config = {}, .sound = std::nullopt, .depth = std::nullopt};
            case 0xff: {
                auto config =
                    detail::read_aac_config(format->extension)
                        ? std::expected<std::vector<std::byte>, rei::error>{format->extension |
                                                                            std::ranges::to<std::vector>()}
                        : detail::write_aac_config(
                              {.rate = rate, .channels = detail::named_layout(layout.count)});
                if (!config) {
                    return std::unexpected(config.error());
                }

                return acm_format{
                    .codec = "aac",
                    .config = *std::move(config),
                    .sound = std::nullopt,
                    .depth = std::nullopt,
                };
            }
            case 0x2000:
                return acm_format{.codec = "ac3", .config = {}, .sound = std::nullopt, .depth = std::nullopt};
            default:
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("the {} track's WAVEFORMATEX has the format tag 0x{:04x}; rei reads PCM (1), "
                                "float (3), MP3 (0x55), AAC (0xff) and AC-3 (0x2000) from it",
                                track, format->tag),
                });
            }
        }

        auto describe_sound(const entry_fields& fields, std::string_view codec, std::string_view track)
            -> std::expected<media::audio_stream, rei::error> {
            auto record = fields.codec_private.value_or(std::span<const std::byte>{});
            const auto sound = fields.audio ? read_sound(*fields.audio) : sound_fields{};
            if (!sound) {
                return std::unexpected(sound.error());
            }

            auto acm = std::optional<acm_format>{};
            if (codec == "acm") {
                auto read = read_acm(record, track);
                if (!read) {
                    return std::unexpected(read.error());
                }

                acm = *std::move(read);
                codec = acm->codec;
                record = acm->config;
            }

            const auto from_element = [&] -> std::expected<media::sound_info, rei::error> {
                return whole_rate(sound->rate, track)
                    .and_then([&](std::uint32_t rate) -> std::expected<media::sound_info, rei::error> {
                        return counted_channels(sound->channels, track)
                            .transform([&](std::uint32_t channels) -> media::sound_info {
                                return {.rate = rate, .channels = detail::named_layout(channels)};
                            });
                    });
            };
            const auto missing = [&](std::string_view what) -> std::unexpected<rei::error> {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} track has no {}", track, what),
                });
            };

            auto stream = media::audio_stream{.codec = std::string{codec}, .config = {}, .sound = {}};
            auto implied_priming = media::ticks{};
            auto built = std::vector<std::byte>{};
            if (acm && acm->sound) {
                stream.sound = *acm->sound;
                stream.depth = acm->depth;
            } else if (codec == "aac") {
                const auto old = old_aac_of(fields.codec_id);
                if (old && old->profile != "LC") {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format("the {} track is AAC {}, which rei doesn't read", track, old->profile),
                    });
                }
                if (old && !detail::read_aac_config(record)) {
                    auto made = aac_config_of(*sound, old->sbr, track);
                    if (!made) {
                        return std::unexpected(made.error());
                    }

                    built = *std::move(made);
                    record = built;
                }
                if (record.empty()) {
                    return missing("CodecPrivate");
                }

                const auto config = detail::read_aac_config(record);
                if (!config) {
                    return std::unexpected(config.error());
                }

                auto layout = detail::aac_layout(config->channels);
                if (config->channels == 0) {
                    layout = detail::aac_program_layout(record);
                }
                if (config->channels == 0 && !layout) {
                    const auto channels = counted_channels(sound->channels, track);
                    if (!channels) {
                        return std::unexpected(channels.error());
                    }

                    layout = detail::named_layout(*channels);
                }
                if (!layout) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format(
                            "the {} track's AudioSpecificConfig has the channel configuration {}, which "
                            "rei doesn't know",
                            track, config->channels),
                    });
                }

                stream.config = record | std::ranges::to<std::vector>();
                stream.sound = {.rate = config->extended_rate.value_or(config->rate), .channels = *layout};
            } else if (codec == "opus") {
                const auto head = detail::read_opus_head(record);
                if (!head) {
                    return std::unexpected(head.error());
                }

                implied_priming = head->pre_skip;
                stream.config = record | std::ranges::to<std::vector>();
                stream.sound = {.rate = opus_rate, .channels = detail::opus_layout(*head)};
            } else if (codec == "flac") {
                constexpr auto magic = std::string_view{"fLaC"};
                const auto valid =
                    record.size() >= flac_front + flac_info_length &&
                    std::ranges::equal(record.first(magic.size()), std::as_bytes(std::span{magic})) &&
                    (record[magic.size()] & std::byte{0x7f}) == std::byte{} &&
                    detail::big_endian<std::uint32_t>(record, magic.size()) % (1U << 24) == flac_info_length;
                if (!valid) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format(
                            "the {} track's CodecPrivate doesn't start with fLaC and a STREAMINFO block",
                            track),
                    });
                }

                stream.config = record.subspan(flac_front, flac_info_length) | std::ranges::to<std::vector>();
                const auto info = detail::read_flac_info(stream.config);
                if (!info) {
                    return std::unexpected(info.error());
                }

                stream.sound = {.rate = info->rate, .channels = detail::named_layout(info->channels)};
                stream.depth = info->depth;
            } else if (codec == "alac") {
                if (record.size() < alac_config_length) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the {} track's ALACSpecificConfig is {} bytes, less than 24", track,
                                    record.size()),
                    });
                }

                const auto rate = detail::big_endian<std::uint32_t>(record, alac_rate_offset);
                const auto channels = std::to_integer<std::uint32_t>(record[alac_channels_offset]);
                if (rate == 0 || channels == 0) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the {} track's ALACSpecificConfig gives {} channels at {} Hz", track,
                                    channels, rate),
                    });
                }

                stream.config = record | std::ranges::to<std::vector>();
                stream.sound = {.rate = rate, .channels = detail::alac_layout(channels)};
                stream.depth = std::to_integer<std::uint8_t>(record[alac_depth_offset]);
            } else if (codec == "pcm") {
                const auto kind = std::ranges::find_if(pcm_ids, [&](const pcm_entry& known) -> bool {
                    return is_text(fields.codec_id, known.id);
                });
                if (!sound->depth) {
                    return missing("BitDepth");
                }

                const auto named = *sound->depth <= 64
                                       ? detail::pcm_codec(static_cast<std::uint32_t>(*sound->depth),
                                                           kind->floating, kind->big, *sound->depth > 8)
                                       : std::nullopt;
                if (!named) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format("the {} track has samples of {} bits, which rei doesn't read", track,
                                    *sound->depth),
                    });
                }

                const auto info = from_element();
                if (!info) {
                    return std::unexpected(info.error());
                }

                stream.codec = std::string{*named};
                stream.sound = *info;
                stream.depth = static_cast<std::uint8_t>(*sound->depth);
            } else {
                if (codec == "vorbis" && record.empty()) {
                    return missing("CodecPrivate");
                }

                const auto info = from_element();
                if (!info) {
                    return std::unexpected(info.error());
                }

                stream.config = codec == "vorbis" || ((codec == "ac3" || codec == "eac3") && !record.empty())
                                    ? record | std::ranges::to<std::vector>()
                                    : std::vector<std::byte>{};
                stream.sound = *info;
            }

            stream.time_base = {.numerator = 1, .denominator = stream.sound.rate};
            stream.priming =
                fields.delay
                    ? detail::scale(static_cast<media::ticks>(std::min(*fields.delay, farthest)),
                                    stream.sound.rate, nanoseconds_per_second, detail::rounding::nearest)
                    : implied_priming;
            stream.preroll =
                fields.pre_roll > 0
                    ? detail::scale(static_cast<media::ticks>(std::min(fields.pre_roll, farthest)),
                                    stream.sound.rate, nanoseconds_per_second, detail::rounding::nearest)
                    : detail::preroll_of(stream);
            return stream;
        }

        auto describe_picture(const entry_fields& fields, std::string_view codec)
            -> std::expected<media::video_stream, rei::error> {
            if (!fields.codec_private) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} track has no CodecPrivate",
                                detail::printable(text_of(fields.codec_id))),
                });
            }
            if (!fields.video) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} track has no Video element",
                                detail::printable(text_of(fields.codec_id))),
                });
            }

            const auto format = detail::frame_format_of(codec, *fields.codec_private);
            if (!format) {
                return std::unexpected(format.error());
            }

            auto described = describe_video(*fields.video, *format);
            if (!described) {
                return std::unexpected(described.error());
            }

            described->codec = std::string{codec};
            described->config = *fields.codec_private | std::ranges::to<std::vector>();
            return described;
        }

        auto rate_of(std::uint64_t frame) noexcept -> std::optional<media::frame_rate> {
            for (const auto seconds : {std::uint64_t{1'000}, std::uint64_t{1'001}}) {
                const auto span = seconds * nanoseconds_per_second;
                const auto thousands = ((span / 1'000) + (frame / 2)) / frame;
                const auto count = thousands * 1'000;
                const auto covered = count * frame;
                if (std::max(covered, span) - std::min(covered, span) < count) {
                    return detail::frame_rate_of(count, seconds);
                }
            }

            return detail::frame_rate_of(nanoseconds_per_second, frame);
        }

        auto describe_track(const entry_fields& fields, std::expected<void, rei::error> walked,
                            const media::time_base& base, std::uint64_t scale)
            -> std::pair<media::track_info, track_clock> {
            const auto sound = fields.type == 2;
            const auto shown = detail::printable(text_of(fields.codec_id));
            const auto known = sound ? sound_codec_of(fields.codec_id) : picture_codec_of(fields.codec_id);

            auto clock = track_clock{
                .number = fields.number,
                .problem = std::nullopt,
                .sound = sound,
                .multiplier = 1,
                .divisor = 1,
                .delay = 0,
                .frame = std::nullopt,
                .rounding = 0,
            };
            const auto fail = [&](media::error_code code, std::string detail) -> void {
                clock.problem = rei::error{code, std::move(detail)};
            };

            if (!walked) {
                clock.problem = walked.error();
            } else if (fields.number == 0) {
                fail(media::error_code::invalid_data, std::format("the {} track has the number 0", shown));
            } else if (!known) {
                fail(media::error_code::not_supported,
                     std::format("the codec of the {} track isn't one rei reads", shown));
            } else if (fields.encoded) {
                fail(media::error_code::not_supported,
                     std::format(
                         "the {} track's blocks are compressed or encrypted (ContentEncodings), which rei "
                         "doesn't read",
                         shown));
            } else if (fields.track_scale != 1.0) {
                fail(media::error_code::not_supported,
                     std::format("the {} track has a TrackTimestampScale of {}, rei reads 1 only", shown,
                                 fields.track_scale));
            } else if (fields.default_duration == 0) {
                fail(media::error_code::invalid_data,
                     std::format("the {} track has a DefaultDuration of 0", shown));
            }

            const auto language = fields.language_bcp47 ? fields.language_bcp47 : fields.language;
            auto info = media::track_info{
                .stream = media::video_stream{},
                .name = string_of(fields.name),
                .language = language ? string_of(*language) : std::string{"eng"},
                .preferred = fields.flag_default != 0 && fields.flag_enabled != 0,
            };
            if (info.language == "und" || info.language->empty()) {
                info.language.reset();
            }

            const auto name = known && *known != "pcm" && *known != "acm" ? *known : std::string_view{shown};
            if (sound) {
                auto described =
                    clock.problem
                        ? std::expected<media::audio_stream, rei::error>{std::unexpected(*clock.problem)}
                        : describe_sound(fields, *known, shown);
                if (!described) {
                    clock.problem = described.error();
                    const auto sound_info =
                        fields.audio ? read_sound(*fields.audio).value_or(sound_fields{}) : sound_fields{};
                    const auto rate = whole_rate(sound_info.rate, shown).value_or(default_rate);
                    described = media::audio_stream{
                        .codec = std::string{name},
                        .config = fields.codec_private.value_or(std::span<const std::byte>{}) |
                                  std::ranges::to<std::vector>(),
                        .sound =
                            {
                                .rate = rate,
                                .channels = detail::named_layout(
                                    counted_channels(sound_info.channels, shown).value_or(1)),
                            },
                        .time_base = {.numerator = 1, .denominator = rate},
                    };
                }

                const auto rate = std::uint64_t{described->sound.rate};
                clock.multiplier = base.numerator * rate;
                clock.divisor = base.denominator;
                clock.delay = described->priming;
                clock.rounding = detail::scale(1, clock.multiplier, clock.divisor, detail::rounding::up);
                if (fields.default_duration) {
                    clock.frame =
                        detail::scale(static_cast<media::ticks>(std::min(*fields.default_duration, farthest)),
                                      rate, nanoseconds_per_second, detail::rounding::nearest);
                }

                info.stream = *std::move(described);
                return {std::move(info), std::move(clock)};
            }

            auto described =
                clock.problem
                    ? std::expected<media::video_stream, rei::error>{std::unexpected(*clock.problem)}
                    : describe_picture(fields, name);
            const auto delay = ticks_of(fields.delay.value_or(0), scale, "CodecDelay");
            const auto frame =
                fields.default_duration
                    ? ticks_of(*fields.default_duration, scale, "DefaultDuration")
                          .transform([](media::ticks ticks) -> std::optional<media::ticks> { return ticks; })
                    : std::expected<std::optional<media::ticks>, rei::error>{std::nullopt};
            if (described && !delay) {
                described = std::unexpected(delay.error());
            }
            if (described && !frame) {
                described = std::unexpected(frame.error());
            }
            if (!described) {
                clock.problem = described.error();
                auto fallback = fields.video ? describe_video(*fields.video, media::frame_format::nv12)
                                                   .value_or(media::video_stream{})
                                             : media::video_stream{};
                fallback.codec = std::string{name};
                fallback.config = fields.codec_private.value_or(std::span<const std::byte>{}) |
                                  std::ranges::to<std::vector>();
                described = std::move(fallback);
            } else {
                clock.delay = *delay;
                clock.frame = *frame;
                described->rate = fields.default_duration.and_then(rate_of);
            }

            described->time_base = base;
            info.stream = *std::move(described);
            return {std::move(info), std::move(clock)};
        }

        auto list_tracks(std::span<const std::byte> tracks, const media::time_base& base, std::uint64_t scale)
            -> std::expected<listing, rei::error> {
            auto listed = listing{};
            const auto walked =
                each_child(tracks, "Tracks", [&](const child& entry) -> std::expected<void, rei::error> {
                    if (entry.id != element_id::track_entry) {
                        return {};
                    }

                    auto fields = entry_fields{};
                    auto read = read_entry(entry.data, fields);
                    if (fields.type != 1 && fields.type != 2) {
                        return {};
                    }
                    if (listed.tracks.size() == most_listed) {
                        return std::unexpected(rei::error{
                            media::error_code::limit_exceeded,
                            std::format("the Tracks element has more than the {} tracks rei reads",
                                        most_listed),
                        });
                    }

                    auto [info, clock] = describe_track(fields, std::move(read), base, scale);
                    const auto earlier = std::ranges::find(listed.clocks, clock.number, &track_clock::number);
                    if (!clock.problem && earlier != listed.clocks.end()) {
                        clock.problem = rei::error{
                            media::error_code::invalid_data,
                            std::format("track {} has the number {} of track {}", listed.clocks.size(),
                                        clock.number, earlier - listed.clocks.begin()),
                        };
                    }

                    listed.tracks.push_back(std::move(info));
                    listed.clocks.push_back(std::move(clock));
                    return {};
                });
            if (!walked) {
                return std::unexpected(walked.error());
            }

            return listed;
        }

        auto index_of(std::span<const std::byte> cues, std::uint64_t segment, std::uint64_t room)
            -> std::expected<std::vector<cue>, rei::error> {
            auto found = std::vector<cue>{};
            const auto walked =
                each_child(cues, "Cues", [&](const child& point) -> std::expected<void, rei::error> {
                    if (point.id != element_id::cue_point) {
                        return {};
                    }

                    auto time = std::optional<std::uint64_t>{};
                    const auto timed = each_child(point.data, "CuePoint",
                                                  [&](const child& item) -> std::expected<void, rei::error> {
                                                      if (item.id != element_id::cue_time) {
                                                          return {};
                                                      }

                                                      return read_into(time, item.data, "CueTime");
                                                  });
                    if (!timed) {
                        return timed;
                    }
                    if (!time || *time > farthest) {
                        return std::unexpected(rei::error{media::error_code::invalid_data,
                                                          "a CuePoint has no CueTime rei's ticks hold"});
                    }

                    return each_child(
                        point.data, "CuePoint", [&](const child& item) -> std::expected<void, rei::error> {
                            if (item.id != element_id::cue_track_positions) {
                                return {};
                            }

                            auto number = std::optional<std::uint64_t>{};
                            auto position = std::optional<std::uint64_t>{};
                            const auto read = each_child(
                                item.data, "CueTrackPositions",
                                [&](const child& part) -> std::expected<void, rei::error> {
                                    switch (part.id) {
                                    case element_id::cue_track:
                                        return read_into(number, part.data, "CueTrack");
                                    case element_id::cue_cluster_position:
                                        return read_into(position, part.data, "CueClusterPosition");
                                    default:
                                        return {};
                                    }
                                });
                            if (!read) {
                                return read;
                            }
                            if (!number || !position) {
                                return std::unexpected(rei::error{
                                    media::error_code::invalid_data,
                                    "a CueTrackPositions element lacks its CueTrack or CueClusterPosition"});
                            }
                            if (*position >= room) {
                                return std::unexpected(rei::error{
                                    media::error_code::invalid_data,
                                    std::format("the Cues point at position {}, past the end of the Segment",
                                                *position),
                                });
                            }
                            if (found.size() == most_cues) {
                                return std::unexpected(rei::error{
                                    media::error_code::limit_exceeded,
                                    std::format("the Cues list more than the {} points rei indexes",
                                                most_cues),
                                });
                            }

                            found.push_back(
                                {.time = static_cast<media::ticks>(*time), .offset = segment + *position});
                            return {};
                        });
                });
            if (!walked) {
                return std::unexpected(walked.error());
            }

            return found;
        }

        auto read_unsigned(const media::file_source& source, const element& found)
            -> std::expected<std::uint64_t, rei::error> {
            auto bytes = std::array<std::byte, 8>{};
            const auto size = found.size.value_or(0);
            if (size > bytes.size()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} element at offset {} is {} bytes, more than an "
                                "integer's 8",
                                name_of(found.id), found.offset, size),
                });
            }

            const auto wanted = std::span{bytes}.first(static_cast<std::size_t>(size));
            const auto got = source.read(found.data, wanted);
            if (!got) {
                return std::unexpected(got.error());
            }
            if (*got < wanted.size()) {
                return std::unexpected(rei::error{
                    media::error_code::truncated,
                    std::format("the file ends inside the {} element at offset {}", name_of(found.id),
                                found.offset),
                });
            }

            return unsigned_of(wanted, name_of(found.id));
        }

        auto read_signed(const media::file_source& source, const element& found)
            -> std::expected<std::int64_t, rei::error> {
            return read_unsigned(source, found).transform([&](std::uint64_t value) -> std::int64_t {
                const auto width = found.size.value_or(0) * 8;
                if (width == 0 || width == 64) {
                    return static_cast<std::int64_t>(value);
                }

                const auto sign = std::uint64_t{1} << (width - 1);
                return static_cast<std::int64_t>((value ^ sign) - sign);
            });
        }

        auto read_block(const media::file_source& source, const element& found, const cluster_state& cluster,
                        std::uint64_t number, std::optional<media::ticks> duration,
                        std::optional<std::int64_t> padding, bool referenced)
            -> std::expected<std::optional<block>, rei::error> {
            auto bytes = std::array<std::byte, 11>{};
            const auto size = found.size.value_or(0);
            const auto wanted =
                std::span{bytes}.first(static_cast<std::size_t>(std::min<std::uint64_t>(11, size)));
            const auto got = source.read(found.data, wanted);
            if (!got) {
                return std::unexpected(got.error());
            }
            if (*got < wanted.size()) {
                return std::unexpected(rei::error{
                    media::error_code::truncated,
                    std::format("the file ends inside the {} at offset {}", name_of(found.id), found.offset),
                });
            }

            const auto track_length = wanted.empty() ? 0uz : length_of(wanted[0]);
            if (track_length > 8) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} at offset {} has a track number longer than 8 bytes",
                                name_of(found.id), found.offset),
                });
            }
            if (wanted.empty() || wanted.size() < track_length + 3) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} at offset {} is {} bytes, too few for its header", name_of(found.id),
                                found.offset, size),
                });
            }

            auto track = std::to_integer<std::uint64_t>(wanted[0]) & (0xffU >> track_length);
            for (const auto byte : wanted.subspan(1, track_length - 1)) {
                track = (track << 8) | std::to_integer<std::uint64_t>(byte);
            }
            if (track != number) {
                return std::nullopt;
            }
            if (!cluster.time) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} at offset {} comes before its Cluster's Timestamp", name_of(found.id),
                                found.offset),
                });
            }

            const auto offset =
                static_cast<std::int16_t>(detail::big_endian<std::uint16_t>(wanted, track_length));
            const auto flags = std::to_integer<std::uint32_t>(wanted[track_length + 2]);
            return block{
                .kind = found.id,
                .element = found.offset,
                .offset = found.data + track_length + 3,
                .size = size - track_length - 3,
                .time = *cluster.time + offset,
                .duration = duration,
                .padding = padding,
                .lacing = (flags >> 1) & 0x03,
                .key = found.id == element_id::simple_block ? (flags & 0x80) != 0 : !referenced,
            };
        }

        auto read_group(const media::file_source& source, const element& group, const cluster_state& cluster,
                        std::uint64_t number) -> std::expected<std::optional<block>, rei::error> {
            const auto end = group.data + group.size.value_or(0);
            auto found = std::optional<element>{};
            auto duration = std::optional<media::ticks>{};
            auto padding = std::optional<std::int64_t>{};
            auto referenced = false;
            for (auto offset = group.data; offset < end;) {
                const auto part = read_element(source, offset, end, "BlockGroup");
                if (!part) {
                    return std::unexpected(part.error());
                }
                if (!part->size) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the {} element at offset {} has an unknown size", name_of(part->id),
                                    part->offset),
                    });
                }

                if (part->id == element_id::block) {
                    found = *part;
                } else if (part->id == element_id::reference_block) {
                    referenced = true;
                } else if (part->id == element_id::block_duration) {
                    const auto value = read_unsigned(source, *part);
                    if (!value) {
                        return std::unexpected(value.error());
                    }
                    if (*value > farthest) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format(
                                "the BlockDuration at offset {} is {} ticks, past what rei's ticks hold",
                                part->offset, *value),
                        });
                    }

                    duration = static_cast<media::ticks>(*value);
                } else if (part->id == element_id::discard_padding) {
                    const auto value = read_signed(source, *part);
                    if (!value) {
                        return std::unexpected(value.error());
                    }

                    padding = *value;
                }

                offset = part->data + *part->size;
            }
            if (!found) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the BlockGroup at offset {} has no Block", group.offset),
                });
            }

            return read_block(source, *found, cluster, number, duration, padding, referenced);
        }

        auto next_block(const media::file_source& source, const layout& file, cursor& place,
                        std::uint64_t number, std::uint64_t end)
            -> std::expected<std::optional<block>, rei::error> {
            const auto finish = [&](rei::error error) -> std::expected<std::optional<block>, rei::error> {
                place = cursor{.offset = file.end, .cluster = std::nullopt};
                return std::unexpected(std::move(error));
            };
            const auto abandon = [&](rei::error error) -> std::expected<std::optional<block>, rei::error> {
                if (error.code() == media::error_code::truncated || !place.cluster || !place.cluster->end) {
                    return finish(std::move(error));
                }

                place = {.offset = *place.cluster->end, .cluster = std::nullopt};
                return std::unexpected(std::move(error));
            };

            while (true) {
                if (!place.cluster) {
                    if (place.offset >= end) {
                        return std::nullopt;
                    }

                    const auto found = read_element(source, place.offset, file.segment_end, "Segment");
                    if (!found) {
                        return finish(found.error());
                    }
                    if (found->id == element_id::ebml || found->id == element_id::segment) {
                        place = cursor{.offset = file.end, .cluster = std::nullopt};
                        return std::nullopt;
                    }
                    if (found->id == element_id::cluster) {
                        place = {
                            .offset = found->data,
                            .cluster =
                                cluster_state{
                                    .end = found->size ? std::optional{found->data + *found->size}
                                                       : std::nullopt,
                                    .time = std::nullopt,
                                },
                        };
                        continue;
                    }
                    if (!found->size) {
                        return finish(rei::error{
                            media::error_code::invalid_data,
                            std::format("the {} element at offset {} has an unknown size, which "
                                        "only a Cluster may have",
                                        name_of(found->id), found->offset),
                        });
                    }

                    place.offset = found->data + *found->size;
                    continue;
                }

                auto& cluster = *place.cluster;
                if (place.offset >= cluster.end.value_or(end) || (end < file.end && place.offset >= end)) {
                    place.cluster.reset();
                    continue;
                }

                const auto found = read_element(source, place.offset,
                                                cluster.end ? cluster.end : file.segment_end, "Cluster");
                if (!found) {
                    return abandon(found.error());
                }
                if (!cluster.end && std::ranges::contains(cluster_ends, found->id)) {
                    place.cluster.reset();
                    continue;
                }
                if (!found->size) {
                    return abandon(rei::error{
                        media::error_code::invalid_data,
                        std::format("the {} element at offset {} in a Cluster has an unknown size",
                                    name_of(found->id), found->offset),
                    });
                }

                place.offset = found->data + *found->size;
                switch (found->id) {
                case element_id::timestamp: {
                    const auto value = read_unsigned(source, *found);
                    if (!value) {
                        return abandon(value.error());
                    }
                    if (*value > farthest) {
                        return abandon(rei::error{
                            media::error_code::invalid_data,
                            std::format("the Cluster's Timestamp at offset {} is {} ticks, past what rei's "
                                        "ticks hold",
                                        found->offset, *value),
                        });
                    }

                    cluster.time = static_cast<media::ticks>(*value);
                    continue;
                }
                case element_id::simple_block:
                case element_id::block_group: {
                    auto read =
                        found->id == element_id::simple_block
                            ? read_block(source, *found, cluster, number, std::nullopt, std::nullopt, false)
                            : read_group(source, *found, cluster, number);
                    if (!read && read.error().code() == media::error_code::truncated) {
                        return finish(read.error());
                    }
                    if (!read || *read) {
                        return read;
                    }

                    continue;
                }
                default:
                    continue;
                }
            }
        }

        auto time_of(const track_clock& clock, media::ticks raw) noexcept -> media::ticks {
            return detail::scale(raw, clock.multiplier, clock.divisor, detail::rounding::nearest) -
                   clock.delay;
        }

        auto lace_of(const block& item, std::span<const std::byte> data)
            -> std::expected<std::vector<std::span<const std::byte>>, rei::error> {
            if (item.lacing == 0) {
                return std::vector{data};
            }

            const auto damaged = [&](std::string_view what) -> std::unexpected<rei::error> {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the lace of the {} at offset {} {}", name_of(item.kind), item.element, what),
                });
            };
            if (data.empty()) {
                return damaged("has no frame count");
            }

            const auto count = std::to_integer<std::size_t>(data[0]) + 1;
            auto rest = data.subspan(1);
            auto sizes = std::vector<std::uint64_t>{};
            if (item.lacing == fixed_lacing) {
                if (rest.size() % count != 0) {
                    return damaged(std::format("splits {} bytes into {} equal frames", rest.size(), count));
                }

                sizes.assign(count - 1, rest.size() / count);
            } else if (item.lacing == xiph_lacing) {
                for (auto i = 1uz; i < count; i++) {
                    auto size = std::uint64_t{};
                    auto more = true;
                    while (more) {
                        if (rest.empty()) {
                            return damaged("ends inside its frame sizes");
                        }

                        const auto byte = std::to_integer<std::uint64_t>(rest[0]);
                        rest = rest.subspan(1);
                        size += byte;
                        more = byte == 0xff;
                    }

                    sizes.push_back(size);
                }
            } else {
                auto previous = std::int64_t{};
                for (auto i = 1uz; i < count; i++) {
                    const auto length = rest.empty() ? 9uz : length_of(rest[0]);
                    if (length > 8 || length > rest.size()) {
                        return damaged("ends inside its frame sizes");
                    }

                    auto value = std::to_integer<std::uint64_t>(rest[0]) & (0xffU >> length);
                    for (const auto byte : rest.subspan(1, length - 1)) {
                        value = (value << 8) | std::to_integer<std::uint64_t>(byte);
                    }
                    rest = rest.subspan(length);

                    const auto bias = (std::int64_t{1} << ((7 * length) - 1)) - 1;
                    const auto size = i == 1 ? static_cast<std::int64_t>(value)
                                             : previous + (static_cast<std::int64_t>(value) - bias);
                    if (size < 0 || std::cmp_greater(size, data.size())) {
                        return damaged(std::format("gives frame {} a size of {} bytes", i - 1, size));
                    }

                    sizes.push_back(static_cast<std::uint64_t>(size));
                    previous = size;
                }
            }

            auto frames = std::vector<std::span<const std::byte>>{};
            for (const auto size : sizes) {
                if (size > rest.size()) {
                    return damaged(
                        std::format("holds {} bytes, less than its frame sizes add up to", data.size()));
                }

                frames.push_back(rest.first(static_cast<std::size_t>(size)));
                rest = rest.subspan(static_cast<std::size_t>(size));
            }

            frames.push_back(rest);
            return frames;
        }

        auto sound_packets(const media::audio_stream& stream, const track_clock& clock, const block& item,
                           std::span<const std::byte> data)
            -> std::expected<std::vector<media::packet>, rei::error> {
            const auto frames = lace_of(item, data);
            if (!frames) {
                return std::unexpected(frames.error());
            }

            const auto kind = detail::pcm_kind_of(stream.codec);
            const auto sample = kind ? std::size_t{kind->bytes} * stream.sound.channels.count : 0uz;
            auto packets = std::vector<media::packet>{};
            auto time = time_of(clock, item.time);
            const auto advance = [&](media::ticks step) -> std::expected<void, rei::error> {
                if (time > farthest_tick || step > farthest_tick - time) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the {} at offset {} reaches past what rei's ticks hold",
                                    name_of(item.kind), item.element),
                    });
                }

                time += step;
                return {};
            };
            for (const auto frame : *frames) {
                if (kind) {
                    if (sample == 0 || frame.size() % sample != 0) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("the {} at offset {} holds a frame of {} bytes, not a whole number "
                                        "of {}-byte samples",
                                        name_of(item.kind), item.element, frame.size(), sample),
                        });
                    }

                    for (auto rest = frame; !rest.empty();) {
                        const auto piece = rest.first(std::min(rest.size(), most_pcm_samples * sample));
                        packets.push_back(
                            {.data = piece | std::ranges::to<std::vector>(), .time = time, .key = true});
                        if (const auto moved = advance(static_cast<media::ticks>(piece.size() / sample));
                            !moved) {
                            return std::unexpected(moved.error());
                        }
                        rest = rest.subspan(piece.size());
                    }
                    continue;
                }

                auto length = detail::packet_length(stream, frame);
                const auto known = length.has_value();
                if (!length && frames->size() == 1 && item.duration) {
                    length = detail::scale(*item.duration, clock.multiplier, clock.divisor,
                                           detail::rounding::nearest);
                } else if (!length) {
                    length = clock.frame;
                }
                if (!length && frames->size() > 1) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format(
                            "the {} at offset {} laces {} frames of {}, whose lengths rei doesn't know "
                            "without a DefaultDuration",
                            name_of(item.kind), item.element, frames->size(), stream.codec),
                    });
                }

                packets.push_back({
                    .data = frame | std::ranges::to<std::vector>(),
                    .time = time,
                    .duration = known ? std::nullopt : length,
                    .key = true,
                });
                if (const auto moved = advance(length.value_or(0)); !moved) {
                    return std::unexpected(moved.error());
                }
            }

            if (!item.padding || *item.padding == 0) {
                return packets;
            }
            if (*item.padding < 0) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "the {} at offset {} has a DiscardPadding of {} ns, which cuts its start, and rei "
                        "cuts only the end of a track",
                        name_of(item.kind), item.element, *item.padding),
                });
            }

            auto cut = detail::scale(*item.padding, stream.sound.rate, nanoseconds_per_second,
                                     detail::rounding::nearest);
            while (cut > 0 && !packets.empty()) {
                auto& last = packets.back();
                const auto length = last.duration ? last.duration : detail::packet_length(stream, last.data);
                if (!length) {
                    break;
                }
                if (cut < *length) {
                    last.duration = *length - cut;
                    break;
                }

                cut -= *length;
                packets.pop_back();
            }

            return packets;
        }

        auto picture_packets(const track_clock& clock, const block& item, std::span<const std::byte> data)
            -> std::expected<std::vector<media::packet>, rei::error> {
            if (item.lacing != 0) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "the {} at offset {} laces several frames of the video track, which rei doesn't read",
                        name_of(item.kind), item.element),
                });
            }

            return std::vector{
                media::packet{
                    .data = data | std::ranges::to<std::vector>(),
                    .time = time_of(clock, item.time),
                    .duration = item.duration ? item.duration : clock.frame,
                    .key = item.key,
                },
            };
        }

        auto put(std::vector<std::byte>& into, std::uint64_t value, std::size_t width) -> void {
            for (auto i = width; i > 0; i--) {
                into.push_back(static_cast<std::byte>((value >> (8 * (i - 1))) & 0xff));
            }
        }

        auto put_head(std::vector<std::byte>& into, element_id identity, std::optional<std::uint64_t> size)
            -> void {
            const auto code = std::to_underlying(identity);
            put(into, code, static_cast<std::size_t>(std::bit_width(code) + 7) / 8);
            if (!size) {
                put(into, unknown_size, long_size_length);
                return;
            }

            auto length = 1uz;
            while (*size >= (std::uint64_t{1} << (7 * length)) - 1) {
                length++;
            }

            put(into, *size | (std::uint64_t{1} << (7 * length)), length);
        }

        auto framed(element_id identity, std::initializer_list<std::span<const std::byte>> parts)
            -> std::vector<std::byte> {
            auto size = 0uz;
            for (const auto part : parts) {
                size += part.size();
            }

            auto bytes = std::vector<std::byte>{};
            put_head(bytes, identity, size);
            for (const auto part : parts) {
                bytes.append_range(part);
            }

            return bytes;
        }

        auto number(element_id identity, std::uint64_t value, std::optional<std::size_t> width = std::nullopt)
            -> std::vector<std::byte> {
            const auto length =
                width.value_or(std::max(1uz, static_cast<std::size_t>(std::bit_width(value) + 7) / 8));
            auto bytes = std::vector<std::byte>{};
            put_head(bytes, identity, length);
            put(bytes, value, length);
            return bytes;
        }

        auto void_like(std::span<const std::byte> replaced) -> std::vector<std::byte> {
            return framed(element_id::void_element, {std::vector<std::byte>(replaced.size() - 2)});
        }

        auto seek_entry(element_id target, std::uint64_t position) -> std::vector<std::byte> {
            return framed(element_id::seek, {
                                                number(element_id::seek_id, std::to_underlying(target)),
                                                number(element_id::seek_position, position, long_size_length),
                                            });
        }

        auto seal(media::file_sink& sink, const cue& cluster, std::uint64_t end)
            -> std::expected<void, rei::error> {
            auto size = std::vector<std::byte>{};
            put(size, (end - cluster.offset - cluster_id_length - long_size_length) | long_size,
                long_size_length);
            return sink.write(cluster.offset + cluster_id_length, size);
        }

        auto signed_number(element_id identity, std::uint64_t value) -> std::vector<std::byte> {
            return number(identity, value,
                          std::max(1uz, static_cast<std::size_t>(std::bit_width(value) + 8) / 8));
        }

        auto text_element(element_id identity, std::string_view value) -> std::vector<std::byte> {
            return framed(identity, {std::as_bytes(std::span{value})});
        }

        struct held_packet {
            media::packet packet;
            std::size_t track;
        };

        struct muxed_track {
            std::optional<media::audio_stream> sound;
            media::time_base base;
            std::optional<media::frame_rate> rate;
            std::uint64_t default_duration_room;
            std::optional<std::uint64_t> streaminfo_at;
            std::optional<media::stream> described;
            bool started;
            bool counted;
            std::optional<media::ticks> first_length;
            std::optional<media::ticks> previous_length;
            bool varied;
            std::optional<media::ticks> stated;
        };

        struct muxing {
            media::file_sink sink;
            std::vector<muxed_track> tracks;
            bool pictures;
            std::uint64_t segment;
            std::uint64_t cues_room;
            std::uint64_t duration_room;
            std::uint64_t end;
            std::optional<cue> cluster;
            std::vector<std::byte> cues;
            std::size_t cue_points;
            std::deque<held_packet> held;
            std::optional<double> last;
            std::vector<std::byte> block;
            bool closed;
        };

        auto stored_of(const muxed_track& track, const media::packet& packet) noexcept -> media::ticks {
            const auto time = track.sound ? packet.time + track.sound->priming : packet.time;
            return detail::scale(time, std::uint64_t{track.base.numerator} * ticks_per_second,
                                 track.base.denominator, detail::rounding::nearest);
        }

        auto heard_of(const muxed_track& track, const media::packet& packet) noexcept -> media::ticks {
            if (!track.sound) {
                return packet.duration.value_or(0);
            }

            return packet.duration
                       ? *packet.duration
                       : detail::packet_length(*track.sound, packet.data).value_or(media::ticks{});
        }

        auto end_of(const muxed_track& track, const media::packet& packet) noexcept
            -> std::chrono::nanoseconds {
            return track.base.to_duration(packet.time + heard_of(track, packet));
        }

        auto open_cluster(muxing& into, media::ticks time) -> std::expected<void, rei::error> {
            if (into.cluster) {
                if (auto sealed = seal(into.sink, *into.cluster, into.end); !sealed) {
                    return sealed;
                }
            }

            auto head = std::vector<std::byte>{};
            put_head(head, element_id::cluster, std::nullopt);
            head.append_range(number(element_id::timestamp, static_cast<std::uint64_t>(time)));
            if (auto written = into.sink.write(into.end, head); !written) {
                return written;
            }

            into.cluster = cue{.time = time, .offset = into.end};
            into.end += head.size();
            return {};
        }

        auto add_cue(muxing& into, media::ticks time, std::size_t track) -> void {
            const auto point = framed(
                element_id::cue_point,
                {
                    number(element_id::cue_time, static_cast<std::uint64_t>(time)),
                    framed(element_id::cue_track_positions,
                           {
                               number(element_id::cue_track, track + 1),
                               number(element_id::cue_cluster_position, into.cluster->offset - into.segment),
                           }),
                });
            if (into.cue_points < most_cues && into.cues.size() + point.size() <= largest_element) {
                into.cues.append_range(point);
                into.cue_points++;
            }
        }

        auto put_block(muxing& into, std::size_t index, const media::packet& packet)
            -> std::expected<void, rei::error> {
            const auto& track = into.tracks[index];
            const auto offset = stored_of(track, packet) - into.cluster->time;
            if (offset < std::numeric_limits<std::int16_t>::min()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the packet of track {} lies {} ms before the start of its Cluster, past the "
                                "32768 ms a Matroska block reaches back",
                                index, -offset),
                });
            }

            auto duration = std::optional<media::ticks>{};
            auto padding = std::optional<media::ticks>{};
            if (track.sound) {
                const auto rate = track.sound->sound.rate;
                const auto length = detail::packet_length(*track.sound, packet.data);
                if (length && packet.duration && *packet.duration < *length) {
                    padding = detail::scale(*length - *packet.duration, nanoseconds_per_second, rate,
                                            detail::rounding::nearest);
                }
                if (!length && packet.duration && packet.duration != track.first_length) {
                    duration =
                        detail::scale(*packet.duration, ticks_per_second, rate, detail::rounding::nearest);
                }
            }

            auto frame = std::vector<std::byte>{};
            put(frame, 0x80 | (index + 1), 1);
            put(frame, static_cast<std::uint16_t>(offset), 2);
            auto& bytes = into.block;
            if (duration || padding) {
                put(frame, 0, 1);
                frame.append_range(packet.data);
                bytes = framed(
                    element_id::block_group,
                    {
                        framed(element_id::block, {frame}),
                        duration ? number(element_id::block_duration, static_cast<std::uint64_t>(*duration))
                                 : std::vector<std::byte>{},
                        padding
                            ? signed_number(element_id::discard_padding, static_cast<std::uint64_t>(*padding))
                            : std::vector<std::byte>{},
                    });
            } else {
                put(frame, packet.key || track.sound ? 0x80 : 0x00, 1);
                bytes.clear();
                put_head(bytes, element_id::simple_block, frame.size() + packet.data.size());
                bytes.append_range(frame);
                bytes.append_range(packet.data);
            }

            if (auto written = into.sink.write(into.end, bytes); !written) {
                return written;
            }

            into.end += bytes.size();
            return {};
        }

        auto place(muxing& into, std::size_t index, const media::packet& packet)
            -> std::expected<void, rei::error> {
            const auto time = stored_of(into.tracks[index], packet);
            if (!into.cluster || time - into.cluster->time >= static_cast<media::ticks>(ticks_per_second)) {
                if (auto opened = open_cluster(into, time); !opened) {
                    return opened;
                }
                if (!into.pictures) {
                    add_cue(into, time, index);
                }
            }

            return put_block(into, index, packet);
        }

        auto release(muxing& into, std::chrono::nanoseconds limit) -> std::expected<void, rei::error> {
            for (auto i = 0uz; i < into.held.size();) {
                if (end_of(into.tracks[into.held[i].track], into.held[i].packet) > limit) {
                    i++;
                    continue;
                }

                const auto taken = std::move(into.held[i]);
                into.held.erase(into.held.begin() + static_cast<std::ptrdiff_t>(i));
                if (auto placed = place(into, taken.track, taken.packet); !placed) {
                    return placed;
                }
            }

            return {};
        }

        auto common_fields(const media::track_info& info, std::size_t index, std::uint64_t type)
            -> std::vector<std::byte> {
            auto bytes = std::vector<std::byte>{};
            bytes.append_range(number(element_id::track_number, index + 1));
            bytes.append_range(number(element_id::track_uid, index + 1));
            bytes.append_range(number(element_id::track_type, type));
            if (!info.preferred) {
                bytes.append_range(number(element_id::flag_default, 0));
            }
            if (!info.name.empty()) {
                bytes.append_range(text_element(element_id::name, info.name));
            }

            const auto legacy = info.language && info.language->size() == 3 &&
                                std::ranges::all_of(*info.language, [](char letter) -> bool {
                                    return letter >= 'a' && letter <= 'z';
                                });
            if (info.language && !info.language->empty() && !legacy) {
                bytes.append_range(text_element(element_id::language_bcp47, *info.language));
            }
            bytes.append_range(text_element(element_id::language, legacy ? *info.language : "und"));
            return bytes;
        }

        auto picture_payload(const media::video_stream& stream)
            -> std::expected<std::vector<std::byte>, rei::error> {
            const auto kind = std::ranges::find(codecs, stream.codec, &codec_entry::codec);
            if (kind == codecs.end()) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("the stream's codec is \"{}\", rei writes av1, h264 and h265 into Matroska",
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
            if (stream.time_base.numerator == 0 || stream.time_base.denominator == 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the stream's time base is {}/{}", stream.time_base.numerator,
                                stream.time_base.denominator),
                });
            }
            if (stream.rate && (stream.rate->numerator == 0 || stream.rate->denominator == 0)) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the stream's frame rate is {}/{}", stream.rate->numerator,
                                stream.rate->denominator),
                });
            }

            const auto pose = std::ranges::find_if(
                poses, [&](const auto& entry) -> bool { return std::get<2>(entry) == stream.orientation; });
            if (pose == poses.end()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the stream's orientation is {}, none of the eight rei names",
                                std::to_underlying(stream.orientation)),
                });
            }

            auto colour = std::vector<std::byte>{};
            if (frames.color.primaries != media::primaries::unspecified) {
                colour.append_range(
                    number(element_id::primaries, std::to_underlying(frames.color.primaries)));
            }
            if (frames.color.transfer != media::transfer::unspecified) {
                colour.append_range(
                    number(element_id::transfer_characteristics, std::to_underlying(frames.color.transfer)));
            }
            if (frames.matrix != media::matrix::unspecified) {
                colour.append_range(
                    number(element_id::matrix_coefficients, std::to_underlying(frames.matrix)));
            }
            if (!colour.empty() || frames.range == media::range::full) {
                colour.append_range(number(element_id::range, frames.range == media::range::full ? 2 : 1));
            }
            if (const auto sited = std::ranges::find(sitings, frames.siting, &siting_entry::siting);
                sited != sitings.end()) {
                colour.append_range(number(element_id::chroma_siting_horz, sited->horizontal));
                colour.append_range(number(element_id::chroma_siting_vert, sited->vertical));
            }
            if (stream.light_level) {
                colour.append_range(number(element_id::max_cll, stream.light_level->max_content));
                colour.append_range(number(element_id::max_fall, stream.light_level->max_frame_average));
            }
            if (stream.mastering) {
                const auto& given = *stream.mastering;
                const auto values = std::to_array({
                    given.red.x,
                    given.red.y,
                    given.green.x,
                    given.green.y,
                    given.blue.x,
                    given.blue.y,
                    given.white.x,
                    given.white.y,
                    given.max_luminance,
                    given.min_luminance,
                });

                auto metadata = std::vector<std::byte>{};
                for (auto i = 0uz; i < values.size(); i++) {
                    const auto chromaticity = i < chromaticity_elements;
                    const auto& [identity, name] = mastering_elements[i];
                    if (!std::isfinite(values[i]) || values[i] < 0.0 || (chromaticity && values[i] > 1.0)) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_argument,
                            std::format(
                                "the stream's mastering display gives Matroska's {} the value {}, which "
                                "it holds {}",
                                name, values[i], chromaticity ? "from 0 to 1" : "from 0 up"),
                        });
                    }

                    metadata.append_range(
                        number(identity, std::bit_cast<std::uint64_t>(values[i]), long_size_length));
                }
                colour.append_range(framed(element_id::mastering_metadata, {metadata}));
            }

            const auto projection =
                stream.orientation == media::orientation::upright
                    ? std::vector<std::byte>{}
                    : framed(element_id::projection,
                             {
                                 number(element_id::projection_type, 0),
                                 number(element_id::projection_pose_yaw,
                                        std::bit_cast<std::uint64_t>(std::get<0>(*pose)), long_size_length),
                                 number(element_id::projection_pose_roll,
                                        std::bit_cast<std::uint64_t>(std::get<1>(*pose)), long_size_length),
                             });

            auto bytes = text_element(element_id::codec_id, kind->id);
            bytes.append_range(framed(element_id::codec_private, {stream.config}));
            bytes.append_range(
                framed(element_id::video,
                       {
                           number(element_id::pixel_width, frames.width),
                           number(element_id::pixel_height, frames.height),
                           colour.empty() ? std::vector<std::byte>{} : framed(element_id::colour, {colour}),
                           projection,
                       }));
            return bytes;
        }

        struct sound_part {
            std::vector<std::byte> bytes;
            std::optional<std::size_t> streaminfo;
        };

        auto sound_payload(const media::audio_stream& stream) -> std::expected<sound_part, rei::error> {
            const auto rate = stream.sound.rate;
            const auto codec = detail::printable(std::as_bytes(std::span{stream.codec}));
            const auto refused = [&](media::error_code code,
                                     std::string message) -> std::unexpected<rei::error> {
                return std::unexpected(rei::error{code, std::move(message)});
            };
            if (rate == 0 || stream.time_base.numerator != 1 || stream.time_base.denominator != rate) {
                return refused(
                    media::error_code::invalid_argument,
                    std::format("the {} stream's time base is {}/{}, rei writes sound timed in its "
                                "samples, 1/{}",
                                codec, stream.time_base.numerator, stream.time_base.denominator, rate));
            }
            if (stream.sound.channels.count == 0 || stream.sound.channels.count > most_channels) {
                return refused(media::error_code::invalid_argument,
                               std::format("the {} stream has {} channels, Matroska holds 1 to {}", codec,
                                           stream.sound.channels.count, most_channels));
            }
            if (stream.priming < 0 || stream.preroll < 0 || stream.priming > farthest_tick ||
                stream.preroll > farthest_tick) {
                return refused(media::error_code::invalid_argument,
                               std::format("the {} stream's warm-up is {} samples and its pre-roll {}", codec,
                                           stream.priming, stream.preroll));
            }

            auto codec_id = std::string_view{};
            auto depth = stream.depth;
            auto record = std::vector<std::byte>{};
            if (const auto kind = detail::pcm_kind_of(stream.codec)) {
                if (kind->floating && kind->big) {
                    return refused(
                        media::error_code::not_supported,
                        std::format("Matroska holds floating-point samples little-endian only, not {}",
                                    codec));
                }
                if (kind->bytes == 1 && kind->sign) {
                    return refused(media::error_code::not_supported,
                                   std::format("Matroska holds 8-bit samples unsigned only, not {}", codec));
                }

                codec_id = kind->big ? "A_PCM/INT/BIG" : "A_PCM/INT/LIT";
                if (kind->floating) {
                    codec_id = "A_PCM/FLOAT/IEEE";
                }
                depth = static_cast<std::uint8_t>(kind->bytes * 8);

                const auto& channels = stream.sound.channels;
                if (channels.speakers != detail::named_layout(channels.count).speakers) {
                    if (kind->big) {
                        return refused(media::error_code::not_supported,
                                       std::format("Matroska names the speakers of little-endian samples "
                                                   "only, and {} has {} channels with speakers 0x{:x}",
                                                   codec, channels.count, channels.speakers));
                    }

                    codec_id = acm_id;
                    record = detail::write_wave_format(*kind, stream.sound, stream.depth.value_or(*depth));
                }
            } else if (const auto known = std::ranges::find(sound_codecs, stream.codec, &codec_entry::codec);
                       known != sound_codecs.end()) {
                codec_id = known->id;
            } else {
                return refused(
                    media::error_code::not_supported,
                    std::format("the sound stream's codec is \"{}\", which rei doesn't write into Matroska",
                                codec));
            }

            auto streaminfo = std::optional<std::size_t>{};
            auto sampled = static_cast<double>(rate);
            auto output = std::optional<double>{};
            if (stream.codec == "aac") {
                const auto config = detail::read_aac_config(stream.config);
                if (!config) {
                    return std::unexpected(config.error());
                }

                record = stream.config;
                sampled = config->rate;
                if (config->extended_rate) {
                    output = *config->extended_rate;
                }
            } else if (stream.codec == "opus") {
                const auto head = detail::read_opus_head(stream.config);
                if (!head) {
                    return std::unexpected(head.error());
                }
                if (std::cmp_not_equal(head->pre_skip, stream.priming)) {
                    return refused(media::error_code::invalid_argument,
                                   std::format("the opus stream's warm-up is {} samples, but its OpusHead's "
                                               "pre-skip is {}",
                                               stream.priming, head->pre_skip));
                }

                record = stream.config;
            } else if (stream.codec == "flac") {
                if (stream.config.size() != flac_info_length) {
                    return refused(media::error_code::invalid_argument,
                                   std::format("the flac stream's config is {} bytes, not a STREAMINFO of {}",
                                               stream.config.size(), flac_info_length));
                }

                constexpr auto magic = std::string_view{"fLaC"};
                record = std::as_bytes(std::span{magic}) | std::ranges::to<std::vector>();
                put(record, 0x80000000U | flac_info_length, 4);
                record.append_range(stream.config);
                streaminfo = flac_front;
            } else if (stream.codec == "alac" || stream.codec == "vorbis") {
                if (stream.config.size() < (stream.codec == "alac" ? alac_config_length : 1uz)) {
                    return refused(
                        media::error_code::invalid_argument,
                        std::format("the {} stream's config is {} bytes", codec, stream.config.size()));
                }

                record = stream.config;
            }

            auto part =
                sound_part{.bytes = text_element(element_id::codec_id, codec_id), .streaminfo = std::nullopt};
            if (!record.empty()) {
                const auto framed_record = framed(element_id::codec_private, {record});
                if (streaminfo) {
                    streaminfo = part.bytes.size() + framed_record.size() - record.size() + *streaminfo;
                }
                part.bytes.append_range(framed_record);
                part.streaminfo = streaminfo;
            }
            if (stream.priming > 0) {
                part.bytes.append_range(
                    number(element_id::codec_delay,
                           static_cast<std::uint64_t>(detail::scale(stream.priming, nanoseconds_per_second,
                                                                    rate, detail::rounding::nearest))));
            }
            if (stream.preroll > 0) {
                part.bytes.append_range(
                    number(element_id::seek_pre_roll,
                           static_cast<std::uint64_t>(detail::scale(stream.preroll, nanoseconds_per_second,
                                                                    rate, detail::rounding::nearest))));
            }

            auto audio = number(element_id::sampling_frequency, std::bit_cast<std::uint64_t>(sampled),
                                long_size_length);
            if (output) {
                audio.append_range(number(element_id::output_sampling_frequency,
                                          std::bit_cast<std::uint64_t>(*output), long_size_length));
            }
            audio.append_range(number(element_id::channels, stream.sound.channels.count));
            if (depth && *depth > 0) {
                audio.append_range(number(element_id::bit_depth, *depth));
            }
            part.bytes.append_range(framed(element_id::audio, {audio}));
            return part;
        }
    } // namespace

    struct matroska::file::state {
        media::file_source source;
        layout file;
        std::uint64_t start;
        std::vector<media::track_info> tracks;
        std::vector<track_clock> clocks;
        std::vector<cue> cues;
    };

    struct matroska::reader::state {
        std::shared_ptr<const file::state> opened;
        std::size_t track;
        cursor place;
        std::deque<media::packet> waiting;
        std::optional<media::ticks> target;
    };

    matroska::file::file(std::shared_ptr<const file::state> state) noexcept : m_state(std::move(state)) {}

    auto matroska::file::tracks() const noexcept -> std::span<const media::track_info> {
        return m_state->tracks;
    }

    auto matroska::file::track(std::size_t track) const -> std::expected<matroska::reader, rei::error> {
        if (track >= m_state->tracks.size()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("there is no track {}, the file has {}", track, m_state->tracks.size()),
            });
        }
        if (const auto& problem = m_state->clocks[track].problem) {
            return std::unexpected(*problem);
        }

        return matroska::reader{std::make_unique<reader::state>(reader::state{
            .opened = m_state,
            .track = track,
            .place = {.offset = m_state->start, .cluster = std::nullopt},
            .waiting = {},
            .target = std::nullopt,
        })};
    }

    matroska::reader::reader(std::unique_ptr<reader::state> state) noexcept : m_state(std::move(state)) {}
    matroska::reader::reader(reader&& other) noexcept = default;
    auto matroska::reader::operator=(reader&& other) noexcept -> reader& = default;
    matroska::reader::~reader() = default;

    auto matroska::reader::rounding() const noexcept -> media::ticks {
        return m_state->opened->clocks[m_state->track].rounding;
    }

    auto matroska::reader::read() -> std::expected<std::optional<media::packet>, rei::error> {
        auto& current = *m_state;
        const auto& opened = *current.opened;
        const auto& clock = opened.clocks[current.track];
        while (current.waiting.empty()) {
            const auto found =
                next_block(opened.source, opened.file, current.place, clock.number, opened.file.end);
            if (!found) {
                return std::unexpected(found.error());
            }
            if (!*found) {
                return std::nullopt;
            }

            const auto& item = **found;
            if (item.offset > opened.file.size || item.size > opened.file.size - item.offset) {
                current.place = cursor{.offset = opened.file.end, .cluster = std::nullopt};
                return std::unexpected(rei::error{
                    media::error_code::truncated,
                    std::format("the file ends at offset {}, inside the block at offset {}", opened.file.size,
                                item.element),
                });
            }
            if (item.size > largest_frame) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the block at offset {} holds {} bytes, more than the {} rei reads",
                                item.element, item.size, largest_frame),
                });
            }

            auto data = std::vector<std::byte>(static_cast<std::size_t>(item.size));
            const auto got = opened.source.read(item.offset, data);
            if (!got) {
                return std::unexpected(got.error());
            }
            if (*got < data.size()) {
                current.place = cursor{.offset = opened.file.end, .cluster = std::nullopt};
                return std::unexpected(rei::error{
                    media::error_code::truncated,
                    std::format("the file ends inside the block at offset {}", item.element),
                });
            }

            auto packets =
                clock.sound
                    ? sound_packets(std::get<media::audio_stream>(opened.tracks[current.track].stream), clock,
                                    item, data)
                    : picture_packets(clock, item, data);
            if (!packets) {
                return std::unexpected(packets.error());
            }
            if (packets->empty()) {
                continue;
            }

            auto first = packets->begin();
            if (current.target) {
                while (std::next(first) != packets->end() && std::next(first)->time <= *current.target) {
                    first++;
                }

                current.target.reset();
            }

            current.waiting.insert(current.waiting.end(), std::make_move_iterator(first),
                                   std::make_move_iterator(packets->end()));
        }

        auto packet = std::move(current.waiting.front());
        current.waiting.pop_front();
        return packet;
    }

    auto matroska::reader::seek(media::ticks time) -> std::expected<void, rei::error> {
        auto& current = *m_state;
        const auto& opened = *current.opened;
        const auto& clock = opened.clocks[current.track];
        current.waiting.clear();
        current.target.reset();

        auto starts =
            std::vector<cue>{{.time = std::numeric_limits<media::ticks>::min(), .offset = opened.start}};
        for (const auto& point : opened.cues) {
            if (time_of(clock, point.time) <= time) {
                starts.push_back(point);
            }
        }
        std::ranges::sort(starts, std::ranges::greater{}, &cue::offset);
        const auto repeated = std::ranges::unique(starts, {}, &cue::offset);
        starts.erase(repeated.begin(), repeated.end());

        for (auto i = 0uz; i < starts.size(); i++) {
            const auto from = starts[i].offset;
            if (from != opened.start) {
                const auto found = read_element(opened.source, from, opened.file.segment_end, "Segment");
                if (!found) {
                    return std::unexpected(found.error());
                }
                if (found->id != element_id::cluster) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format(
                            "the Cues point at offset {} for time {}, where there is a {} element, not a "
                            "Cluster",
                            from, starts[i].time, name_of(found->id)),
                    });
                }
            }

            const auto until = i == 0 ? opened.file.end : std::min(starts[i - 1].offset, opened.file.end);
            auto place = cursor{.offset = from, .cluster = std::nullopt};
            auto chosen = std::optional<std::pair<cursor, media::ticks>>{};
            while (true) {
                const auto before = place;
                const auto found = next_block(opened.source, opened.file, place, clock.number, until);
                if (!found || (*found && !clock.sound && !(*found)->key)) {
                    continue;
                }
                if (!*found) {
                    break;
                }

                const auto reached = time_of(clock, (*found)->time);
                if (reached > time) {
                    break;
                }
                if (!chosen || reached > chosen->second) {
                    chosen = std::pair{before, reached};
                }
            }
            if (chosen) {
                current.place = chosen->first;
                if (clock.sound) {
                    current.target = time;
                }

                return {};
            }
        }

        current.place = {.offset = opened.start, .cluster = std::nullopt};
        return {};
    }

    auto matroska::name() noexcept -> std::string_view {
        return "matroska";
    }

    auto matroska::matches(std::span<const std::byte> head) noexcept -> bool {
        constexpr auto magic =
            std::to_array({std::byte{0x1a}, std::byte{0x45}, std::byte{0xdf}, std::byte{0xa3}});
        return head.size() >= magic.size() && std::ranges::equal(head.first(magic.size()), magic);
    }

    auto matroska::open(media::file_source source) -> std::expected<matroska::file, rei::error> {
        const auto size = source.size();
        if (!size) {
            return std::unexpected(size.error());
        }

        const auto header = read_element(source, 0, std::nullopt, "file");
        if (!header) {
            return std::unexpected(header.error());
        }
        if (header->id != element_id::ebml) {
            return std::unexpected(
                rei::error{media::error_code::invalid_data, "the file doesn't start with an EBML header"});
        }
        if (auto checked = read_whole(source, *header).and_then(check_header); !checked) {
            return std::unexpected(checked.error());
        }

        auto segment = std::optional<element>{};
        for (auto offset = header->data + header->size.value_or(0); !segment;) {
            if (offset >= *size) {
                return std::unexpected(rei::error{
                    media::error_code::truncated,
                    std::format("the file ends at offset {}, before its Segment", offset),
                });
            }

            const auto found = read_element(source, offset, std::nullopt, "file");
            if (!found) {
                return std::unexpected(found.error());
            }
            if (found->id == element_id::segment) {
                segment = *found;
            } else if (found->id == element_id::void_element && found->size) {
                offset = found->data + *found->size;
            } else {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("after the EBML header comes a {} element at offset {}, not a Segment",
                                name_of(found->id), found->offset),
                });
            }
        }

        const auto segment_end = segment->size ? std::optional{segment->data + *segment->size} : std::nullopt;
        const auto end = segment_end.value_or(*size);
        auto info = std::optional<element>{};
        auto tracks = std::optional<element>{};
        auto cues = std::optional<element>{};
        auto pointed = std::array<std::optional<std::uint64_t>, 3>{};
        auto start = end;
        for (auto offset = segment->data; offset < end;) {
            const auto found = read_element(source, offset, segment_end, "Segment");
            if (!found) {
                return std::unexpected(found.error());
            }
            if (found->id == element_id::cluster || found->id == element_id::ebml ||
                found->id == element_id::segment) {
                start = offset;
                break;
            }
            if (!found->size) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} element at offset {} has an unknown size, which "
                                "only a Cluster may have",
                                name_of(found->id), found->offset),
                });
            }

            switch (found->id) {
            case element_id::info:
                info = *found;
                break;
            case element_id::tracks:
                tracks = *found;
                break;
            case element_id::cues:
                cues = *found;
                break;
            case element_id::seek_head: {
                const auto bytes = read_whole(source, *found);
                if (!bytes) {
                    return std::unexpected(bytes.error());
                }

                const auto walked =
                    each_child(*bytes, "SeekHead", [&](const child& seek) -> std::expected<void, rei::error> {
                        if (seek.id != element_id::seek) {
                            return {};
                        }

                        auto target = std::uint64_t{};
                        auto position = std::optional<std::uint64_t>{};
                        const auto read = each_child(
                            seek.data, "Seek", [&](const child& item) -> std::expected<void, rei::error> {
                                switch (item.id) {
                                case element_id::seek_id:
                                    return read_into(target, item.data, "SeekID");
                                case element_id::seek_position:
                                    return read_into(position, item.data, "SeekPosition");
                                default:
                                    return {};
                                }
                            });
                        if (!read) {
                            return read;
                        }

                        const auto wanted =
                            std::array{element_id::info, element_id::tracks, element_id::cues};
                        const auto slot = std::ranges::find(wanted, static_cast<element_id>(target));
                        if (!position || slot == wanted.end()) {
                            return {};
                        }
                        if (*slot == element_id::cues && *position >= *size - segment->data) {
                            return {};
                        }
                        if (*position >= end - segment->data) {
                            return std::unexpected(rei::error{
                                media::error_code::invalid_data,
                                std::format("the SeekHead points at position {} for the {} element, "
                                            "past the end of the Segment",
                                            *position, name_of(*slot)),
                            });
                        }

                        pointed[static_cast<std::size_t>(slot - wanted.begin())] = segment->data + *position;
                        return {};
                    });
                if (!walked) {
                    return std::unexpected(walked.error());
                }
                break;
            }
            default:
                break;
            }

            offset = found->data + *found->size;
        }

        const auto locate = [&](std::optional<element>& found, std::size_t slot,
                                element_id wanted) -> std::expected<void, rei::error> {
            if (found || !pointed[slot]) {
                return {};
            }

            const auto there = read_element(source, *pointed[slot], segment_end, "Segment");
            if (!there) {
                return std::unexpected(there.error());
            }
            if (there->id != wanted) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format(
                        "the SeekHead points at offset {} for the {} element, where there is a {} element",
                        *pointed[slot], name_of(wanted), name_of(there->id)),
                });
            }

            found = *there;
            return {};
        };
        const auto located = locate(info, 0, element_id::info)
                                 .and_then([&] -> std::expected<void, rei::error> {
                                     return locate(tracks, 1, element_id::tracks);
                                 })
                                 .and_then([&] -> std::expected<void, rei::error> {
                                     return locate(cues, 2, element_id::cues);
                                 });
        if (!located) {
            return std::unexpected(located.error());
        }
        if (cues && cues->size && *cues->size > *size - cues->data) {
            cues.reset();
        }
        if (!info || !tracks) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format(
                    "the Segment has no {} element before its first Cluster or where its SeekHead points",
                    info ? "Tracks" : "Info"),
            });
        }

        auto scale = std::uint64_t{1'000'000};
        auto length = std::optional<double>{};
        const auto described =
            read_whole(source, *info)
                .and_then([&](const std::vector<std::byte>& bytes) -> std::expected<void, rei::error> {
                    return each_child(bytes, "Info",
                                      [&](const child& item) -> std::expected<void, rei::error> {
                                          switch (item.id) {
                                          case element_id::timestamp_scale:
                                              return read_into(scale, item.data, "TimestampScale");
                                          case element_id::duration:
                                              return read_into(length, item.data, "Duration");
                                          default:
                                              return {};
                                          }
                                      });
                });
        if (!described) {
            return std::unexpected(described.error());
        }
        if (scale == 0) {
            return std::unexpected(
                rei::error{media::error_code::invalid_data, "the Info element has a TimestampScale of 0"});
        }

        const auto common = std::gcd(scale, nanoseconds_per_second);
        if (scale / common > std::numeric_limits<std::uint32_t>::max()) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the TimestampScale of {} ns is longer than rei's time base holds", scale),
            });
        }
        if (length &&
            (!std::isfinite(*length) || *length <= 0.0 || *length > static_cast<double>(farthest))) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the Info element has a Duration of {}", *length),
            });
        }

        const auto base = media::time_base{
            .numerator = static_cast<std::uint32_t>(scale / common),
            .denominator = static_cast<std::uint32_t>(nanoseconds_per_second / common),
        };
        auto listed =
            read_whole(source, *tracks)
                .and_then([&](const std::vector<std::byte>& bytes) -> std::expected<listing, rei::error> {
                    return list_tracks(bytes, base, scale);
                });
        if (!listed) {
            return std::unexpected(listed.error());
        }

        auto index = std::vector<cue>{};
        if (cues) {
            auto points = read_whole(source, *cues)
                              .and_then([&](const std::vector<std::byte>& bytes)
                                            -> std::expected<std::vector<cue>, rei::error> {
                                  return index_of(bytes, segment->data, end - segment->data);
                              });
            if (!points) {
                return std::unexpected(points.error());
            }

            index = *std::move(points);
        }

        if (length) {
            for (auto& track : listed->tracks) {
                std::visit(
                    [&](auto& stream) -> void {
                        const auto ticks =
                            *length * stream.time_base.denominator * base.numerator /
                            (static_cast<double>(stream.time_base.numerator) * base.denominator);
                        if (ticks <= static_cast<double>(farthest)) {
                            stream.duration = static_cast<media::ticks>(std::llround(ticks));
                        }
                    },
                    track.stream);
            }
        }

        return matroska::file{std::make_shared<const file::state>(file::state{
            .source = std::move(source),
            .file = {.size = *size, .segment_end = segment_end, .end = end},
            .start = start,
            .tracks = std::move(listed->tracks),
            .clocks = std::move(listed->clocks),
            .cues = std::move(index),
        })};
    }

    struct matroska::writer::state : muxing {};

    matroska::writer::writer(std::unique_ptr<writer::state> state) noexcept : m_state(std::move(state)) {}
    matroska::writer::writer(writer&& other) noexcept = default;
    auto matroska::writer::operator=(writer&& other) noexcept -> writer& = default;
    matroska::writer::~writer() = default;

    auto matroska::writer::write(const media::packet& packet, std::size_t track)
        -> std::expected<void, rei::error> {
        auto& current = *m_state;
        if (current.closed) {
            return std::unexpected(
                rei::error{media::error_code::invalid_argument, "the Matroska writer is closed"});
        }
        if (track >= current.tracks.size()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("there is no track {}, the writer has {}", track, current.tracks.size()),
            });
        }
        if (packet.duration && *packet.duration < 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the packet's duration is {} ticks", *packet.duration),
            });
        }
        if (packet.data.size() > largest_frame) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format("the packet holds {} bytes, more than the {} rei reads in a block",
                            packet.data.size(), largest_frame),
            });
        }

        auto& written = current.tracks[track];
        auto length = packet.duration;
        if (written.sound) {
            const auto& sound = *written.sound;
            const auto measured = detail::packet_length(sound, packet.data);
            if (measured && packet.duration && *packet.duration > *measured) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the {} packet's duration is {} samples, longer than its frame of {}",
                                sound.codec, *packet.duration, *measured),
                });
            }
            if (packet.time < -sound.priming) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the {} packet's time is {} samples, before its warm-up of {} begins",
                                sound.codec, packet.time, sound.priming),
                });
            }

            length = measured ? measured : packet.duration;
        } else if (packet.time < 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "the packet's time is {} ticks, before the stream's start, which Matroska can't hold",
                    packet.time),
            });
        }

        const auto delay = written.sound ? written.sound->priming : media::ticks{};
        const auto shown = heard_of(written, packet);
        if (packet.time > farthest_tick - delay || shown > farthest_tick - (packet.time + delay) ||
            written.base.to_duration(packet.time + delay + shown) == std::chrono::nanoseconds::max()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "the packet ends {} + {} ticks into the stream, past the 292 years rei's times hold",
                    packet.time, shown),
            });
        }

        if (!written.started) {
            written.started = true;
            written.counted =
                !written.sound || detail::packet_length(*written.sound, packet.data).has_value();
            written.first_length = length;
        } else if (written.sound ? written.previous_length != written.first_length
                                 : length != written.first_length) {
            written.varied = true;
        }
        written.previous_length = length;

        const auto stated =
            written.first_length && *written.first_length > 0 && (!written.varied || !written.counted)
                ? written.first_length
                : std::nullopt;
        if (stated != written.stated) {
            auto room = void_like(number(element_id::default_duration, 0, long_size_length));
            if (stated) {
                const auto follows_rate =
                    written.rate &&
                    *stated == detail::scale(written.rate->denominator, written.base.denominator,
                                             std::uint64_t{written.rate->numerator} * written.base.numerator,
                                             detail::rounding::nearest);
                const auto frame =
                    follows_rate
                        ? detail::scale(written.rate->denominator, nanoseconds_per_second,
                                        written.rate->numerator, detail::rounding::nearest)
                        : detail::scale(*stated,
                                        std::uint64_t{written.base.numerator} * nanoseconds_per_second,
                                        written.base.denominator, detail::rounding::nearest);
                room =
                    number(element_id::default_duration, static_cast<std::uint64_t>(frame), long_size_length);
            }
            if (auto rewritten = current.sink.write(written.default_duration_room, room); !rewritten) {
                return rewritten;
            }

            written.stated = stated;
        }

        const auto end = static_cast<double>(packet.time + shown) * written.base.numerator *
                         ticks_per_second / written.base.denominator;
        current.last = std::max(current.last.value_or(end), end);

        if (written.sound && !current.pictures) {
            return place(current, track, packet);
        }
        if (written.sound) {
            const auto now = written.base.to_duration(packet.time);
            current.held.push_back({.packet = packet, .track = track});
            const auto waited =
                end_of(current.tracks[current.held.front().track], current.held.front().packet);
            if (current.cluster || waited + std::chrono::seconds{1} <= now) {
                return release(current, now);
            }

            return {};
        }

        const auto time = stored_of(written, packet);
        const auto opens = !current.cluster || packet.key ||
                           time - current.cluster->time >= static_cast<media::ticks>(ticks_per_second);
        if (!opens) {
            const auto decoded = written.base.to_duration(packet.decode_time.value_or(packet.time));
            if (auto released = release(current, decoded); !released) {
                return released;
            }

            return place(current, track, packet);
        }

        if (current.cluster) {
            if (auto released = release(current, written.base.to_duration(packet.time)); !released) {
                return released;
            }
        }

        auto first = time;
        for (const auto& [waiting, index] : current.held) {
            first = std::min(first, stored_of(current.tracks[index], waiting));
        }
        if (auto opened = open_cluster(current, first); !opened) {
            return opened;
        }
        while (!current.held.empty()) {
            const auto taken = std::move(current.held.front());
            current.held.pop_front();
            if (auto placed = place(current, taken.track, taken.packet); !placed) {
                return placed;
            }
        }
        if (auto placed = place(current, track, packet); !placed) {
            return placed;
        }
        if (packet.key) {
            add_cue(current, time, track);
        }

        return {};
    }

    auto matroska::writer::describe(std::size_t track, const media::stream& stream) -> void {
        auto& current = *m_state;
        if (track < current.tracks.size()) {
            current.tracks[track].described = stream;
        }
    }

    auto matroska::writer::close() -> std::expected<void, rei::error> {
        auto& current = *m_state;
        if (current.closed) {
            return std::unexpected(
                rei::error{media::error_code::invalid_argument, "the Matroska writer is closed"});
        }

        current.closed = true;
        if (auto released = release(current, std::chrono::nanoseconds::max()); !released) {
            return released;
        }
        if (current.cluster) {
            if (auto sealed = seal(current.sink, *current.cluster, current.end); !sealed) {
                return sealed;
            }
        }

        const auto cues_position = current.end - current.segment;
        if (!current.cues.empty()) {
            const auto index = framed(element_id::cues, {current.cues});
            if (auto written = current.sink.write(current.end, index); !written) {
                return written;
            }

            current.end += index.size();
        }
        if (auto synced = current.sink.sync(); !synced) {
            return synced;
        }
        if (!current.cues.empty()) {
            if (auto pointed =
                    current.sink.write(current.cues_room, seek_entry(element_id::cues, cues_position));
                !pointed) {
                return pointed;
            }
        }

        for (const auto& track : current.tracks) {
            const auto* given =
                track.described ? std::get_if<media::audio_stream>(&*track.described) : nullptr;
            if (track.streaminfo_at && given != nullptr && given->codec == "flac" &&
                given->config.size() == flac_info_length) {
                if (auto written = current.sink.write(*track.streaminfo_at, given->config); !written) {
                    return written;
                }
            }
        }

        if (current.last && *current.last > 0.0) {
            const auto duration =
                number(element_id::duration, std::bit_cast<std::uint64_t>(*current.last), long_size_length);
            if (auto written = current.sink.write(current.duration_room, duration); !written) {
                return written;
            }
        }

        auto size = std::vector<std::byte>{};
        put(size, (current.end - current.segment) | long_size, long_size_length);
        return current.sink.write(current.segment - long_size_length, size);
    }

    auto matroska::create(media::file_sink sink, std::span<const media::track_info> tracks)
        -> std::expected<matroska::writer, rei::error> {
        if (tracks.empty()) {
            return std::unexpected(rei::error{media::error_code::invalid_argument,
                                              "rei writes at least one track into Matroska"});
        }
        if (tracks.size() > most_tracks) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format("there are {} tracks, rei writes at most {} into Matroska", tracks.size(),
                            most_tracks),
            });
        }

        const auto room = void_like(number(element_id::default_duration, 0, long_size_length));
        auto entries = std::vector<std::byte>{};
        auto written = std::vector<muxed_track>{};
        for (auto i = 0uz; i < tracks.size(); i++) {
            auto stream = tracks[i].stream;
            auto* const sound = std::get_if<media::audio_stream>(&stream);
            if (sound != nullptr && sound->codec == "opus") {
                const auto head = detail::read_opus_head(sound->config);
                sound->priming = std::max(sound->priming, head ? media::ticks{head->pre_skip} : 0);
            }

            auto payload = common_fields(tracks[i], i, sound != nullptr ? 2 : 1);
            auto streaminfo = std::optional<std::size_t>{};
            if (sound != nullptr) {
                auto part = sound_payload(*sound);
                if (!part) {
                    return std::unexpected(part.error());
                }

                streaminfo = part->streaminfo.transform(
                    [&](std::size_t offset) -> std::size_t { return payload.size() + offset; });
                payload.append_range(part->bytes);
            } else {
                auto part = picture_payload(std::get<media::video_stream>(stream));
                if (!part) {
                    return std::unexpected(part.error());
                }

                payload.append_range(*part);
            }
            payload.append_range(room);

            const auto entry = framed(element_id::track_entry, {payload});
            const auto head = entry.size() - payload.size();
            written.push_back({
                .sound = sound != nullptr ? std::optional{*sound} : std::nullopt,
                .base = sound != nullptr ? sound->time_base : std::get<media::video_stream>(stream).time_base,
                .rate = sound != nullptr ? std::nullopt : std::get<media::video_stream>(stream).rate,
                .default_duration_room = entries.size() + entry.size() - room.size(),
                .streaminfo_at = streaminfo.transform(
                    [&](std::size_t offset) -> std::uint64_t { return entries.size() + head + offset; }),
                .described = std::nullopt,
                .started = false,
                .counted = false,
                .first_length = std::nullopt,
                .previous_length = std::nullopt,
                .varied = false,
                .stated = std::nullopt,
            });
            entries.append_range(entry);
        }
        if (entries.size() > largest_element) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format("the tracks' records make a Tracks element of {} bytes, over the {} rei reads",
                            entries.size(), largest_element),
            });
        }

        const auto duration_room = void_like(number(element_id::duration, 0, long_size_length));
        const auto info = framed(element_id::info, {
                                                       number(element_id::timestamp_scale, tick),
                                                       text_element(element_id::muxing_app, application),
                                                       text_element(element_id::writing_app, application),
                                                       duration_room,
                                                   });
        const auto listed = framed(element_id::tracks, {entries});

        const auto cues_room = void_like(seek_entry(element_id::cues, 0));
        auto seeks = framed(element_id::seek_head,
                            {seek_entry(element_id::info, 0), seek_entry(element_id::tracks, 0), cues_room});
        seeks = framed(element_id::seek_head, {
                                                  seek_entry(element_id::info, seeks.size()),
                                                  seek_entry(element_id::tracks, seeks.size() + info.size()),
                                                  cues_room,
                                              });

        auto header = framed(element_id::ebml, {
                                                   number(element_id::ebml_version, 1),
                                                   number(element_id::ebml_read_version, 1),
                                                   number(element_id::max_id_length, 4),
                                                   number(element_id::max_size_length, 8),
                                                   text_element(element_id::doc_type, document_type),
                                                   number(element_id::doc_type_version, 4),
                                                   number(element_id::doc_type_read_version, 2),
                                               });
        put_head(header, element_id::segment, std::nullopt);
        const auto segment = header.size();
        header.append_range(seeks);
        header.append_range(info);
        const auto entries_at = header.size() + listed.size() - entries.size();
        header.append_range(listed);
        if (auto wrote = sink.write(0, header); !wrote) {
            return std::unexpected(wrote.error());
        }

        for (auto& track : written) {
            track.default_duration_room += entries_at;
            track.streaminfo_at = track.streaminfo_at.transform(
                [&](std::uint64_t offset) -> std::uint64_t { return entries_at + offset; });
        }

        const auto pictures = std::ranges::any_of(tracks, [](const media::track_info& track) -> bool {
            return std::holds_alternative<media::video_stream>(track.stream);
        });
        return matroska::writer{std::make_unique<matroska::writer::state>(matroska::writer::state{
            {
                .sink = std::move(sink),
                .tracks = std::move(written),
                .pictures = pictures,
                .segment = segment,
                .cues_room = segment + seeks.size() - cues_room.size(),
                .duration_room = segment + seeks.size() + info.size() - duration_room.size(),
                .end = header.size(),
                .cluster = std::nullopt,
                .cues = {},
                .cue_points = 0,
                .held = {},
                .last = std::nullopt,
                .block = {},
                .closed = false,
            },
        })};
    }
} // namespace rei::media
