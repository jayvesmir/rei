#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <vk_video/vulkan_video_codec_av1std_decode.h>

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/video/av1.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/detail.hpp"

namespace rei::media {
    namespace {
        constexpr auto obu_sequence_header = std::uint32_t{1};
        constexpr auto obu_temporal_delimiter = std::uint32_t{2};
        constexpr auto obu_frame_header = std::uint32_t{3};
        constexpr auto obu_tile_group = std::uint32_t{4};
        constexpr auto obu_metadata = std::uint32_t{5};
        constexpr auto obu_frame = std::uint32_t{6};
        constexpr auto obu_redundant_frame_header = std::uint32_t{7};
        constexpr auto obu_tile_list = std::uint32_t{8};

        constexpr auto all_frames = std::uint32_t{0xff};
        constexpr auto widest_frame = std::uint32_t{16384};
        constexpr auto tallest_frame = std::uint32_t{8704};
        constexpr auto most_frames = 64uz;
        constexpr auto metadata_light_level = std::uint32_t{1};
        constexpr auto metadata_mastering = std::uint32_t{2};
        constexpr auto chromaticity_unit = 65536.0;
        constexpr auto max_luminance_unit = 256.0;
        constexpr auto min_luminance_unit = 16384.0;

        constexpr auto reference_names = std::to_array<std::string_view>({
            "LAST_FRAME",
            "LAST2_FRAME",
            "LAST3_FRAME",
            "GOLDEN_FRAME",
            "BWDREF_FRAME",
            "ALTREF2_FRAME",
            "ALTREF_FRAME",
        });
        constexpr auto default_ref_deltas = std::to_array<std::int8_t>({1, 0, 0, 0, -1, 0, -1, -1});
        constexpr auto feature_bits = std::to_array<std::uint32_t>({8, 6, 6, 6, 6, 3, 0, 0});
        constexpr auto feature_maxima = std::to_array<std::int32_t>({255, 63, 63, 63, 63, 7, 0, 0});
        constexpr auto restoration_types = std::to_array<StdVideoAV1FrameRestorationType>({
            STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE,
            STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SWITCHABLE,
            STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_WIENER,
            STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SGRPROJ,
        });

        struct obu {
            std::uint32_t type;
            std::size_t offset;
            std::size_t length;
            std::size_t payload_offset;
            std::span<const std::byte> payload;
            std::uint32_t temporal_id;
            std::uint32_t spatial_id;
            bool extended;
        };

        struct sequence_syntax {
            std::vector<std::byte> identity;
            std::array<std::uint32_t, 32> operating_point_idc{};
            std::array<bool, 32> decoder_model_present{};
            std::size_t operating_points{};
            bool decoder_model_info_present{};
            bool equal_picture_interval{};
            std::uint32_t buffer_delay_length{};
            std::uint32_t buffer_removal_time_length{};
            std::uint32_t frame_presentation_time_length{};
        };

        struct parsed_sequence {
            av1::sequence described;
            sequence_syntax syntax;
        };

        struct grain_params {
            bool apply;
            StdVideoAV1FilmGrain params;
        };

        struct reference_entry {
            std::uint8_t slot;
            StdVideoDecodeAV1ReferenceInfo info;
            std::uint32_t frame_id;
            std::uint32_t upscaled_width;
            std::uint32_t frame_width;
            std::uint32_t frame_height;
            std::uint32_t render_width;
            std::uint32_t render_height;
            bool showable;
            StdVideoAV1GlobalMotion global_motion;
            grain_params grain;
            std::array<std::int8_t, STD_VIDEO_AV1_TOTAL_REFS_PER_FRAME> loop_filter_ref_deltas;
            std::array<std::int8_t, STD_VIDEO_AV1_LOOP_FILTER_ADJUSTMENTS> loop_filter_mode_deltas;
            StdVideoAV1Segmentation segmentation;
        };

        struct history {
            std::array<std::optional<reference_entry>, STD_VIDEO_AV1_NUM_REF_FRAMES> references{};
            std::array<std::uint8_t, STD_VIDEO_AV1_TOTAL_REFS_PER_FRAME> order_hints{};
            std::uint8_t sign_bias{};
            bool loop_filter_delta_enabled{};
            std::optional<std::uint32_t> frame_id;
            bool waiting{true};
        };

        struct context {
            media::frame_info container;
            std::optional<av1::sequence> sequence;
            sequence_syntax syntax{};
            history past{};
            bool sequence_changed{};
        };

        struct frame_header {
            bool show_existing{};
            std::uint8_t shown_entry{};
            bool show_frame{};
            bool showable_frame{};
            bool intra{};
            bool dropped{};
            std::uint32_t upscaled_width{};
            std::uint32_t frame_width{};
            std::uint32_t frame_height{};
            std::uint32_t render_width{};
            std::uint32_t render_height{};
            std::uint32_t mi_cols{};
            std::uint32_t mi_rows{};
            std::uint32_t tile_cols_log2{};
            std::uint32_t tile_rows_log2{};
            std::uint32_t tile_size_bytes{};
            std::array<std::uint8_t, STD_VIDEO_AV1_REFS_PER_FRAME> ref_frame_idx{};
            bool coded_lossless{};
            av1::decode decode;
        };

        auto relative_distance(std::uint32_t first, std::uint32_t second,
                               const StdVideoAV1SequenceHeader& header) -> std::int32_t {
            if (header.flags.enable_order_hint == 0) {
                return 0;
            }

            const auto difference = first - second;
            const auto half = std::uint32_t{1} << header.order_hint_bits_minus_1;
            return static_cast<std::int32_t>(difference & (half - 1)) -
                   static_cast<std::int32_t>(difference & half);
        }

        auto tile_log2(std::uint32_t block, std::uint32_t target) -> std::uint32_t {
            auto shift = std::uint32_t{};
            while ((block << shift) < target) {
                shift++;
            }

            return shift;
        }

        auto read_obu(std::span<const std::byte> data, std::size_t offset) -> std::expected<obu, rei::error> {
            const auto rest = data.subspan(offset);
            const auto header = std::to_integer<std::uint32_t>(rest[0]);
            if ((header & 0x80) != 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the OBU at offset {} has obu_forbidden_bit set", offset),
                });
            }

            auto unit = obu{
                .type = (header >> 3) & 0x0f,
                .offset = offset,
                .length = 0,
                .payload_offset = 0,
                .payload = {},
                .temporal_id = 0,
                .spatial_id = 0,
                .extended = (header & 0x04) != 0,
            };
            auto length = 1uz;
            if (unit.extended) {
                if (rest.size() < 2) {
                    return std::unexpected(rei::error{
                        media::error_code::truncated,
                        std::format("the packet ends inside the header of the OBU at offset {}", offset),
                    });
                }

                const auto extension = std::to_integer<std::uint32_t>(rest[1]);
                unit.temporal_id = extension >> 5;
                unit.spatial_id = (extension >> 3) & 0x03;
                length = 2;
            }

            auto size = rest.size() - length;
            if ((header & 0x02) != 0) {
                auto value = std::uint64_t{};
                auto count = 0uz;
                while (true) {
                    if (count == 8) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("the obu_size of the OBU at offset {} runs past 8 bytes", offset),
                        });
                    }
                    if (length + count >= rest.size()) {
                        return std::unexpected(rei::error{
                            media::error_code::truncated,
                            std::format("the packet ends inside the obu_size of the OBU at offset {}",
                                        offset),
                        });
                    }

                    const auto byte = std::to_integer<std::uint64_t>(rest[length + count]);
                    value |= (byte & 0x7f) << (count * 7);
                    count++;
                    if ((byte & 0x80) == 0) {
                        break;
                    }
                }

                length += count;
                if (value > std::numeric_limits<std::uint32_t>::max()) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the OBU at offset {} has obu_size {}, more than 2^32 - 1", offset,
                                    value),
                    });
                }
                if (value > rest.size() - length) {
                    return std::unexpected(rei::error{
                        media::error_code::truncated,
                        std::format("the OBU at offset {} is {} bytes, more than the {} left in the packet",
                                    offset, value, rest.size() - length),
                    });
                }

                size = static_cast<std::size_t>(value);
            }

            unit.length = length + size;
            unit.payload_offset = offset + length;
            unit.payload = rest.subspan(length, size);
            return unit;
        }

        auto read_sequence_header(detail::bit_reader& reader, const obu& unit,
                                  const media::frame_info& container)
            -> std::expected<parsed_sequence, rei::error> {
            const auto where = std::format("the sequence header at offset {}", unit.offset);
            auto parsed = parsed_sequence{};
            auto& header = parsed.described.header;
            auto& color = parsed.described.color;
            auto& syntax = parsed.syntax;
            auto skipped = std::vector<std::pair<std::size_t, std::size_t>>{};

            const auto profile = reader.bits(3);
            if (profile > 2) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("{} has seq_profile {}, a reserved value", where, profile),
                });
            }
            if (profile != 0) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "{} is profile {} ({}), rei decodes profile 0, which is 4:2:0 at 8 or 10 bits", where,
                        profile, profile == 1 ? "4:4:4" : "4:2:2 or 12 bits"),
                });
            }

            header.seq_profile = STD_VIDEO_AV1_PROFILE_MAIN;
            header.flags.still_picture = reader.bits(1);
            header.flags.reduced_still_picture_header = reader.bits(1);
            if (header.flags.reduced_still_picture_header != 0 && header.flags.still_picture == 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("{} has reduced_still_picture_header 1 and still_picture 0", where),
                });
            }

            auto level = std::uint32_t{};
            auto tier = std::uint32_t{};
            if (header.flags.reduced_still_picture_header != 0) {
                level = reader.bits(5);
                syntax.operating_points = 1;
                if (level >= 24 && level <= 30) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("{} has seq_level_idx {}, a reserved value", where, level),
                    });
                }
            } else {
                header.flags.timing_info_present_flag = reader.bits(1);
                if (header.flags.timing_info_present_flag != 0) {
                    auto timing = StdVideoAV1TimingInfo{};
                    timing.num_units_in_display_tick = reader.bits(32);
                    timing.time_scale = reader.bits(32);
                    timing.flags.equal_picture_interval = reader.bits(1);
                    if (timing.flags.equal_picture_interval != 0) {
                        timing.num_ticks_per_picture_minus_1 = reader.golomb();
                    }
                    if (timing.num_units_in_display_tick == 0 || timing.time_scale == 0 ||
                        timing.num_ticks_per_picture_minus_1 == std::numeric_limits<std::uint32_t>::max()) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("{} has num_units_in_display_tick {}, time_scale {} and "
                                        "num_ticks_per_picture_minus_1 {}",
                                        where, timing.num_units_in_display_tick, timing.time_scale,
                                        timing.num_ticks_per_picture_minus_1),
                        });
                    }

                    syntax.equal_picture_interval = timing.flags.equal_picture_interval != 0;
                    parsed.described.timing = timing;

                    syntax.decoder_model_info_present = reader.flag();
                    if (syntax.decoder_model_info_present) {
                        syntax.buffer_delay_length = reader.bits(5) + 1;
                        if (reader.bits(32) == 0) {
                            return std::unexpected(rei::error{
                                media::error_code::invalid_data,
                                std::format("{} has num_units_in_decoding_tick 0", where),
                            });
                        }

                        syntax.buffer_removal_time_length = reader.bits(5) + 1;
                        syntax.frame_presentation_time_length = reader.bits(5) + 1;
                    }
                }

                header.flags.initial_display_delay_present_flag = reader.bits(1);
                syntax.operating_points = reader.bits(5) + 1uz;
                for (auto i = 0uz; i < syntax.operating_points; i++) {
                    syntax.operating_point_idc[i] = reader.bits(12);
                    if (std::ranges::contains(std::span{syntax.operating_point_idc}.first(i),
                                              syntax.operating_point_idc[i])) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format(
                                "{} gives operating point {} the operating_point_idc {} of an earlier one",
                                where, i, syntax.operating_point_idc[i]),
                        });
                    }

                    const auto point_level = reader.bits(5);
                    const auto point_tier = point_level > 7 ? reader.bits(1) : 0U;
                    if (point_level >= 24 && point_level <= 30) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("{} gives operating point {} seq_level_idx {}, a reserved value",
                                        where, i, point_level),
                        });
                    }
                    if (i == 0) {
                        level = point_level;
                        tier = point_tier;
                    }

                    if (syntax.decoder_model_info_present) {
                        syntax.decoder_model_present[i] = reader.flag();
                        if (syntax.decoder_model_present[i]) {
                            const auto from = reader.position();
                            reader.bits(syntax.buffer_delay_length);
                            reader.bits(syntax.buffer_delay_length);
                            reader.bits(1);
                            skipped.emplace_back(from, reader.position());
                        }
                    }
                    if (header.flags.initial_display_delay_present_flag != 0 && reader.flag()) {
                        reader.bits(4);
                    }
                }
            }

            const auto spatial_layers = std::popcount(syntax.operating_point_idc[0] >> 8);
            if (spatial_layers > 1) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("{} puts {} spatial layers in operating point 0, rei decodes one", where,
                                spatial_layers),
                });
            }

            header.frame_width_bits_minus_1 = reader.bits(4);
            header.frame_height_bits_minus_1 = reader.bits(4);
            header.max_frame_width_minus_1 = reader.bits(header.frame_width_bits_minus_1 + 1U);
            header.max_frame_height_minus_1 = reader.bits(header.frame_height_bits_minus_1 + 1U);
            if (header.max_frame_width_minus_1 + 1U > widest_frame ||
                header.max_frame_height_minus_1 + 1U > tallest_frame) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("{} allows {}x{} frames, more than the {}x{} of the largest AV1 level, 6.3",
                                where, header.max_frame_width_minus_1 + 1U,
                                header.max_frame_height_minus_1 + 1U, widest_frame, tallest_frame),
                });
            }

            if (header.flags.reduced_still_picture_header == 0) {
                header.flags.frame_id_numbers_present_flag = reader.bits(1);
            }
            if (header.flags.frame_id_numbers_present_flag != 0) {
                header.delta_frame_id_length_minus_2 = reader.bits(4);
                header.additional_frame_id_length_minus_1 = reader.bits(3);
                const auto id_length =
                    header.additional_frame_id_length_minus_1 + header.delta_frame_id_length_minus_2 + 3U;
                if (id_length > 16) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("{} has {}-bit frame ids, more than 16", where, id_length),
                    });
                }
            }

            header.flags.use_128x128_superblock = reader.bits(1);
            header.flags.enable_filter_intra = reader.bits(1);
            header.flags.enable_intra_edge_filter = reader.bits(1);
            header.seq_force_screen_content_tools = STD_VIDEO_AV1_SELECT_SCREEN_CONTENT_TOOLS;
            header.seq_force_integer_mv = STD_VIDEO_AV1_SELECT_INTEGER_MV;
            if (header.flags.reduced_still_picture_header == 0) {
                header.flags.enable_interintra_compound = reader.bits(1);
                header.flags.enable_masked_compound = reader.bits(1);
                header.flags.enable_warped_motion = reader.bits(1);
                header.flags.enable_dual_filter = reader.bits(1);
                header.flags.enable_order_hint = reader.bits(1);
                if (header.flags.enable_order_hint != 0) {
                    header.flags.enable_jnt_comp = reader.bits(1);
                    header.flags.enable_ref_frame_mvs = reader.bits(1);
                }
                if (!reader.flag()) {
                    header.seq_force_screen_content_tools = reader.bits(1);
                }
                if (header.seq_force_screen_content_tools > 0 && !reader.flag()) {
                    header.seq_force_integer_mv = reader.bits(1);
                }
                if (header.flags.enable_order_hint != 0) {
                    header.order_hint_bits_minus_1 = reader.bits(3);
                }
            }

            header.flags.enable_superres = reader.bits(1);
            header.flags.enable_cdef = reader.bits(1);
            header.flags.enable_restoration = reader.bits(1);

            color.BitDepth = reader.flag() ? 10 : 8;
            if (reader.flag()) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("{} is monochrome, rei decodes 4:2:0 only", where),
                });
            }

            color.flags.color_description_present_flag = reader.bits(1);
            color.color_primaries = STD_VIDEO_AV1_COLOR_PRIMARIES_UNSPECIFIED;
            color.transfer_characteristics = STD_VIDEO_AV1_TRANSFER_CHARACTERISTICS_UNSPECIFIED;
            color.matrix_coefficients = STD_VIDEO_AV1_MATRIX_COEFFICIENTS_UNSPECIFIED;
            if (color.flags.color_description_present_flag != 0) {
                color.color_primaries = static_cast<StdVideoAV1ColorPrimaries>(reader.bits(8));
                color.transfer_characteristics =
                    static_cast<StdVideoAV1TransferCharacteristics>(reader.bits(8));
                color.matrix_coefficients = static_cast<StdVideoAV1MatrixCoefficients>(reader.bits(8));
            }
            if (color.matrix_coefficients == STD_VIDEO_AV1_MATRIX_COEFFICIENTS_IDENTITY) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("{} has the identity matrix, which AV1 allows with 4:4:4 only, in profile 0",
                                where),
                });
            }

            color.flags.color_range = reader.bits(1);
            color.subsampling_x = 1;
            color.subsampling_y = 1;
            color.chroma_sample_position = static_cast<StdVideoAV1ChromaSamplePosition>(reader.bits(2));
            color.flags.separate_uv_delta_q = reader.bits(1);
            header.flags.film_grain_params_present = reader.bits(1);

            const auto end = reader.position();
            if (!reader.trailing(unit.payload.size() * 8)) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("{} doesn't end in trailing bits after its {} bits", where, end),
                });
            }

            syntax.identity = unit.payload.first(std::min((end + 7) / 8, unit.payload.size())) |
                              std::ranges::to<std::vector>();
            if (end % 8 != 0) {
                syntax.identity.back() &= static_cast<std::byte>((0xff << (8 - (end % 8))) & 0xff);
            }
            for (const auto& [from, until] : skipped) {
                for (auto bit = from; bit < until; bit++) {
                    syntax.identity[bit / 8] &= ~static_cast<std::byte>(0x80 >> (bit % 8));
                }
            }

            if (level != 31) {
                parsed.described.level = static_cast<StdVideoAV1Level>(level);
            }
            parsed.described.tier = static_cast<std::uint8_t>(tier);

            auto siting = media::chroma_siting::unspecified;
            if (color.chroma_sample_position == STD_VIDEO_AV1_CHROMA_SAMPLE_POSITION_VERTICAL) {
                siting = media::chroma_siting::left;
            } else if (color.chroma_sample_position == STD_VIDEO_AV1_CHROMA_SAMPLE_POSITION_COLOCATED) {
                siting = media::chroma_siting::top_left;
            }

            parsed.described.frames =
                detail::coded_colour(container,
                                     {
                                         static_cast<std::uint32_t>(color.color_primaries),
                                         static_cast<std::uint32_t>(color.transfer_characteristics),
                                         static_cast<std::uint32_t>(color.matrix_coefficients),
                                     },
                                     color.flags.color_range != 0, siting);
            parsed.described.frames.width = header.max_frame_width_minus_1 + 1U;
            parsed.described.frames.height = header.max_frame_height_minus_1 + 1U;
            parsed.described.frames.format =
                color.BitDepth == 10 ? media::frame_format::p010 : media::frame_format::nv12;

            return parsed;
        }

        auto sequence_from(const obu& unit, const media::frame_info& container)
            -> std::expected<parsed_sequence, rei::error> {
            auto reader = detail::bit_reader{unit.payload};
            auto parsed = read_sequence_header(reader, unit, container);
            if (reader.overran()) {
                return std::unexpected(rei::error{
                    media::error_code::truncated,
                    std::format(
                        "the sequence header at offset {} ends after its {} bytes, before its last field",
                        unit.offset, unit.payload.size()),
                });
            }

            return parsed;
        }

        auto read_superres(detail::bit_reader& reader, frame_header& frame,
                           const StdVideoAV1SequenceHeader& header) -> void {
            auto& info = frame.decode.info;
            info.flags.use_superres = header.flags.enable_superres != 0 ? reader.bits(1) : 0;

            auto denominator = std::uint32_t{8};
            if (info.flags.use_superres != 0) {
                info.coded_denom = reader.bits(3);
                denominator = info.coded_denom + 9U;
            }

            frame.frame_width = ((frame.upscaled_width * 8) + (denominator / 2)) / denominator;
            frame.mi_cols = 2 * ((frame.frame_width + 7) >> 3);
            frame.mi_rows = 2 * ((frame.frame_height + 7) >> 3);
        }

        auto read_frame_size(detail::bit_reader& reader, frame_header& frame,
                             const StdVideoAV1SequenceHeader& header, std::string_view where)
            -> std::expected<void, rei::error> {
            frame.upscaled_width = header.max_frame_width_minus_1 + 1U;
            frame.frame_height = header.max_frame_height_minus_1 + 1U;
            if (frame.decode.info.flags.frame_size_override_flag != 0) {
                const auto width = reader.bits(header.frame_width_bits_minus_1 + 1U) + 1;
                const auto height = reader.bits(header.frame_height_bits_minus_1 + 1U) + 1;
                if (width > frame.upscaled_width || height > frame.frame_height) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("{} codes a {}x{} frame, larger than the sequence's {}x{}", where, width,
                                    height, frame.upscaled_width, frame.frame_height),
                    });
                }

                frame.upscaled_width = width;
                frame.frame_height = height;
            }

            read_superres(reader, frame, header);
            return {};
        }

        auto read_render_size(detail::bit_reader& reader, frame_header& frame) -> void {
            frame.decode.info.flags.render_and_frame_size_different = reader.bits(1);
            frame.render_width = frame.upscaled_width;
            frame.render_height = frame.frame_height;
            if (frame.decode.info.flags.render_and_frame_size_different != 0) {
                frame.render_width = reader.bits(16) + 1;
                frame.render_height = reader.bits(16) + 1;
            }
        }

        auto derive_frame_refs(frame_header& frame, const StdVideoAV1SequenceHeader& header,
                               const history& past, std::uint32_t last, std::uint32_t golden,
                               std::string_view where) -> std::expected<void, rei::error> {
            const auto& references = past.references;
            for (const auto& [name, index] : {std::pair{0uz, last}, std::pair{3uz, golden}}) {
                if (!references[index]) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("{} names reference entry {} for {}, which holds no frame", where, index,
                                    reference_names[name]),
                    });
                }
            }

            const auto current = std::int32_t{1} << header.order_hint_bits_minus_1;
            auto shifted = std::array<std::int32_t, STD_VIDEO_AV1_NUM_REF_FRAMES>{};
            for (auto i = 0uz; i < shifted.size(); i++) {
                if (references[i]) {
                    shifted[i] = current + relative_distance(references[i]->info.OrderHint,
                                                             frame.decode.info.OrderHint, header);
                }
            }
            if (shifted[last] >= current || shifted[golden] >= current) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format(
                        "{} names reference entries {} and {} for LAST_FRAME and GOLDEN_FRAME, which don't "
                        "both come before it",
                        where, last, golden),
                });
            }

            auto chosen = std::array<std::optional<std::uint32_t>, STD_VIDEO_AV1_REFS_PER_FRAME>{};
            auto used = std::array<bool, STD_VIDEO_AV1_NUM_REF_FRAMES>{};
            chosen[0] = last;
            chosen[3] = golden;
            used[last] = true;
            used[golden] = true;

            const auto find = [&](bool backward, bool latest) -> std::optional<std::uint32_t> {
                auto found = std::optional<std::uint32_t>{};
                auto best = std::int32_t{};
                for (auto i = std::uint32_t{}; i < STD_VIDEO_AV1_NUM_REF_FRAMES; i++) {
                    const auto hint = shifted[i];
                    if (!references[i] || used[i] || (hint >= current) != backward) {
                        continue;
                    }
                    if (!found || (latest && hint >= best) || (!latest && hint < best)) {
                        found = i;
                        best = hint;
                    }
                }
                if (found) {
                    used[*found] = true;
                }

                return found;
            };

            chosen[6] = find(true, true);
            chosen[4] = find(true, false);
            chosen[5] = find(true, false);
            for (const auto name : {1uz, 2uz, 4uz, 5uz, 6uz}) {
                if (!chosen[name]) {
                    chosen[name] = find(false, true);
                }
            }

            auto earliest = std::optional<std::uint32_t>{};
            for (auto i = std::uint32_t{}; i < STD_VIDEO_AV1_NUM_REF_FRAMES; i++) {
                if (references[i] && (!earliest || shifted[i] < shifted[*earliest])) {
                    earliest = i;
                }
            }
            for (auto i = 0uz; i < chosen.size(); i++) {
                frame.ref_frame_idx[i] = static_cast<std::uint8_t>(chosen[i].value_or(earliest.value_or(0)));
            }

            return {};
        }

        auto read_tile_info(detail::bit_reader& reader, frame_header& frame,
                            const StdVideoAV1SequenceHeader& header, std::string_view where)
            -> std::expected<void, rei::error> {
            auto& decode = frame.decode;
            auto& info = decode.tile_info;
            const auto large = header.flags.use_128x128_superblock != 0;
            const auto shift = large ? 5U : 4U;
            const auto columns = (frame.mi_cols + (1U << shift) - 1) >> shift;
            const auto rows = (frame.mi_rows + (1U << shift) - 1) >> shift;
            const auto widest_tile = 4096U >> (shift + 2);
            const auto largest_area = (4096U * 2304U) >> (2 * (shift + 2));
            const auto least_columns_log2 = tile_log2(widest_tile, columns);
            const auto most_columns_log2 = tile_log2(1, std::min(columns, 64U));
            const auto most_rows_log2 = tile_log2(1, std::min(rows, 64U));
            const auto least_tiles_log2 =
                std::max(least_columns_log2, tile_log2(largest_area, rows * columns));

            auto tile_columns = std::uint32_t{};
            auto tile_rows = std::uint32_t{};
            info.flags.uniform_tile_spacing_flag = reader.bits(1);
            if (info.flags.uniform_tile_spacing_flag != 0) {
                frame.tile_cols_log2 = least_columns_log2;
                while (frame.tile_cols_log2 < most_columns_log2 && reader.flag()) {
                    frame.tile_cols_log2++;
                }

                const auto tile_width = (columns + (1U << frame.tile_cols_log2) - 1) >> frame.tile_cols_log2;
                for (auto start = std::uint32_t{}; start < columns; start += tile_width) {
                    if (tile_columns == STD_VIDEO_AV1_MAX_TILE_COLS) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("{} divides the frame into more than 64 tile columns", where),
                        });
                    }

                    decode.mi_col_starts[tile_columns] = static_cast<std::uint16_t>(start << shift);
                    decode.width_in_sbs_minus_1[tile_columns] =
                        static_cast<std::uint16_t>(std::min(tile_width, columns - start) - 1);
                    tile_columns++;
                }

                frame.tile_rows_log2 =
                    least_tiles_log2 > frame.tile_cols_log2 ? least_tiles_log2 - frame.tile_cols_log2 : 0U;
                while (frame.tile_rows_log2 < most_rows_log2 && reader.flag()) {
                    frame.tile_rows_log2++;
                }

                const auto tile_height = (rows + (1U << frame.tile_rows_log2) - 1) >> frame.tile_rows_log2;
                for (auto start = std::uint32_t{}; start < rows; start += tile_height) {
                    if (tile_rows == STD_VIDEO_AV1_MAX_TILE_ROWS) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("{} divides the frame into more than 64 tile rows", where),
                        });
                    }

                    decode.mi_row_starts[tile_rows] = static_cast<std::uint16_t>(start << shift);
                    decode.height_in_sbs_minus_1[tile_rows] =
                        static_cast<std::uint16_t>(std::min(tile_height, rows - start) - 1);
                    tile_rows++;
                }
            } else {
                auto widest = std::uint32_t{1};
                for (auto start = std::uint32_t{}; start < columns; tile_columns++) {
                    if (tile_columns == STD_VIDEO_AV1_MAX_TILE_COLS) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("{} divides the frame into more than 64 tile columns", where),
                        });
                    }

                    const auto width = reader.non_symmetric(std::min(columns - start, widest_tile)) + 1;
                    decode.mi_col_starts[tile_columns] = static_cast<std::uint16_t>(start << shift);
                    decode.width_in_sbs_minus_1[tile_columns] = static_cast<std::uint16_t>(width - 1);
                    widest = std::max(widest, width);
                    start += width;
                }
                frame.tile_cols_log2 = tile_log2(1, tile_columns);

                const auto area =
                    least_tiles_log2 > 0 ? (rows * columns) >> (least_tiles_log2 + 1) : rows * columns;
                const auto tallest = std::max(area / widest, 1U);
                for (auto start = std::uint32_t{}; start < rows; tile_rows++) {
                    if (tile_rows == STD_VIDEO_AV1_MAX_TILE_ROWS) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("{} divides the frame into more than 64 tile rows", where),
                        });
                    }

                    const auto height = reader.non_symmetric(std::min(rows - start, tallest)) + 1;
                    decode.mi_row_starts[tile_rows] = static_cast<std::uint16_t>(start << shift);
                    decode.height_in_sbs_minus_1[tile_rows] = static_cast<std::uint16_t>(height - 1);
                    start += height;
                }
                frame.tile_rows_log2 = tile_log2(1, tile_rows);
            }

            info.TileCols = static_cast<std::uint8_t>(tile_columns);
            info.TileRows = static_cast<std::uint8_t>(tile_rows);
            if (frame.tile_cols_log2 > 0 || frame.tile_rows_log2 > 0) {
                info.context_update_tile_id = reader.bits(frame.tile_cols_log2 + frame.tile_rows_log2);
                info.tile_size_bytes_minus_1 = reader.bits(2);
                frame.tile_size_bytes = info.tile_size_bytes_minus_1 + 1U;
                if (info.context_update_tile_id >= tile_columns * tile_rows) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("{} has context_update_tile_id {}, past its {} tiles", where,
                                    info.context_update_tile_id, tile_columns * tile_rows),
                    });
                }
            }

            return {};
        }

        auto read_quantization(detail::bit_reader& reader, frame_header& frame,
                               const StdVideoAV1ColorConfig& color) -> void {
            auto& quantization = frame.decode.quantization;
            const auto delta = [&] -> std::int8_t {
                return reader.flag() ? static_cast<std::int8_t>(reader.signed_bits(7)) : std::int8_t{};
            };

            quantization.base_q_idx = reader.bits(8);
            quantization.DeltaQYDc = delta();
            quantization.flags.diff_uv_delta = color.flags.separate_uv_delta_q != 0 ? reader.bits(1) : 0;
            quantization.DeltaQUDc = delta();
            quantization.DeltaQUAc = delta();
            quantization.DeltaQVDc = quantization.DeltaQUDc;
            quantization.DeltaQVAc = quantization.DeltaQUAc;
            if (quantization.flags.diff_uv_delta != 0) {
                quantization.DeltaQVDc = delta();
                quantization.DeltaQVAc = delta();
            }

            quantization.flags.using_qmatrix = reader.bits(1);
            if (quantization.flags.using_qmatrix != 0) {
                quantization.qm_y = reader.bits(4);
                quantization.qm_u = reader.bits(4);
                quantization.qm_v = color.flags.separate_uv_delta_q != 0 ? reader.bits(4) : quantization.qm_u;
            }
        }

        auto read_segmentation(detail::bit_reader& reader, frame_header& frame) -> void {
            auto& info = frame.decode.info;
            auto& segmentation = frame.decode.segmentation;
            info.flags.segmentation_enabled = reader.bits(1);
            if (info.flags.segmentation_enabled == 0) {
                segmentation = {};
                return;
            }

            info.flags.segmentation_update_map = 1;
            info.flags.segmentation_update_data = 1;
            if (info.primary_ref_frame != STD_VIDEO_AV1_PRIMARY_REF_NONE) {
                info.flags.segmentation_update_map = reader.bits(1);
                if (info.flags.segmentation_update_map != 0) {
                    info.flags.segmentation_temporal_update = reader.bits(1);
                }
                info.flags.segmentation_update_data = reader.bits(1);
            }
            if (info.flags.segmentation_update_data == 0) {
                return;
            }

            for (auto segment = std::uint32_t{}; segment < STD_VIDEO_AV1_MAX_SEGMENTS; segment++) {
                segmentation.FeatureEnabled[segment] = 0;
                for (auto feature = std::uint32_t{}; feature < STD_VIDEO_AV1_SEG_LVL_MAX; feature++) {
                    auto value = std::int32_t{};
                    if (reader.flag()) {
                        segmentation.FeatureEnabled[segment] |= static_cast<std::uint8_t>(1U << feature);
                        const auto limit = feature_maxima[feature];
                        value =
                            feature < 5
                                ? std::clamp(reader.signed_bits(1 + feature_bits[feature]), -limit, limit)
                                : std::clamp(static_cast<std::int32_t>(reader.bits(feature_bits[feature])), 0,
                                             limit);
                    }

                    segmentation.FeatureData[segment][feature] = static_cast<std::int16_t>(value);
                }
            }
        }

        auto read_loop_filter(detail::bit_reader& reader, frame_header& frame, history& past) -> void {
            auto& filter = frame.decode.loop_filter;
            if (frame.coded_lossless || frame.decode.info.flags.allow_intrabc != 0) {
                std::ranges::copy(default_ref_deltas, std::begin(filter.loop_filter_ref_deltas));
                std::ranges::fill(filter.loop_filter_mode_deltas, std::int8_t{});
                filter.flags.loop_filter_delta_enabled = past.loop_filter_delta_enabled ? 1 : 0;
                return;
            }

            filter.loop_filter_level[0] = reader.bits(6);
            filter.loop_filter_level[1] = reader.bits(6);
            if (filter.loop_filter_level[0] != 0 || filter.loop_filter_level[1] != 0) {
                filter.loop_filter_level[2] = reader.bits(6);
                filter.loop_filter_level[3] = reader.bits(6);
            }

            filter.loop_filter_sharpness = reader.bits(3);
            past.loop_filter_delta_enabled = reader.flag();
            filter.flags.loop_filter_delta_enabled = past.loop_filter_delta_enabled ? 1 : 0;
            if (!past.loop_filter_delta_enabled) {
                return;
            }

            filter.flags.loop_filter_delta_update = reader.bits(1);
            if (filter.flags.loop_filter_delta_update == 0) {
                return;
            }

            for (auto i = std::uint32_t{}; i < STD_VIDEO_AV1_TOTAL_REFS_PER_FRAME; i++) {
                if (reader.flag()) {
                    filter.update_ref_delta |= static_cast<std::uint8_t>(1U << i);
                    filter.loop_filter_ref_deltas[i] = static_cast<std::int8_t>(reader.signed_bits(7));
                }
            }
            for (auto i = std::uint32_t{}; i < STD_VIDEO_AV1_LOOP_FILTER_ADJUSTMENTS; i++) {
                if (reader.flag()) {
                    filter.update_mode_delta |= static_cast<std::uint8_t>(1U << i);
                    filter.loop_filter_mode_deltas[i] = static_cast<std::int8_t>(reader.signed_bits(7));
                }
            }
        }

        auto read_cdef(detail::bit_reader& reader, frame_header& frame,
                       const StdVideoAV1SequenceHeader& header) -> void {
            auto& cdef = frame.decode.cdef;
            if (frame.coded_lossless || frame.decode.info.flags.allow_intrabc != 0 ||
                header.flags.enable_cdef == 0) {
                return;
            }

            cdef.cdef_damping_minus_3 = reader.bits(2);
            cdef.cdef_bits = reader.bits(2);
            for (auto i = 0uz; i < (1uz << cdef.cdef_bits); i++) {
                cdef.cdef_y_pri_strength[i] = reader.bits(4);
                cdef.cdef_y_sec_strength[i] = reader.bits(2);
                cdef.cdef_uv_pri_strength[i] = reader.bits(4);
                cdef.cdef_uv_sec_strength[i] = reader.bits(2);
            }
        }

        auto read_restoration(detail::bit_reader& reader, frame_header& frame,
                              const StdVideoAV1SequenceHeader& header) -> void {
            auto& info = frame.decode.info;
            auto& restoration = frame.decode.loop_restoration;
            const auto all_lossless = frame.coded_lossless && frame.frame_width == frame.upscaled_width;
            if (all_lossless || info.flags.allow_intrabc != 0 || header.flags.enable_restoration == 0) {
                return;
            }

            for (auto plane = std::uint32_t{}; plane < STD_VIDEO_AV1_MAX_NUM_PLANES; plane++) {
                restoration.FrameRestorationType[plane] = restoration_types[reader.bits(2)];
                if (restoration.FrameRestorationType[plane] != STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE) {
                    info.flags.UsesLr = 1;
                    info.flags.usesChromaLr = plane > 0 ? 1 : info.flags.usesChromaLr;
                }
            }
            if (info.flags.UsesLr == 0) {
                return;
            }

            auto unit_shift = reader.bits(1);
            if (header.flags.use_128x128_superblock != 0) {
                unit_shift++;
            } else if (unit_shift != 0) {
                unit_shift += reader.bits(1);
            }

            const auto chroma_shift = info.flags.usesChromaLr != 0 ? reader.bits(1) : 0U;
            restoration.LoopRestorationSize[0] = static_cast<std::uint16_t>(1 + unit_shift);
            restoration.LoopRestorationSize[1] = static_cast<std::uint16_t>(1 + unit_shift - chroma_shift);
            restoration.LoopRestorationSize[2] = restoration.LoopRestorationSize[1];
        }

        auto read_skip_mode(detail::bit_reader& reader, frame_header& frame,
                            const StdVideoAV1SequenceHeader& header, const history& past) -> void {
            auto& info = frame.decode.info;
            if (frame.intra || info.flags.reference_select == 0 || header.flags.enable_order_hint == 0) {
                return;
            }

            const auto hint_of = [&](std::size_t name) -> std::uint32_t {
                return past.references[frame.ref_frame_idx[name]]->info.OrderHint;
            };

            auto forward = std::optional<std::size_t>{};
            auto backward = std::optional<std::size_t>{};
            for (auto i = std::uint32_t{}; i < STD_VIDEO_AV1_REFS_PER_FRAME; i++) {
                const auto distance = relative_distance(hint_of(i), info.OrderHint, header);
                if (distance < 0 &&
                    (!forward || relative_distance(hint_of(i), hint_of(*forward), header) > 0)) {
                    forward = i;
                } else if (distance > 0 &&
                           (!backward || relative_distance(hint_of(i), hint_of(*backward), header) < 0)) {
                    backward = i;
                }
            }
            if (!forward) {
                return;
            }

            auto second = backward;
            if (!second) {
                for (auto i = std::uint32_t{}; i < STD_VIDEO_AV1_REFS_PER_FRAME; i++) {
                    if (relative_distance(hint_of(i), hint_of(*forward), header) < 0 &&
                        (!second || relative_distance(hint_of(i), hint_of(*second), header) > 0)) {
                        second = i;
                    }
                }
            }
            if (!second) {
                return;
            }

            info.SkipModeFrame[0] = static_cast<std::uint8_t>(STD_VIDEO_AV1_REFERENCE_NAME_LAST_FRAME +
                                                              std::min(*forward, *second));
            info.SkipModeFrame[1] = static_cast<std::uint8_t>(STD_VIDEO_AV1_REFERENCE_NAME_LAST_FRAME +
                                                              std::max(*forward, *second));
            info.flags.skip_mode_present = reader.bits(1);
        }

        auto read_global_motion(detail::bit_reader& reader, frame_header& frame,
                                const StdVideoAV1GlobalMotion& previous) -> void {
            auto& motion = frame.decode.global_motion;
            for (auto name = std::uint32_t{1}; name < STD_VIDEO_AV1_NUM_REF_FRAMES; name++) {
                motion.GmType[name] = 0;
                for (auto i = std::uint32_t{}; i < STD_VIDEO_AV1_GLOBAL_MOTION_PARAMS; i++) {
                    motion.gm_params[name][i] = i % 3 == 2 ? std::int32_t{1} << 16 : 0;
                }
            }
            if (frame.intra) {
                return;
            }

            const auto subexponential = [&](std::int32_t count) -> std::int32_t {
                auto step = std::int32_t{};
                auto offset = std::int32_t{};
                while (true) {
                    const auto width = step != 0 ? 3 + step - 1 : 3;
                    const auto size = std::int32_t{1} << width;
                    if (count <= offset + (3 * size)) {
                        return static_cast<std::int32_t>(
                                   reader.non_symmetric(static_cast<std::uint32_t>(count - offset))) +
                               offset;
                    }
                    if (!reader.flag()) {
                        return static_cast<std::int32_t>(reader.bits(static_cast<std::uint32_t>(width))) +
                               offset;
                    }

                    step++;
                    offset += size;
                }
            };
            const auto recenter = [](std::int32_t center, std::int32_t value) -> std::int32_t {
                if (value > 2 * center) {
                    return value;
                }

                return (value & 1) != 0 ? center - ((value + 1) >> 1) : center + (value >> 1);
            };

            const auto precise = frame.decode.info.flags.allow_high_precision_mv != 0;
            const auto read_parameter = [&](std::size_t name, std::uint8_t type, std::size_t index) -> void {
                auto absolute_bits = 12;
                auto precision_bits = 15;
                if (index < 2 && type == 1) {
                    const auto coarse = precise ? 0 : 1;
                    absolute_bits = 9 - coarse;
                    precision_bits = 3 - coarse;
                } else if (index < 2) {
                    precision_bits = 6;
                }

                const auto precision_shift = 16 - precision_bits;
                const auto rounding = index % 3 == 2 ? std::int32_t{1} << 16 : 0;
                const auto subtracted = index % 3 == 2 ? std::int32_t{1} << precision_bits : 0;
                const auto range = std::int32_t{1} << absolute_bits;
                const auto reference = (previous.gm_params[name][index] >> precision_shift) - subtracted;

                const auto count = (2 * range) + 1;
                const auto center = reference + range;
                const auto coded = subexponential(count);
                const auto unsigned_value = 2 * center <= count
                                                ? recenter(center, coded)
                                                : count - 1 - recenter(count - 1 - center, coded);
                motion.gm_params[name][index] =
                    ((unsigned_value - range) * (std::int32_t{1} << precision_shift)) + rounding;
            };

            for (auto name = std::uint32_t{1}; name < STD_VIDEO_AV1_NUM_REF_FRAMES; name++) {
                auto type = std::uint8_t{};
                if (reader.flag()) {
                    type = 2;
                    if (!reader.flag()) {
                        type = reader.flag() ? 1 : 3;
                    }
                }

                motion.GmType[name] = type;
                if (type >= 2) {
                    read_parameter(name, type, 2);
                    read_parameter(name, type, 3);
                    if (type == 3) {
                        read_parameter(name, type, 4);
                        read_parameter(name, type, 5);
                    } else {
                        motion.gm_params[name][4] = -motion.gm_params[name][3];
                        motion.gm_params[name][5] = motion.gm_params[name][2];
                    }
                }
                if (type >= 1) {
                    read_parameter(name, type, 0);
                    read_parameter(name, type, 1);
                }
            }
        }

        auto read_film_grain(detail::bit_reader& reader, frame_header& frame,
                             const StdVideoAV1SequenceHeader& header, const history& past,
                             std::string_view where) -> std::expected<void, rei::error> {
            auto& info = frame.decode.info;
            auto& grain = frame.decode.film_grain;
            if (header.flags.film_grain_params_present == 0 || (!frame.show_frame && !frame.showable_frame)) {
                return {};
            }

            info.flags.apply_grain = reader.bits(1);
            if (info.flags.apply_grain == 0) {
                return {};
            }

            grain.grain_seed = reader.bits(16);
            grain.flags.update_grain = info.frame_type == STD_VIDEO_AV1_FRAME_TYPE_INTER ? reader.bits(1) : 1;
            if (grain.flags.update_grain == 0) {
                const auto index = reader.bits(3);
                if (!std::ranges::contains(frame.ref_frame_idx, index)) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("{} loads film grain from reference entry {}, which it doesn't reference",
                                    where, index),
                    });
                }

                const auto seed = grain.grain_seed;
                const auto& saved = past.references[index]->grain;
                grain = saved.params;
                grain.grain_seed = seed;
                info.flags.apply_grain = saved.apply ? 1 : 0;
                return {};
            }

            const auto read_points =
                [&](std::uint32_t most, std::string_view plane, std::span<std::uint8_t> values,
                    std::span<std::uint8_t> scalings) -> std::expected<std::uint8_t, rei::error> {
                const auto count = reader.bits(4);
                if (count > most) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("{} has {} film grain points for {}, more than {}", where, count, plane,
                                    most),
                    });
                }

                for (auto i = std::uint32_t{}; i < count; i++) {
                    values[i] = static_cast<std::uint8_t>(reader.bits(8));
                    scalings[i] = static_cast<std::uint8_t>(reader.bits(8));
                    if (i > 0 && values[i] <= values[i - 1]) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("{} has film grain points for {} that don't rise", where, plane),
                        });
                    }
                }

                return static_cast<std::uint8_t>(count);
            };

            const auto luma = read_points(STD_VIDEO_AV1_MAX_NUM_Y_POINTS, "luma", grain.point_y_value,
                                          grain.point_y_scaling);
            if (!luma) {
                return std::unexpected(luma.error());
            }

            grain.num_y_points = *luma;
            grain.flags.chroma_scaling_from_luma = reader.bits(1);
            if (grain.flags.chroma_scaling_from_luma == 0 && grain.num_y_points > 0) {
                const auto blue = read_points(STD_VIDEO_AV1_MAX_NUM_CB_POINTS, "cb", grain.point_cb_value,
                                              grain.point_cb_scaling);
                if (!blue) {
                    return std::unexpected(blue.error());
                }

                grain.num_cb_points = *blue;
                const auto red = read_points(STD_VIDEO_AV1_MAX_NUM_CR_POINTS, "cr", grain.point_cr_value,
                                             grain.point_cr_scaling);
                if (!red) {
                    return std::unexpected(red.error());
                }

                grain.num_cr_points = *red;
                if ((grain.num_cb_points == 0) != (grain.num_cr_points == 0)) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format(
                            "{} has {} film grain points for cb and {} for cr, where 4:2:0 needs both or "
                            "neither",
                            where, grain.num_cb_points, grain.num_cr_points),
                    });
                }
            }

            grain.grain_scaling_minus_8 = reader.bits(2);
            grain.ar_coeff_lag = reader.bits(2);
            const auto luma_positions = 2uz * grain.ar_coeff_lag * (grain.ar_coeff_lag + 1uz);
            const auto chroma_positions = grain.num_y_points > 0 ? luma_positions + 1 : luma_positions;
            const auto read_coefficients = [&](std::span<std::int8_t> coefficients,
                                               std::size_t count) -> void {
                for (auto i = 0uz; i < count; i++) {
                    coefficients[i] = static_cast<std::int8_t>(reader.bits(8));
                }
            };

            if (grain.num_y_points > 0) {
                read_coefficients(grain.ar_coeffs_y_plus_128, luma_positions);
            }
            if (grain.flags.chroma_scaling_from_luma != 0 || grain.num_cb_points > 0) {
                read_coefficients(grain.ar_coeffs_cb_plus_128, chroma_positions);
            }
            if (grain.flags.chroma_scaling_from_luma != 0 || grain.num_cr_points > 0) {
                read_coefficients(grain.ar_coeffs_cr_plus_128, chroma_positions);
            }

            grain.ar_coeff_shift_minus_6 = reader.bits(2);
            grain.grain_scale_shift = reader.bits(2);
            if (grain.num_cb_points > 0) {
                grain.cb_mult = reader.bits(8);
                grain.cb_luma_mult = reader.bits(8);
                grain.cb_offset = reader.bits(9);
            }
            if (grain.num_cr_points > 0) {
                grain.cr_mult = reader.bits(8);
                grain.cr_luma_mult = reader.bits(8);
                grain.cr_offset = reader.bits(9);
            }

            grain.flags.overlap_flag = reader.bits(1);
            grain.flags.clip_to_restricted_range = reader.bits(1);
            return {};
        }

        auto read_frame_header(detail::bit_reader& reader, const obu& unit, const av1::sequence& sequence,
                               const sequence_syntax& syntax, history& past)
            -> std::expected<frame_header, rei::error> {
            const auto& header = sequence.header;
            const auto where = std::format("the frame header at offset {}", unit.offset);
            const auto id_length =
                header.flags.frame_id_numbers_present_flag != 0
                    ? header.additional_frame_id_length_minus_1 + header.delta_frame_id_length_minus_2 + 3U
                    : 0U;
            const auto hint_bits =
                header.flags.enable_order_hint != 0 ? header.order_hint_bits_minus_1 + 1U : 0U;
            const auto reduced = header.flags.reduced_still_picture_header != 0;
            auto frame = frame_header{};
            auto& info = frame.decode.info;

            info.frame_type = STD_VIDEO_AV1_FRAME_TYPE_KEY;
            info.flags.error_resilient_mode = 1;
            frame.show_frame = true;
            if (!reduced) {
                frame.show_existing = reader.flag();
                if (frame.show_existing) {
                    frame.shown_entry = static_cast<std::uint8_t>(reader.bits(3));
                    if (syntax.decoder_model_info_present && !syntax.equal_picture_interval) {
                        reader.bits(syntax.frame_presentation_time_length);
                    }

                    const auto display_frame_id = reader.bits(id_length);
                    const auto& entry = past.references[frame.shown_entry];
                    const auto key = entry && entry->info.frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY;
                    if (past.waiting && !key) {
                        frame.dropped = true;
                        return frame;
                    }
                    if (!entry) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("{} shows reference entry {}, which holds no frame", where,
                                        frame.shown_entry),
                        });
                    }
                    if (id_length > 0 && display_frame_id != entry->frame_id) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("{} shows frame id {}, where reference entry {} holds frame id {}",
                                        where, display_frame_id, frame.shown_entry, entry->frame_id),
                        });
                    }
                    if (!entry->showable) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("{} shows reference entry {}, whose frame isn't showable", where,
                                        frame.shown_entry),
                        });
                    }

                    info.frame_type = static_cast<StdVideoAV1FrameType>(entry->info.frame_type);
                    return frame;
                }

                info.frame_type = static_cast<StdVideoAV1FrameType>(reader.bits(2));
                frame.show_frame = reader.flag();
                if (frame.show_frame && syntax.decoder_model_info_present && !syntax.equal_picture_interval) {
                    reader.bits(syntax.frame_presentation_time_length);
                }

                frame.showable_frame =
                    frame.show_frame ? info.frame_type != STD_VIDEO_AV1_FRAME_TYPE_KEY : reader.flag();
                const auto resilient = info.frame_type == STD_VIDEO_AV1_FRAME_TYPE_SWITCH ||
                                       (info.frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY && frame.show_frame);
                info.flags.error_resilient_mode = resilient ? 1 : reader.bits(1);
            }

            const auto key = info.frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY;
            frame.intra = key || info.frame_type == STD_VIDEO_AV1_FRAME_TYPE_INTRA_ONLY;
            if (key && frame.show_frame) {
                past.references = {};
                std::ranges::fill(std::span{past.order_hints}.subspan(1), std::uint8_t{});
            }

            info.flags.disable_cdf_update = reader.bits(1);
            info.flags.allow_screen_content_tools =
                header.seq_force_screen_content_tools == STD_VIDEO_AV1_SELECT_SCREEN_CONTENT_TOOLS
                    ? reader.bits(1)
                    : header.seq_force_screen_content_tools;
            if (info.flags.allow_screen_content_tools != 0) {
                info.flags.force_integer_mv = header.seq_force_integer_mv == STD_VIDEO_AV1_SELECT_INTEGER_MV
                                                  ? reader.bits(1)
                                                  : header.seq_force_integer_mv;
            }
            if (frame.intra) {
                info.flags.force_integer_mv = 1;
            }

            if (id_length > 0) {
                info.current_frame_id = reader.bits(id_length);
                if (!(key && frame.show_frame) && past.frame_id) {
                    const auto previous = *past.frame_id;
                    const auto difference = info.current_frame_id > previous
                                                ? info.current_frame_id - previous
                                                : (1U << id_length) + info.current_frame_id - previous;
                    if (info.current_frame_id == previous || difference >= (1U << (id_length - 1))) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("{} has frame id {} after frame id {}", where, info.current_frame_id,
                                        previous),
                        });
                    }
                }

                const auto window = 1U << (header.delta_frame_id_length_minus_2 + 2U);
                for (auto& entry : past.references) {
                    if (!entry) {
                        continue;
                    }

                    const auto stale =
                        info.current_frame_id > window
                            ? entry->frame_id > info.current_frame_id ||
                                  entry->frame_id < info.current_frame_id - window
                            : entry->frame_id > info.current_frame_id &&
                                  entry->frame_id < (1U << id_length) + info.current_frame_id - window;
                    if (stale) {
                        entry.reset();
                    }
                }
                past.frame_id = info.current_frame_id;
            }

            if (info.frame_type == STD_VIDEO_AV1_FRAME_TYPE_SWITCH) {
                info.flags.frame_size_override_flag = 1;
            } else if (!reduced) {
                info.flags.frame_size_override_flag = reader.bits(1);
            }

            info.OrderHint = static_cast<std::uint8_t>(reader.bits(hint_bits));
            info.primary_ref_frame = STD_VIDEO_AV1_PRIMARY_REF_NONE;
            if (!frame.intra && info.flags.error_resilient_mode == 0) {
                info.primary_ref_frame = static_cast<std::uint8_t>(reader.bits(3));
            }

            if (syntax.decoder_model_info_present) {
                info.flags.buffer_removal_time_present_flag = reader.bits(1);
                if (info.flags.buffer_removal_time_present_flag != 0) {
                    for (auto point = 0uz; point < syntax.operating_points; point++) {
                        const auto idc = syntax.operating_point_idc[point];
                        const auto in_layers =
                            ((idc >> unit.temporal_id) & 1) != 0 && ((idc >> (unit.spatial_id + 8)) & 1) != 0;
                        if (syntax.decoder_model_present[point] && (idc == 0 || in_layers)) {
                            reader.bits(syntax.buffer_removal_time_length);
                        }
                    }
                }
            }

            const auto refreshes_all =
                info.frame_type == STD_VIDEO_AV1_FRAME_TYPE_SWITCH || (key && frame.show_frame);
            info.refresh_frame_flags = static_cast<std::uint8_t>(refreshes_all ? all_frames : reader.bits(8));
            if (info.frame_type == STD_VIDEO_AV1_FRAME_TYPE_INTRA_ONLY &&
                info.refresh_frame_flags == all_frames) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("{} refreshes all eight reference entries with an intra-only frame", where),
                });
            }
            if (past.waiting && !key) {
                for (auto i = 0uz; i < past.references.size(); i++) {
                    if (((info.refresh_frame_flags >> i) & 1) != 0) {
                        past.references[i].reset();
                    }
                }

                frame.dropped = true;
                return frame;
            }

            if ((!frame.intra || info.refresh_frame_flags != all_frames) &&
                info.flags.error_resilient_mode != 0 && header.flags.enable_order_hint != 0) {
                for (auto& entry : past.references) {
                    const auto hint = reader.bits(hint_bits);
                    if (entry && entry->info.OrderHint != hint) {
                        entry.reset();
                    }
                }
            }

            if (frame.intra) {
                if (auto sized = read_frame_size(reader, frame, header, where); !sized) {
                    return std::unexpected(sized.error());
                }

                read_render_size(reader, frame);
                if (info.flags.allow_screen_content_tools != 0 && frame.upscaled_width == frame.frame_width) {
                    info.flags.allow_intrabc = reader.bits(1);
                }
            } else {
                if (header.flags.enable_order_hint != 0) {
                    info.flags.frame_refs_short_signaling = reader.bits(1);
                }
                if (info.flags.frame_refs_short_signaling != 0) {
                    const auto last = reader.bits(3);
                    const auto golden = reader.bits(3);
                    if (auto derived = derive_frame_refs(frame, header, past, last, golden, where);
                        !derived) {
                        return std::unexpected(derived.error());
                    }
                }

                for (auto i = std::uint32_t{}; i < STD_VIDEO_AV1_REFS_PER_FRAME; i++) {
                    if (info.flags.frame_refs_short_signaling == 0) {
                        frame.ref_frame_idx[i] = static_cast<std::uint8_t>(reader.bits(3));
                    }
                    if (id_length > 0) {
                        const auto delta = reader.bits(header.delta_frame_id_length_minus_2 + 2U) + 1;
                        info.expectedFrameId[i] =
                            ((info.current_frame_id + (1U << id_length)) - delta) % (1U << id_length);
                    }
                }

                for (auto i = std::uint32_t{}; i < STD_VIDEO_AV1_REFS_PER_FRAME; i++) {
                    const auto& entry = past.references[frame.ref_frame_idx[i]];
                    if (!entry) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("{} names reference entry {} for {}, which holds no frame", where,
                                        frame.ref_frame_idx[i], reference_names[i]),
                        });
                    }
                    if (id_length > 0 && entry->frame_id != info.expectedFrameId[i]) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format(
                                "{} expects frame id {} for {}, where reference entry {} holds frame id {}",
                                where, info.expectedFrameId[i], reference_names[i], frame.ref_frame_idx[i],
                                entry->frame_id),
                        });
                    }
                }

                auto found = false;
                if (info.flags.frame_size_override_flag != 0 && info.flags.error_resilient_mode == 0) {
                    for (auto i = std::uint32_t{}; i < STD_VIDEO_AV1_REFS_PER_FRAME && !found; i++) {
                        found = reader.flag();
                        if (found) {
                            const auto& entry = *past.references[frame.ref_frame_idx[i]];
                            frame.upscaled_width = entry.upscaled_width;
                            frame.frame_height = entry.frame_height;
                            frame.render_width = entry.render_width;
                            frame.render_height = entry.render_height;
                        }
                    }
                }
                if (found) {
                    read_superres(reader, frame, header);
                } else {
                    if (auto sized = read_frame_size(reader, frame, header, where); !sized) {
                        return std::unexpected(sized.error());
                    }

                    read_render_size(reader, frame);
                }

                for (auto i = std::uint32_t{}; i < STD_VIDEO_AV1_REFS_PER_FRAME; i++) {
                    const auto& entry = *past.references[frame.ref_frame_idx[i]];
                    if (2 * frame.frame_width < entry.upscaled_width ||
                        2 * frame.frame_height < entry.frame_height ||
                        frame.frame_width > 16 * entry.upscaled_width ||
                        frame.frame_height > 16 * entry.frame_height) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("{} codes a {}x{} frame, which {} at {}x{} can't predict", where,
                                        frame.frame_width, frame.frame_height, reference_names[i],
                                        entry.upscaled_width, entry.frame_height),
                        });
                    }
                }

                if (info.flags.force_integer_mv == 0) {
                    info.flags.allow_high_precision_mv = reader.bits(1);
                }

                info.flags.is_filter_switchable = reader.bits(1);
                info.interpolation_filter = info.flags.is_filter_switchable != 0
                                                ? STD_VIDEO_AV1_INTERPOLATION_FILTER_SWITCHABLE
                                                : static_cast<StdVideoAV1InterpolationFilter>(reader.bits(2));
                info.flags.is_motion_mode_switchable = reader.bits(1);
                if (info.flags.error_resilient_mode == 0 && header.flags.enable_ref_frame_mvs != 0) {
                    info.flags.use_ref_frame_mvs = reader.bits(1);
                }

                past.sign_bias = 0;
                for (auto i = std::uint32_t{}; i < STD_VIDEO_AV1_REFS_PER_FRAME; i++) {
                    const auto hint = past.references[frame.ref_frame_idx[i]]->info.OrderHint;
                    past.order_hints[i + 1] = hint;
                    if (relative_distance(hint, info.OrderHint, header) > 0) {
                        past.sign_bias |= static_cast<std::uint8_t>(1U << (i + 1));
                    }
                }
            }

            info.flags.disable_frame_end_update_cdf = 1;
            if (!reduced && info.flags.disable_cdf_update == 0) {
                info.flags.disable_frame_end_update_cdf = reader.bits(1);
            }

            auto previous_motion = StdVideoAV1GlobalMotion{};
            if (info.primary_ref_frame == STD_VIDEO_AV1_PRIMARY_REF_NONE) {
                for (auto name = std::uint32_t{1}; name < STD_VIDEO_AV1_NUM_REF_FRAMES; name++) {
                    previous_motion.gm_params[name][2] = std::int32_t{1} << 16;
                    previous_motion.gm_params[name][5] = std::int32_t{1} << 16;
                }

                past.loop_filter_delta_enabled = true;
                std::ranges::copy(default_ref_deltas,
                                  std::begin(frame.decode.loop_filter.loop_filter_ref_deltas));
            } else {
                const auto& primary = *past.references[frame.ref_frame_idx[info.primary_ref_frame]];
                previous_motion = primary.global_motion;
                std::ranges::copy(primary.loop_filter_ref_deltas,
                                  std::begin(frame.decode.loop_filter.loop_filter_ref_deltas));
                std::ranges::copy(primary.loop_filter_mode_deltas,
                                  std::begin(frame.decode.loop_filter.loop_filter_mode_deltas));
                frame.decode.segmentation = primary.segmentation;
            }

            if (auto tiled = read_tile_info(reader, frame, header, where); !tiled) {
                return std::unexpected(tiled.error());
            }

            read_quantization(reader, frame, sequence.color);
            read_segmentation(reader, frame);

            const auto& quantization = frame.decode.quantization;
            if (quantization.base_q_idx > 0) {
                info.flags.delta_q_present = reader.bits(1);
            }
            if (info.flags.delta_q_present != 0) {
                info.delta_q_res = reader.bits(2);
                if (info.flags.allow_intrabc == 0) {
                    info.flags.delta_lf_present = reader.bits(1);
                }
                if (info.flags.delta_lf_present != 0) {
                    info.delta_lf_res = reader.bits(2);
                    info.flags.delta_lf_multi = reader.bits(1);
                }
            }

            const auto deltas_zero = quantization.DeltaQYDc == 0 && quantization.DeltaQUAc == 0 &&
                                     quantization.DeltaQUDc == 0 && quantization.DeltaQVAc == 0 &&
                                     quantization.DeltaQVDc == 0;
            frame.coded_lossless = deltas_zero;
            for (auto segment = std::uint32_t{}; segment < STD_VIDEO_AV1_MAX_SEGMENTS; segment++) {
                auto index = std::int32_t{quantization.base_q_idx};
                if (info.flags.segmentation_enabled != 0 &&
                    (frame.decode.segmentation.FeatureEnabled[segment] & 1) != 0) {
                    index = std::clamp(index + frame.decode.segmentation.FeatureData[segment][0], 0, 255);
                }
                if (index != 0) {
                    frame.coded_lossless = false;
                }
            }
            if (frame.coded_lossless && info.flags.delta_q_present != 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("{} has delta_q_present 1 in a lossless frame", where),
                });
            }

            read_loop_filter(reader, frame, past);
            read_cdef(reader, frame, header);
            read_restoration(reader, frame, header);
            if (!frame.coded_lossless) {
                info.TxMode = reader.flag() ? STD_VIDEO_AV1_TX_MODE_SELECT : STD_VIDEO_AV1_TX_MODE_LARGEST;
            }
            if (!frame.intra) {
                info.flags.reference_select = reader.bits(1);
            }

            read_skip_mode(reader, frame, header, past);
            if (!frame.intra && info.flags.error_resilient_mode == 0 &&
                header.flags.enable_warped_motion != 0) {
                info.flags.allow_warped_motion = reader.bits(1);
            }

            info.flags.reduced_tx_set = reader.bits(1);
            read_global_motion(reader, frame, previous_motion);
            if (auto grained = read_film_grain(reader, frame, header, past, where); !grained) {
                return std::unexpected(grained.error());
            }

            std::ranges::copy(past.order_hints, std::begin(info.OrderHints));
            return frame;
        }

        auto read_tile_group(detail::bit_reader& reader, const obu& unit, frame_header& frame,
                             std::uint32_t& next_tile) -> std::expected<bool, rei::error> {
            const auto where = std::format("the tile group in the OBU at offset {}", unit.offset);
            const auto tiles =
                std::uint32_t{frame.decode.tile_info.TileCols} * frame.decode.tile_info.TileRows;
            auto first = std::uint32_t{};
            auto last = tiles - 1;
            if (tiles > 1 && reader.flag()) {
                if (unit.type == obu_frame) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("{} has tile_start_and_end_present_flag 1 in a frame OBU", where),
                    });
                }

                first = reader.bits(frame.tile_cols_log2 + frame.tile_rows_log2);
                last = reader.bits(frame.tile_cols_log2 + frame.tile_rows_log2);
            }
            if (!reader.zero_padding()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("{} has bits set in its byte alignment", where),
                });
            }
            if (reader.overran()) {
                return std::unexpected(rei::error{
                    media::error_code::truncated,
                    std::format("{} ends inside its header", where),
                });
            }
            if (first != next_tile || last < first || last >= tiles) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("{} holds tiles {} to {} of {}, where tile {} comes next", where, first, last,
                                tiles, next_tile),
                });
            }

            const auto payload = unit.payload;
            auto position = reader.position() / 8;
            for (auto tile = first; tile <= last; tile++) {
                auto size = payload.size() - position;
                if (tile != last) {
                    if (size < frame.tile_size_bytes) {
                        return std::unexpected(rei::error{
                            media::error_code::truncated,
                            std::format("{} ends inside the size of tile {}", where, tile),
                        });
                    }

                    size = 0;
                    for (auto i = std::uint32_t{}; i < frame.tile_size_bytes; i++) {
                        size |= std::to_integer<std::size_t>(payload[position + i]) << (8 * i);
                    }

                    size++;
                    position += frame.tile_size_bytes;
                    if (size > payload.size() - position) {
                        return std::unexpected(rei::error{
                            media::error_code::truncated,
                            std::format("{} says tile {} is {} bytes, more than the {} left in it", where,
                                        tile, size, payload.size() - position),
                        });
                    }
                }
                if (size == 0) {
                    return std::unexpected(rei::error{
                        media::error_code::truncated,
                        std::format("{} ends before tile {}", where, tile),
                    });
                }

                frame.decode.tiles.push_back({
                    .offset = static_cast<std::uint32_t>(unit.payload_offset + position),
                    .size = static_cast<std::uint32_t>(size),
                });
                position += size;
            }

            next_tile = last + 1;
            return last == tiles - 1;
        }

        auto entry_of(const frame_header& frame, std::uint8_t slot) -> reference_entry {
            const auto& decode = frame.decode;
            auto entry = reference_entry{
                .slot = slot,
                .info = decode.setup,
                .frame_id = decode.info.current_frame_id,
                .upscaled_width = frame.upscaled_width,
                .frame_width = frame.frame_width,
                .frame_height = frame.frame_height,
                .render_width = frame.render_width,
                .render_height = frame.render_height,
                .showable = frame.showable_frame,
                .global_motion = decode.global_motion,
                .grain = {.apply = decode.info.flags.apply_grain != 0, .params = decode.film_grain},
                .loop_filter_ref_deltas = {},
                .loop_filter_mode_deltas = {},
                .segmentation = decode.segmentation,
            };
            std::ranges::copy(decode.loop_filter.loop_filter_ref_deltas,
                              entry.loop_filter_ref_deltas.begin());
            std::ranges::copy(decode.loop_filter.loop_filter_mode_deltas,
                              entry.loop_filter_mode_deltas.begin());

            return entry;
        }

        auto prepare(frame_header& frame, const history& past, std::size_t header_offset) -> std::uint8_t {
            auto slot = std::uint8_t{};
            while (std::ranges::any_of(past.references,
                                       [&](const std::optional<reference_entry>& entry) -> bool {
                                           return entry && entry->slot == slot;
                                       })) {
                slot++;
            }

            auto& decode = frame.decode;
            decode.header_offset = static_cast<std::uint32_t>(header_offset);
            decode.setup = StdVideoDecodeAV1ReferenceInfo{
                .flags =
                    {
                        .disable_frame_end_update_cdf = decode.info.flags.disable_frame_end_update_cdf,
                        .segmentation_enabled = decode.info.flags.segmentation_enabled,
                        .reserved = 0,
                    },
                .frame_type = static_cast<std::uint8_t>(decode.info.frame_type),
                .RefFrameSignBias = past.sign_bias,
                .OrderHint = decode.info.OrderHint,
                .SavedOrderHints = {},
            };
            std::ranges::copy(past.order_hints, std::begin(decode.setup.SavedOrderHints));

            if (!frame.intra) {
                for (auto i = std::uint32_t{}; i < STD_VIDEO_AV1_REFS_PER_FRAME; i++) {
                    const auto& entry = *past.references[frame.ref_frame_idx[i]];
                    decode.reference_slots[i] = entry.slot;
                    if (!std::ranges::contains(decode.references, entry.slot, &av1::reference::slot)) {
                        decode.references.push_back({.slot = entry.slot, .info = entry.info});
                    }
                }
            }

            return slot;
        }

        auto decode_packet(context& current, const media::packet& packet)
            -> std::expected<std::vector<av1::picture>, rei::error> {
            const auto data = std::span{packet.data};
            if (data.size() > std::numeric_limits<std::uint32_t>::max()) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the packet is {} bytes, more than the 2^32 - 1 AV1 decoding takes",
                                data.size()),
                });
            }

            auto pictures = std::vector<av1::picture>{};
            auto pending = std::optional<parsed_sequence>{};
            auto frame = std::optional<frame_header>{};
            auto frame_offset = 0uz;
            auto frame_slot = std::uint8_t{};
            auto next_tile = std::uint32_t{};
            auto skipping = false;
            auto seen_frame_header = false;
            auto frames = 0uz;

            const auto commit = [&](parsed_sequence parsed) -> void {
                current.sequence = parsed.described;
                current.syntax = std::move(parsed.syntax);
                current.sequence_changed = true;
            };
            const auto finish = [&](frame_header& done, std::uint8_t slot) -> void {
                auto& past = current.past;
                const auto entry = entry_of(done, slot);
                for (auto i = 0uz; i < past.references.size(); i++) {
                    if (((done.decode.info.refresh_frame_flags >> i) & 1) != 0) {
                        past.references[i] = entry;
                    }
                }
                if (done.decode.info.frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY && done.show_frame) {
                    past.waiting = false;
                }

                auto shown = current.sequence->frames;
                shown.width = done.upscaled_width;
                shown.height = done.frame_height;
                pictures.push_back({
                    .slot = slot,
                    .shown = done.show_frame,
                    .new_sequence = current.sequence_changed && pictures.empty(),
                    .frame = shown,
                    .decode = std::move(done.decode),
                });
            };

            for (auto offset = 0uz; offset < data.size();) {
                const auto unit = read_obu(data, offset);
                if (!unit) {
                    return std::unexpected(unit.error());
                }

                offset += unit->length;
                const auto& syntax = pending ? pending->syntax : current.syntax;
                const auto known = pending || current.sequence;
                const auto idc = syntax.operating_point_idc[0];
                if (known && idc != 0 && unit->extended && unit->type != obu_sequence_header &&
                    unit->type != obu_temporal_delimiter &&
                    (((idc >> unit->temporal_id) & 1) == 0 || ((idc >> (unit->spatial_id + 8)) & 1) == 0)) {
                    continue;
                }

                if (unit->type == obu_sequence_header) {
                    auto parsed = sequence_from(*unit, current.container);
                    if (!parsed) {
                        return std::unexpected(parsed.error());
                    }
                    if (seen_frame_header) {
                        if (!current.sequence || parsed->syntax.identity != current.syntax.identity) {
                            return std::unexpected(rei::error{
                                media::error_code::invalid_data,
                                std::format(
                                    "the sequence header at offset {} follows a frame header and changes the "
                                    "sequence",
                                    unit->offset),
                            });
                        }

                        continue;
                    }

                    pending = std::move(*parsed);
                } else if (unit->type == obu_temporal_delimiter) {
                    if (frame) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format(
                                "the temporal delimiter at offset {} comes before tile {} of the frame at "
                                "offset {}",
                                unit->offset, next_tile, frame_offset),
                        });
                    }

                    skipping = false;
                    seen_frame_header = false;
                } else if (unit->type == obu_redundant_frame_header) {
                    if (!frame && !skipping) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("the redundant frame header at offset {} repeats no frame header",
                                        unit->offset),
                        });
                    }
                } else if (unit->type == obu_frame_header || unit->type == obu_frame) {
                    if (frame) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("the frame header at offset {} comes before tile {} of the frame at "
                                        "offset {}",
                                        unit->offset, next_tile, frame_offset),
                        });
                    }
                    if (!known) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("the frame header at offset {} comes before any sequence header",
                                        unit->offset),
                        });
                    }

                    frames++;
                    if (frames > most_frames) {
                        return std::unexpected(rei::error{
                            media::error_code::limit_exceeded,
                            std::format("the packet holds more than {} frames", most_frames),
                        });
                    }

                    skipping = false;
                    seen_frame_header = true;
                    const auto& sequence = pending ? pending->described : *current.sequence;
                    auto reader = detail::bit_reader{unit->payload};
                    auto parsed = read_frame_header(reader, *unit, sequence, syntax, current.past);
                    if (reader.overran()) {
                        return std::unexpected(rei::error{
                            media::error_code::truncated,
                            std::format("the frame header at offset {} ends after its {} bytes, before its "
                                        "last field",
                                        unit->offset, unit->payload.size()),
                        });
                    }
                    if (!parsed) {
                        return std::unexpected(parsed.error());
                    }
                    if (unit->type == obu_frame && parsed->show_existing) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("the frame OBU at offset {} has show_existing_frame 1", unit->offset),
                        });
                    }

                    if (pending) {
                        const auto starts = parsed->decode.info.frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY &&
                                            parsed->show_frame && !parsed->show_existing &&
                                            unit->temporal_id == 0;
                        if (current.sequence && pending->syntax.identity != current.syntax.identity &&
                            !starts) {
                            return std::unexpected(rei::error{
                                media::error_code::invalid_data,
                                std::format("the sequence header before offset {} changes the sequence, and "
                                            "the frame "
                                            "there is no shown key frame",
                                            unit->offset),
                            });
                        }
                        if (!current.sequence || pending->syntax.identity != current.syntax.identity) {
                            commit(std::move(*pending));
                        }

                        pending.reset();
                    }

                    if (parsed->dropped) {
                        skipping = unit->type == obu_frame_header && !parsed->show_existing;
                        continue;
                    }
                    if (parsed->show_existing) {
                        auto& past = current.past;
                        const auto entry = *past.references[parsed->shown_entry];
                        if (entry.info.frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY) {
                            std::ranges::copy(entry.info.SavedOrderHints, past.order_hints.begin());
                            past.frame_id = entry.frame_id;
                            auto loaded = entry;
                            loaded.showable = false;
                            past.references.fill(loaded);
                            past.waiting = false;
                        }

                        auto shown = current.sequence->frames;
                        shown.width = entry.upscaled_width;
                        shown.height = entry.frame_height;
                        pictures.push_back({
                            .slot = entry.slot,
                            .shown = true,
                            .new_sequence = current.sequence_changed && pictures.empty(),
                            .frame = shown,
                            .decode = std::nullopt,
                        });
                        if (unit->type == obu_frame_header && !reader.trailing(unit->payload.size() * 8)) {
                            return std::unexpected(rei::error{
                                media::error_code::invalid_data,
                                std::format("the frame header at offset {} doesn't end in trailing bits",
                                            unit->offset),
                            });
                        }

                        continue;
                    }

                    frame = std::move(*parsed);
                    frame_offset = unit->offset;
                    frame_slot = prepare(*frame, current.past, unit->offset);
                    next_tile = 0;
                    if (unit->type == obu_frame_header) {
                        if (!reader.trailing(unit->payload.size() * 8)) {
                            return std::unexpected(rei::error{
                                media::error_code::invalid_data,
                                std::format("the frame header at offset {} doesn't end in trailing bits",
                                            unit->offset),
                            });
                        }

                        continue;
                    }
                    if (!reader.zero_padding()) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format(
                                "the frame OBU at offset {} has bits set in the byte alignment after its "
                                "frame header",
                                unit->offset),
                        });
                    }

                    const auto complete = read_tile_group(reader, *unit, *frame, next_tile);
                    if (!complete) {
                        return std::unexpected(complete.error());
                    }
                    if (*complete) {
                        finish(*frame, frame_slot);
                        frame.reset();
                    }
                } else if (unit->type == obu_tile_group) {
                    if (skipping) {
                        continue;
                    }
                    if (!frame) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("the tile group at offset {} follows no frame header", unit->offset),
                        });
                    }

                    auto reader = detail::bit_reader{unit->payload};
                    const auto complete = read_tile_group(reader, *unit, *frame, next_tile);
                    if (!complete) {
                        return std::unexpected(complete.error());
                    }
                    if (*complete) {
                        finish(*frame, frame_slot);
                        frame.reset();
                    }
                } else if (unit->type == obu_tile_list) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format(
                            "the packet has a tile list OBU at offset {}, and rei doesn't decode large "
                            "scale tiles",
                            unit->offset),
                    });
                }
            }

            if (frame) {
                return std::unexpected(rei::error{
                    media::error_code::truncated,
                    std::format("the packet ends before tile {} of the frame at offset {}", next_tile,
                                frame_offset),
                });
            }
            if (pending) {
                if (current.sequence && pending->syntax.identity != current.syntax.identity) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        "the packet's sequence header changes the sequence, and no shown key frame follows "
                        "it",
                    });
                }
                if (!current.sequence) {
                    commit(std::move(*pending));
                }
            }
            if (!pictures.empty()) {
                current.sequence_changed = false;
            }

            return pictures;
        }

        auto framed(std::span<const std::byte> data, std::vector<std::byte>& into)
            -> std::expected<std::size_t, rei::error> {
            auto frames = 0uz;
            for (auto offset = 0uz; offset < data.size();) {
                const auto unit = read_obu(data, offset);
                if (!unit) {
                    return std::unexpected(unit.error());
                }

                offset += unit->length;
                if (unit->type == obu_temporal_delimiter) {
                    continue;
                }
                if (unit->type == obu_frame || unit->type == obu_frame_header) {
                    frames++;
                }

                const auto header = data.subspan(unit->offset, unit->extended ? 2uz : 1uz);
                if ((std::to_integer<std::uint32_t>(header[0]) & 0x02) != 0) {
                    into.append_range(data.subspan(unit->offset, unit->length));
                    continue;
                }

                into.push_back(header[0] | std::byte{0x02});
                into.append_range(header.subspan(1));
                for (auto size = unit->payload.size();; size >>= 7) {
                    const auto low = static_cast<std::byte>(size & 0x7f);
                    if (size < 0x80) {
                        into.push_back(low);
                        break;
                    }

                    into.push_back(low | std::byte{0x80});
                }
                into.append_range(unit->payload);
            }

            return frames;
        }
    } // namespace

    struct av1::decoder::state {
        context current;
    };

    av1::decoder::decoder(std::unique_ptr<decoder::state> state) noexcept : m_state(std::move(state)) {}
    av1::decoder::decoder(decoder&& other) noexcept = default;
    auto av1::decoder::operator=(decoder&& other) noexcept -> decoder& = default;
    av1::decoder::~decoder() = default;

    auto av1::decoder::make(const media::video_stream& stream) -> std::expected<decoder, rei::error> {
        if (!av1::matches(stream)) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the stream is {}, not av1", stream.codec),
            });
        }

        auto made = std::make_unique<decoder::state>(decoder::state{.current = {.container = stream.frames}});
        const auto config = std::span{stream.config};
        if (config.empty()) {
            return decoder{std::move(made)};
        }
        if (config.size() < 4) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the av1C record is {} bytes, less than its 4-byte header", config.size()),
            });
        }

        const auto marker = std::to_integer<std::uint32_t>(config[0]);
        if ((marker & 0x80) == 0) {
            return std::unexpected(
                rei::error{media::error_code::invalid_data, "the av1C record's marker bit is 0"});
        }
        if ((marker & 0x7f) != 1) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the av1C record is version {}, rei reads version 1", marker & 0x7f),
            });
        }

        const auto profile = std::to_integer<std::uint32_t>(config[1]) >> 5;
        const auto monochrome = (std::to_integer<std::uint32_t>(config[2]) & 0x10) != 0;
        if (profile != 0 || monochrome) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format(
                    "the av1C record describes a profile {}{} stream, rei decodes profile 0, which is 4:2:0 "
                    "at 8 or 10 bits",
                    profile, monochrome ? " monochrome" : ""),
            });
        }

        auto& current = made->current;
        for (auto offset = 4uz; offset < config.size();) {
            const auto unit = read_obu(config, offset);
            if (!unit) {
                return std::unexpected(rei::error{
                    unit.error().code(),
                    "in the av1C record, " + unit.error().detail(),
                    unit.error().location(),
                });
            }

            offset += unit->length;
            if (unit->type != obu_sequence_header) {
                continue;
            }

            auto parsed = sequence_from(*unit, stream.frames);
            if (!parsed) {
                return std::unexpected(rei::error{
                    parsed.error().code(),
                    "in the av1C record, " + parsed.error().detail(),
                    parsed.error().location(),
                });
            }
            if (current.sequence && parsed->syntax.identity != current.syntax.identity) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    "the av1C record holds two different sequence headers",
                });
            }

            current.sequence = parsed->described;
            current.syntax = std::move(parsed->syntax);
        }

        return decoder{std::move(made)};
    }

    auto av1::decoder::sequence() const noexcept -> const std::optional<av1::sequence>& {
        return m_state->current.sequence;
    }

    auto av1::decoder::decode(const media::packet& packet)
        -> std::expected<std::vector<av1::picture>, rei::error> {
        auto pictures = decode_packet(m_state->current, packet);
        if (!pictures) {
            m_state->current.past = history{};
        }

        return pictures;
    }

    auto av1::decoder::reset() noexcept -> void {
        m_state->current.past = history{};
    }

    struct av1::encoder::state {
        av1 settings;
        media::video_stream stream;
        std::vector<std::byte> key_start;
        std::uint32_t interval;
        std::uint32_t hints;
        bool presentation_times;
        media::ticks next{};
        std::uint64_t planned{};
        std::optional<std::uint32_t> since_key{};
        std::array<std::uint8_t, STD_VIDEO_AV1_NUM_REF_FRAMES> held{};
    };

    av1::encoder::encoder(std::unique_ptr<encoder::state> state) noexcept : m_state(std::move(state)) {}
    av1::encoder::encoder(encoder&& other) noexcept = default;
    auto av1::encoder::operator=(encoder&& other) noexcept -> encoder& = default;
    av1::encoder::~encoder() = default;

    auto av1::encoder::make(const av1& settings, std::span<const std::byte> sequence_header,
                            media::time_base tick, const std::optional<media::mastering_display>& mastering,
                            std::optional<media::content_light_level> light_level)
        -> std::expected<encoder, rei::error> {
        if (settings.quality > 100) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("av1's quality goes from 0 to 100, and {} was asked", settings.quality),
            });
        }
        if (settings.bitrate == 0U) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "av1's bitrate is at least 1 bit a second, and 0 was asked",
            });
        }
        if (settings.key_interval == 0U) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "av1's key frame interval is at least 1 frame, and 0 was asked",
            });
        }
        if (tick.numerator == 0 || tick.denominator == 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a frame lasts {}/{} s, which is no time", tick.numerator, tick.denominator),
            });
        }
        if (sequence_header.empty()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the encoder's sequence header is empty",
            });
        }

        const auto unit = read_obu(sequence_header, 0);
        if (!unit) {
            return std::unexpected(rei::error{
                unit.error().code(),
                "in the encoder's sequence header, " + unit.error().detail(),
                unit.error().location(),
            });
        }
        if (unit->type != obu_sequence_header) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format(
                    "the encoder's sequence header begins with an OBU of type {}, not a sequence header",
                    unit->type),
            });
        }

        const auto unspecified = media::frame_info{
            .color = {.primaries = media::primaries::unspecified, .transfer = media::transfer::unspecified},
            .matrix = media::matrix::unspecified,
        };
        auto parsed = sequence_from(*unit, unspecified);
        if (!parsed) {
            return std::unexpected(rei::error{
                parsed.error().code(),
                "in the encoder's sequence header, " + parsed.error().detail(),
                parsed.error().location(),
            });
        }

        const auto& sequence = parsed->described;
        const auto& header = sequence.header;
        if (header.flags.enable_order_hint == 0 || header.flags.reduced_still_picture_header != 0 ||
            header.flags.frame_id_numbers_present_flag != 0) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the encoder's sequence header has enable_order_hint {}, "
                            "reduced_still_picture_header {} and frame_id_numbers_present_flag {}, and rei "
                            "plans frames with order hints, full headers and no frame ids",
                            header.flags.enable_order_hint, header.flags.reduced_still_picture_header,
                            header.flags.frame_id_numbers_present_flag),
            });
        }

        auto key_start = std::vector<std::byte>{};
        if (auto kept = framed(sequence_header, key_start); !kept) {
            return std::unexpected(rei::error{
                kept.error().code(),
                "in the encoder's sequence header, " + kept.error().detail(),
                kept.error().location(),
            });
        }
        if (auto checked = detail::check_records(sequence.frames.color.transfer, mastering, light_level);
            !checked) {
            return std::unexpected(checked.error());
        }

        const auto metadata_unit = [&](std::uint32_t type, std::span<const std::byte> fields) -> void {
            detail::append_big_endian(key_start, (obu_metadata << 3) | 0x02, 1);
            detail::append_big_endian(key_start, fields.size() + 2, 1);
            detail::append_big_endian(key_start, type, 1);
            key_start.append_range(fields);
            detail::append_big_endian(key_start, 0x80, 1);
        };
        if (light_level) {
            auto fields = std::vector<std::byte>{};
            detail::append_big_endian(fields, light_level->max_content, 2);
            detail::append_big_endian(fields, light_level->max_frame_average, 2);
            metadata_unit(metadata_light_level, fields);
        }
        if (mastering) {
            auto fields = std::vector<std::byte>{};
            for (const auto& point : {mastering->red, mastering->green, mastering->blue, mastering->white}) {
                detail::append_big_endian(
                    fields, static_cast<std::uint64_t>(std::round(point.x * chromaticity_unit)), 2);
                detail::append_big_endian(
                    fields, static_cast<std::uint64_t>(std::round(point.y * chromaticity_unit)), 2);
            }
            detail::append_big_endian(
                fields, static_cast<std::uint64_t>(std::round(mastering->max_luminance * max_luminance_unit)),
                4);
            detail::append_big_endian(
                fields, static_cast<std::uint64_t>(std::round(mastering->min_luminance * min_luminance_unit)),
                4);
            metadata_unit(metadata_mastering, fields);
        }

        const auto& color = sequence.color;
        const auto level = sequence.level
                               .transform([](StdVideoAV1Level known) -> std::uint32_t {
                                   return static_cast<std::uint32_t>(std::to_underlying(known));
                               })
                               .value_or(31);
        auto config = std::vector<std::byte>{
            std::byte{0x81},
            static_cast<std::byte>((header.seq_profile << 5) | level),
            static_cast<std::byte>((sequence.tier << 7) | ((color.BitDepth > 8 ? 1U : 0U) << 6) |
                                   ((color.BitDepth == 12 ? 1U : 0U) << 5) | (color.flags.mono_chrome << 4) |
                                   (color.subsampling_x << 3) | (color.subsampling_y << 2) |
                                   color.chroma_sample_position),
            std::byte{},
        };
        config.append_range(key_start);

        const auto two_seconds =
            ((2 * std::uint64_t{tick.denominator}) + (tick.numerator / 2)) / tick.numerator;
        const auto interval = settings.key_interval.value_or(
            static_cast<std::uint32_t>(std::clamp<std::uint64_t>(two_seconds, 1, 0xffff'ffff)));

        return encoder{std::make_unique<encoder::state>(encoder::state{
            .settings = settings,
            .stream =
                {
                    .codec = std::string{av1::name()},
                    .config = std::move(config),
                    .frames = sequence.frames,
                    .orientation = media::orientation::upright,
                    .time_base = tick,
                    .rate = media::frame_rate{.numerator = tick.denominator, .denominator = tick.numerator},
                    .duration = std::nullopt,
                    .mastering = mastering,
                    .light_level = light_level,
                },
            .key_start = std::move(key_start),
            .interval = interval,
            .hints = header.order_hint_bits_minus_1 + 1U,
            .presentation_times =
                parsed->syntax.decoder_model_info_present && !parsed->syntax.equal_picture_interval,
        })};
    }

    auto av1::encoder::stream() const noexcept -> const media::video_stream& {
        return m_state->stream;
    }

    auto av1::encoder::interval() const noexcept -> std::uint32_t {
        return m_state->interval;
    }

    auto av1::encoder::q_index(std::uint32_t lowest, std::uint32_t highest) const noexcept
        -> std::optional<std::uint32_t> {
        if (m_state->settings.bitrate) {
            return std::nullopt;
        }

        const auto span = std::max(highest, lowest) - lowest;
        return lowest + span - (((m_state->settings.quality * span) + 50) / 100);
    }

    auto av1::encoder::plan(bool key) -> av1::plan {
        auto& self = *m_state;
        const auto time = self.next++;
        const auto index = self.planned++;
        const auto keyed = key || !self.since_key || *self.since_key >= self.interval;
        const auto slot = static_cast<std::uint8_t>(index % 2);
        const auto hint = static_cast<std::uint8_t>(index % (std::uint64_t{1} << self.hints));
        const auto previous = static_cast<std::uint8_t>(slot ^ 1U);
        const auto& frames = self.stream.frames;

        auto made = av1::plan{
            .time = time,
            .key = keyed,
            .slot = slot,
            .reference = keyed ? std::nullopt : std::optional{previous},
            .info =
                {
                    .frame_type = keyed ? STD_VIDEO_AV1_FRAME_TYPE_KEY : STD_VIDEO_AV1_FRAME_TYPE_INTER,
                    .order_hint = hint,
                    .primary_ref_frame =
                        keyed ? std::uint8_t{STD_VIDEO_AV1_PRIMARY_REF_NONE} : std::uint8_t{0},
                    .refresh_frame_flags = keyed ? std::uint8_t{0xff} : static_cast<std::uint8_t>(1U << slot),
                    .render_width_minus_1 = static_cast<std::uint16_t>(frames.width - 1),
                    .render_height_minus_1 = static_cast<std::uint16_t>(frames.height - 1),
                    .TxMode = STD_VIDEO_AV1_TX_MODE_SELECT,
                },
            .setup =
                {
                    .frame_type = keyed ? STD_VIDEO_AV1_FRAME_TYPE_KEY : STD_VIDEO_AV1_FRAME_TYPE_INTER,
                    .OrderHint = hint,
                },
        };
        made.info.flags.error_resilient_mode = keyed ? 1U : 0U;
        made.info.flags.show_frame = 1;
        made.info.flags.showable_frame = keyed ? 0U : 1U;
        std::ranges::copy(self.held, std::begin(made.info.ref_order_hint));
        std::ranges::fill(made.info.ref_frame_idx,
                          keyed ? std::int8_t{} : static_cast<std::int8_t>(previous));

        for (auto entry = 0uz; entry < self.held.size(); entry++) {
            if (((made.info.refresh_frame_flags >> entry) & 1U) != 0) {
                self.held[entry] = hint;
            }
        }
        self.since_key = keyed ? 1U : *self.since_key + 1;

        return made;
    }

    auto av1::encoder::packet(std::span<const std::byte> coded, const av1::plan& planned) const
        -> std::expected<media::packet, rei::error> {
        auto data = planned.key ? m_state->key_start : std::vector<std::byte>{};
        const auto frames = framed(coded, data);
        if (!frames) {
            return std::unexpected(rei::error{
                frames.error().code(),
                std::format("in the encoded frame at time {}, {}", planned.time, frames.error().detail()),
                frames.error().location(),
            });
        }
        if (*frames == 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the encoded frame at time {} has {} bytes and no frame OBU", planned.time,
                            coded.size()),
            });
        }

        return media::packet{
            .data = std::move(data),
            .time = planned.time,
            .decode_time = std::nullopt,
            .duration = 1,
            .key = planned.key,
        };
    }

    auto av1::encoder::repeat() -> std::expected<media::packet, rei::error> {
        auto& self = *m_state;
        if (self.presentation_times) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                "the encoder's sequence header has a decoder model that times every frame, and rei shows "
                "no frame again with a presentation time",
            });
        }
        if (!self.since_key) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "there is no frame to show again at time {}: none has been given yet, or the last "
                    "was lost and the next must be a key frame",
                    self.next),
            });
        }
        if (*self.since_key == 1) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the frame at time {} is a key frame, which av1 can't show again: give the "
                            "picture again",
                            self.next - 1),
            });
        }

        const auto entry = static_cast<std::uint32_t>((self.planned - 1) % 2);
        *self.since_key += 1;
        return media::packet{
            .data =
                {
                    static_cast<std::byte>((obu_frame_header << 3) | 0x02),
                    std::byte{0x01},
                    static_cast<std::byte>(0x80 | (entry << 4) | 0x08),
                },
            .time = self.next++,
            .decode_time = std::nullopt,
            .duration = 1,
            .key = false,
        };
    }

    auto av1::encoder::reset() noexcept -> void {
        m_state->since_key.reset();
    }

    auto av1::name() noexcept -> std::string_view {
        return "av1";
    }

    auto av1::matches(const media::video_stream& stream) noexcept -> bool {
        return stream.codec == "av1";
    }

    static_assert(media::video_codec<media::av1>);
} // namespace rei::media
