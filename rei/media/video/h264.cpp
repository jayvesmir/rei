#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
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
#include <vector>

#include <vk_video/vulkan_video_codec_h264std_decode.h>

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/detail.hpp"
#include "rei/media/video/h264.hpp"

namespace rei::media {
    namespace {
        constexpr auto nal_slice = std::uint32_t{1};
        constexpr auto nal_idr = std::uint32_t{5};
        constexpr auto nal_sequence = std::uint32_t{7};
        constexpr auto nal_picture_set = std::uint32_t{8};

        constexpr auto slice_p = std::uint32_t{0};
        constexpr auto slice_b = std::uint32_t{1};
        constexpr auto slice_i = std::uint32_t{2};

        constexpr auto header_limit = 4096uz;
        constexpr auto most_frames = 16U;
        constexpr auto most_operations = 66uz;
        constexpr auto widest_in_macroblocks = 1055U;
        constexpr auto largest_in_macroblocks = 139264U;
        constexpr auto largest_order_count = std::int64_t{std::numeric_limits<std::int32_t>::max()};
        constexpr auto smallest_order_count = std::int64_t{std::numeric_limits<std::int32_t>::min()};

        struct level {
            std::uint32_t idc;
            StdVideoH264LevelIdc vulkan;
            std::uint32_t buffered_macroblocks;
        };

        constexpr auto levels = std::to_array<level>({
            {.idc = 9, .vulkan = STD_VIDEO_H264_LEVEL_IDC_1_1, .buffered_macroblocks = 396},
            {.idc = 10, .vulkan = STD_VIDEO_H264_LEVEL_IDC_1_0, .buffered_macroblocks = 396},
            {.idc = 11, .vulkan = STD_VIDEO_H264_LEVEL_IDC_1_1, .buffered_macroblocks = 900},
            {.idc = 12, .vulkan = STD_VIDEO_H264_LEVEL_IDC_1_2, .buffered_macroblocks = 2376},
            {.idc = 13, .vulkan = STD_VIDEO_H264_LEVEL_IDC_1_3, .buffered_macroblocks = 2376},
            {.idc = 20, .vulkan = STD_VIDEO_H264_LEVEL_IDC_2_0, .buffered_macroblocks = 2376},
            {.idc = 21, .vulkan = STD_VIDEO_H264_LEVEL_IDC_2_1, .buffered_macroblocks = 4752},
            {.idc = 22, .vulkan = STD_VIDEO_H264_LEVEL_IDC_2_2, .buffered_macroblocks = 8100},
            {.idc = 30, .vulkan = STD_VIDEO_H264_LEVEL_IDC_3_0, .buffered_macroblocks = 8100},
            {.idc = 31, .vulkan = STD_VIDEO_H264_LEVEL_IDC_3_1, .buffered_macroblocks = 18000},
            {.idc = 32, .vulkan = STD_VIDEO_H264_LEVEL_IDC_3_2, .buffered_macroblocks = 20480},
            {.idc = 40, .vulkan = STD_VIDEO_H264_LEVEL_IDC_4_0, .buffered_macroblocks = 32768},
            {.idc = 41, .vulkan = STD_VIDEO_H264_LEVEL_IDC_4_1, .buffered_macroblocks = 32768},
            {.idc = 42, .vulkan = STD_VIDEO_H264_LEVEL_IDC_4_2, .buffered_macroblocks = 34816},
            {.idc = 50, .vulkan = STD_VIDEO_H264_LEVEL_IDC_5_0, .buffered_macroblocks = 110400},
            {.idc = 51, .vulkan = STD_VIDEO_H264_LEVEL_IDC_5_1, .buffered_macroblocks = 184320},
            {.idc = 52, .vulkan = STD_VIDEO_H264_LEVEL_IDC_5_2, .buffered_macroblocks = 184320},
            {.idc = 60, .vulkan = STD_VIDEO_H264_LEVEL_IDC_6_0, .buffered_macroblocks = 696320},
            {.idc = 61, .vulkan = STD_VIDEO_H264_LEVEL_IDC_6_1, .buffered_macroblocks = 696320},
            {.idc = 62, .vulkan = STD_VIDEO_H264_LEVEL_IDC_6_2, .buffered_macroblocks = 696320},
        });

        constexpr auto default_4x4_intra =
            std::to_array<std::uint8_t>({6, 13, 13, 20, 20, 20, 28, 28, 28, 28, 32, 32, 32, 37, 37, 42});
        constexpr auto default_4x4_inter =
            std::to_array<std::uint8_t>({10, 14, 14, 20, 20, 20, 24, 24, 24, 24, 27, 27, 27, 30, 30, 34});
        constexpr auto default_8x8_intra = std::to_array<std::uint8_t>({
            6,  10, 10, 13, 11, 13, 16, 16, 16, 16, 18, 18, 18, 18, 18, 23, 23, 23, 23, 23, 23, 25,
            25, 25, 25, 25, 25, 25, 27, 27, 27, 27, 27, 27, 27, 27, 29, 29, 29, 29, 29, 29, 29, 31,
            31, 31, 31, 31, 31, 33, 33, 33, 33, 33, 36, 36, 36, 36, 38, 38, 38, 40, 40, 42,
        });
        constexpr auto default_8x8_inter = std::to_array<std::uint8_t>({
            9,  13, 13, 15, 13, 15, 17, 17, 17, 17, 19, 19, 19, 19, 19, 21, 21, 21, 21, 21, 21, 22,
            22, 22, 22, 22, 22, 22, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 27,
            27, 27, 27, 27, 27, 28, 28, 28, 28, 28, 30, 30, 30, 30, 32, 32, 32, 33, 33, 35,
        });

        struct stored_sequence {
            h264::sequence described;
            std::vector<std::byte> bytes;
        };

        struct stored_set {
            std::uint32_t sequence_id;
            std::vector<std::byte> rbsp;
            std::vector<std::byte> bytes;
        };

        struct operation {
            std::uint32_t kind;
            std::uint32_t difference;
            std::uint32_t long_term_number;
            std::uint32_t long_term_index;
            std::uint32_t most_long_term;
        };

        struct slice_header {
            std::size_t offset;
            std::size_t size;
            std::uint32_t nal_type;
            std::uint32_t reference_idc;
            std::uint32_t first_macroblock;
            std::uint32_t type;
            std::uint32_t picture_set_id;
            std::uint32_t frame_num;
            std::uint32_t idr_id;
            std::uint32_t order_lsb;
            std::int32_t order_bottom;
            std::array<std::int32_t, 2> order_deltas;
            bool no_output_of_prior;
            bool long_term;
            bool adaptive;
            std::vector<operation> operations;
        };

        struct entry {
            std::uint8_t slot;
            std::uint32_t frame_num;
            std::int32_t top;
            std::int32_t bottom;
            bool short_term;
            std::optional<std::uint32_t> long_term;
            bool pending;
            media::frame_info frame;
        };

        struct order_state {
            std::int64_t msb;
            std::int64_t lsb;
            std::uint32_t frame_num;
            std::uint32_t reference_frame_num;
            std::int64_t frame_num_offset;
        };

        struct context {
            media::frame_info container;
            std::uint32_t length_size{4};
            std::array<std::optional<stored_sequence>, 32> sequences{};
            std::array<std::optional<stored_set>, 256> sets{};
            std::optional<h264::sequence> active;
            std::vector<std::byte> active_bytes;
            bool changed{};
            std::vector<entry> dpb;
            order_state order{};
            std::optional<std::uint32_t> most_long_term;
            bool waiting_for_idr{true};
        };

        auto is_reference(const entry& frame) noexcept -> bool {
            return frame.short_term || frame.long_term.has_value();
        }

        auto read_scaling_lists(detail::syntax_reader& fields, StdVideoH264ScalingLists& lists,
                                std::size_t coded,
                                const std::optional<StdVideoH264ScalingLists>& sequence_level) -> void {
            for (auto i = 0uz; i < 12; i++) {
                const auto small = i < 6;
                const auto list = small ? std::span<std::uint8_t>{lists.ScalingList4x4[i]}
                                        : std::span<std::uint8_t>{lists.ScalingList8x8[i - 6]};
                const auto intra = small ? i < 3 : (i % 2) == 0;
                const auto defaults =
                    small ? std::span<const std::uint8_t>{intra ? default_4x4_intra : default_4x4_inter}
                          : std::span<const std::uint8_t>{intra ? default_8x8_intra : default_8x8_inter};

                if (i < coded && fields.flag()) {
                    lists.scaling_list_present_mask |= static_cast<std::uint16_t>(1U << i);

                    auto last = 8;
                    auto next = 8;
                    for (auto j = 0uz; j < list.size(); j++) {
                        if (next != 0) {
                            next = (last + fields.signed_golomb("delta_scale", -128, 127) + 256) % 256;
                            if (j == 0 && next == 0) {
                                lists.use_default_scaling_matrix_mask |= static_cast<std::uint16_t>(1U << i);
                                std::ranges::copy(defaults, list.begin());
                                break;
                            }
                        }

                        list[j] = static_cast<std::uint8_t>(next == 0 ? last : next);
                        last = list[j];
                    }
                    continue;
                }

                if ((i == 0 || i == 3 || i == 6 || i == 7) && sequence_level) {
                    const auto source =
                        small ? std::span<const std::uint8_t>{sequence_level->ScalingList4x4[i]}
                              : std::span<const std::uint8_t>{sequence_level->ScalingList8x8[i - 6]};
                    std::ranges::copy(source, list.begin());
                } else if (i == 0 || i == 3 || i == 6 || i == 7) {
                    std::ranges::copy(defaults, list.begin());
                } else {
                    const auto previous = small ? std::span<const std::uint8_t>{lists.ScalingList4x4[i - 1]}
                                                : std::span<const std::uint8_t>{lists.ScalingList8x8[i - 8]};
                    std::ranges::copy(previous, list.begin());
                }
            }
        }

        auto read_hrd(detail::syntax_reader& fields, StdVideoH264HrdParameters& hrd) -> void {
            constexpr auto largest = std::numeric_limits<std::uint32_t>::max() - 1;

            hrd.cpb_cnt_minus1 = static_cast<std::uint8_t>(fields.golomb("cpb_cnt_minus1", 31));
            hrd.bit_rate_scale = static_cast<std::uint8_t>(fields.bits(4));
            hrd.cpb_size_scale = static_cast<std::uint8_t>(fields.bits(4));
            for (auto i = 0uz; i <= hrd.cpb_cnt_minus1; i++) {
                hrd.bit_rate_value_minus1[i] = fields.golomb("bit_rate_value_minus1", largest);
                hrd.cpb_size_value_minus1[i] = fields.golomb("cpb_size_value_minus1", largest);
                hrd.cbr_flag[i] = fields.flag() ? 1 : 0;
            }
            hrd.initial_cpb_removal_delay_length_minus1 = fields.bits(5);
            hrd.cpb_removal_delay_length_minus1 = fields.bits(5);
            hrd.dpb_output_delay_length_minus1 = fields.bits(5);
            hrd.time_offset_length = fields.bits(5);
        }

        auto read_vui(detail::syntax_reader& fields, h264::sequence& sequence) -> void {
            constexpr auto largest = std::numeric_limits<std::uint32_t>::max();
            auto& vui = sequence.vui;
            auto& flags = vui.flags;

            flags.aspect_ratio_info_present_flag = fields.bits(1);
            if (flags.aspect_ratio_info_present_flag != 0) {
                const auto idc = fields.bits(8);
                vui.aspect_ratio_idc = idc <= 16 || idc == 255 ? static_cast<StdVideoH264AspectRatioIdc>(idc)
                                                               : STD_VIDEO_H264_ASPECT_RATIO_IDC_UNSPECIFIED;
                if (idc == 255) {
                    vui.sar_width = static_cast<std::uint16_t>(fields.bits(16));
                    vui.sar_height = static_cast<std::uint16_t>(fields.bits(16));
                }
            }

            flags.overscan_info_present_flag = fields.bits(1);
            if (flags.overscan_info_present_flag != 0) {
                flags.overscan_appropriate_flag = fields.bits(1);
            }

            flags.video_signal_type_present_flag = fields.bits(1);
            vui.video_format = 5;
            vui.colour_primaries = 2;
            vui.transfer_characteristics = 2;
            vui.matrix_coefficients = 2;
            if (flags.video_signal_type_present_flag != 0) {
                vui.video_format = static_cast<std::uint8_t>(std::min(fields.bits(3), 5U));
                flags.video_full_range_flag = fields.bits(1);
                flags.color_description_present_flag = fields.bits(1);
                if (flags.color_description_present_flag != 0) {
                    vui.colour_primaries = static_cast<std::uint8_t>(fields.bits(8));
                    vui.transfer_characteristics = static_cast<std::uint8_t>(fields.bits(8));
                    vui.matrix_coefficients = static_cast<std::uint8_t>(fields.bits(8));
                }
            }

            flags.chroma_loc_info_present_flag = fields.bits(1);
            if (flags.chroma_loc_info_present_flag != 0) {
                vui.chroma_sample_loc_type_top_field =
                    static_cast<std::uint8_t>(fields.golomb("chroma_sample_loc_type_top_field", 5));
                vui.chroma_sample_loc_type_bottom_field =
                    static_cast<std::uint8_t>(fields.golomb("chroma_sample_loc_type_bottom_field", 5));
            }

            flags.timing_info_present_flag = fields.bits(1);
            if (flags.timing_info_present_flag != 0) {
                vui.num_units_in_tick = fields.bits("num_units_in_tick", 32, 1, largest);
                vui.time_scale = fields.bits("time_scale", 32, 1, largest);
                flags.fixed_frame_rate_flag = fields.bits(1);
            }

            flags.nal_hrd_parameters_present_flag = fields.bits(1);
            if (flags.nal_hrd_parameters_present_flag != 0) {
                read_hrd(fields, sequence.hrd);
            }
            flags.vcl_hrd_parameters_present_flag = fields.bits(1);
            if (flags.vcl_hrd_parameters_present_flag != 0) {
                auto vcl = StdVideoH264HrdParameters{};
                read_hrd(fields, flags.nal_hrd_parameters_present_flag != 0 ? vcl : sequence.hrd);
            }
            if (flags.nal_hrd_parameters_present_flag != 0 || flags.vcl_hrd_parameters_present_flag != 0) {
                fields.bits(1);
            }
            fields.bits(1);

            flags.bitstream_restriction_flag = fields.bits(1);
            if (flags.bitstream_restriction_flag != 0) {
                fields.bits(1);
                fields.golomb("max_bytes_per_pic_denom", 16);
                fields.golomb("max_bits_per_mb_denom", 16);
                fields.golomb("log2_max_mv_length_horizontal", 16);
                fields.golomb("log2_max_mv_length_vertical", 16);
                vui.max_num_reorder_frames =
                    static_cast<std::uint8_t>(fields.golomb("max_num_reorder_frames", most_frames));
                vui.max_dec_frame_buffering =
                    static_cast<std::uint8_t>(fields.golomb("max_dec_frame_buffering", most_frames));
            }
        }

        auto read_sequence(std::span<const std::byte> rbsp, std::size_t offset,
                           const media::frame_info& container) -> std::expected<h264::sequence, rei::error> {
            constexpr auto bound = std::numeric_limits<std::int32_t>::max();
            auto fields = detail::syntax_reader{rbsp.subspan(1), std::format("the SPS at offset {}", offset)};
            auto sequence = h264::sequence{};
            auto& header = sequence.header;
            auto& flags = header.flags;

            const auto profile = fields.bits(8);
            flags.constraint_set0_flag = fields.bits(1);
            flags.constraint_set1_flag = fields.bits(1);
            flags.constraint_set2_flag = fields.bits(1);
            flags.constraint_set3_flag = fields.bits(1);
            flags.constraint_set4_flag = fields.bits(1);
            flags.constraint_set5_flag = fields.bits(1);
            fields.bits(2);
            const auto level_idc = fields.bits(8);
            header.seq_parameter_set_id =
                static_cast<std::uint8_t>(fields.golomb("seq_parameter_set_id", 31));

            const auto extended = std::ranges::contains(
                std::to_array<std::uint32_t>({100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135}),
                profile);
            auto chroma_format = 1U;
            auto luma_depth = 0U;
            auto chroma_depth = 0U;
            if (extended) {
                chroma_format = fields.golomb("chroma_format_idc", 3);
                if (chroma_format == 3) {
                    flags.separate_colour_plane_flag = fields.bits(1);
                }
                luma_depth = fields.golomb("bit_depth_luma_minus8", 6);
                chroma_depth = fields.golomb("bit_depth_chroma_minus8", 6);
                flags.qpprime_y_zero_transform_bypass_flag = fields.bits(1);
                flags.seq_scaling_matrix_present_flag = fields.bits(1);
            }
            if (flags.seq_scaling_matrix_present_flag != 0) {
                read_scaling_lists(fields, sequence.scaling, chroma_format != 3 ? 8 : 12, std::nullopt);
            } else {
                for (auto& list : sequence.scaling.ScalingList4x4) {
                    std::ranges::fill(list, std::uint8_t{16});
                }
                for (auto& list : sequence.scaling.ScalingList8x8) {
                    std::ranges::fill(list, std::uint8_t{16});
                }
            }

            header.log2_max_frame_num_minus4 =
                static_cast<std::uint8_t>(fields.golomb("log2_max_frame_num_minus4", 12));
            const auto order_type = fields.golomb("pic_order_cnt_type", 2);
            header.pic_order_cnt_type = static_cast<StdVideoH264PocType>(order_type);
            if (order_type == 0) {
                header.log2_max_pic_order_cnt_lsb_minus4 =
                    static_cast<std::uint8_t>(fields.golomb("log2_max_pic_order_cnt_lsb_minus4", 12));
            } else if (order_type == 1) {
                flags.delta_pic_order_always_zero_flag = fields.bits(1);
                header.offset_for_non_ref_pic = fields.signed_golomb("offset_for_non_ref_pic", -bound, bound);
                header.offset_for_top_to_bottom_field =
                    fields.signed_golomb("offset_for_top_to_bottom_field", -bound, bound);
                header.num_ref_frames_in_pic_order_cnt_cycle =
                    static_cast<std::uint8_t>(fields.golomb("num_ref_frames_in_pic_order_cnt_cycle", 255));
                for (auto i = 0uz; i < header.num_ref_frames_in_pic_order_cnt_cycle; i++) {
                    sequence.offsets_for_ref_frame[i] =
                        fields.signed_golomb("offset_for_ref_frame", -bound, bound);
                }
            }

            header.max_num_ref_frames =
                static_cast<std::uint8_t>(fields.golomb("max_num_ref_frames", most_frames));
            flags.gaps_in_frame_num_value_allowed_flag = fields.bits(1);
            header.pic_width_in_mbs_minus1 = fields.golomb("pic_width_in_mbs_minus1", 65535);
            header.pic_height_in_map_units_minus1 = fields.golomb("pic_height_in_map_units_minus1", 65535);
            flags.frame_mbs_only_flag = fields.bits(1);
            if (flags.frame_mbs_only_flag == 0) {
                flags.mb_adaptive_frame_field_flag = fields.bits(1);
            }
            flags.direct_8x8_inference_flag = fields.bits(1);
            flags.frame_cropping_flag = fields.bits(1);
            if (flags.frame_cropping_flag != 0) {
                const auto widest = (header.pic_width_in_mbs_minus1 + 1) * 8;
                const auto tallest = (header.pic_height_in_map_units_minus1 + 1) * 8;
                header.frame_crop_left_offset = fields.golomb("frame_crop_left_offset", widest - 1);
                header.frame_crop_right_offset =
                    fields.golomb("frame_crop_right_offset", widest - 1 - header.frame_crop_left_offset);
                header.frame_crop_top_offset = fields.golomb("frame_crop_top_offset", tallest - 1);
                header.frame_crop_bottom_offset =
                    fields.golomb("frame_crop_bottom_offset", tallest - 1 - header.frame_crop_top_offset);
            }
            flags.vui_parameters_present_flag = fields.bits(1);
            if (flags.vui_parameters_present_flag != 0) {
                read_vui(fields, sequence);
            }

            const auto where = fields.where();
            if (auto finished = fields.finish_trailing(); !finished) {
                return std::unexpected(finished.error());
            }

            if (!std::ranges::contains(std::to_array<std::uint32_t>({66, 77, 100}), profile)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("{} has profile_idc {}, and rei decodes Constrained Baseline, Main and High "
                                "(66, 77 and 100)",
                                where, profile),
                });
            }
            if (chroma_format != 1 || luma_depth != 0 || chroma_depth != 0) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "{} has chroma_format_idc {} with {}-bit luma and {}-bit chroma, and rei decodes "
                        "4:2:0 at 8 bits",
                        where, chroma_format, luma_depth + 8, chroma_depth + 8),
                });
            }
            if (flags.qpprime_y_zero_transform_bypass_flag != 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format(
                        "{} has qpprime_y_zero_transform_bypass_flag 1, which profile {} doesn't allow",
                        where, profile),
                });
            }
            if (flags.frame_mbs_only_flag == 0) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("{} allows field pictures or MBAFF (frame_mbs_only_flag 0), and rei decodes "
                                "progressive frames only",
                                where),
                });
            }
            if (header.frame_crop_left_offset != 0 || header.frame_crop_top_offset != 0) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("{} crops its frames on the left or the top, and rei shows a frame from its "
                                "picture's top left corner",
                                where),
                });
            }

            const auto found = std::ranges::find(levels, level_idc, &level::idc);
            if (found == levels.end()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("{} has level_idc {}, a value H.264 doesn't define", where, level_idc),
                });
            }

            const auto columns = header.pic_width_in_mbs_minus1 + 1;
            const auto rows = header.pic_height_in_map_units_minus1 + 1;
            if (columns > widest_in_macroblocks || rows > widest_in_macroblocks ||
                columns * rows > largest_in_macroblocks) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("{} has frames of {}x{} macroblocks, more than H.264's largest level allows",
                                where, columns, rows),
                });
            }

            header.profile_idc = static_cast<StdVideoH264ProfileIdc>(profile);
            header.level_idc = found->vulkan;
            header.chroma_format_idc = STD_VIDEO_H264_CHROMA_FORMAT_IDC_420;

            const auto one_b = level_idc == 11 && profile != 100 && flags.constraint_set3_flag != 0;
            const auto level_frames =
                std::min((one_b ? 396U : found->buffered_macroblocks) / (columns * rows), most_frames);
            const auto& vui = sequence.vui;
            const auto restricted =
                flags.vui_parameters_present_flag != 0 && vui.flags.bitstream_restriction_flag != 0;
            if (restricted && (vui.max_dec_frame_buffering < header.max_num_ref_frames ||
                               vui.max_num_reorder_frames > vui.max_dec_frame_buffering)) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("{} has max_num_reorder_frames {}, max_dec_frame_buffering {} and "
                                "max_num_ref_frames {}, which don't fit in each other",
                                where, vui.max_num_reorder_frames, vui.max_dec_frame_buffering,
                                header.max_num_ref_frames),
                });
            }

            sequence.buffered_frames = std::max<std::uint32_t>(
                {restricted ? vui.max_dec_frame_buffering : level_frames, header.max_num_ref_frames, 1U});
            if (restricted) {
                sequence.reordered_frames = vui.max_num_reorder_frames;
            } else if (order_type == 2 || (profile == 100 && flags.constraint_set3_flag != 0)) {
                sequence.reordered_frames = 0;
            } else {
                sequence.reordered_frames = sequence.buffered_frames;
            }

            const auto signalled =
                flags.vui_parameters_present_flag != 0 && vui.flags.video_signal_type_present_flag != 0;
            sequence.frames =
                detail::coded_colour(container,
                                     {
                                         vui.colour_primaries,
                                         vui.transfer_characteristics,
                                         vui.matrix_coefficients,
                                     },
                                     signalled && vui.flags.video_full_range_flag != 0,
                                     static_cast<media::chroma_siting>(vui.chroma_sample_loc_type_top_field));
            sequence.frames.width = (columns * 16) - (header.frame_crop_right_offset * 2);
            sequence.frames.height = (rows * 16) - (header.frame_crop_bottom_offset * 2);
            sequence.frames.format = media::frame_format::nv12;

            return sequence;
        }

        auto read_picture_set(std::span<const std::byte> rbsp, std::size_t offset,
                              const h264::sequence& sequence)
            -> std::expected<h264::picture_set, rei::error> {
            auto fields = detail::syntax_reader{rbsp.subspan(1), std::format("the PPS at offset {}", offset)};
            auto set = h264::picture_set{};
            auto& header = set.header;
            auto& flags = header.flags;

            header.pic_parameter_set_id =
                static_cast<std::uint8_t>(fields.golomb("pic_parameter_set_id", 255));
            header.seq_parameter_set_id =
                static_cast<std::uint8_t>(fields.golomb("seq_parameter_set_id", 31));
            flags.entropy_coding_mode_flag = fields.bits(1);
            flags.bottom_field_pic_order_in_frame_present_flag = fields.bits(1);
            const auto groups = fields.golomb("num_slice_groups_minus1", 7);
            if (groups > 0) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("{} has {} slice groups, and rei decodes pictures of one slice group",
                                fields.where(), groups + 1),
                });
            }
            header.num_ref_idx_l0_default_active_minus1 =
                static_cast<std::uint8_t>(fields.golomb("num_ref_idx_l0_default_active_minus1", 31));
            header.num_ref_idx_l1_default_active_minus1 =
                static_cast<std::uint8_t>(fields.golomb("num_ref_idx_l1_default_active_minus1", 31));
            flags.weighted_pred_flag = fields.bits(1);
            header.weighted_bipred_idc =
                static_cast<StdVideoH264WeightedBipredIdc>(fields.bits("weighted_bipred_idc", 2, 0, 2));
            header.pic_init_qp_minus26 =
                static_cast<std::int8_t>(fields.signed_golomb("pic_init_qp_minus26", -26, 25));
            header.pic_init_qs_minus26 =
                static_cast<std::int8_t>(fields.signed_golomb("pic_init_qs_minus26", -26, 25));
            header.chroma_qp_index_offset =
                static_cast<std::int8_t>(fields.signed_golomb("chroma_qp_index_offset", -12, 12));
            flags.deblocking_filter_control_present_flag = fields.bits(1);
            flags.constrained_intra_pred_flag = fields.bits(1);
            flags.redundant_pic_cnt_present_flag = fields.bits(1);
            header.second_chroma_qp_index_offset = header.chroma_qp_index_offset;
            if (fields.more_data()) {
                flags.transform_8x8_mode_flag = fields.bits(1);
                flags.pic_scaling_matrix_present_flag = fields.bits(1);
                if (flags.pic_scaling_matrix_present_flag != 0) {
                    const auto sequence_level = sequence.header.flags.seq_scaling_matrix_present_flag != 0
                                                    ? std::optional{sequence.scaling}
                                                    : std::nullopt;
                    read_scaling_lists(fields, set.scaling,
                                       6uz + (flags.transform_8x8_mode_flag != 0 ? 2uz : 0uz),
                                       sequence_level);
                }
                header.second_chroma_qp_index_offset =
                    static_cast<std::int8_t>(fields.signed_golomb("second_chroma_qp_index_offset", -12, 12));
            }

            if (auto finished = fields.finish_trailing(); !finished) {
                return std::unexpected(finished.error());
            }

            return set;
        }

        auto read_slice(std::span<const std::byte> rbsp, const detail::nal_unit& unit, std::uint32_t nal_type,
                        std::uint32_t reference_idc, const h264::sequence& sequence,
                        const h264::picture_set& set) -> std::expected<slice_header, rei::error> {
            constexpr auto bound = std::numeric_limits<std::int32_t>::max();
            const auto& header = sequence.header;
            const auto& flags = set.header.flags;
            auto fields =
                detail::syntax_reader{rbsp.subspan(1), std::format("the slice at offset {}", unit.offset)};
            auto slice = slice_header{
                .offset = unit.offset,
                .size = unit.bytes.size(),
                .nal_type = nal_type,
                .reference_idc = reference_idc,
                .first_macroblock = 0,
                .type = 0,
                .picture_set_id = set.header.pic_parameter_set_id,
                .frame_num = 0,
                .idr_id = 0,
                .order_lsb = 0,
                .order_bottom = 0,
                .order_deltas = {},
                .no_output_of_prior = false,
                .long_term = false,
                .adaptive = false,
                .operations = {},
            };

            const auto columns = header.pic_width_in_mbs_minus1 + 1;
            const auto rows = header.pic_height_in_map_units_minus1 + 1;
            slice.first_macroblock = fields.golomb("first_mb_in_slice", (columns * rows) - 1);
            slice.type = fields.golomb("slice_type", 9) % 5;
            fields.golomb("pic_parameter_set_id", 255);
            slice.frame_num = fields.bits(header.log2_max_frame_num_minus4 + 4U);
            if (nal_type == nal_idr) {
                slice.idr_id = fields.golomb("idr_pic_id", 65535);
                if (slice.frame_num != 0 || reference_idc == 0) {
                    fields.fail(rei::error{
                        media::error_code::invalid_data,
                        std::format("{} is an IDR picture with frame_num {} and nal_ref_idc {}",
                                    fields.where(), slice.frame_num, reference_idc),
                    });
                }
            }

            if (header.pic_order_cnt_type == STD_VIDEO_H264_POC_TYPE_0) {
                slice.order_lsb = fields.bits(header.log2_max_pic_order_cnt_lsb_minus4 + 4U);
                if (flags.bottom_field_pic_order_in_frame_present_flag != 0) {
                    slice.order_bottom = fields.signed_golomb("delta_pic_order_cnt_bottom", -bound, bound);
                }
            }
            if (header.pic_order_cnt_type == STD_VIDEO_H264_POC_TYPE_1 &&
                header.flags.delta_pic_order_always_zero_flag == 0) {
                slice.order_deltas[0] = fields.signed_golomb("delta_pic_order_cnt", -bound, bound);
                if (flags.bottom_field_pic_order_in_frame_present_flag != 0) {
                    slice.order_deltas[1] = fields.signed_golomb("delta_pic_order_cnt", -bound, bound);
                }
            }
            if (flags.redundant_pic_cnt_present_flag != 0) {
                fields.golomb("redundant_pic_cnt", 127);
            }
            if (slice.type == slice_b) {
                fields.bits(1);
            }

            auto active = std::array<std::uint32_t, 2>{
                set.header.num_ref_idx_l0_default_active_minus1 + 1U,
                set.header.num_ref_idx_l1_default_active_minus1 + 1U,
            };
            auto lists = 0uz;
            if (slice.type == slice_b) {
                lists = 2;
            } else if (slice.type == slice_p) {
                lists = 1;
            }
            if (lists > 0 && fields.flag()) {
                active[0] = fields.golomb("num_ref_idx_l0_active_minus1", 31) + 1;
                if (lists == 2) {
                    active[1] = fields.golomb("num_ref_idx_l1_active_minus1", 31) + 1;
                }
            }
            for (auto list = 0uz; list < lists; list++) {
                if (active[list] > most_frames) {
                    fields.fail(rei::error{
                        media::error_code::invalid_data,
                        std::format("{} makes reference list {} {} long, more than a frame's 16",
                                    fields.where(), list, active[list]),
                    });
                    active[list] = most_frames;
                }
            }

            const auto most_frame_num = std::uint32_t{1} << (header.log2_max_frame_num_minus4 + 4);
            for (auto list = 0uz; list < lists; list++) {
                if (!fields.flag()) {
                    continue;
                }

                for (auto count = 0U;; count++) {
                    const auto idc = fields.golomb("modification_of_pic_nums_idc", 3);
                    if (idc == 3) {
                        break;
                    }
                    if (count == active[list]) {
                        fields.fail(rei::error{
                            media::error_code::invalid_data,
                            std::format("{} modifies reference list {} more than its {} entries",
                                        fields.where(), list, active[list]),
                        });
                        break;
                    }

                    if (idc == 2) {
                        fields.golomb("long_term_pic_num", most_frames - 1);
                    } else {
                        fields.golomb("abs_diff_pic_num_minus1", most_frame_num - 1);
                    }
                }
            }

            if ((flags.weighted_pred_flag != 0 && slice.type == slice_p) ||
                (set.header.weighted_bipred_idc == STD_VIDEO_H264_WEIGHTED_BIPRED_IDC_EXPLICIT &&
                 slice.type == slice_b)) {
                fields.golomb("luma_log2_weight_denom", 7);
                fields.golomb("chroma_log2_weight_denom", 7);
                for (auto list = 0uz; list < lists; list++) {
                    for (auto i = 0U; i < active[list]; i++) {
                        if (fields.flag()) {
                            fields.signed_golomb("luma_weight", -128, 127);
                            fields.signed_golomb("luma_offset", -128, 127);
                        }
                        if (fields.flag()) {
                            for (auto j = 0uz; j < 4; j++) {
                                fields.signed_golomb(j % 2 == 0 ? "chroma_weight" : "chroma_offset", -128,
                                                     127);
                            }
                        }
                    }
                }
            }

            if (reference_idc != 0 && nal_type == nal_idr) {
                slice.no_output_of_prior = fields.flag();
                slice.long_term = fields.flag();
            } else if (reference_idc != 0) {
                slice.adaptive = fields.flag();
                while (slice.adaptive) {
                    const auto kind = fields.golomb("memory_management_control_operation", 6);
                    if (kind == 0) {
                        break;
                    }
                    if (slice.operations.size() == most_operations) {
                        fields.fail(rei::error{
                            media::error_code::invalid_data,
                            std::format("{} has more than {} memory management operations", fields.where(),
                                        most_operations),
                        });
                        break;
                    }

                    auto& done = slice.operations.emplace_back(operation{
                        .kind = kind,
                        .difference = 0,
                        .long_term_number = 0,
                        .long_term_index = 0,
                        .most_long_term = 0,
                    });
                    if (kind == 1 || kind == 3) {
                        done.difference = fields.golomb("difference_of_pic_nums_minus1", most_frame_num - 1);
                    }
                    if (kind == 2) {
                        done.long_term_number = fields.golomb("long_term_pic_num", most_frames - 1);
                    }
                    if (kind == 3 || kind == 6) {
                        done.long_term_index = fields.golomb("long_term_frame_idx", most_frames - 1);
                    }
                    if (kind == 4) {
                        done.most_long_term = fields.golomb("max_long_term_frame_idx_plus1", most_frames);
                    }
                }
            }

            if (flags.entropy_coding_mode_flag != 0 && slice.type != slice_i) {
                fields.golomb("cabac_init_idc", 2);
            }
            fields.signed_golomb("slice_qp_delta", -26 - set.header.pic_init_qp_minus26,
                                 25 - set.header.pic_init_qp_minus26);
            if (flags.deblocking_filter_control_present_flag != 0 &&
                fields.golomb("disable_deblocking_filter_idc", 2) != 1) {
                fields.signed_golomb("slice_alpha_c0_offset_div2", -6, 6);
                fields.signed_golomb("slice_beta_offset_div2", -6, 6);
            }

            if (auto finished = fields.finish(); !finished) {
                return std::unexpected(finished.error());
            }

            return slice;
        }

        auto order_from(const order_state& previous, const slice_header& slice,
                        const h264::sequence& sequence, std::int64_t offset)
            -> std::expected<std::array<std::int32_t, 2>, rei::error> {
            const auto& header = sequence.header;
            const auto idr = slice.nal_type == nal_idr;
            if (offset > largest_order_count) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format(
                        "the frame numbers at offset {} have wrapped past {}, too far to count pictures",
                        slice.offset, largest_order_count),
                });
            }

            auto top = std::int64_t{};
            auto bottom = std::int64_t{};
            if (header.pic_order_cnt_type == STD_VIDEO_H264_POC_TYPE_0) {
                const auto most_lsb = std::int64_t{1} << (header.log2_max_pic_order_cnt_lsb_minus4 + 4);
                const auto earlier_msb = idr ? 0 : previous.msb;
                const auto earlier_lsb = idr ? 0 : previous.lsb;
                const auto lsb = std::int64_t{slice.order_lsb};
                auto msb = earlier_msb;
                if (lsb < earlier_lsb && earlier_lsb - lsb >= most_lsb / 2) {
                    msb = earlier_msb + most_lsb;
                } else if (lsb > earlier_lsb && lsb - earlier_lsb > most_lsb / 2) {
                    msb = earlier_msb - most_lsb;
                }

                top = msb + lsb;
                bottom = top + slice.order_bottom;
            } else if (header.pic_order_cnt_type == STD_VIDEO_H264_POC_TYPE_1) {
                const auto cycle = std::int64_t{header.num_ref_frames_in_pic_order_cnt_cycle};
                auto absolute = cycle != 0 ? offset + slice.frame_num : 0;
                if (slice.reference_idc == 0 && absolute > 0) {
                    absolute--;
                }

                auto expected = std::int64_t{};
                if (absolute > 0) {
                    const auto offsets =
                        std::span{sequence.offsets_for_ref_frame}.first(static_cast<std::size_t>(cycle));
                    const auto per_cycle = std::accumulate(offsets.begin(), offsets.end(), std::int64_t{});
                    const auto cycles = (absolute - 1) / cycle;
                    const auto in_cycle = static_cast<std::size_t>((absolute - 1) % cycle);
                    if (per_cycle != 0 && cycles > (std::int64_t{1} << 62) / std::abs(per_cycle)) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format(
                                "the picture at offset {} has a picture order count beyond what H.264 "
                                "allows",
                                slice.offset),
                        });
                    }

                    const auto partial = offsets.first(in_cycle + 1);
                    expected = (cycles * per_cycle) +
                               std::accumulate(partial.begin(), partial.end(), std::int64_t{});
                }
                if (slice.reference_idc == 0) {
                    expected += header.offset_for_non_ref_pic;
                }

                top = expected + slice.order_deltas[0];
                bottom = top + header.offset_for_top_to_bottom_field + slice.order_deltas[1];
            } else {
                top = idr ? 0 : (2 * (offset + slice.frame_num)) - (slice.reference_idc == 0 ? 1 : 0);
                bottom = top;
            }

            for (const auto value : {top, bottom}) {
                if (value < smallest_order_count || value > largest_order_count) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format(
                            "the picture at offset {} has a picture order count of {}, beyond the 32 bits "
                            "H.264 allows",
                            slice.offset, value),
                    });
                }
            }

            return std::array{static_cast<std::int32_t>(top), static_cast<std::int32_t>(bottom)};
        }

        auto bump(context& current, std::vector<h264::picture>& pictures) -> bool {
            const auto next =
                std::ranges::min_element(current.dpb, [](const entry& left, const entry& right) -> bool {
                    if (left.pending != right.pending) {
                        return left.pending;
                    }

                    return std::min(left.top, left.bottom) < std::min(right.top, right.bottom);
                });
            if (next == current.dpb.end() || !next->pending) {
                return false;
            }

            pictures.push_back({
                .slot = next->slot,
                .shown = true,
                .new_sequence = false,
                .frame = next->frame,
                .decode = std::nullopt,
            });
            next->pending = false;
            if (!is_reference(*next)) {
                current.dpb.erase(next);
            }

            return true;
        }

        auto mark(context& current, entry& decoded, const slice_header& slice, const h264::sequence& sequence)
            -> std::expected<void, rei::error> {
            const auto most_frame_num = std::int64_t{1} << (sequence.header.log2_max_frame_num_minus4 + 4);
            const auto most_references = std::max<std::size_t>(sequence.header.max_num_ref_frames, 1);
            const auto wrapped = [&](const entry& frame) -> std::int64_t {
                return frame.frame_num > slice.frame_num ? std::int64_t{frame.frame_num} - most_frame_num
                                                         : std::int64_t{frame.frame_num};
            };
            const auto references = [&] -> std::size_t {
                return static_cast<std::size_t>(std::ranges::count_if(current.dpb, is_reference));
            };

            if (slice.nal_type == nal_idr) {
                decoded.long_term = slice.long_term ? std::optional{0U} : std::nullopt;
                decoded.short_term = !slice.long_term;
                current.most_long_term = slice.long_term ? std::optional{0U} : std::nullopt;
                return {};
            }

            if (!slice.adaptive && references() == most_references) {
                auto oldest = current.dpb.end();
                for (auto frame = current.dpb.begin(); frame != current.dpb.end(); frame++) {
                    if (frame->short_term &&
                        (oldest == current.dpb.end() || wrapped(*frame) < wrapped(*oldest))) {
                        oldest = frame;
                    }
                }
                if (oldest == current.dpb.end()) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the picture at offset {} finds every reference frame long-term, and the "
                                    "sliding window needs a short-term one",
                                    slice.offset),
                    });
                }

                oldest->short_term = false;
            }

            decoded.short_term = true;
            for (const auto& done : slice.operations) {
                const auto number = std::int64_t{slice.frame_num} - (std::int64_t{done.difference} + 1);
                const auto target = std::ranges::find_if(current.dpb, [&](const entry& frame) -> bool {
                    return frame.short_term && wrapped(frame) == number;
                });
                if ((done.kind == 1 || done.kind == 3) && target == current.dpb.end()) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format(
                            "the picture at offset {} marks picture number {}, which is no short-term "
                            "reference",
                            slice.offset, number),
                    });
                }
                if ((done.kind == 3 || done.kind == 6) &&
                    (!current.most_long_term || done.long_term_index > *current.most_long_term)) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format(
                            "the picture at offset {} assigns long-term frame index {}, beyond the largest "
                            "allowed",
                            slice.offset, done.long_term_index),
                    });
                }

                if (done.kind == 1) {
                    target->short_term = false;
                } else if (done.kind == 2) {
                    const auto unmarked = std::ranges::find(current.dpb, std::optional{done.long_term_number},
                                                            &entry::long_term);
                    if (unmarked == current.dpb.end()) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format(
                                "the picture at offset {} unmarks long-term picture {}, which no frame is",
                                slice.offset, done.long_term_number),
                        });
                    }

                    unmarked->long_term.reset();
                } else if (done.kind == 3 || done.kind == 6) {
                    for (auto& frame : current.dpb) {
                        if (frame.long_term == done.long_term_index) {
                            frame.long_term.reset();
                        }
                    }
                    if (done.kind == 3) {
                        target->short_term = false;
                        target->long_term = done.long_term_index;
                    } else {
                        decoded.short_term = false;
                        decoded.long_term = done.long_term_index;
                    }
                } else if (done.kind == 4) {
                    current.most_long_term =
                        done.most_long_term == 0 ? std::nullopt : std::optional{done.most_long_term - 1};
                    for (auto& frame : current.dpb) {
                        if (frame.long_term &&
                            (!current.most_long_term || *frame.long_term > *current.most_long_term)) {
                            frame.long_term.reset();
                        }
                    }
                } else if (done.kind == 5) {
                    for (auto& frame : current.dpb) {
                        frame.short_term = false;
                        frame.long_term.reset();
                    }
                    current.most_long_term.reset();
                }
            }

            if (references() + 1 > most_references) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the picture at offset {} leaves {} reference frames, more than "
                                "max_num_ref_frames {}",
                                slice.offset, references() + 1, sequence.header.max_num_ref_frames),
                });
            }

            return {};
        }

        auto activate(context& current, std::uint32_t sequence_id, std::size_t offset)
            -> std::expected<void, rei::error> {
            const auto& stored = *current.sequences[sequence_id];
            auto active = stored.described;
            for (const auto& set : current.sets) {
                if (!set || set->sequence_id != sequence_id) {
                    continue;
                }

                auto parsed = read_picture_set(set->rbsp, offset, active);
                if (!parsed) {
                    return std::unexpected(parsed.error());
                }

                active.picture_sets.push_back(*std::move(parsed));
            }

            current.active = std::move(active);
            current.active_bytes = stored.bytes;
            current.changed = true;
            return {};
        }

        auto store_set(context& current, std::span<const std::byte> rbsp, const detail::nal_unit& unit)
            -> std::expected<void, rei::error> {
            auto fields =
                detail::syntax_reader{rbsp.subspan(1), std::format("the PPS at offset {}", unit.offset)};
            const auto set_id = fields.golomb("pic_parameter_set_id", 255);
            const auto sequence_id = fields.golomb("seq_parameter_set_id", 31);
            if (auto finished = fields.finish(); !finished) {
                return std::unexpected(finished.error());
            }

            auto& stored = current.sets[set_id];
            if (stored && std::ranges::equal(stored->bytes, unit.bytes)) {
                return {};
            }
            if (!current.sequences[sequence_id]) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the PPS at offset {} refers to SPS {}, which the stream hasn't sent",
                                unit.offset, sequence_id),
                });
            }

            auto parsed = read_picture_set(rbsp, unit.offset, current.sequences[sequence_id]->described);
            if (!parsed) {
                return std::unexpected(parsed.error());
            }

            stored = stored_set{
                .sequence_id = sequence_id,
                .rbsp = rbsp | std::ranges::to<std::vector>(),
                .bytes = unit.bytes | std::ranges::to<std::vector>(),
            };
            if (current.active && current.active->header.seq_parameter_set_id == sequence_id) {
                const auto by_id = [](const h264::picture_set& set) -> std::uint32_t {
                    return set.header.pic_parameter_set_id;
                };
                auto& sets = current.active->picture_sets;
                const auto place = std::ranges::lower_bound(sets, set_id, {}, by_id);
                if (place != sets.end() && by_id(*place) == set_id) {
                    *place = *std::move(parsed);
                } else {
                    sets.insert(place, *std::move(parsed));
                }
                current.changed = true;
            }

            return {};
        }

        auto store_sequence(context& current, std::span<const std::byte> rbsp, const detail::nal_unit& unit)
            -> std::expected<std::uint32_t, rei::error> {
            auto parsed = read_sequence(rbsp, unit.offset, current.container);
            if (!parsed) {
                return std::unexpected(parsed.error());
            }

            const auto sequence_id = std::uint32_t{parsed->header.seq_parameter_set_id};
            auto& stored = current.sequences[sequence_id];
            if (!stored || !std::ranges::equal(stored->bytes, unit.bytes)) {
                stored = stored_sequence{
                    .described = *std::move(parsed),
                    .bytes = unit.bytes | std::ranges::to<std::vector>(),
                };
            }

            return sequence_id;
        }

        auto same_picture(const slice_header& first, const slice_header& other) noexcept -> bool {
            const auto marking = [](const slice_header& slice) -> auto {
                return std::tuple{
                    slice.no_output_of_prior,
                    slice.long_term,
                    slice.adaptive,
                    slice.operations | std::views::transform([](const operation& done) -> auto {
                        return std::tuple{done.kind, done.difference, done.long_term_number,
                                          done.long_term_index, done.most_long_term};
                    }) | std::ranges::to<std::vector>(),
                };
            };

            return first.nal_type == other.nal_type &&
                   (first.reference_idc == 0) == (other.reference_idc == 0) &&
                   first.picture_set_id == other.picture_set_id && first.frame_num == other.frame_num &&
                   first.idr_id == other.idr_id && first.order_lsb == other.order_lsb &&
                   first.order_bottom == other.order_bottom && first.order_deltas == other.order_deltas &&
                   (first.reference_idc == 0 || marking(first) == marking(other));
        }

        auto read_slices(context& current, std::span<const detail::nal_unit> units)
            -> std::expected<std::vector<slice_header>, rei::error> {
            auto slices = std::vector<slice_header>{};
            auto skipped = false;
            for (const auto& unit : units) {
                const auto header = std::to_integer<std::uint32_t>(unit.bytes[0]);
                const auto type = header & 0x1f;
                if ((header & 0x80) != 0) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the NAL unit at offset {} has forbidden_zero_bit set", unit.offset),
                    });
                }

                if (type == nal_sequence || type == nal_picture_set) {
                    if (!slices.empty() || skipped) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("the parameter set at offset {} follows the picture's slices",
                                        unit.offset),
                        });
                    }

                    const auto rbsp = detail::unescaped(unit.bytes, unit.bytes.size());
                    auto stored =
                        type == nal_sequence
                            ? store_sequence(current, rbsp, unit).transform([](std::uint32_t) -> void {})
                            : store_set(current, rbsp, unit);
                    if (!stored) {
                        return std::unexpected(stored.error());
                    }
                    continue;
                }
                if (type >= 2 && type <= 4) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format(
                            "the NAL unit at offset {} is a data partition (Extended profile), which rei "
                            "doesn't decode",
                            unit.offset),
                    });
                }
                if (type != nal_slice && type != nal_idr) {
                    continue;
                }
                if (current.waiting_for_idr && type != nal_idr) {
                    skipped = true;
                    continue;
                }

                const auto rbsp = detail::unescaped(unit.bytes, header_limit);
                auto fields = detail::syntax_reader{std::span{rbsp}.subspan(1),
                                                    std::format("the slice at offset {}", unit.offset)};
                fields.golomb("first_mb_in_slice", std::numeric_limits<std::uint32_t>::max() - 1);
                const auto slice_type = fields.golomb("slice_type", 9) % 5;
                const auto set_id = fields.golomb("pic_parameter_set_id", 255);
                if (auto finished = fields.finish(); !finished) {
                    return std::unexpected(finished.error());
                }
                if (slice_type > slice_i) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format(
                            "the slice at offset {} is an SP or SI slice (Extended profile), which rei "
                            "doesn't decode",
                            unit.offset),
                    });
                }

                const auto& set = current.sets[set_id];
                if (!set) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the slice at offset {} refers to PPS {}, which the stream hasn't sent",
                                    unit.offset, set_id),
                    });
                }

                const auto in_force = [&] -> bool {
                    return current.active &&
                           current.active->header.seq_parameter_set_id == set->sequence_id &&
                           current.active_bytes == current.sequences[set->sequence_id]->bytes;
                };
                if (type == nal_idr && slices.empty() && !in_force()) {
                    if (auto activated = activate(current, set->sequence_id, unit.offset); !activated) {
                        return std::unexpected(activated.error());
                    }
                }
                if (!in_force()) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format(
                            "the slice at offset {} uses SPS {}, which no IDR picture has put in force",
                            unit.offset, set->sequence_id),
                    });
                }

                const auto& sequence = *current.active;
                const auto found =
                    std::ranges::find_if(sequence.picture_sets, [&](const h264::picture_set& each) -> bool {
                        return each.header.pic_parameter_set_id == set_id;
                    });
                if (found == sequence.picture_sets.end()) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format(
                            "the slice at offset {} refers to PPS {}, which isn't for the SPS in force",
                            unit.offset, set_id),
                    });
                }

                auto slice = read_slice(rbsp, unit, type, (header >> 5) & 0x03, sequence, *found);
                if (!slice) {
                    return std::unexpected(slice.error());
                }
                if (!slices.empty() && !same_picture(slices.front(), *slice)) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the slice at offset {} starts another picture, and a packet holds one",
                                    unit.offset),
                    });
                }
                if (slices.empty() ? slice->first_macroblock != 0
                                   : slice->first_macroblock <= slices.back().first_macroblock) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format(
                            "the slice at offset {} starts at macroblock {}, and rei decodes a picture's "
                            "slices in order from its first macroblock",
                            unit.offset, slice->first_macroblock),
                    });
                }

                slices.push_back(*std::move(slice));
            }

            return slices;
        }

        auto describe(const std::vector<slice_header>& slices, const context& current,
                      const std::array<std::int32_t, 2>& counts, std::uint8_t slot) -> h264::decode {
            const auto& first = slices.front();
            const auto idr = first.nal_type == nal_idr;
            const auto has = [&](std::uint32_t type) -> bool {
                return std::ranges::contains(slices, type, &slice_header::type);
            };

            auto decode = h264::decode{
                .info =
                    {
                        .flags =
                            {
                                .field_pic_flag = 0,
                                .is_intra = !has(slice_p) && !has(slice_b) ? 1U : 0U,
                                .IdrPicFlag = idr ? 1U : 0U,
                                .bottom_field_flag = 0,
                                .is_reference = first.reference_idc != 0 ? 1U : 0U,
                                .complementary_field_pair = 0,
                            },
                        .seq_parameter_set_id = current.active->header.seq_parameter_set_id,
                        .pic_parameter_set_id = static_cast<std::uint8_t>(first.picture_set_id),
                        .reserved1 = 0,
                        .reserved2 = 0,
                        .frame_num = static_cast<std::uint16_t>(first.frame_num),
                        .idr_pic_id = static_cast<std::uint16_t>(first.idr_id),
                        .PicOrderCnt = {counts[0], counts[1]},
                    },
                .type = STD_VIDEO_H264_PICTURE_TYPE_I,
                .setup =
                    {
                        .flags = {},
                        .FrameNum = static_cast<std::uint16_t>(first.frame_num),
                        .reserved = 0,
                        .PicOrderCnt = {counts[0], counts[1]},
                    },
                .references = {},
                .slices = slices | std::views::transform([](const slice_header& slice) -> h264::slice {
                              return {
                                  .offset = static_cast<std::uint32_t>(slice.offset),
                                  .size = static_cast<std::uint32_t>(slice.size),
                              };
                          }) |
                          std::ranges::to<std::vector>(),
            };
            if (idr) {
                decode.type = STD_VIDEO_H264_PICTURE_TYPE_IDR;
            } else if (has(slice_b)) {
                decode.type = STD_VIDEO_H264_PICTURE_TYPE_B;
            } else if (has(slice_p)) {
                decode.type = STD_VIDEO_H264_PICTURE_TYPE_P;
            }

            for (const auto& frame : current.dpb) {
                if (!is_reference(frame) || frame.slot == slot) {
                    continue;
                }

                decode.references.push_back({
                    .slot = frame.slot,
                    .info =
                        {
                            .flags =
                                {
                                    .top_field_flag = 0,
                                    .bottom_field_flag = 0,
                                    .used_for_long_term_reference = frame.long_term ? 1U : 0U,
                                    .is_non_existing = 0,
                                },
                            .FrameNum = static_cast<std::uint16_t>(frame.long_term.value_or(frame.frame_num)),
                            .reserved = 0,
                            .PicOrderCnt = {frame.top, frame.bottom},
                        },
                });
            }

            return decode;
        }

        auto decode_packet(context& current, const media::packet& packet)
            -> std::expected<std::vector<h264::picture>, rei::error> {
            const auto data = std::span{packet.data};
            if (data.size() > std::numeric_limits<std::uint32_t>::max()) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the packet is {} bytes, more than the 2^32 - 1 H.264 decoding takes",
                                data.size()),
                });
            }

            const auto units = detail::nal_units(data, current.length_size);
            if (!units) {
                return std::unexpected(units.error());
            }

            const auto slices = read_slices(current, *units);
            if (!slices) {
                return std::unexpected(slices.error());
            }

            auto pictures = std::vector<h264::picture>{};
            if (slices->empty()) {
                return pictures;
            }

            const auto& first = slices->front();
            const auto& sequence = *current.active;
            const auto idr = first.nal_type == nal_idr;
            const auto gaps = sequence.header.flags.gaps_in_frame_num_value_allowed_flag != 0;
            const auto most_frame_num = std::uint32_t{1} << (sequence.header.log2_max_frame_num_minus4 + 4);
            const auto previous = current.order.reference_frame_num;
            if (!idr && first.frame_num != previous && first.frame_num != (previous + 1) % most_frame_num) {
                return std::unexpected(rei::error{
                    gaps ? media::error_code::not_supported : media::error_code::invalid_data,
                    std::format("the picture at offset {} has frame_num {} after {}, a gap {}", first.offset,
                                first.frame_num, previous,
                                gaps ? "the stream allows and rei doesn't fill" : "the stream doesn't allow"),
                });
            }
            if (!idr && first.reference_idc != 0 && first.frame_num == previous) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the reference picture at offset {} repeats frame_num {}", first.offset,
                                first.frame_num),
                });
            }

            auto offset = std::int64_t{};
            if (!idr) {
                const auto wrapped = current.order.frame_num > first.frame_num;
                offset = current.order.frame_num_offset + (wrapped ? std::int64_t{most_frame_num} : 0);
            }
            const auto counts = order_from(current.order, first, sequence, offset);
            if (!counts) {
                return std::unexpected(counts.error());
            }

            if (idr) {
                while (!first.no_output_of_prior && bump(current, pictures)) {
                }
                current.dpb.clear();
            }

            auto slot = std::uint8_t{};
            while (std::ranges::contains(current.dpb, slot, &entry::slot)) {
                slot++;
            }

            pictures.push_back({
                .slot = slot,
                .shown = false,
                .new_sequence = false,
                .frame = sequence.frames,
                .decode = describe(*slices, current, *counts, slot),
            });

            const auto reset = std::ranges::contains(first.operations, 5U, &operation::kind);
            auto decoded = entry{
                .slot = slot,
                .frame_num = reset ? 0 : first.frame_num,
                .top = (*counts)[0],
                .bottom = (*counts)[1],
                .short_term = false,
                .long_term = std::nullopt,
                .pending = true,
                .frame = sequence.frames,
            };
            if (first.reference_idc != 0) {
                if (auto marked = mark(current, decoded, first, sequence); !marked) {
                    return std::unexpected(marked.error());
                }
            }
            if (reset) {
                const auto shift = std::min(decoded.top, decoded.bottom);
                decoded.top -= shift;
                decoded.bottom -= shift;
            }

            current.order.frame_num = reset ? 0 : first.frame_num;
            current.order.frame_num_offset = reset ? 0 : offset;
            if (first.reference_idc != 0) {
                current.order.reference_frame_num = reset ? 0 : first.frame_num;
                current.order.msb = reset ? 0 : std::int64_t{(*counts)[0]} - first.order_lsb;
                current.order.lsb = reset ? decoded.top : first.order_lsb;
            }

            std::erase_if(current.dpb,
                          [](const entry& frame) -> bool { return !frame.pending && !is_reference(frame); });
            if (reset) {
                while (bump(current, pictures)) {
                }
                current.dpb.clear();
            }

            auto stored = true;
            while (current.dpb.size() >= sequence.buffered_frames) {
                const auto lowest = std::ranges::all_of(current.dpb, [&](const entry& frame) -> bool {
                    return !frame.pending ||
                           std::min(decoded.top, decoded.bottom) < std::min(frame.top, frame.bottom);
                });
                if (!is_reference(decoded) && lowest) {
                    pictures.push_back({
                        .slot = decoded.slot,
                        .shown = true,
                        .new_sequence = false,
                        .frame = decoded.frame,
                        .decode = std::nullopt,
                    });
                    stored = false;
                    break;
                }
                if (!bump(current, pictures)) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the picture at offset {} finds the DPB of {} frames full of references",
                                    first.offset, sequence.buffered_frames),
                    });
                }
            }
            if (stored) {
                current.dpb.push_back(decoded);
            }

            while (std::cmp_greater(std::ranges::count_if(current.dpb, &entry::pending),
                                    sequence.reordered_frames) &&
                   bump(current, pictures)) {
            }

            current.waiting_for_idr = false;
            pictures.front().new_sequence = std::exchange(current.changed, false);
            return pictures;
        }
    } // namespace

    struct h264::decoder::state {
        context current;
    };

    h264::decoder::decoder(std::unique_ptr<decoder::state> state) noexcept : m_state(std::move(state)) {}
    h264::decoder::decoder(decoder&& other) noexcept = default;
    auto h264::decoder::operator=(decoder&& other) noexcept -> decoder& = default;
    h264::decoder::~decoder() = default;

    auto h264::decoder::make(const media::video_stream& stream) -> std::expected<decoder, rei::error> {
        if (!h264::matches(stream)) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the stream is {}, not h264", stream.codec),
            });
        }

        const auto record = detail::read_avc_record(stream.config);
        if (!record) {
            return std::unexpected(record.error());
        }
        if (stream.config[0] != std::byte{1}) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the avcC record is version {}, rei reads version 1",
                            std::to_integer<std::uint32_t>(stream.config[0])),
            });
        }
        if (record->length_size == 3) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the avcC record gives NAL units 3-byte lengths, which ISO/IEC 14496-15 doesn't allow",
            });
        }

        auto made = std::make_unique<decoder::state>();
        auto& current = made->current;
        current.container = stream.frames;
        current.length_size = record->length_size;

        const auto in_record = [](const rei::error& error) -> rei::error {
            return rei::error{error.code(), "in the avcC record, " + error.detail(), error.location()};
        };
        const auto checked =
            [&](std::span<const std::byte> bytes,
                std::uint32_t type) -> std::expected<std::span<const std::byte>, rei::error> {
            if (bytes.empty() || (std::to_integer<std::uint32_t>(bytes[0]) & 0x1f) != type) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the avcC record holds a parameter set of {} bytes that isn't an {}",
                                bytes.size(), type == nal_sequence ? "SPS" : "PPS"),
                });
            }

            return bytes;
        };

        auto first = std::optional<std::uint32_t>{};
        for (const auto bytes : record->sequences) {
            auto stored =
                checked(bytes, nal_sequence)
                    .and_then(
                        [&](std::span<const std::byte> set) -> std::expected<std::uint32_t, rei::error> {
                            return store_sequence(current, detail::unescaped(set, set.size()),
                                                  {.offset = 0, .bytes = set});
                        });
            if (!stored) {
                return std::unexpected(in_record(stored.error()));
            }

            first = first.value_or(*stored);
        }
        for (const auto bytes : record->pictures) {
            auto stored =
                checked(bytes, nal_picture_set)
                    .and_then([&](std::span<const std::byte> set) -> std::expected<void, rei::error> {
                        return store_set(current, detail::unescaped(set, set.size()),
                                         {.offset = 0, .bytes = set});
                    });
            if (!stored) {
                return std::unexpected(in_record(stored.error()));
            }
        }

        if (first) {
            if (auto activated = activate(current, *first, 0); !activated) {
                return std::unexpected(in_record(activated.error()));
            }
            current.changed = false;
        }

        return decoder{std::move(made)};
    }

    auto h264::decoder::sequence() const noexcept -> const std::optional<h264::sequence>& {
        return m_state->current.active;
    }

    auto h264::decoder::decode(const media::packet& packet)
        -> std::expected<std::vector<h264::picture>, rei::error> {
        auto pictures = decode_packet(m_state->current, packet);
        if (!pictures) {
            reset();
        }

        return pictures;
    }

    auto h264::decoder::flush() -> std::vector<h264::picture> {
        auto pictures = std::vector<h264::picture>{};
        while (bump(m_state->current, pictures)) {
        }

        reset();
        return pictures;
    }

    auto h264::decoder::reset() noexcept -> void {
        auto& current = m_state->current;
        current.dpb.clear();
        current.order = {};
        current.most_long_term.reset();
        current.waiting_for_idr = true;
    }

    struct h264::encoder::state {
        struct held {
            media::ticks time;
            std::uint32_t since;
        };

        h264 settings;
        media::video_stream stream;
        std::uint32_t interval;
        std::uint8_t sequence_id;
        std::uint8_t picture_set_id;
        std::uint32_t frame_nums;
        media::ticks shift;
        media::ticks next{};
        std::optional<std::uint32_t> since_key{};
        std::uint32_t references{};
        std::uint16_t idrs{};
        std::vector<held> waiting{};

        [[nodiscard]] auto planned(StdVideoH264PictureType type, const held& picture, std::uint8_t slot,
                                   std::optional<std::uint8_t> before,
                                   std::optional<std::uint8_t> after) const -> h264::plan {
            const auto keyed = type == STD_VIDEO_H264_PICTURE_TYPE_IDR;
            const auto bidirectional = type == STD_VIDEO_H264_PICTURE_TYPE_B;
            const auto frame_num = keyed ? 0U : references % frame_nums;
            const auto order = static_cast<std::int32_t>(2 * picture.since);
            auto slice_type = STD_VIDEO_H264_SLICE_TYPE_P;
            if (keyed) {
                slice_type = STD_VIDEO_H264_SLICE_TYPE_I;
            } else if (bidirectional) {
                slice_type = STD_VIDEO_H264_SLICE_TYPE_B;
            }

            auto made = h264::plan{
                .time = picture.time,
                .key = keyed,
                .slot = slot,
                .reference = before,
                .info =
                    {
                        .flags = {.IdrPicFlag = keyed ? 1U : 0U, .is_reference = bidirectional ? 0U : 1U},
                        .seq_parameter_set_id = sequence_id,
                        .pic_parameter_set_id = picture_set_id,
                        .idr_pic_id = keyed ? idrs : std::uint16_t{},
                        .primary_pic_type = type,
                        .frame_num = frame_num,
                        .PicOrderCnt = order,
                    },
                .slice =
                    {
                        .flags = {.direct_spatial_mv_pred_flag = bidirectional ? 1U : 0U},
                        .slice_type = slice_type,
                        .cabac_init_idc = STD_VIDEO_H264_CABAC_INIT_IDC_0,
                        .disable_deblocking_filter_idc =
                            STD_VIDEO_H264_DISABLE_DEBLOCKING_FILTER_IDC_DISABLED,
                    },
                .setup =
                    {
                        .primary_pic_type = type,
                        .FrameNum = frame_num,
                        .PicOrderCnt = order,
                    },
            };
            std::ranges::fill(made.lists.RefPicList0, std::uint8_t{STD_VIDEO_H264_NO_REFERENCE_PICTURE});
            std::ranges::fill(made.lists.RefPicList1, std::uint8_t{STD_VIDEO_H264_NO_REFERENCE_PICTURE});
            if (before) {
                made.lists.RefPicList0[0] = *before;
            }
            if (after) {
                made.lists.RefPicList1[0] = *after;
            }

            return made;
        }

        auto group() -> std::vector<h264::plan> {
            auto plans = std::vector<h264::plan>{};
            if (waiting.empty()) {
                return plans;
            }

            const auto before = static_cast<std::uint8_t>((references - 1) % 2);
            const auto slot = static_cast<std::uint8_t>(references % 2);
            plans.push_back(
                planned(STD_VIDEO_H264_PICTURE_TYPE_P, waiting.back(), slot, before, std::nullopt));
            references++;
            for (const auto& picture : std::span{waiting}.first(waiting.size() - 1)) {
                plans.push_back(planned(STD_VIDEO_H264_PICTURE_TYPE_B, picture, 2, before, slot));
            }

            for (auto i = 0uz; i < plans.size(); i++) {
                plans[i].decode_time = waiting[i].time - shift;
            }
            waiting.clear();
            return plans;
        }
    };

    h264::encoder::encoder(std::unique_ptr<encoder::state> state) noexcept : m_state(std::move(state)) {}
    h264::encoder::encoder(encoder&& other) noexcept = default;
    auto h264::encoder::operator=(encoder&& other) noexcept -> encoder& = default;
    h264::encoder::~encoder() = default;

    auto h264::encoder::make(const h264& settings, std::span<const std::byte> parameter_sets,
                             media::time_base tick) -> std::expected<encoder, rei::error> {
        constexpr auto longest_interval = std::uint32_t{1} << 30;
        constexpr auto longest_set = 0xffffuz;

        if (settings.quality > 100) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("h264's quality goes from 0 to 100, and {} was asked", settings.quality),
            });
        }
        if (settings.bitrate == 0U) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "h264's bitrate is at least 1 bit a second, and 0 was asked",
            });
        }
        if (settings.key_interval == 0U || settings.key_interval > longest_interval) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "h264's key frame interval goes from 1 to {} frames, so that picture order counts "
                    "fit in 32 bits, and {} was asked",
                    longest_interval, *settings.key_interval),
            });
        }
        if (tick.numerator == 0 || tick.denominator == 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a frame lasts {}/{} s, which is no time", tick.numerator, tick.denominator),
            });
        }
        if (tick.denominator > std::numeric_limits<std::int32_t>::max()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "a frame lasts {}/{} s, and h264's VUI times {}/{} frames a second by a time_scale "
                    "of twice its numerator, which 32 bits don't hold",
                    tick.numerator, tick.denominator, tick.denominator, tick.numerator),
            });
        }

        const auto in_sets = [](const rei::error& error) -> rei::error {
            return rei::error{error.code(), "in the encoder's parameter sets, " + error.detail(),
                              error.location()};
        };
        const auto units = detail::annex_b_units(parameter_sets);
        if (!units) {
            return std::unexpected(in_sets(units.error()));
        }

        auto sequences = std::vector<detail::nal_unit>{};
        auto picture_sets = std::vector<detail::nal_unit>{};
        for (const auto& unit : *units) {
            const auto type = std::to_integer<std::uint32_t>(unit.bytes[0]) & 0x1f;
            if (type != nal_sequence && type != nal_picture_set) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the encoder's parameter sets hold a NAL unit of type {} at offset {}, where "
                                "rei takes an SPS and a PPS",
                                type, unit.offset),
                });
            }

            (type == nal_sequence ? sequences : picture_sets).push_back(unit);
        }
        if (sequences.size() != 1 || picture_sets.size() != 1) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format(
                    "the encoder's parameter sets hold {} SPS and {} PPS, and rei's record takes one of "
                    "each",
                    sequences.size(), picture_sets.size()),
            });
        }

        const auto& sequence_unit = sequences.front();
        const auto& set_unit = picture_sets.front();
        if (sequence_unit.bytes.size() > longest_set || set_unit.bytes.size() > longest_set) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format(
                    "the encoder's SPS of {} bytes and PPS of {} bytes don't both fit the {} bytes an "
                    "avcC record gives each",
                    sequence_unit.bytes.size(), set_unit.bytes.size(), longest_set),
            });
        }

        const auto unspecified = media::frame_info{
            .color = {.primaries = media::primaries::unspecified, .transfer = media::transfer::unspecified},
            .matrix = media::matrix::unspecified,
        };
        const auto sequence =
            read_sequence(detail::unescaped(sequence_unit.bytes, sequence_unit.bytes.size()),
                          sequence_unit.offset, unspecified);
        if (!sequence) {
            return std::unexpected(in_sets(sequence.error()));
        }
        const auto set = read_picture_set(detail::unescaped(set_unit.bytes, set_unit.bytes.size()),
                                          set_unit.offset, *sequence);
        if (!set) {
            return std::unexpected(in_sets(set.error()));
        }

        const auto& header = sequence->header;
        if (set->header.seq_parameter_set_id != header.seq_parameter_set_id) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the encoder's PPS refers to SPS {}, and its SPS is {}",
                            set->header.seq_parameter_set_id, header.seq_parameter_set_id),
            });
        }
        if (header.pic_order_cnt_type == STD_VIDEO_H264_POC_TYPE_1 || header.max_num_ref_frames == 0) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format(
                    "the encoder's SPS has pic_order_cnt_type {} and max_num_ref_frames {}, and rei plans "
                    "pictures with order count type 0 or 2 and a reference",
                    std::to_underlying(header.pic_order_cnt_type), header.max_num_ref_frames),
            });
        }
        if (settings.b_frames > 0 &&
            (header.pic_order_cnt_type != STD_VIDEO_H264_POC_TYPE_0 || header.max_num_ref_frames < 2)) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format(
                    "the encoder's SPS has pic_order_cnt_type {} and max_num_ref_frames {}, and rei's B "
                    "pictures need order count type 0 and two reference frames",
                    std::to_underlying(header.pic_order_cnt_type), header.max_num_ref_frames),
            });
        }
        const auto order_wrap = std::uint64_t{1} << (header.log2_max_pic_order_cnt_lsb_minus4 + 4U);
        if (settings.b_frames > 0 && order_wrap <= 4 * (std::uint64_t{settings.b_frames} + 1)) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format(
                    "the encoder's SPS wraps picture order counts at {}, and a group of {} B pictures "
                    "and its P picture needs a wrap above {}",
                    order_wrap, settings.b_frames, 4 * (std::uint64_t{settings.b_frames} + 1)),
            });
        }

        const auto& sequence_bytes = sequence_unit.bytes;
        auto config = std::vector<std::byte>{
            std::byte{1},      sequence_bytes[1], sequence_bytes[2],
            sequence_bytes[3], std::byte{0xff},   std::byte{0xe1},
        };
        detail::append_big_endian(config, sequence_bytes.size(), 2);
        config.append_range(sequence_bytes);
        config.push_back(std::byte{1});
        detail::append_big_endian(config, set_unit.bytes.size(), 2);
        config.append_range(set_unit.bytes);
        if (header.profile_idc == STD_VIDEO_H264_PROFILE_IDC_HIGH) {
            config.append_range(std::array{std::byte{0xfd}, std::byte{0xf8}, std::byte{0xf8}, std::byte{}});
        }

        const auto two_seconds =
            ((2 * std::uint64_t{tick.denominator}) + (tick.numerator / 2)) / tick.numerator;
        const auto interval = settings.key_interval.value_or(
            static_cast<std::uint32_t>(std::clamp<std::uint64_t>(two_seconds, 1, longest_interval)));

        return encoder{std::make_unique<encoder::state>(encoder::state{
            .settings = settings,
            .stream =
                {
                    .codec = std::string{h264::name()},
                    .config = std::move(config),
                    .frames = sequence->frames,
                    .orientation = media::orientation::upright,
                    .time_base = tick,
                    .rate = media::frame_rate{.numerator = tick.denominator, .denominator = tick.numerator},
                    .duration = std::nullopt,
                },
            .interval = interval,
            .sequence_id = header.seq_parameter_set_id,
            .picture_set_id = set->header.pic_parameter_set_id,
            .frame_nums = std::uint32_t{1} << (header.log2_max_frame_num_minus4 + 4U),
            .shift = settings.b_frames > 0 ? 1 : 0,
        })};
    }

    auto h264::encoder::stream() const noexcept -> const media::video_stream& {
        return m_state->stream;
    }

    auto h264::encoder::interval() const noexcept -> std::uint32_t {
        return m_state->interval;
    }

    auto h264::encoder::qp(std::uint32_t lowest, std::uint32_t highest) const noexcept
        -> std::optional<std::uint32_t> {
        if (m_state->settings.bitrate) {
            return std::nullopt;
        }

        const auto span = std::max(highest, lowest) - lowest;
        return lowest + span - (((m_state->settings.quality * span) + 50) / 100);
    }

    auto h264::encoder::plan(bool key) -> std::vector<h264::plan> {
        auto& self = *m_state;
        const auto time = self.next++;
        if (key || !self.since_key || *self.since_key >= self.interval) {
            auto plans = self.group();
            auto idr = self.planned(STD_VIDEO_H264_PICTURE_TYPE_IDR, {.time = time, .since = 0}, 0,
                                    std::nullopt, std::nullopt);
            idr.decode_time = time - self.shift;
            plans.push_back(idr);
            self.idrs++;
            self.since_key = 1;
            self.references = 1;
            return plans;
        }

        self.waiting.push_back({.time = time, .since = *self.since_key});
        *self.since_key += 1;
        if (self.waiting.size() <= self.settings.b_frames) {
            return {};
        }

        return self.group();
    }

    auto h264::encoder::flush() -> std::vector<h264::plan> {
        return m_state->group();
    }

    auto h264::encoder::packet(std::span<const std::byte> coded, const h264::plan& planned) const
        -> std::expected<media::packet, rei::error> {
        const auto units = detail::annex_b_units(coded);
        if (!units) {
            return std::unexpected(rei::error{
                units.error().code(),
                std::format("in the encoded picture at time {}, {}", planned.time, units.error().detail()),
                units.error().location(),
            });
        }

        auto data = std::vector<std::byte>{};
        auto sliced = false;
        for (const auto& unit : *units) {
            const auto type = std::to_integer<std::uint32_t>(unit.bytes[0]) & 0x1f;
            if (type == nal_sequence || type == nal_picture_set) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format(
                        "the encoded picture at time {} holds a parameter set (NAL unit type {}) at offset "
                        "{}, and its parameter sets are the record's",
                        planned.time, type, unit.offset),
                });
            }

            sliced = sliced || type == nal_slice || type == nal_idr;
            detail::append_big_endian(data, unit.bytes.size(), 4);
            data.append_range(unit.bytes);
        }
        if (!sliced) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the encoded picture at time {} has {} bytes and no slice", planned.time,
                            coded.size()),
            });
        }

        return media::packet{
            .data = std::move(data),
            .time = planned.time,
            .decode_time = planned.decode_time,
            .duration = 1,
            .key = planned.key,
        };
    }

    auto h264::encoder::reset() noexcept -> void {
        m_state->since_key.reset();
        m_state->waiting.clear();
    }

    auto h264::name() noexcept -> std::string_view {
        return "h264";
    }

    auto h264::matches(const media::video_stream& stream) noexcept -> bool {
        return stream.codec == "h264";
    }

    static_assert(media::video_codec<media::h264>);
} // namespace rei::media
