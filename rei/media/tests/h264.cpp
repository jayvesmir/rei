#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <initializer_list>
#include <map>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include <vk_video/vulkan_video_codec_h264std_decode.h>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/clips.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/detail.hpp"
#include "rei/media/video/h264.hpp"

namespace rei::media::tests {
    namespace {
        using pictures = std::vector<media::h264::picture>;

        static_assert(media::video_codec<media::h264>);
        static_assert(std::movable<media::h264::decoder> && !std::copyable<media::h264::decoder>);

        constexpr auto h264_clips =
            std::to_array<std::string_view>({"h264_bframes", "h264_tools", "h264_open", "h264_cropped"});

        using sequence_field = std::function<std::int64_t(const media::h264::sequence&, const element&)>;
        using set_field = std::function<std::int64_t(const media::h264::picture_set&, const element&)>;
        using slice_field =
            std::function<std::int64_t(const media::h264::sequence&, const media::h264::decode&)>;

        constexpr auto levels = std::to_array<std::int64_t>({
            10, 11, 12, 13, 20, 21, 22, 30, 31, 32, 40, 41, 42, 50, 51, 52, 60, 61, 62,
        });

        const auto sequence_fields = std::map<std::string_view, sequence_field>{
            {
                "profile_idc",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.profile_idc; },
            },
            {
                "constraint_set0_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.constraint_set0_flag;
                },
            },
            {
                "constraint_set1_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.constraint_set1_flag;
                },
            },
            {
                "constraint_set2_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.constraint_set2_flag;
                },
            },
            {
                "constraint_set3_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.constraint_set3_flag;
                },
            },
            {
                "constraint_set4_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.constraint_set4_flag;
                },
            },
            {
                "constraint_set5_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.constraint_set5_flag;
                },
            },
            {
                "level_idc",
                [](const auto& seq, const auto&) -> std::int64_t { return levels.at(seq.header.level_idc); },
            },
            {
                "seq_parameter_set_id",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.seq_parameter_set_id; },
            },
            {
                "chroma_format_idc",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.chroma_format_idc; },
            },
            {
                "bit_depth_luma_minus8",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.bit_depth_luma_minus8; },
            },
            {
                "bit_depth_chroma_minus8",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.bit_depth_chroma_minus8;
                },
            },
            {
                "qpprime_y_zero_transform_bypass_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.qpprime_y_zero_transform_bypass_flag;
                },
            },
            {
                "seq_scaling_matrix_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.seq_scaling_matrix_present_flag;
                },
            },
            {
                "seq_scaling_list_present_flag",
                [](const auto& seq, const auto& coded) -> std::int64_t {
                    return (seq.scaling.scaling_list_present_mask >> coded.indices.at(0)) & 1;
                },
            },
            {
                "log2_max_frame_num_minus4",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.log2_max_frame_num_minus4;
                },
            },
            {
                "pic_order_cnt_type",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.pic_order_cnt_type; },
            },
            {
                "log2_max_pic_order_cnt_lsb_minus4",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.log2_max_pic_order_cnt_lsb_minus4;
                },
            },
            {
                "delta_pic_order_always_zero_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.delta_pic_order_always_zero_flag;
                },
            },
            {
                "offset_for_non_ref_pic",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.offset_for_non_ref_pic;
                },
            },
            {
                "offset_for_top_to_bottom_field",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.offset_for_top_to_bottom_field;
                },
            },
            {
                "num_ref_frames_in_pic_order_cnt_cycle",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.num_ref_frames_in_pic_order_cnt_cycle;
                },
            },
            {
                "offset_for_ref_frame",
                [](const auto& seq, const auto& coded) -> std::int64_t {
                    return seq.offsets_for_ref_frame.at(coded.indices.at(0));
                },
            },
            {
                "max_num_ref_frames",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.max_num_ref_frames; },
            },
            {
                "gaps_in_frame_num_allowed_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.gaps_in_frame_num_value_allowed_flag;
                },
            },
            {
                "pic_width_in_mbs_minus1",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.pic_width_in_mbs_minus1;
                },
            },
            {
                "pic_height_in_map_units_minus1",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.pic_height_in_map_units_minus1;
                },
            },
            {
                "frame_mbs_only_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.frame_mbs_only_flag;
                },
            },
            {
                "direct_8x8_inference_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.direct_8x8_inference_flag;
                },
            },
            {
                "frame_cropping_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.frame_cropping_flag;
                },
            },
            {
                "frame_crop_left_offset",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.frame_crop_left_offset;
                },
            },
            {
                "frame_crop_right_offset",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.frame_crop_right_offset;
                },
            },
            {
                "frame_crop_top_offset",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.frame_crop_top_offset; },
            },
            {
                "frame_crop_bottom_offset",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.frame_crop_bottom_offset;
                },
            },
            {
                "vui_parameters_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.vui_parameters_present_flag;
                },
            },
            {
                "aspect_ratio_info_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.aspect_ratio_info_present_flag;
                },
            },
            {
                "aspect_ratio_idc",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.vui.aspect_ratio_idc; },
            },
            {
                "sar_width",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.vui.sar_width; },
            },
            {
                "sar_height",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.vui.sar_height; },
            },
            {
                "overscan_info_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.overscan_info_present_flag;
                },
            },
            {
                "overscan_appropriate_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.overscan_appropriate_flag;
                },
            },
            {
                "video_signal_type_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.video_signal_type_present_flag;
                },
            },
            {
                "video_format",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.vui.video_format; },
            },
            {
                "video_full_range_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.video_full_range_flag;
                },
            },
            {
                "colour_description_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.color_description_present_flag;
                },
            },
            {
                "colour_primaries",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.vui.colour_primaries; },
            },
            {
                "transfer_characteristics",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.vui.transfer_characteristics; },
            },
            {
                "matrix_coefficients",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.vui.matrix_coefficients; },
            },
            {
                "chroma_loc_info_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.chroma_loc_info_present_flag;
                },
            },
            {
                "chroma_sample_loc_type_top_field",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.chroma_sample_loc_type_top_field;
                },
            },
            {
                "chroma_sample_loc_type_bottom_field",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.chroma_sample_loc_type_bottom_field;
                },
            },
            {
                "timing_info_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.timing_info_present_flag;
                },
            },
            {
                "num_units_in_tick",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.vui.num_units_in_tick; },
            },
            {
                "time_scale",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.vui.time_scale; },
            },
            {
                "fixed_frame_rate_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.fixed_frame_rate_flag;
                },
            },
            {
                "nal_hrd_parameters_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.nal_hrd_parameters_present_flag;
                },
            },
            {
                "vcl_hrd_parameters_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.vcl_hrd_parameters_present_flag;
                },
            },
            {
                "bitstream_restriction_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.bitstream_restriction_flag;
                },
            },
            {
                "max_num_reorder_frames",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.vui.max_num_reorder_frames; },
            },
            {
                "max_dec_frame_buffering",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.vui.max_dec_frame_buffering; },
            },
        };

        const auto set_fields = std::map<std::string_view, set_field>{
            {
                "pic_parameter_set_id",
                [](const auto& set, const auto&) -> std::int64_t { return set.header.pic_parameter_set_id; },
            },
            {
                "seq_parameter_set_id",
                [](const auto& set, const auto&) -> std::int64_t { return set.header.seq_parameter_set_id; },
            },
            {
                "entropy_coding_mode_flag",
                [](const auto& set, const auto&) -> std::int64_t {
                    return set.header.flags.entropy_coding_mode_flag;
                },
            },
            {
                "bottom_field_pic_order_in_frame_present_flag",
                [](const auto& set, const auto&) -> std::int64_t {
                    return set.header.flags.bottom_field_pic_order_in_frame_present_flag;
                },
            },
            {
                "num_ref_idx_l0_default_active_minus1",
                [](const auto& set, const auto&) -> std::int64_t {
                    return set.header.num_ref_idx_l0_default_active_minus1;
                },
            },
            {
                "num_ref_idx_l1_default_active_minus1",
                [](const auto& set, const auto&) -> std::int64_t {
                    return set.header.num_ref_idx_l1_default_active_minus1;
                },
            },
            {
                "weighted_pred_flag",
                [](const auto& set, const auto&) -> std::int64_t {
                    return set.header.flags.weighted_pred_flag;
                },
            },
            {
                "weighted_bipred_idc",
                [](const auto& set, const auto&) -> std::int64_t { return set.header.weighted_bipred_idc; },
            },
            {
                "pic_init_qp_minus26",
                [](const auto& set, const auto&) -> std::int64_t { return set.header.pic_init_qp_minus26; },
            },
            {
                "pic_init_qs_minus26",
                [](const auto& set, const auto&) -> std::int64_t { return set.header.pic_init_qs_minus26; },
            },
            {
                "chroma_qp_index_offset",
                [](const auto& set, const auto&) -> std::int64_t {
                    return set.header.chroma_qp_index_offset;
                },
            },
            {
                "deblocking_filter_control_present_flag",
                [](const auto& set, const auto&) -> std::int64_t {
                    return set.header.flags.deblocking_filter_control_present_flag;
                },
            },
            {
                "constrained_intra_pred_flag",
                [](const auto& set, const auto&) -> std::int64_t {
                    return set.header.flags.constrained_intra_pred_flag;
                },
            },
            {
                "redundant_pic_cnt_present_flag",
                [](const auto& set, const auto&) -> std::int64_t {
                    return set.header.flags.redundant_pic_cnt_present_flag;
                },
            },
            {
                "transform_8x8_mode_flag",
                [](const auto& set, const auto&) -> std::int64_t {
                    return set.header.flags.transform_8x8_mode_flag;
                },
            },
            {
                "pic_scaling_matrix_present_flag",
                [](const auto& set, const auto&) -> std::int64_t {
                    return set.header.flags.pic_scaling_matrix_present_flag;
                },
            },
            {
                "pic_scaling_list_present_flag",
                [](const auto& set, const auto& coded) -> std::int64_t {
                    return (set.scaling.scaling_list_present_mask >> coded.indices.at(0)) & 1;
                },
            },
            {
                "second_chroma_qp_index_offset",
                [](const auto& set, const auto&) -> std::int64_t {
                    return set.header.second_chroma_qp_index_offset;
                },
            },
        };

        const auto slice_fields = std::map<std::string_view, slice_field>{
            {
                "nal_ref_idc",
                [](const auto&, const auto& decode) -> std::int64_t {
                    return decode.info.flags.is_reference;
                },
            },
            {
                "nal_unit_type",
                [](const auto&, const auto& decode) -> std::int64_t {
                    return decode.info.flags.IdrPicFlag != 0 ? 5 : 1;
                },
            },
            {
                "pic_parameter_set_id",
                [](const auto&, const auto& decode) -> std::int64_t {
                    return decode.info.pic_parameter_set_id;
                },
            },
            {
                "frame_num",
                [](const auto&, const auto& decode) -> std::int64_t { return decode.info.frame_num; },
            },
            {
                "idr_pic_id",
                [](const auto&, const auto& decode) -> std::int64_t { return decode.info.idr_pic_id; },
            },
            {
                "pic_order_cnt_lsb",
                [](const auto& seq, const auto& decode) -> std::int64_t {
                    return decode.info.PicOrderCnt[0] &
                           ((1 << (seq.header.log2_max_pic_order_cnt_lsb_minus4 + 4)) - 1);
                },
            },
            {
                "delta_pic_order_cnt_bottom",
                [](const auto&, const auto& decode) -> std::int64_t {
                    return decode.info.PicOrderCnt[1] - decode.info.PicOrderCnt[0];
                },
            },
        };

        constexpr auto not_held = std::to_array<std::string_view>({
            "nal_ref_idc",
            "nal_unit_type",
            "reserved_zero_2bits",
            "low_delay_hrd_flag",
            "pic_struct_present_flag",
            "motion_vectors_over_pic_boundaries_flag",
            "max_bytes_per_pic_denom",
            "max_bits_per_mb_denom",
            "log2_max_mv_length_horizontal",
            "log2_max_mv_length_vertical",
            "num_slice_groups_minus1",
            "delta_scale",
            "first_mb_in_slice",
            "slice_type",
            "direct_spatial_mv_pred_flag",
            "num_ref_idx_active_override_flag",
            "num_ref_idx_l0_active_minus1",
            "num_ref_idx_l1_active_minus1",
            "ref_pic_list_modification_flag_l0",
            "ref_pic_list_modification_flag_l1",
            "modification_of_pic_nums_idc",
            "abs_diff_pic_num_minus1",
            "long_term_pic_num",
            "luma_log2_weight_denom",
            "chroma_log2_weight_denom",
            "luma_weight_l0_flag",
            "luma_weight_l0",
            "luma_offset_l0",
            "chroma_weight_l0_flag",
            "chroma_weight_l0",
            "chroma_offset_l0",
            "luma_weight_l1_flag",
            "luma_weight_l1",
            "luma_offset_l1",
            "chroma_weight_l1_flag",
            "chroma_weight_l1",
            "chroma_offset_l1",
            "no_output_of_prior_pics_flag",
            "long_term_reference_flag",
            "adaptive_ref_pic_marking_mode_flag",
            "memory_management_control_operation",
            "difference_of_pic_nums_minus1",
            "long_term_frame_idx",
            "max_long_term_frame_idx_plus1",
            "cabac_init_idc",
            "slice_qp_delta",
            "disable_deblocking_filter_idc",
            "slice_alpha_c0_offset_div2",
            "slice_beta_offset_div2",
        });

        auto coded_lists(const unit& coded_unit) -> std::map<std::size_t, std::vector<std::int64_t>> {
            auto lists = std::map<std::size_t, std::vector<std::int64_t>>{};
            auto current = std::optional<std::size_t>{};
            auto last = std::int64_t{8};
            for (const auto& coded : coded_unit.elements) {
                if (coded.name.ends_with("scaling_list_present_flag")) {
                    current = coded.value != 0 ? std::optional{coded.indices.at(0)} : std::nullopt;
                    last = 8;
                } else if (coded.name == "delta_scale" && current) {
                    auto& list = lists[*current];
                    last = (last + coded.value + 256) % 256;
                    list.push_back(last);
                }
            }

            return lists;
        }

        auto check_lists(const unit& coded_unit, const StdVideoH264ScalingLists& scaling) -> void {
            for (const auto& [index, values] : coded_lists(coded_unit)) {
                SCOPED_TRACE(std::format("scaling list {}", index));
                const auto held = index < 6
                                      ? std::span<const std::uint8_t>{scaling.ScalingList4x4[index]}
                                      : std::span<const std::uint8_t>{scaling.ScalingList8x8[index - 6]};
                ASSERT_FALSE(values.empty());
                if (values.front() == 0) {
                    EXPECT_NE((scaling.use_default_scaling_matrix_mask >> index) & 1, 0);
                    continue;
                }

                for (auto j = 0uz; j < held.size(); j++) {
                    EXPECT_EQ(held[j], values[std::min(j, values.size() - 1)] == 0
                                           ? held[j - 1]
                                           : values[std::min(j, values.size() - 1)])
                        << "entry " << j;
                }
            }
        }

        auto check_sequence(const unit& coded_unit, const media::h264::sequence& sequence) -> void {
            for (const auto& coded : coded_unit.elements) {
                SCOPED_TRACE(coded.name);
                const auto field = sequence_fields.find(coded.name);
                if (field != sequence_fields.end()) {
                    EXPECT_EQ(field->second(sequence, coded), coded.value);
                } else {
                    EXPECT_TRUE(std::ranges::contains(not_held, coded.name))
                        << "no table entry for this element";
                }
            }
            check_lists(coded_unit, sequence.scaling);
        }

        auto check_set(const unit& coded_unit, const media::h264::sequence& sequence) -> void {
            const auto set_id = value_of(coded_unit, "pic_parameter_set_id").value_or(-1);
            const auto set = std::ranges::find_if(
                sequence.picture_sets, [&](const media::h264::picture_set& each) -> bool {
                    return std::cmp_equal(each.header.pic_parameter_set_id, set_id);
                });
            ASSERT_NE(set, sequence.picture_sets.end()) << "PPS " << set_id;

            for (const auto& coded : coded_unit.elements) {
                SCOPED_TRACE(coded.name);
                const auto field = set_fields.find(coded.name);
                if (field != set_fields.end()) {
                    EXPECT_EQ(field->second(*set, coded), coded.value);
                } else {
                    EXPECT_TRUE(std::ranges::contains(not_held, coded.name))
                        << "no table entry for this element";
                }
            }
            check_lists(coded_unit, set->scaling);
        }

        struct sequence_parameters {
            std::uint32_t profile{100};
            std::uint32_t level{30};
            std::uint32_t chroma_format{1};
            std::uint32_t depth{0};
            bool frames_only{true};
            std::uint32_t crop_left{0};
            std::uint32_t width_in_macroblocks{11};
            std::optional<std::uint32_t> chroma_type;
        };

        auto sequence_set(const sequence_parameters& parameters) -> std::vector<std::byte> {
            auto writer = bit_writer{};
            writer.bits(0x67, 8).bits(parameters.profile, 8).bits(0, 8).bits(parameters.level, 8).golomb(0);
            if (parameters.profile == 100 || parameters.profile == 110 || parameters.profile == 122) {
                writer.golomb(parameters.chroma_format)
                    .golomb(parameters.depth)
                    .golomb(parameters.depth)
                    .bits(0, 2);
            }
            writer.golomb(0).golomb(0).golomb(2).golomb(3).bits(0, 1);
            writer.golomb(parameters.width_in_macroblocks - 1)
                .golomb(6)
                .bits(parameters.frames_only ? 1 : 0, 1);
            if (!parameters.frames_only) {
                writer.bits(0, 1);
            }
            writer.bits(1, 1).bits(parameters.crop_left != 0 ? 1 : 0, 1);
            if (parameters.crop_left != 0) {
                writer.golomb(parameters.crop_left).golomb(0).golomb(0).golomb(0);
            }
            if (parameters.chroma_type) {
                writer.bits(1, 1).bits(0, 3).bits(1, 1).golomb(*parameters.chroma_type);
                return writer.golomb(0).bits(0, 5).nal();
            }

            return writer.bits(0, 1).nal();
        }

        auto picture_set(std::uint32_t set_id, std::uint32_t slice_groups) -> std::vector<std::byte> {
            auto writer = bit_writer{};
            writer.bits(0x68, 8).golomb(set_id).golomb(0).bits(0, 2).golomb(slice_groups);
            if (slice_groups > 0) {
                writer.golomb(0);
                for (auto i = 0U; i <= slice_groups; i++) {
                    writer.golomb(0);
                }
            }

            return writer.golomb(0).golomb(0).bits(0, 3).golomb(0).golomb(0).golomb(0).bits(0, 3).nal();
        }

        auto record_of(std::span<const std::byte> sequence, std::span<const std::byte> picture,
                       std::uint8_t version = 1, std::uint8_t lengths = 0xff) -> std::vector<std::byte> {
            auto record = bytes_from({version, 100, 0, 30, lengths, 0xe1});
            record.append_range(bytes_from({
                static_cast<std::uint8_t>(sequence.size() >> 8),
                static_cast<std::uint8_t>(sequence.size()),
            }));
            record.append_range(sequence);
            record.append_range(bytes_from({
                1,
                static_cast<std::uint8_t>(picture.size() >> 8),
                static_cast<std::uint8_t>(picture.size()),
            }));
            record.append_range(picture);
            return record;
        }

        auto start_coded(std::initializer_list<std::span<const std::byte>> units) -> std::vector<std::byte> {
            auto stream = std::vector<std::byte>{};
            for (const auto unit : units) {
                stream.append_range(bytes_from({0, 0, 0, 1}));
                stream.append_range(unit);
            }

            return stream;
        }

        auto parameter_sets_of(const media::video_stream& stream) -> std::vector<std::byte> {
            const auto record = detail::read_avc_record(stream.config);
            EXPECT_TRUE(record && record->sequences.size() == 1 && record->pictures.size() == 1);
            return record ? start_coded({record->sequences.front(), record->pictures.front()})
                          : std::vector<std::byte>{};
        }

    } // namespace

    TEST(media_h264, fills_the_std_structures_with_every_element_the_trace_holds) {
        for (const auto name : h264_clips) {
            SCOPED_TRACE(name);
            const auto read = read_clip(std::string{name} + ".mp4");
            const auto headers = read_trace(name);
            auto decoder = media::h264::decoder::make(read.video);
            ASSERT_TRUE(decoder) << decoder.error();
            ASSERT_TRUE(decoder->sequence());

            for (const auto& coded_unit : headers.extradata) {
                if (coded_unit.type == "sps") {
                    check_sequence(coded_unit, *decoder->sequence());
                } else if (coded_unit.type == "pps") {
                    check_set(coded_unit, *decoder->sequence());
                }
            }

            ASSERT_EQ(headers.packets.size(), read.packets.size());
            for (auto i = 0uz; i < read.packets.size(); i++) {
                SCOPED_TRACE(std::format("packet {}", i));
                const auto made = decoder->decode(read.packets[i]);
                ASSERT_TRUE(made) << made.error();

                const auto decode = std::ranges::find_if(*made, has_value, &media::h264::picture::decode);
                ASSERT_NE(decode, made->end()) << "every packet holds one picture";
                const auto& sequence = *decoder->sequence();
                auto slices = 0uz;
                for (const auto& coded_unit : headers.packets[i]) {
                    if (coded_unit.type == "sps") {
                        check_sequence(coded_unit, sequence);
                    } else if (coded_unit.type == "pps") {
                        check_set(coded_unit, sequence);
                    } else if (coded_unit.type == "slice") {
                        slices++;
                        for (const auto& coded : coded_unit.elements) {
                            SCOPED_TRACE(coded.name);
                            const auto field = slice_fields.find(coded.name);
                            if (field != slice_fields.end()) {
                                EXPECT_EQ(field->second(sequence, *decode->decode),
                                          coded.name == "nal_ref_idc" ? std::int64_t{coded.value != 0}
                                                                      : coded.value);
                            } else {
                                EXPECT_TRUE(std::ranges::contains(not_held, coded.name))
                                    << "no table entry for this element";
                            }
                        }
                    }
                }
                EXPECT_EQ(decode->decode->slices.size(), slices);
            }
        }
    }

    TEST(media_h264, references_order_counts_and_output_follow_a_model_replayed_from_the_trace) {
        for (const auto name : h264_clips) {
            SCOPED_TRACE(name);
            const auto read = read_clip(std::string{name} + ".mp4");
            const auto headers = read_trace(name);
            auto decoder = media::h264::decoder::make(read.video);
            ASSERT_TRUE(decoder) << decoder.error();

            const auto& sequence = *decoder->sequence();
            const auto most = std::max<std::size_t>(sequence.header.max_num_ref_frames, 1);
            const auto wrap = std::int64_t{1} << (sequence.header.log2_max_frame_num_minus4 + 4);

            struct kept {
                std::size_t picture;
                std::int64_t frame_num;
            };
            auto references = std::vector<kept>{};
            auto owners = std::array<std::optional<std::size_t>, 17>{};
            auto setups = std::vector<StdVideoDecodeH264ReferenceInfo>{};
            auto results = std::vector<pictures>{};
            for (auto i = 0uz; i < read.packets.size(); i++) {
                SCOPED_TRACE(std::format("packet {}", i));
                auto made = decoder->decode(read.packets[i]);
                ASSERT_TRUE(made) << made.error();

                const auto& slice = *std::ranges::find(headers.packets[i], "slice", &unit::type);
                const auto frame_num = value_of(slice, "frame_num").value();
                if (value_of(slice, "nal_unit_type") == 5) {
                    references.clear();
                }
                for (const auto& picture : *made) {
                    if (!picture.decode) {
                        continue;
                    }

                    const auto& decode = *picture.decode;
                    auto passed = std::set<std::size_t>{};
                    for (const auto& reference : decode.references) {
                        ASSERT_TRUE(owners.at(reference.slot));
                        const auto owner = *owners.at(reference.slot);
                        passed.insert(owner);
                        EXPECT_EQ(reference.info.FrameNum, setups[owner].FrameNum);
                        EXPECT_EQ(std::to_array(reference.info.PicOrderCnt),
                                  std::to_array(setups[owner].PicOrderCnt));
                    }
                    EXPECT_EQ(passed, references | std::views::transform(&kept::picture) |
                                          std::ranges::to<std::set>());

                    const auto types =
                        headers.packets[i] |
                        std::views::filter([](const unit& each) -> bool { return each.type == "slice"; }) |
                        std::views::transform([](const unit& each) -> std::int64_t {
                            return value_of(each, "slice_type").value() % 5;
                        }) |
                        std::ranges::to<std::set>();
                    auto expected_type = STD_VIDEO_H264_PICTURE_TYPE_I;
                    if (value_of(slice, "nal_unit_type") == 5) {
                        expected_type = STD_VIDEO_H264_PICTURE_TYPE_IDR;
                    } else if (types.contains(1)) {
                        expected_type = STD_VIDEO_H264_PICTURE_TYPE_B;
                    } else if (types.contains(0)) {
                        expected_type = STD_VIDEO_H264_PICTURE_TYPE_P;
                    }
                    EXPECT_EQ(decode.type, expected_type);

                    owners.at(picture.slot) = setups.size();
                    setups.push_back(decode.setup);
                }

                if (value_of(slice, "nal_ref_idc").value_or(0) != 0) {
                    if (value_of(slice, "adaptive_ref_pic_marking_mode_flag").value_or(0) == 0 &&
                        references.size() == most) {
                        references.erase(
                            std::ranges::min_element(references, {}, [&](const kept& frame) -> std::int64_t {
                                return frame.frame_num > frame_num ? frame.frame_num - wrap : frame.frame_num;
                            }));
                    }
                    for (const auto& coded : slice.elements) {
                        if (coded.name == "memory_management_control_operation") {
                            ASSERT_LE(coded.value, 1) << "the model knows operation 1 only";
                        } else if (coded.name == "difference_of_pic_nums_minus1") {
                            std::erase_if(references, [&](const kept& frame) -> bool {
                                const auto number =
                                    frame.frame_num > frame_num ? frame.frame_num - wrap : frame.frame_num;
                                return number == frame_num - (coded.value + 1);
                            });
                        }
                    }
                    references.push_back({.picture = setups.size() - 1, .frame_num = frame_num});
                }

                results.push_back(*std::move(made));
            }
            results.push_back(decoder->flush());

            auto times =
                read.packets | std::views::transform(&media::packet::time) | std::ranges::to<std::vector>();
            std::ranges::sort(times);
            EXPECT_EQ(shown_times(results, read.packets), times)
                << "every picture comes out once, in presentation order";
        }
    }

    TEST(media_h264, takes_parameter_sets_from_the_record_or_the_stream_and_follows_a_changed_set) {
        const auto read = read_clip("h264_tools.mp4");
        const auto sets = avc_sets(read.video.config);

        auto configured = media::h264::decoder::make(read.video);
        ASSERT_TRUE(configured) << configured.error();
        ASSERT_TRUE(configured->sequence());
        EXPECT_EQ(configured->sequence()->frames.width, 176U);
        EXPECT_EQ(configured->sequence()->frames.height, 112U);

        auto bare_stream = read.video;
        bare_stream.config = bytes_from({1, 100, 0, 30, 0xff, 0xe0, 0});
        auto bare = media::h264::decoder::make(bare_stream);
        ASSERT_TRUE(bare) << bare.error();
        EXPECT_FALSE(bare->sequence());
        EXPECT_TRUE(has_error(bare->decode(read.packets[0]), media::error_code::invalid_data,
                              "refers to PPS 0, which the stream hasn't sent"));

        const auto from_config = configured->decode(read.packets[0]);
        const auto from_stream = bare->decode(joined({sets, read.packets[0].data}));
        ASSERT_TRUE(from_config) << from_config.error();
        ASSERT_TRUE(from_stream) << from_stream.error();
        EXPECT_FALSE(from_config->front().new_sequence);
        EXPECT_TRUE(from_stream->front().new_sequence);
        EXPECT_EQ(std::tuple(configured->sequence()->buffered_frames, configured->sequence()->frames.width),
                  std::tuple(bare->sequence()->buffered_frames, bare->sequence()->frames.width));

        const auto repeated = bare->decode(joined({sets, read.packets[1].data}));
        ASSERT_TRUE(repeated) << repeated.error();
        EXPECT_FALSE(repeated->front().new_sequence) << "sets sent again unchanged change nothing";

        const auto second = picture_set(1, 0);
        const auto added = bare->decode(joined({length_prefixed(second), read.packets[2].data}));
        ASSERT_TRUE(added) << added.error();
        EXPECT_TRUE(added->front().new_sequence) << "another PPS for the SPS in force changes the parameters";
        EXPECT_EQ(bare->sequence()->picture_sets.size(), 2U);

        EXPECT_TRUE(
            has_error(bare->decode(joined({read.packets[3].data, length_prefixed(picture_set(0, 0))})),
                      media::error_code::invalid_data, "follows the picture's slices"));
    }

    TEST(media_h264, refuses_interlacing_other_profiles_depths_and_chroma_slice_groups_and_partitions) {
        const auto set = picture_set(0, 0);
        const auto refused = std::to_array<
            std::tuple<sequence_parameters, std::uint32_t, media::error_code, std::string_view>>({
            {{.frames_only = false}, 0, media::error_code::not_supported, "frame_mbs_only_flag 0"},
            {{.profile = 110, .depth = 2}, 0, media::error_code::not_supported, "profile_idc 110"},
            {{.depth = 2}, 0, media::error_code::not_supported, "with 10-bit luma"},
            {{.chroma_format = 2}, 0, media::error_code::not_supported, "chroma_format_idc 2"},
            {{.profile = 88}, 0, media::error_code::not_supported, "profile_idc 88"},
            {{.crop_left = 1}, 0, media::error_code::not_supported, "crops its frames on the left"},
            {{.level = 7}, 0, media::error_code::invalid_data, "level_idc 7"},
            {{.width_in_macroblocks = 1100}, 0, media::error_code::limit_exceeded, "1100x7 macroblocks"},
            {{}, 2, media::error_code::not_supported, "has 3 slice groups"},
        });
        for (const auto& [parameters, groups, code, mentioned] : refused) {
            SCOPED_TRACE(mentioned);
            const auto stream = media::video_stream{
                .codec = "h264",
                .config = record_of(sequence_set(parameters), picture_set(0, groups)),
                .frames = {},
            };
            EXPECT_TRUE(has_error(media::h264::decoder::make(stream), code, mentioned));
        }

        const auto plain = record_of(sequence_set({}), set);
        EXPECT_TRUE(media::h264::decoder::make({.codec = "h264", .config = plain, .frames = {}}));

        const auto widest_vectors = bytes_from({
            0x67, 0x64, 0x08, 0x0d, 0xac, 0x2c, 0xac, 0x16, 0x09, 0x6c, 0x05, 0xa2, 0x00,
            0x00, 0x03, 0x00, 0x02, 0x00, 0x00, 0x03, 0x00, 0x65, 0x1e, 0x11, 0x08, 0xa7,
        });
        const auto vaapi = media::h264::decoder::make(
            {.codec = "h264", .config = record_of(widest_vectors, set), .frames = {}});
        EXPECT_TRUE(vaapi)
            << "Mesa's VA-API encoder writes log2_max_mv_length_horizontal 16, which H.264 allows: "
            << vaapi.error();
        EXPECT_TRUE(has_error(media::h264::decoder::make({.codec = "h265", .config = plain, .frames = {}}),
                              media::error_code::invalid_argument, "the stream is h265, not h264"));
        EXPECT_TRUE(has_error(media::h264::decoder::make({.codec = "h264", .config = {}, .frames = {}}),
                              media::error_code::invalid_data, "the avcC record has 0 bytes"));
        EXPECT_TRUE(
            has_error(media::h264::decoder::make(
                          {.codec = "h264", .config = record_of(sequence_set({}), set, 2), .frames = {}}),
                      media::error_code::not_supported, "version 2"));
        EXPECT_TRUE(has_error(
            media::h264::decoder::make(
                {.codec = "h264", .config = record_of(sequence_set({}), set, 1, 0xfe), .frames = {}}),
            media::error_code::invalid_data, "3-byte lengths"));

        auto decoder = media::h264::decoder::make({.codec = "h264", .config = plain, .frames = {}});
        ASSERT_TRUE(decoder) << decoder.error();
        EXPECT_TRUE(has_error(decoder->decode({.data = length_prefixed(bytes_from({0x22, 0x80}))}),
                              media::error_code::not_supported, "is a data partition"));
    }

    TEST(media_h264, reports_cut_off_and_corrupted_packets_and_resumes_at_the_next_idr_picture) {
        const auto read = read_clip("h264_bframes.mp4");
        const auto next_idr = 8uz;
        auto fresh = media::h264::decoder::make(read.video);
        ASSERT_TRUE(fresh) << fresh.error();
        const auto expected = shown_times(decoded(*fresh, std::span{read.packets}.subspan(next_idr)),
                                          std::span{read.packets}.subspan(next_idr));
        const auto& damaged = read.packets[3];

        const auto resumes = [&](const media::packet& packet) -> std::optional<rei::error> {
            auto restarted = media::h264::decoder::make(read.video);
            EXPECT_TRUE(restarted);
            for (auto i = 0uz; i < 3; i++) {
                EXPECT_TRUE(restarted->decode(read.packets[i]));
            }

            auto made = restarted->decode(packet);
            if (made) {
                return std::nullopt;
            }

            for (auto i = 4uz; i < next_idr; i++) {
                const auto skipped = restarted->decode(read.packets[i]);
                EXPECT_TRUE(skipped && skipped->empty()) << "packet " << i;
            }

            const auto later = std::span{read.packets}.subspan(next_idr);
            EXPECT_EQ(shown_times(decoded(*restarted, later), later), expected);
            return made.error();
        };

        auto cut = 0uz;
        for (auto length = 1uz; length < damaged.data.size(); length++) {
            auto packet = damaged;
            packet.data.resize(length);
            const auto failed = resumes(packet);
            if (failed) {
                cut++;
                EXPECT_TRUE(failed->code() == media::error_code::truncated ||
                            failed->code() == media::error_code::invalid_data)
                    << length << ": " << *failed;
            }
        }
        EXPECT_GT(cut, damaged.data.size() * 9 / 10);

        auto corrupted = 0uz;
        for (auto bit = 5uz * 8; bit < 9uz * 8; bit++) {
            auto packet = damaged;
            packet.data[bit / 8] ^= static_cast<std::byte>(0x80 >> (bit % 8));
            corrupted += resumes(packet) ? 1 : 0;
        }
        EXPECT_GT(corrupted, 8uz);
    }

    TEST(media_h264, flush_gives_what_waits_in_order_and_reset_forgets_it_until_the_next_idr_picture) {
        const auto read = read_clip("h264_bframes.mp4");
        auto decoder = media::h264::decoder::make(read.video);
        ASSERT_TRUE(decoder) << decoder.error();

        const auto first = std::span{read.packets}.first(6);
        auto results = decoded(*decoder, first);
        const auto& flushed = results.back();
        EXPECT_FALSE(flushed.empty());
        EXPECT_TRUE(std::ranges::all_of(flushed, [](const media::h264::picture& picture) -> bool {
            return picture.shown && !picture.decode;
        }));
        auto times = first | std::views::transform(&media::packet::time) | std::ranges::to<std::vector>();
        std::ranges::sort(times);
        EXPECT_EQ(shown_times(results, first), times) << "a flush leaves nothing behind";

        const auto after = decoder->decode(read.packets[6]);
        EXPECT_TRUE(after && after->empty()) << "after a flush, decoding starts at an IDR picture";
        EXPECT_TRUE(decoder->flush().empty());

        auto again = media::h264::decoder::make(read.video);
        ASSERT_TRUE(again) << again.error();
        for (auto i = 0uz; i < 4; i++) {
            EXPECT_TRUE(again->decode(read.packets[i]));
        }
        again->reset();
        EXPECT_TRUE(again->flush().empty()) << "a reset forgets the pictures waiting to be shown";
        for (auto i = 4uz; i < 8; i++) {
            const auto skipped = again->decode(read.packets[i]);
            EXPECT_TRUE(skipped && skipped->empty()) << "packet " << i;
        }

        const auto later = std::span{read.packets}.subspan(8);
        auto fresh = media::h264::decoder::make(read.video);
        ASSERT_TRUE(fresh) << fresh.error();
        EXPECT_EQ(shown_times(decoded(*again, later), later), shown_times(decoded(*fresh, later), later));
    }

    TEST(
        media_h264,
        an_encoder_plans_idr_pictures_at_its_interval_when_asked_and_after_a_reset_and_p_pictures_on_the_last) {
        const auto read = read_clip("h264_tools.mp4");
        auto encoder = media::h264::encoder::make({.key_interval = 40}, parameter_sets_of(read.video),
                                                  {.numerator = 1, .denominator = 30});
        ASSERT_TRUE(encoder) << encoder.error();
        EXPECT_EQ(encoder->interval(), 40U);

        auto last_key = 0uz;
        auto idrs = 0U;
        auto wrapped = false;
        for (auto i = 0uz; i < 300; i++) {
            SCOPED_TRACE(std::format("frame {}", i));
            const auto forced = i == 7 || i == 9;
            if (i == 200) {
                encoder->reset();
            }

            const auto plans = encoder->plan(forced);
            ASSERT_EQ(plans.size(), 1U) << "without B pictures each picture is planned when it is given";
            const auto& plan = plans.front();
            const auto key = i == 0 || forced || i == 200 || i - last_key == 40;
            last_key = key ? i : last_key;
            const auto since = static_cast<std::uint32_t>(i - last_key);
            const auto slot = static_cast<std::uint8_t>(since % 2);
            const auto type = key ? STD_VIDEO_H264_PICTURE_TYPE_IDR : STD_VIDEO_H264_PICTURE_TYPE_P;
            wrapped = wrapped || (since > 0 && since % 16 == 0);

            const auto& info = plan.info;
            EXPECT_EQ(plan.time, static_cast<media::ticks>(i));
            EXPECT_EQ(plan.decode_time, plan.time);
            EXPECT_EQ(plan.key, key);
            EXPECT_EQ(plan.slot, slot)
                << "every IDR picture is set up in slot 0, the frames after it alternate";
            EXPECT_EQ(plan.reference,
                      key ? std::nullopt : std::optional{static_cast<std::uint8_t>(slot ^ 1U)});
            EXPECT_EQ(info.flags.IdrPicFlag, key ? 1U : 0U);
            EXPECT_EQ(info.flags.is_reference, 1U) << "every picture is the next one's reference";
            EXPECT_EQ(info.flags.adaptive_ref_pic_marking_mode_flag, 0U);
            EXPECT_EQ(info.flags.long_term_reference_flag, 0U);
            EXPECT_EQ(info.primary_pic_type, type);
            EXPECT_EQ(info.frame_num, since % 16) << "frame numbers wrap at the SPS's 16";
            EXPECT_EQ(info.PicOrderCnt, static_cast<std::int32_t>(2 * since));
            EXPECT_EQ(info.idr_pic_id, key ? idrs : 0U) << "consecutive IDR pictures differ in idr_pic_id";
            EXPECT_EQ(info.seq_parameter_set_id, 0U);
            EXPECT_EQ(info.pic_parameter_set_id, 0U);
            EXPECT_EQ(plan.setup.primary_pic_type, type);
            EXPECT_EQ(plan.setup.FrameNum, info.frame_num);
            EXPECT_EQ(plan.setup.PicOrderCnt, info.PicOrderCnt);
            EXPECT_EQ(plan.setup.flags.used_for_long_term_reference, 0U);

            const auto& lists = plan.lists;
            const auto none = [](std::uint8_t entry) -> bool {
                return entry == STD_VIDEO_H264_NO_REFERENCE_PICTURE;
            };
            EXPECT_EQ(lists.num_ref_idx_l0_active_minus1, 0U);
            EXPECT_EQ(lists.RefPicList0[0], key ? STD_VIDEO_H264_NO_REFERENCE_PICTURE : slot ^ 1U)
                << "a P picture's one reference is the frame before";
            EXPECT_TRUE(std::ranges::all_of(std::span{lists.RefPicList0}.subspan(1), none));
            EXPECT_TRUE(std::ranges::all_of(lists.RefPicList1, none));
            EXPECT_EQ(lists.refList0ModOpCount + lists.refList1ModOpCount + lists.refPicMarkingOpCount, 0)
                << "the default list order and the sliding window";
            EXPECT_EQ(plan.slice.slice_type, key ? STD_VIDEO_H264_SLICE_TYPE_I : STD_VIDEO_H264_SLICE_TYPE_P);
            EXPECT_EQ(plan.slice.first_mb_in_slice, 0U);
            EXPECT_EQ(plan.slice.cabac_init_idc, STD_VIDEO_H264_CABAC_INIT_IDC_0);
            EXPECT_EQ(plan.slice.disable_deblocking_filter_idc,
                      STD_VIDEO_H264_DISABLE_DEBLOCKING_FILTER_IDC_DISABLED)
                << "the deblocking filter runs";
            idrs += key ? 1U : 0U;
        }
        EXPECT_TRUE(wrapped);

        for (const auto& [tick, interval] : std::to_array<std::pair<media::time_base, std::uint32_t>>({
                 {{.numerator = 1001, .denominator = 30000}, 60},
                 {{.numerator = 1, .denominator = 60}, 120},
                 {{.numerator = 3, .denominator = 1}, 1},
                 {{.numerator = 1, .denominator = 2'000'000'000}, 1U << 30},
             })) {
            const auto made = media::h264::encoder::make({}, parameter_sets_of(read.video), tick);
            ASSERT_TRUE(made) << made.error();
            EXPECT_EQ(made->interval(), interval) << "two seconds' worth of frames at " << tick.numerator
                                                  << "/" << tick.denominator << ", at most 2^30";
        }
    }

    namespace {
        auto ordered_sets(std::uint32_t order_type, std::uint32_t order_bits_minus4, std::uint32_t references)
            -> std::vector<std::byte> {
            auto writer = bit_writer{};
            writer.bits(0x67, 8).bits(100, 8).bits(0, 8).bits(10, 8).golomb(0).golomb(1).golomb(0).golomb(0);
            writer.bits(0, 2).golomb(4).golomb(order_type);
            if (order_type == 0) {
                writer.golomb(order_bits_minus4);
            }
            writer.golomb(references).bits(0, 1);
            const auto sequence = writer.golomb(5).golomb(1).bits(0b1100, 4).nal();
            return start_coded({sequence, picture_set(0, 0)});
        }
    } // namespace

    TEST(media_h264,
         an_encoder_with_b_pictures_holds_them_codes_each_group_p_first_and_closes_it_early_at_a_key) {
        using row = std::tuple<std::uint32_t, media::ticks, media::ticks, StdVideoH264PictureType,
                               std::uint32_t, std::int32_t, std::uint8_t, std::uint8_t, std::uint8_t>;
        constexpr auto none = std::uint8_t{STD_VIDEO_H264_NO_REFERENCE_PICTURE};
        constexpr auto idr_picture = STD_VIDEO_H264_PICTURE_TYPE_IDR;
        constexpr auto p_picture = STD_VIDEO_H264_PICTURE_TYPE_P;
        constexpr auto b_picture = STD_VIDEO_H264_PICTURE_TYPE_B;
        constexpr auto flushed = 100U;
        const auto expected = std::to_array<row>({
            {0, 0, -1, idr_picture, 0, 0, 0, none, none},
            {3, 3, 0, p_picture, 1, 6, 1, 0, none},
            {3, 1, 1, b_picture, 2, 2, 2, 0, 1},
            {3, 2, 2, b_picture, 2, 4, 2, 0, 1},
            {6, 6, 3, p_picture, 2, 12, 0, 1, none},
            {6, 4, 4, b_picture, 3, 8, 2, 1, 0},
            {6, 5, 5, b_picture, 3, 10, 2, 1, 0},
            {8, 7, 6, p_picture, 3, 14, 1, 0, none},
            {8, 8, 7, idr_picture, 0, 0, 0, none, none},
            {11, 10, 8, p_picture, 1, 4, 1, 0, none},
            {11, 9, 9, b_picture, 2, 2, 2, 0, 1},
            {11, 11, 10, idr_picture, 0, 0, 0, none, none},
            {14, 14, 11, p_picture, 1, 6, 1, 0, none},
            {14, 12, 12, b_picture, 2, 2, 2, 0, 1},
            {14, 13, 13, b_picture, 2, 4, 2, 0, 1},
            {flushed + 16, 16, 14, p_picture, 2, 10, 0, 1, none},
            {flushed + 16, 15, 15, b_picture, 3, 8, 2, 1, 0},
        });

        auto encoder = media::h264::encoder::make({.key_interval = 8, .b_frames = 2}, ordered_sets(0, 4, 2),
                                                  {.numerator = 1, .denominator = 30});
        ASSERT_TRUE(encoder) << encoder.error();
        auto planned = std::vector<std::pair<std::uint32_t, media::h264::plan>>{};
        for (auto i = 0U; i < 17; i++) {
            for (const auto& plan : encoder->plan(i == 11)) {
                planned.emplace_back(i, plan);
            }
            if (i == 14) {
                EXPECT_TRUE(encoder->flush().empty()) << "the group that closed at 14 leaves nothing held";
            }
        }
        for (const auto& plan : encoder->flush()) {
            planned.emplace_back(flushed + 16, plan);
        }
        EXPECT_TRUE(encoder->flush().empty()) << "a flush leaves nothing held";

        ASSERT_EQ(planned.size(), expected.size());
        for (auto i = 0uz; i < expected.size(); i++) {
            SCOPED_TRACE(std::format("decode order {}", i));
            const auto& [call, time, decode_time, type, frame_num, order, slot, before, after] = expected[i];
            const auto& [returned_by, plan] = planned[i];
            const auto bidirectional = type == b_picture;
            const auto keyed = type == idr_picture;
            EXPECT_EQ(returned_by, call) << "the call that returns the plan";
            EXPECT_EQ(plan.time, time);
            EXPECT_EQ(plan.decode_time, decode_time) << "the group's times in order, one tick earlier";
            EXPECT_EQ(plan.key, keyed);
            EXPECT_EQ(plan.info.primary_pic_type, type);
            EXPECT_EQ(plan.info.flags.IdrPicFlag, keyed ? 1U : 0U);
            EXPECT_EQ(plan.info.flags.is_reference, bidirectional ? 0U : 1U)
                << "a B picture is never a reference";
            EXPECT_EQ(plan.info.frame_num, frame_num) << "references coded since the IDR";
            EXPECT_EQ(plan.info.PicOrderCnt, order);
            EXPECT_EQ(plan.slot, slot) << "references alternate in slots 0 and 1, B pictures use slot 2";
            EXPECT_EQ(plan.reference, before == none ? std::nullopt : std::optional{before});
            EXPECT_EQ(plan.lists.RefPicList0[0], before);
            EXPECT_EQ(plan.lists.RefPicList1[0], after);
            EXPECT_EQ(plan.lists.num_ref_idx_l0_active_minus1, 0U);
            EXPECT_EQ(plan.lists.num_ref_idx_l1_active_minus1, 0U);
            EXPECT_EQ(plan.lists.RefPicList0[1], none);
            EXPECT_EQ(plan.lists.RefPicList1[1], none);
            EXPECT_EQ(plan.lists.refList0ModOpCount + plan.lists.refList1ModOpCount +
                          plan.lists.refPicMarkingOpCount,
                      0);
            auto slice = STD_VIDEO_H264_SLICE_TYPE_P;
            if (keyed) {
                slice = STD_VIDEO_H264_SLICE_TYPE_I;
            } else if (bidirectional) {
                slice = STD_VIDEO_H264_SLICE_TYPE_B;
            }
            EXPECT_EQ(plan.slice.slice_type, slice);
            EXPECT_EQ(plan.slice.flags.direct_spatial_mv_pred_flag, bidirectional ? 1U : 0U);
            EXPECT_EQ(plan.setup.primary_pic_type, type);
            EXPECT_EQ(plan.setup.FrameNum, frame_num);
            EXPECT_EQ(plan.setup.PicOrderCnt, order);
        }

        auto single = media::h264::encoder::make({.b_frames = 1}, ordered_sets(0, 4, 2),
                                                 {.numerator = 1, .denominator = 30});
        ASSERT_TRUE(single) << single.error();
        const auto shape = std::to_array<std::vector<media::ticks>>({{0}, {}, {2, 1}, {}, {4, 3}, {}});
        for (const auto& times : shape) {
            const auto plans = single->plan(false);
            EXPECT_EQ(plans | std::views::transform(&media::h264::plan::time) |
                          std::ranges::to<std::vector>(),
                      times)
                << "groups of a P and one B";
        }
        single->reset();
        const auto after = single->plan(false);
        ASSERT_EQ(after.size(), 1U) << "a reset drops the held picture, and the next is an IDR alone";
        EXPECT_EQ(after.front().time, 6);
        EXPECT_TRUE(after.front().key);
        EXPECT_EQ(after.front().decode_time, 5);
        EXPECT_TRUE(single->flush().empty());
    }

    TEST(media_h264,
         b_pictures_are_off_unless_asked_and_refused_by_name_where_the_parameter_sets_can_t_order_them) {
        static_assert(media::h264{}.b_frames == 0);
        const auto tick = media::time_base{.numerator = 1, .denominator = 30};
        auto plain = media::h264::encoder::make({}, ordered_sets(0, 4, 2), tick);
        ASSERT_TRUE(plain) << plain.error();
        for (auto i = 0U; i < 3U; i++) {
            const auto plans = plain->plan(false);
            ASSERT_EQ(plans.size(), 1U) << "without b_frames nothing is held";
            EXPECT_EQ(plans.front().decode_time, plans.front().time);
        }

        auto ordered = media::h264::encoder::make({.b_frames = 2}, ordered_sets(0, 0, 2), tick);
        ASSERT_TRUE(ordered) << ordered.error()
                             << ": two B pictures and their P fit order counts that wrap at 16";
        ASSERT_EQ(ordered->plan(false).size(), 1U);
        EXPECT_TRUE(ordered->plan(false).empty());
        EXPECT_TRUE(ordered->plan(false).empty());
        const auto later = ordered->plan(false);
        ASSERT_EQ(later.size(), 3U);
        const auto bidirectional = ordered->packet(start_coded({bytes_from({0x01, 0x9e, 0x80})}), later[1]);
        ASSERT_TRUE(bidirectional) << bidirectional.error();
        EXPECT_EQ(bidirectional->time, 1);
        EXPECT_EQ(bidirectional->decode_time, 1) << "a packet takes its plan's decode time";
        EXPECT_FALSE(bidirectional->key);
        const auto forward = ordered->packet(start_coded({bytes_from({0x41, 0x9a, 0x80})}), later[0]);
        ASSERT_TRUE(forward) << forward.error();
        EXPECT_EQ(forward->time, 3);
        EXPECT_EQ(forward->decode_time, 0);

        const auto refused = std::to_array<
            std::tuple<media::h264, std::vector<std::byte>, std::string_view>>({
            {
                {.b_frames = 1},
                ordered_sets(2, 0, 2),
                "the encoder's SPS has pic_order_cnt_type 2 and max_num_ref_frames 2, and rei's B pictures "
                "need order count type 0 and two reference frames",
            },
            {
                {.b_frames = 1},
                ordered_sets(0, 4, 1),
                "has pic_order_cnt_type 0 and max_num_ref_frames 1, and rei's B pictures need",
            },
            {
                {.b_frames = 3},
                ordered_sets(0, 0, 2),
                "the encoder's SPS wraps picture order counts at 16, and a group of 3 B pictures and its P "
                "picture needs a wrap above 16",
            },
        });
        for (const auto& [settings, sets, mentioned] : refused) {
            EXPECT_TRUE(has_error(media::h264::encoder::make(settings, sets, tick),
                                  media::error_code::not_supported, mentioned));
        }
    }

    TEST(media_h264, an_encoder_describes_its_stream_with_the_avcc_record_a_reader_gives_for_the_same_sets) {
        const auto tick = media::time_base{.numerator = 1001, .denominator = 30000};
        for (const auto clip : h264_clips) {
            SCOPED_TRACE(clip);
            const auto read = read_clip(std::string{clip} + ".mp4");
            const auto encoder = media::h264::encoder::make({}, parameter_sets_of(read.video), tick);
            ASSERT_TRUE(encoder) << encoder.error();

            auto bare = read.video;
            bare.frames = {
                .color =
                    {
                        .primaries = media::primaries::unspecified,
                        .transfer = media::transfer::unspecified,
                    },
                .matrix = media::matrix::unspecified,
            };
            const auto parsed = media::h264::decoder::make(bare);
            ASSERT_TRUE(parsed && parsed->sequence());
            const auto& expected = parsed->sequence()->frames;

            const auto& stream = encoder->stream();
            EXPECT_EQ(stream.codec, "h264");
            EXPECT_EQ(stream.config, read.video.config) << "the record ffmpeg's MP4 muxer wrote";
            EXPECT_EQ(stream.frames.width, expected.width);
            EXPECT_EQ(stream.frames.height, expected.height);
            EXPECT_EQ(stream.frames.format, expected.format);
            EXPECT_EQ(stream.frames.color, expected.color);
            EXPECT_EQ(stream.frames.matrix, expected.matrix);
            EXPECT_EQ(stream.frames.range, expected.range);
            EXPECT_EQ(stream.orientation, media::orientation::upright);
            EXPECT_EQ(stream.time_base.numerator, tick.numerator);
            EXPECT_EQ(stream.time_base.denominator, tick.denominator);
            ASSERT_TRUE(stream.rate);
            EXPECT_EQ(stream.rate->numerator, tick.denominator);
            EXPECT_EQ(stream.rate->denominator, tick.numerator);
            EXPECT_FALSE(stream.duration);
        }

        const auto main_sequence = sequence_set({.profile = 77});
        const auto main_set = picture_set(0, 0);
        const auto main = media::h264::encoder::make({}, start_coded({main_sequence, main_set}), tick);
        ASSERT_TRUE(main) << main.error();
        auto record =
            bytes_from({1, 77, 0, 30, 0xff, 0xe1, 0, static_cast<std::uint8_t>(main_sequence.size())});
        record.append_range(main_sequence);
        record.append_range(bytes_from({1, 0, static_cast<std::uint8_t>(main_set.size())}));
        record.append_range(main_set);
        EXPECT_EQ(main->stream().config, record) << "no chroma format and depths after a Main profile's sets";
        const auto reread = media::h264::decoder::make(main->stream());
        ASSERT_TRUE(reread && reread->sequence()) << "rei's reader reads the record back";
        EXPECT_EQ(reread->sequence()->frames.width, 176U);
        EXPECT_EQ(reread->sequence()->frames.height, 112U);
    }

    TEST(media_h264, reads_the_chroma_position_its_vui_says_and_left_where_it_says_none) {
        const auto set = picture_set(0, 0);
        const auto tick = media::time_base{.numerator = 1, .denominator = 30};
        for (const auto& [chroma_type, siting] :
             std::to_array<std::pair<std::optional<std::uint32_t>, media::chroma_siting>>({
                 {std::nullopt, media::chroma_siting::left},
                 {0, media::chroma_siting::left},
                 {1, media::chroma_siting::center},
                 {2, media::chroma_siting::top_left},
                 {3, media::chroma_siting::top},
                 {4, media::chroma_siting::bottom_left},
                 {5, media::chroma_siting::bottom},
             })) {
            SCOPED_TRACE(chroma_type
                             .transform([](std::uint32_t type) -> std::string {
                                 return std::format("chroma_sample_loc_type {}", type);
                             })
                             .value_or("no VUI"));
            const auto sequence = sequence_set({.chroma_type = chroma_type});
            const auto read = media::h264::decoder::make({
                .codec = "h264",
                .config = record_of(sequence, set),
                .frames = {.siting = media::chroma_siting::unspecified},
            });
            ASSERT_TRUE(read) << read.error();
            ASSERT_TRUE(read->sequence());
            EXPECT_EQ(read->sequence()->frames.siting, siting);

            const auto encoder = media::h264::encoder::make({}, start_coded({sequence, set}), tick);
            ASSERT_TRUE(encoder) << encoder.error();
            EXPECT_EQ(encoder->stream().frames.siting, siting)
                << "an encoder's stream says what its SPS says";
        }

        const auto stated = media::h264::decoder::make({
            .codec = "h264",
            .config = record_of(sequence_set({.chroma_type = 2}), set),
            .frames = {.siting = media::chroma_siting::center},
        });
        ASSERT_TRUE(stated && stated->sequence());
        EXPECT_EQ(stated->sequence()->frames.siting, media::chroma_siting::center)
            << "a siting the container states stands, as its colour does";

        for (const auto clip : h264_clips) {
            SCOPED_TRACE(clip);
            const auto read = read_clip(std::string{clip} + ".mp4");
            EXPECT_EQ(read.video.frames.siting, media::chroma_siting::unspecified) << "MP4 says nothing";
            const auto decoder = media::h264::decoder::make(read.video);
            ASSERT_TRUE(decoder && decoder->sequence());
            EXPECT_EQ(decoder->sequence()->frames.siting, media::chroma_siting::left)
                << "a VUI without chroma_loc_info";
        }
        EXPECT_EQ(read_clip("h264_interleaved.mkv").video.frames.siting, media::chroma_siting::left)
            << "ffmpeg's ChromaSitingHorz 1 and ChromaSitingVert 2";
    }

    TEST(media_h264, an_encoder_frames_each_packet_as_a_reader_gives_it_with_four_byte_lengths_and_its_time) {
        const auto read = read_clip("h264_bframes.mp4");
        auto encoder = media::h264::encoder::make({}, parameter_sets_of(read.video),
                                                  {.numerator = 1, .denominator = 30});
        ASSERT_TRUE(encoder) << encoder.error();
        const auto key = encoder->plan(false).front();
        const auto inter = encoder->plan(false).front();

        const auto coded = [](const media::packet& packet,
                              std::span<const std::byte> start) -> std::vector<std::byte> {
            const auto units = detail::nal_units(packet.data, 4);
            EXPECT_TRUE(units) << units.error();
            auto stream = std::vector<std::byte>{};
            for (const auto& unit : units.value_or(std::vector<detail::nal_unit>{})) {
                stream.append_range(start);
                stream.append_range(unit.bytes);
            }

            return stream;
        };
        const auto four = bytes_from({0, 0, 0, 1});
        const auto three = bytes_from({0, 0, 1});
        ASSERT_TRUE(read.packets[0].key);
        ASSERT_FALSE(read.packets[1].key);

        const auto first = encoder->packet(coded(read.packets[0], four), key);
        ASSERT_TRUE(first) << first.error();
        EXPECT_EQ(first->data, read.packets[0].data);
        EXPECT_EQ(first->time, 0);
        EXPECT_EQ(first->decode_time, 0) << "nothing is reordered, so a picture is decoded at its time";
        EXPECT_EQ(first->duration, 1);
        EXPECT_TRUE(first->key);

        auto padded = coded(read.packets[1], three);
        padded.append_range(bytes_from({0, 0}));
        const auto second = encoder->packet(padded, inter);
        ASSERT_TRUE(second) << second.error();
        EXPECT_EQ(second->data, read.packets[1].data) << "three-byte start codes and trailing zeros";
        EXPECT_EQ(second->time, 1);
        EXPECT_EQ(second->decode_time, 1);
        EXPECT_FALSE(second->key);

        EXPECT_TRUE(has_error(encoder->packet({}, inter), media::error_code::invalid_data,
                              "the encoded picture at time 1 has 0 bytes and no slice"));
        EXPECT_TRUE(has_error(
            encoder->packet(start_coded({bytes_from({0x06, 0x05, 0x01, 0x00, 0x80})}), inter),
            media::error_code::invalid_data, "the encoded picture at time 1 has 9 bytes and no slice"));
        const auto inline_set = picture_set(0, 0);
        EXPECT_TRUE(has_error(
            encoder->packet(joined({start_coded({inline_set}), coded(read.packets[1], four)}).data, inter),
            media::error_code::invalid_data,
            "the encoded picture at time 1 holds a parameter set (NAL unit type 8) at offset 4, and "
            "its parameter sets are the record's"));
        EXPECT_TRUE(has_error(
            encoder->packet(bytes_from({0x65, 0x88, 0x80}), inter), media::error_code::invalid_data,
            "in the encoded picture at time 1, the Annex B stream doesn't begin with a start code"));
    }

    TEST(media_h264,
         an_encoder_maps_quality_onto_the_qp_range_and_refuses_settings_and_parameter_sets_by_name) {
        const auto sequence = [](std::uint32_t order_type,
                                 std::uint32_t references) -> std::vector<std::byte> {
            auto writer = bit_writer{};
            writer.bits(0x67, 8).bits(100, 8).bits(0, 8).bits(10, 8).golomb(0);
            writer.golomb(1).golomb(0).golomb(0).bits(0, 2).golomb(0).golomb(order_type);
            if (order_type == 1) {
                writer.bits(1, 1).golomb(0).golomb(0).golomb(0);
            }

            return writer.golomb(references).bits(0, 1).golomb(5).golomb(1).bits(0b1100, 4).nal();
        };
        const auto set_of = [](std::uint32_t sequence_id) -> std::vector<std::byte> {
            auto writer = bit_writer{};
            writer.bits(0x68, 8).golomb(0).golomb(sequence_id).bits(0b10, 2).golomb(0).golomb(0).golomb(0);
            return writer.bits(0, 3).golomb(0).golomb(0).golomb(0).bits(0, 3).nal();
        };
        const auto plain = sequence(2, 1);
        const auto set = set_of(0);
        const auto sets = start_coded({plain, set});
        const auto tick = media::time_base{.numerator = 1, .denominator = 30};

        const auto smallest = media::h264::encoder::make({}, sets, tick);
        ASSERT_TRUE(smallest) << smallest.error();
        EXPECT_EQ(smallest->stream().frames.width, 96U);
        EXPECT_EQ(smallest->stream().frames.height, 32U);

        const auto quantizer = [&](const media::h264& settings, std::uint32_t lowest,
                                   std::uint32_t highest) -> std::optional<std::uint32_t> {
            const auto made = media::h264::encoder::make(settings, sets, tick);
            EXPECT_TRUE(made) << made.error();
            return made ? made->qp(lowest, highest) : std::nullopt;
        };
        EXPECT_EQ(quantizer({.quality = 0}, 0, 51), 51U);
        EXPECT_EQ(quantizer({.quality = 50}, 0, 51), 25U);
        EXPECT_EQ(quantizer({}, 0, 51), 13U) << "the default quality, 75";
        EXPECT_EQ(quantizer({.quality = 100}, 0, 51), 0U);
        EXPECT_EQ(quantizer({.quality = 0}, 10, 40), 40U);
        EXPECT_EQ(quantizer({.quality = 100}, 10, 40), 10U);
        EXPECT_EQ(quantizer({.quality = 80, .bitrate = 4'000'000}, 0, 51), std::nullopt)
            << "a bitrate hands the QP to rate control";
        auto previous = 52U;
        for (auto quality = 0U; quality <= 100; quality++) {
            const auto chosen =
                quantizer({.quality = static_cast<std::uint8_t>(quality)}, 0, 51).value_or(52);
            EXPECT_LE(chosen, previous) << "quality " << quality;
            previous = chosen;
        }

        EXPECT_TRUE(media::h264::encoder::make({.key_interval = 1U << 30}, sets, tick));
        const auto refused = std::to_array<std::tuple<media::h264, media::time_base, std::string_view>>({
            {{.quality = 101}, tick, "h264's quality goes from 0 to 100, and 101 was asked"},
            {{.bitrate = 0}, tick, "h264's bitrate is at least 1 bit a second, and 0 was asked"},
            {{.key_interval = 0}, tick, "h264's key frame interval goes from 1 to 1073741824 frames"},
            {{.key_interval = (1U << 30) + 1}, tick, "and 1073741825 was asked"},
            {{}, {.numerator = 1, .denominator = 0}, "a frame lasts 1/0 s, which is no time"},
            {
                {},
                {.numerator = 2'147'483'647, .denominator = 2'147'483'648},
                "by a time_scale of twice its numerator, which 32 bits don't hold",
            },
        });
        EXPECT_TRUE(media::h264::encoder::make({}, sets, {.numerator = 1, .denominator = 2'147'483'647}));
        for (const auto& [settings, given, mentioned] : refused) {
            EXPECT_TRUE(has_error(media::h264::encoder::make(settings, sets, given),
                                  media::error_code::invalid_argument, mentioned));
        }

        const auto sei = bytes_from({0x06, 0x05, 0x01, 0x00, 0x80});
        const auto faulty =
            std::to_array<std::tuple<std::vector<std::byte>, std::error_code, std::string_view>>({
                {{}, media::error_code::invalid_data, "the encoder's parameter sets hold 0 SPS and 0 PPS"},
                {start_coded({plain}), media::error_code::invalid_data, "hold 1 SPS and 0 PPS"},
                {start_coded({plain, plain, set}), media::error_code::invalid_data, "hold 2 SPS and 1 PPS"},
                {
                    start_coded({plain, sei, set}),
                    media::error_code::invalid_data,
                    "the encoder's parameter sets hold a NAL unit of type 6 at offset",
                },
                {
                    plain,
                    media::error_code::invalid_data,
                    "in the encoder's parameter sets, the Annex B stream doesn't begin with a start code",
                },
                {
                    start_coded({plain, set_of(1)}),
                    media::error_code::invalid_data,
                    "the encoder's PPS refers to SPS 1, and its SPS is 0",
                },
                {
                    start_coded({sequence(1, 1), set}),
                    media::error_code::not_supported,
                    "the encoder's SPS has pic_order_cnt_type 1 and max_num_ref_frames 1",
                },
                {
                    start_coded({sequence(2, 0), set}),
                    media::error_code::not_supported,
                    "has pic_order_cnt_type 2 and max_num_ref_frames 0",
                },
                {
                    start_coded({sequence_set({.profile = 88}), set}),
                    media::error_code::not_supported,
                    "in the encoder's parameter sets, the SPS at offset 4 has profile_idc 88",
                },
            });
        for (const auto& [given, code, mentioned] : faulty) {
            EXPECT_TRUE(has_error(media::h264::encoder::make({}, given, tick), code, mentioned));
        }
    }
} // namespace rei::media::tests
