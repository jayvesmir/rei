#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <map>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <string_view>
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

                const auto decode = std::ranges::find_if(
                    *made, &std::optional<media::h264::decode>::has_value, &media::h264::picture::decode);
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
} // namespace rei::media::tests
