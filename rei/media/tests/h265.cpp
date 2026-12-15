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

#include <vk_video/vulkan_video_codec_h265std_decode.h>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/clips.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/h265.hpp"

namespace rei::media::tests {
    namespace {
        static_assert(media::video_codec<media::h265>);
        static_assert(std::movable<media::h265::decoder> && !std::copyable<media::h265::decoder>);

        constexpr auto h265_clips = std::to_array<std::string_view>({"h265_10bit", "h265_tools"});

        using sequence_field = std::function<std::int64_t(const media::h265::sequence&, const element&)>;
        using set_field = std::function<std::int64_t(const media::h265::picture_set&, const element&)>;

        constexpr auto levels =
            std::to_array<std::int64_t>({30, 60, 63, 90, 93, 120, 123, 150, 153, 156, 180, 183, 186});

        const auto video_fields = std::map<std::string_view, sequence_field>{
            {
                "general_tier_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.video.profile.flags.general_tier_flag;
                },
            },
            {
                "general_profile_idc",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.video.profile.general_profile_idc;
                },
            },
            {
                "general_progressive_source_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.video.profile.flags.general_progressive_source_flag;
                },
            },
            {
                "general_interlaced_source_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.video.profile.flags.general_interlaced_source_flag;
                },
            },
            {
                "general_non_packed_constraint_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.video.profile.flags.general_non_packed_constraint_flag;
                },
            },
            {
                "general_frame_only_constraint_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.video.profile.flags.general_frame_only_constraint_flag;
                },
            },
            {
                "general_level_idc",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return levels.at(seq.video.profile.general_level_idc);
                },
            },
            {
                "vps_video_parameter_set_id",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.video.header.vps_video_parameter_set_id;
                },
            },
            {
                "vps_max_sub_layers_minus1",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.video.header.vps_max_sub_layers_minus1;
                },
            },
            {
                "vps_temporal_id_nesting_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.video.header.flags.vps_temporal_id_nesting_flag;
                },
            },
            {
                "vps_sub_layer_ordering_info_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.video.header.flags.vps_sub_layer_ordering_info_present_flag;
                },
            },
            {
                "vps_max_dec_pic_buffering_minus1",
                [](const auto& seq, const auto& coded) -> std::int64_t {
                    return seq.video.buffering.max_dec_pic_buffering_minus1[coded.indices.at(0)];
                },
            },
            {
                "vps_max_num_reorder_pics",
                [](const auto& seq, const auto& coded) -> std::int64_t {
                    return seq.video.buffering.max_num_reorder_pics[coded.indices.at(0)];
                },
            },
            {
                "vps_max_latency_increase_plus1",
                [](const auto& seq, const auto& coded) -> std::int64_t {
                    return seq.video.buffering.max_latency_increase_plus1[coded.indices.at(0)];
                },
            },
            {
                "vps_timing_info_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.video.header.flags.vps_timing_info_present_flag;
                },
            },
            {
                "vps_num_units_in_tick",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.video.header.vps_num_units_in_tick;
                },
            },
            {
                "vps_time_scale",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.video.header.vps_time_scale; },
            },
            {
                "vps_poc_proportional_to_timing_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.video.header.flags.vps_poc_proportional_to_timing_flag;
                },
            },
            {
                "vps_num_ticks_poc_diff_one_minus1",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.video.header.vps_num_ticks_poc_diff_one_minus1;
                },
            },
        };

        const auto sequence_fields = std::map<std::string_view, sequence_field>{
            {
                "general_tier_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.profile.flags.general_tier_flag;
                },
            },
            {
                "general_profile_idc",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.profile.general_profile_idc; },
            },
            {
                "general_progressive_source_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.profile.flags.general_progressive_source_flag;
                },
            },
            {
                "general_interlaced_source_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.profile.flags.general_interlaced_source_flag;
                },
            },
            {
                "general_non_packed_constraint_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.profile.flags.general_non_packed_constraint_flag;
                },
            },
            {
                "general_frame_only_constraint_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.profile.flags.general_frame_only_constraint_flag;
                },
            },
            {
                "general_level_idc",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return levels.at(seq.profile.general_level_idc);
                },
            },
            {
                "sps_video_parameter_set_id",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.sps_video_parameter_set_id;
                },
            },
            {
                "sps_max_sub_layers_minus1",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.sps_max_sub_layers_minus1;
                },
            },
            {
                "sps_temporal_id_nesting_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.sps_temporal_id_nesting_flag;
                },
            },
            {
                "sps_seq_parameter_set_id",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.sps_seq_parameter_set_id;
                },
            },
            {
                "chroma_format_idc",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.chroma_format_idc; },
            },
            {
                "separate_colour_plane_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.separate_colour_plane_flag;
                },
            },
            {
                "pic_width_in_luma_samples",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.pic_width_in_luma_samples;
                },
            },
            {
                "pic_height_in_luma_samples",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.pic_height_in_luma_samples;
                },
            },
            {
                "conformance_window_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.conformance_window_flag;
                },
            },
            {
                "conf_win_left_offset",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.conf_win_left_offset; },
            },
            {
                "conf_win_right_offset",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.conf_win_right_offset; },
            },
            {
                "conf_win_top_offset",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.conf_win_top_offset; },
            },
            {
                "conf_win_bottom_offset",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.conf_win_bottom_offset;
                },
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
                "log2_max_pic_order_cnt_lsb_minus4",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.log2_max_pic_order_cnt_lsb_minus4;
                },
            },
            {
                "sps_sub_layer_ordering_info_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.sps_sub_layer_ordering_info_present_flag;
                },
            },
            {
                "sps_max_dec_pic_buffering_minus1",
                [](const auto& seq, const auto& coded) -> std::int64_t {
                    return seq.buffering.max_dec_pic_buffering_minus1[coded.indices.at(0)];
                },
            },
            {
                "sps_max_num_reorder_pics",
                [](const auto& seq, const auto& coded) -> std::int64_t {
                    return seq.buffering.max_num_reorder_pics[coded.indices.at(0)];
                },
            },
            {
                "sps_max_latency_increase_plus1",
                [](const auto& seq, const auto& coded) -> std::int64_t {
                    return seq.buffering.max_latency_increase_plus1[coded.indices.at(0)];
                },
            },
            {
                "log2_min_luma_coding_block_size_minus3",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.log2_min_luma_coding_block_size_minus3;
                },
            },
            {
                "log2_diff_max_min_luma_coding_block_size",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.log2_diff_max_min_luma_coding_block_size;
                },
            },
            {
                "log2_min_luma_transform_block_size_minus2",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.log2_min_luma_transform_block_size_minus2;
                },
            },
            {
                "log2_diff_max_min_luma_transform_block_size",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.log2_diff_max_min_luma_transform_block_size;
                },
            },
            {
                "max_transform_hierarchy_depth_inter",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.max_transform_hierarchy_depth_inter;
                },
            },
            {
                "max_transform_hierarchy_depth_intra",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.max_transform_hierarchy_depth_intra;
                },
            },
            {
                "scaling_list_enabled_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.scaling_list_enabled_flag;
                },
            },
            {
                "sps_scaling_list_data_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.sps_scaling_list_data_present_flag;
                },
            },
            {
                "amp_enabled_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.amp_enabled_flag;
                },
            },
            {
                "sample_adaptive_offset_enabled_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.sample_adaptive_offset_enabled_flag;
                },
            },
            {
                "pcm_enabled_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.pcm_enabled_flag;
                },
            },
            {
                "pcm_sample_bit_depth_luma_minus1",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.pcm_sample_bit_depth_luma_minus1;
                },
            },
            {
                "pcm_sample_bit_depth_chroma_minus1",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.pcm_sample_bit_depth_chroma_minus1;
                },
            },
            {
                "log2_min_pcm_luma_coding_block_size_minus3",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.log2_min_pcm_luma_coding_block_size_minus3;
                },
            },
            {
                "log2_diff_max_min_pcm_luma_coding_block_size",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.log2_diff_max_min_pcm_luma_coding_block_size;
                },
            },
            {
                "pcm_loop_filter_disabled_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.pcm_loop_filter_disabled_flag;
                },
            },
            {
                "num_short_term_ref_pic_sets",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.num_short_term_ref_pic_sets;
                },
            },
            {
                "long_term_ref_pics_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.long_term_ref_pics_present_flag;
                },
            },
            {
                "num_long_term_ref_pics_sps",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.num_long_term_ref_pics_sps;
                },
            },
            {
                "lt_ref_pic_poc_lsb_sps",
                [](const auto& seq, const auto& coded) -> std::int64_t {
                    return seq.long_term.lt_ref_pic_poc_lsb_sps[coded.indices.at(0)];
                },
            },
            {
                "used_by_curr_pic_lt_sps_flag",
                [](const auto& seq, const auto& coded) -> std::int64_t {
                    return (seq.long_term.used_by_curr_pic_lt_sps_flag >> coded.indices.at(0)) & 1U;
                },
            },
            {
                "sps_temporal_mvp_enabled_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.sps_temporal_mvp_enabled_flag;
                },
            },
            {
                "strong_intra_smoothing_enabled_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.strong_intra_smoothing_enabled_flag;
                },
            },
            {
                "vui_parameters_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.vui_parameters_present_flag;
                },
            },
            {
                "sps_extension_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.sps_extension_present_flag;
                },
            },
            {
                "sps_range_extension_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.sps_range_extension_flag;
                },
            },
            {
                "sps_scc_extension_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.sps_scc_extension_flag;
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
                    return seq.vui.flags.colour_description_present_flag;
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
                [](const auto& seq, const auto&) -> std::int64_t { return seq.vui.matrix_coeffs; },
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
                "neutral_chroma_indication_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.neutral_chroma_indication_flag;
                },
            },
            {
                "field_seq_flag",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.vui.flags.field_seq_flag; },
            },
            {
                "frame_field_info_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.frame_field_info_present_flag;
                },
            },
            {
                "default_display_window_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.default_display_window_flag;
                },
            },
            {
                "def_disp_win_left_offset",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.vui.def_disp_win_left_offset; },
            },
            {
                "def_disp_win_right_offset",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.def_disp_win_right_offset;
                },
            },
            {
                "def_disp_win_top_offset",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.vui.def_disp_win_top_offset; },
            },
            {
                "def_disp_win_bottom_offset",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.def_disp_win_bottom_offset;
                },
            },
            {
                "vui_timing_info_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.vui_timing_info_present_flag;
                },
            },
            {
                "vui_num_units_in_tick",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.vui.vui_num_units_in_tick; },
            },
            {
                "vui_time_scale",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.vui.vui_time_scale; },
            },
            {
                "vui_poc_proportional_to_timing_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.vui_poc_proportional_to_timing_flag;
                },
            },
            {
                "vui_num_ticks_poc_diff_one_minus1",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.vui_num_ticks_poc_diff_one_minus1;
                },
            },
            {
                "vui_hrd_parameters_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.vui_hrd_parameters_present_flag;
                },
            },
            {
                "bitstream_restriction_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.bitstream_restriction_flag;
                },
            },
            {
                "tiles_fixed_structure_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.tiles_fixed_structure_flag;
                },
            },
            {
                "motion_vectors_over_pic_boundaries_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.motion_vectors_over_pic_boundaries_flag;
                },
            },
            {
                "restricted_ref_pic_lists_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.flags.restricted_ref_pic_lists_flag;
                },
            },
            {
                "min_spatial_segmentation_idc",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.min_spatial_segmentation_idc;
                },
            },
            {
                "max_bytes_per_pic_denom",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.vui.max_bytes_per_pic_denom; },
            },
            {
                "max_bits_per_min_cu_denom",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.max_bits_per_min_cu_denom;
                },
            },
            {
                "log2_max_mv_length_horizontal",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.log2_max_mv_length_horizontal;
                },
            },
            {
                "log2_max_mv_length_vertical",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.vui.log2_max_mv_length_vertical;
                },
            },
        };

        const auto set_fields = std::map<std::string_view, set_field>{
            {
                "pps_pic_parameter_set_id",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.pps_pic_parameter_set_id;
                },
            },
            {
                "pps_seq_parameter_set_id",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.pps_seq_parameter_set_id;
                },
            },
            {
                "dependent_slice_segments_enabled_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.dependent_slice_segments_enabled_flag;
                },
            },
            {
                "output_flag_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.output_flag_present_flag;
                },
            },
            {
                "num_extra_slice_header_bits",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.num_extra_slice_header_bits;
                },
            },
            {
                "sign_data_hiding_enabled_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.sign_data_hiding_enabled_flag;
                },
            },
            {
                "cabac_init_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.cabac_init_present_flag;
                },
            },
            {
                "num_ref_idx_l0_default_active_minus1",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.num_ref_idx_l0_default_active_minus1;
                },
            },
            {
                "num_ref_idx_l1_default_active_minus1",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.num_ref_idx_l1_default_active_minus1;
                },
            },
            {
                "init_qp_minus26",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.init_qp_minus26; },
            },
            {
                "constrained_intra_pred_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.constrained_intra_pred_flag;
                },
            },
            {
                "transform_skip_enabled_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.transform_skip_enabled_flag;
                },
            },
            {
                "cu_qp_delta_enabled_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.cu_qp_delta_enabled_flag;
                },
            },
            {
                "diff_cu_qp_delta_depth",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.diff_cu_qp_delta_depth;
                },
            },
            {
                "pps_cb_qp_offset",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.pps_cb_qp_offset; },
            },
            {
                "pps_cr_qp_offset",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.pps_cr_qp_offset; },
            },
            {
                "pps_slice_chroma_qp_offsets_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.pps_slice_chroma_qp_offsets_present_flag;
                },
            },
            {
                "weighted_pred_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.weighted_pred_flag;
                },
            },
            {
                "weighted_bipred_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.weighted_bipred_flag;
                },
            },
            {
                "transquant_bypass_enabled_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.transquant_bypass_enabled_flag;
                },
            },
            {
                "tiles_enabled_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.tiles_enabled_flag;
                },
            },
            {
                "entropy_coding_sync_enabled_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.entropy_coding_sync_enabled_flag;
                },
            },
            {
                "num_tile_columns_minus1",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.num_tile_columns_minus1;
                },
            },
            {
                "num_tile_rows_minus1",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.num_tile_rows_minus1; },
            },
            {
                "uniform_spacing_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.uniform_spacing_flag;
                },
            },
            {
                "loop_filter_across_tiles_enabled_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.loop_filter_across_tiles_enabled_flag;
                },
            },
            {
                "pps_loop_filter_across_slices_enabled_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.pps_loop_filter_across_slices_enabled_flag;
                },
            },
            {
                "deblocking_filter_control_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.deblocking_filter_control_present_flag;
                },
            },
            {
                "deblocking_filter_override_enabled_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.deblocking_filter_override_enabled_flag;
                },
            },
            {
                "pps_deblocking_filter_disabled_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.pps_deblocking_filter_disabled_flag;
                },
            },
            {
                "pps_beta_offset_div2",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.pps_beta_offset_div2; },
            },
            {
                "pps_tc_offset_div2",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.pps_tc_offset_div2; },
            },
            {
                "pps_scaling_list_data_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.pps_scaling_list_data_present_flag;
                },
            },
            {
                "lists_modification_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.lists_modification_present_flag;
                },
            },
            {
                "log2_parallel_merge_level_minus2",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.log2_parallel_merge_level_minus2;
                },
            },
            {
                "slice_segment_header_extension_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.slice_segment_header_extension_present_flag;
                },
            },
            {
                "pps_extension_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.pps_extension_present_flag;
                },
            },
            {
                "pps_range_extension_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.pps_range_extension_flag;
                },
            },
            {
                "column_width_minus1",
                [](const auto& seq, const auto& coded) -> std::int64_t {
                    return seq.header.column_width_minus1[coded.indices.at(0)];
                },
            },
            {
                "row_height_minus1",
                [](const auto& seq, const auto& coded) -> std::int64_t {
                    return seq.header.row_height_minus1[coded.indices.at(0)];
                },
            },
        };

        constexpr auto not_held = std::to_array<std::string_view>({
            "nal_unit_type",
            "nuh_layer_id",
            "nuh_temporal_id_plus1",
            "general_profile_space",
            "general_profile_compatibility_flag",
            "general_reserved_zero_7bits",
            "general_reserved_zero_35bits",
            "general_reserved_zero_43bits",
            "general_one_picture_only_constraint_flag",
            "general_inbld_flag",
            "general_reserved_zero_bit",
            "vps_base_layer_internal_flag",
            "vps_base_layer_available_flag",
            "vps_max_layers_minus1",
            "vps_reserved_0xffff_16bits",
            "vps_max_layer_id",
            "vps_num_layer_sets_minus1",
            "vps_extension_flag",
            "first_slice_segment_in_pic_flag",
            "no_output_of_prior_pics_flag",
            "slice_segment_address",
            "dependent_slice_segment_flag",
            "slice_type",
            "num_negative_pics",
            "num_positive_pics",
            "delta_poc_s0_minus1",
            "used_by_curr_pic_s0_flag",
            "delta_poc_s1_minus1",
            "used_by_curr_pic_s1_flag",
            "slice_temporal_mvp_enabled_flag",
            "slice_sao_luma_flag",
            "slice_sao_chroma_flag",
            "num_ref_idx_active_override_flag",
            "num_ref_idx_l0_active_minus1",
            "num_ref_idx_l1_active_minus1",
            "mvd_l1_zero_flag",
            "collocated_from_l0_flag",
            "collocated_ref_idx",
            "luma_log2_weight_denom",
            "delta_chroma_log2_weight_denom",
            "luma_weight_l0_flag",
            "chroma_weight_l0_flag",
            "delta_luma_weight_l0",
            "luma_offset_l0",
            "delta_chroma_weight_l0",
            "delta_chroma_offset_l0",
            "five_minus_max_num_merge_cand",
            "slice_qp_delta",
            "slice_loop_filter_across_slices_enabled_flag",
            "num_entry_point_offsets",
            "offset_len_minus1",
            "entry_point_offset_minus1",
        });

        auto check(const unit& coded_unit, const std::map<std::string_view, sequence_field>& fields,
                   const media::h265::sequence& sequence) -> void {
            for (const auto& coded : coded_unit.elements) {
                SCOPED_TRACE(coded.name);
                const auto field = fields.find(coded.name);
                if (field != fields.end()) {
                    EXPECT_EQ(field->second(sequence, coded), coded.value);
                } else {
                    EXPECT_TRUE(std::ranges::contains(not_held, coded.name))
                        << "no table entry for this element";
                }
            }
        }

        auto check_set(const unit& coded_unit, const media::h265::sequence& sequence) -> void {
            const auto set_id = value_of(coded_unit, "pps_pic_parameter_set_id").value_or(-1);
            const auto set = std::ranges::find_if(
                sequence.picture_sets, [&](const media::h265::picture_set& each) -> bool {
                    return std::cmp_equal(each.header.pps_pic_parameter_set_id, set_id);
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
        }

        auto golomb_bits(std::int64_t value) -> std::int64_t {
            return (2 * static_cast<std::int64_t>(std::bit_width(static_cast<std::uint64_t>(value + 1)))) - 1;
        }

        auto with_byte(media::video_stream stream, std::size_t offset, std::uint8_t value)
            -> media::video_stream {
            stream.config[offset] = std::byte{value};
            return stream;
        }

        auto annex_b(std::span<const std::byte> prefixed) -> std::vector<std::byte> {
            auto started = std::vector<std::byte>{};
            for (auto offset = 0uz; offset + 4 <= prefixed.size();) {
                auto size = 0uz;
                for (const auto part : prefixed.subspan(offset, 4)) {
                    size = (size << 8) | std::to_integer<std::size_t>(part);
                }
                started.append_range(bytes_from({0, 0, 0, 1}));
                started.append_range(prefixed.subspan(offset + 4, size));
                offset += 4 + size;
            }

            return started;
        }

        auto distinct_sets(std::optional<std::uint32_t> chroma_type = std::nullopt)
            -> std::vector<std::byte> {
            const auto unit_header = [](std::uint32_t type) -> bit_writer {
                auto writer = bit_writer{};
                writer.bits(type << 1U, 8).bits(1, 8);
                return writer;
            };
            const auto profile_tier_level = [](bit_writer& writer) -> void {
                writer.bits(1, 8)
                    .bits(0x60000000, 32)
                    .bits(9, 4)
                    .bits(0, 32)
                    .bits(0, 12)
                    .bits(30, 8)
                    .bits(0, 16);
            };

            auto video = unit_header(32);
            video.bits(1, 4).bits(3, 2).bits(0, 6).bits(1, 3).bits(0, 1).bits(0xffff, 16);
            profile_tier_level(video);
            video.bits(1, 1).golomb(2).golomb(0).golomb(0).golomb(2).golomb(0).golomb(0);
            video.bits(0, 6).golomb(0).bits(0, 2);

            auto sequence = unit_header(33);
            sequence.bits(1, 4).bits(1, 3).bits(0, 1);
            profile_tier_level(sequence);
            sequence.golomb(2).golomb(1).golomb(64).golomb(64).bits(0, 1).golomb(0).golomb(0).golomb(4);
            sequence.bits(1, 1).golomb(2).golomb(0).golomb(0).golomb(2).golomb(0).golomb(0);
            sequence.golomb(0).golomb(3).golomb(0).golomb(3).golomb(0).golomb(0).bits(0, 4);
            sequence.golomb(0).bits(0, 3).bits(1, 1).bits(0, 3).bits(chroma_type ? 1 : 0, 1);
            if (chroma_type) {
                sequence.golomb(*chroma_type).golomb(0);
            }
            sequence.bits(0, 5).bits(1, 1).bits(0, 3);
            sequence.golomb(5).golomb(0).golomb(0).golomb(15).golomb(15).bits(0, 1);

            auto picture = unit_header(34);
            picture.golomb(3).golomb(2).bits(0, 7).golomb(0).golomb(0).golomb(0).bits(0, 3).golomb(0).golomb(
                0);
            picture.bits(0, 10).golomb(0).bits(0, 2);

            const auto start = bytes_from({0, 0, 0, 1});
            return joined({start, video.nal(), start, sequence.nal(), start, picture.nal()}).data;
        }
    } // namespace

    TEST(media_h265, fills_the_std_structures_with_every_element_the_trace_holds) {
        for (const auto name : h265_clips) {
            SCOPED_TRACE(name);
            const auto read = read_clip(std::string{name} + ".mp4");
            const auto headers = read_trace(name);
            auto decoder = media::h265::decoder::make(read.video);
            ASSERT_TRUE(decoder) << decoder.error();
            ASSERT_TRUE(decoder->sequence());

            const auto check_unit = [&](const unit& coded_unit,
                                        const media::h265::sequence& sequence) -> void {
                if (coded_unit.type == "vps") {
                    check(coded_unit, video_fields, sequence);
                } else if (coded_unit.type == "sps") {
                    check(coded_unit, sequence_fields, sequence);
                } else if (coded_unit.type == "pps") {
                    check_set(coded_unit, sequence);
                }
            };
            for (const auto& coded_unit : headers.extradata) {
                check_unit(coded_unit, *decoder->sequence());
            }

            ASSERT_EQ(headers.packets.size(), read.packets.size());
            for (auto i = 0uz; i < read.packets.size(); i++) {
                SCOPED_TRACE(std::format("packet {}", i));
                const auto made = decoder->decode(read.packets[i]);
                ASSERT_TRUE(made) << made.error();

                const auto decode = std::ranges::find_if(
                    *made, &std::optional<media::h265::decode>::has_value, &media::h265::picture::decode);
                ASSERT_NE(decode, made->end()) << "every packet holds one picture";
                const auto& info = decode->decode->info;
                const auto& sequence = *decoder->sequence();
                const auto lsb_mask = (1 << (sequence.header.log2_max_pic_order_cnt_lsb_minus4 + 4)) - 1;
                auto segments = 0uz;
                for (const auto& coded_unit : headers.packets[i]) {
                    check_unit(coded_unit, sequence);
                    if (coded_unit.type != "slice") {
                        continue;
                    }

                    segments++;
                    EXPECT_EQ(value_of(coded_unit, "slice_pic_parameter_set_id"),
                              info.pps_pic_parameter_set_id);
                    EXPECT_EQ(value_of(coded_unit, "slice_pic_order_cnt_lsb").value_or(0),
                              info.PicOrderCntVal & lsb_mask);
                    if (const auto chosen = value_of(coded_unit, "short_term_ref_pic_set_sps_flag")) {
                        EXPECT_EQ(*chosen, info.flags.short_term_ref_pic_set_sps_flag);
                    }
                    for (const auto& coded : coded_unit.elements) {
                        const auto held = coded.name == "slice_pic_parameter_set_id" ||
                                          coded.name == "slice_pic_order_cnt_lsb" ||
                                          coded.name == "short_term_ref_pic_set_sps_flag";
                        EXPECT_TRUE(held || std::ranges::contains(not_held, coded.name))
                            << "no table entry for " << coded.name;
                    }
                }
                EXPECT_EQ(decode->decode->slices.size(), segments);
            }
        }
    }

    TEST(media_h265, references_order_counts_and_output_follow_a_model_replayed_from_the_trace) {
        for (const auto name : h265_clips) {
            SCOPED_TRACE(name);
            const auto read = read_clip(std::string{name} + ".mp4");
            const auto headers = read_trace(name);
            auto decoder = media::h265::decoder::make(read.video);
            ASSERT_TRUE(decoder) << decoder.error();

            auto decoded_orders = std::set<std::int64_t>{};
            auto owners = std::array<std::optional<std::int32_t>, 17>{};
            auto results = std::vector<std::vector<media::h265::picture>>{};
            for (auto i = 0uz; i < read.packets.size(); i++) {
                SCOPED_TRACE(std::format("packet {}", i));
                auto made = decoder->decode(read.packets[i]);
                ASSERT_TRUE(made) << made.error();

                const auto& slice = *std::ranges::find(headers.packets[i], "slice", &unit::type);
                const auto nal_type = value_of(slice, "nal_unit_type").value();
                for (const auto& picture : *made) {
                    if (!picture.decode) {
                        continue;
                    }

                    const auto& info = picture.decode->info;
                    const auto order = info.PicOrderCntVal;
                    EXPECT_EQ(info.flags.IrapPicFlag, nal_type >= 16 && nal_type <= 23);
                    EXPECT_EQ(info.flags.IdrPicFlag, nal_type == 19 || nal_type == 20);
                    ASSERT_EQ(value_of(slice, "short_term_ref_pic_set_sps_flag").value_or(0), 0)
                        << "the model knows sets coded in the slice only";
                    EXPECT_EQ(value_of(slice, "inter_ref_pic_set_prediction_flag").value_or(0), 0)
                        << "the model knows sets without prediction only";

                    auto before = std::vector<std::int64_t>{};
                    auto after = std::vector<std::int64_t>{};
                    auto listed = std::set<std::int64_t>{};
                    auto bits = std::int64_t{};
                    if (nal_type != 19 && nal_type != 20) {
                        const auto negative = value_of(slice, "num_negative_pics").value_or(0);
                        const auto positive = value_of(slice, "num_positive_pics").value_or(0);
                        bits = golomb_bits(negative) + golomb_bits(positive);
                        auto delta = std::int64_t{};
                        for (auto j = 0; j < negative; j++) {
                            const auto step =
                                value_of(slice, "delta_poc_s0_minus1", static_cast<std::size_t>(j)).value();
                            delta -= step + 1;
                            bits += golomb_bits(step) + 1;
                            listed.insert(order + delta);
                            if (value_of(slice, "used_by_curr_pic_s0_flag", static_cast<std::size_t>(j)) ==
                                1) {
                                before.push_back(order + delta);
                            }
                        }
                        delta = 0;
                        for (auto j = 0; j < positive; j++) {
                            const auto step =
                                value_of(slice, "delta_poc_s1_minus1", static_cast<std::size_t>(j)).value();
                            delta += step + 1;
                            bits += golomb_bits(step) + 1;
                            listed.insert(order + delta);
                            if (value_of(slice, "used_by_curr_pic_s1_flag", static_cast<std::size_t>(j)) ==
                                1) {
                                after.push_back(order + delta);
                            }
                        }
                    }
                    EXPECT_EQ(info.NumBitsForSTRefPicSetInSlice, bits);

                    const auto orders_of =
                        [&](std::span<const std::uint8_t> slots) -> std::vector<std::int64_t> {
                        return slots | std::views::take_while([](std::uint8_t slot) -> bool {
                                   return slot != STD_VIDEO_H265_NO_REFERENCE_PICTURE;
                               }) |
                               std::views::transform([&](std::uint8_t slot) -> std::int64_t {
                                   return owners.at(slot).value_or(-1);
                               }) |
                               std::ranges::to<std::vector>();
                    };
                    EXPECT_EQ(orders_of(info.RefPicSetStCurrBefore), before);
                    EXPECT_EQ(orders_of(info.RefPicSetStCurrAfter), after);
                    EXPECT_EQ(orders_of(info.RefPicSetLtCurr), std::vector<std::int64_t>{});

                    auto expected = std::set<std::int64_t>{};
                    std::ranges::set_intersection(listed, decoded_orders,
                                                  std::inserter(expected, expected.end()));
                    EXPECT_EQ(picture.decode->references |
                                  std::views::transform(
                                      [&](const media::h265::reference& reference) -> std::int64_t {
                                          EXPECT_EQ(owners.at(reference.slot), reference.info.PicOrderCntVal);
                                          return reference.info.PicOrderCntVal;
                                      }) |
                                  std::ranges::to<std::set>(),
                              expected);

                    if (nal_type == 19 || nal_type == 20) {
                        decoded_orders.clear();
                    }
                    decoded_orders.insert(order);
                    owners.at(picture.slot) = order;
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

    TEST(media_h265,
         takes_parameter_sets_from_the_record_or_the_stream_and_starts_a_new_sequence_at_an_irap_picture) {
        const auto tools = read_clip("h265_tools.mp4");
        const auto deep = read_clip("h265_10bit.mp4");
        auto configured = media::h265::decoder::make(tools.video);
        ASSERT_TRUE(configured) << configured.error();
        EXPECT_EQ(configured->sequence()->frames.format, media::frame_format::nv12);

        auto bare_stream = tools.video;
        bare_stream.config.resize(23);
        bare_stream.config[22] = std::byte{};
        auto bare = media::h265::decoder::make(bare_stream);
        ASSERT_TRUE(bare) << bare.error();
        EXPECT_FALSE(bare->sequence());
        EXPECT_TRUE(has_error(bare->decode(tools.packets[0]), media::error_code::invalid_data,
                              "refers to PPS 0, which the stream hasn't sent"));

        const auto sets = hevc_sets(tools.video.config);
        const auto from_config = configured->decode(tools.packets[0]);
        const auto from_stream = bare->decode(joined({sets, tools.packets[0].data}));
        ASSERT_TRUE(from_config) << from_config.error();
        ASSERT_TRUE(from_stream) << from_stream.error();
        EXPECT_FALSE(from_config->front().new_sequence);
        EXPECT_TRUE(from_stream->front().new_sequence);
        const auto repeated = bare->decode(joined({sets, tools.packets[1].data}));
        ASSERT_TRUE(repeated) << repeated.error();
        EXPECT_FALSE(repeated->front().new_sequence) << "sets sent again unchanged change nothing";

        const auto switched =
            configured->decode(joined({hevc_sets(deep.video.config), deep.packets[0].data}));
        ASSERT_TRUE(switched) << switched.error();
        EXPECT_TRUE(switched->front().new_sequence);
        EXPECT_EQ(configured->sequence()->frames.format, media::frame_format::p010);
        EXPECT_TRUE(std::ranges::any_of(*switched, [](const media::h265::picture& picture) -> bool {
            return picture.shown && !picture.decode;
        })) << "the IDR picture first gives what the earlier sequence left waiting";

        EXPECT_TRUE(has_error(configured->decode(joined({deep.packets[1].data, sets})),
                              media::error_code::invalid_data, "follows the picture's slices"));
    }

    TEST(media_h265, refuses_other_profiles_and_bad_records_and_skips_other_layers) {
        const auto read = read_clip("h265_tools.mp4");
        const auto& config = read.video.config;
        auto offset = 23uz;
        auto profile_at = 0uz;
        for (auto array = 0U; array < std::to_integer<std::uint32_t>(config[22]); array++) {
            const auto type = std::to_integer<std::uint32_t>(config[offset]) & 0x3f;
            const auto count = (std::to_integer<std::size_t>(config[offset + 1]) << 8) |
                               std::to_integer<std::size_t>(config[offset + 2]);
            offset += 3;
            for (auto i = 0uz; i < count; i++) {
                const auto size = (std::to_integer<std::size_t>(config[offset]) << 8) |
                                  std::to_integer<std::size_t>(config[offset + 1]);
                if (type == 33) {
                    profile_at = offset + 2 + 3;
                }
                offset += 2 + size;
            }
        }
        ASSERT_NE(profile_at, 0uz);
        const auto profile = std::to_integer<std::uint8_t>(config[profile_at]) & 0xe0;
        const auto window = std::span{config}.subspan(profile_at + 11, 6);
        const auto level_at =
            profile_at + 11 +
            static_cast<std::size_t>(std::ranges::find(window, std::byte{30}) - window.begin());
        ASSERT_LT(level_at, profile_at + 17) << "level 1 sits after the flags and their escape bytes";

        const auto refused =
            std::to_array<std::tuple<media::video_stream, media::error_code, std::string_view>>({
                {
                    with_byte(with_byte(read.video, profile_at, profile | 4), profile_at + 1, 0x08),
                    media::error_code::not_supported,
                    "general_profile_idc 4 and no compatibility flag",
                },
                {
                    with_byte(with_byte(read.video, profile_at, profile | 9), profile_at + 1, 0x08),
                    media::error_code::not_supported,
                    "general_profile_idc 9 and no compatibility flag",
                },
                {with_byte(read.video, level_at, 7), media::error_code::invalid_data, "general_level_idc 7"},
                {with_byte(read.video, level_at, 255), media::error_code::not_supported, "is level 8.5"},
                {with_byte(read.video, 0, 2), media::error_code::not_supported, "version 2"},
                {with_byte(read.video, 21, 0xfe), media::error_code::invalid_data, "3-byte lengths"},
                {
                    {.codec = "h265", .config = bytes_from({1, 1}), .frames = {}},
                    media::error_code::invalid_data,
                    "the hvcC record has 2 bytes",
                },
                {
                    {.codec = "h264", .config = config, .frames = {}},
                    media::error_code::invalid_argument,
                    "the stream is h264, not h265",
                },
            });
        for (const auto& [stream, code, mentioned] : refused) {
            SCOPED_TRACE(mentioned);
            EXPECT_TRUE(has_error(media::h265::decoder::make(stream), code, mentioned));
        }
        EXPECT_TRUE(media::h265::decoder::make(with_byte(read.video, profile_at, profile | 4)))
            << "general_profile_idc 4 with Main's compatibility flag set conforms to Main";

        auto layered = read.packets[0].data | std::views::drop(4) | std::ranges::to<std::vector>();
        layered[1] |= std::byte{0x08};
        auto plain = media::h265::decoder::make(read.video);
        auto with_layer = media::h265::decoder::make(read.video);
        ASSERT_TRUE(plain && with_layer);
        const auto expected = plain->decode(read.packets[0]);
        const auto skipped = with_layer->decode(joined({length_prefixed(layered), read.packets[0].data}));
        ASSERT_TRUE(expected && skipped) << (skipped ? expected.error() : skipped.error());
        EXPECT_EQ(skipped->size(), expected->size()) << "a NAL unit of another layer is skipped";
        EXPECT_EQ(skipped->front().decode->slices.size(), expected->front().decode->slices.size());
    }

    TEST(media_h265, reports_cut_off_packets_and_resumes_at_the_next_irap_picture) {
        const auto read = read_clip("h265_10bit.mp4");
        const auto next_irap = 8uz;
        const auto later = std::span{read.packets}.subspan(next_irap);
        auto fresh = media::h265::decoder::make(read.video);
        ASSERT_TRUE(fresh) << fresh.error();
        const auto expected = shown_times(decoded(*fresh, later), later);
        const auto& damaged = read.packets[3];

        auto cut = 0uz;
        for (auto length = 1uz; length < damaged.data.size(); length++) {
            auto packet = damaged;
            packet.data.resize(length);
            auto decoder = media::h265::decoder::make(read.video);
            ASSERT_TRUE(decoder);
            for (auto i = 0uz; i < 3; i++) {
                ASSERT_TRUE(decoder->decode(read.packets[i]));
            }
            const auto made = decoder->decode(packet);
            if (made) {
                continue;
            }

            cut++;
            EXPECT_TRUE(made.error().code() == media::error_code::truncated ||
                        made.error().code() == media::error_code::invalid_data)
                << length << ": " << made.error();
            for (auto i = 4uz; i < next_irap; i++) {
                const auto skipped = decoder->decode(read.packets[i]);
                EXPECT_TRUE(skipped && skipped->empty()) << "packet " << i;
            }
            EXPECT_EQ(shown_times(decoded(*decoder, later), later), expected);
        }
        EXPECT_GT(cut, damaged.data.size() * 9 / 10);
    }

    TEST(media_h265,
         starting_at_a_cra_picture_drops_its_rasl_pictures_and_decodes_the_rest_as_a_full_decode_does) {
        const auto read = read_clip("h265_tools.mp4");
        const auto headers = read_trace("h265_tools");
        const auto cra =
            std::ranges::find_if(headers.packets,
                                 [](const std::vector<unit>& units) -> bool {
                                     return value_of(*std::ranges::find(units, "slice", &unit::type),
                                                     "nal_unit_type") == 21;
                                 }) -
            headers.packets.begin();
        ASSERT_LT(cra, std::ssize(read.packets));

        auto full = media::h265::decoder::make(read.video);
        ASSERT_TRUE(full) << full.error();
        auto orders = std::map<std::size_t, std::int32_t>{};
        for (auto i = 0uz; i < read.packets.size(); i++) {
            const auto made = full->decode(read.packets[i]);
            ASSERT_TRUE(made) << made.error();
            for (const auto& picture : *made) {
                if (picture.decode) {
                    orders[i] = picture.decode->info.PicOrderCntVal;
                }
            }
        }

        const auto from = static_cast<std::size_t>(cra);
        const auto rest = std::span{read.packets}.subspan(from);
        for (const auto restart : {false, true}) {
            SCOPED_TRACE(restart ? "after reset()" : "a fresh decoder");
            auto decoder = media::h265::decoder::make(read.video);
            ASSERT_TRUE(decoder) << decoder.error();
            if (restart) {
                ASSERT_TRUE(decoder->decode(read.packets[0]));
                decoder->reset();
            }

            const auto results = decoded(*decoder, rest);
            auto dropped = 0uz;
            auto later_irap = false;
            auto times = std::vector<media::ticks>{};
            for (auto i = 0uz; i < rest.size(); i++) {
                const auto& units = headers.packets[from + i];
                const auto type =
                    value_of(*std::ranges::find(units, "slice", &unit::type), "nal_unit_type").value();
                later_irap = later_irap || (i > 0 && type >= 16 && type <= 23);
                const auto decode =
                    std::ranges::find_if(results[i], &std::optional<media::h265::decode>::has_value,
                                         &media::h265::picture::decode);
                if ((type == 8 || type == 9) && !later_irap) {
                    EXPECT_EQ(decode, results[i].end())
                        << "a RASL picture of the first CRA is dropped, packet " << from + i;
                    dropped++;
                    continue;
                }

                ASSERT_NE(decode, results[i].end()) << "packet " << from + i;
                EXPECT_EQ(decode->decode->info.PicOrderCntVal, orders.at(from + i)) << "packet " << from + i;
                times.push_back(rest[i].time);
            }
            EXPECT_GT(dropped, 0uz) << "the clip has RASL pictures after its first CRA";
            std::ranges::sort(times);
            EXPECT_EQ(shown_times(results, rest), times);
        }
    }
    TEST(media_h265,
         a_sub_layer_non_reference_picture_that_a_higher_sub_layer_uses_is_set_up_as_a_reference) {
        const auto unit_header = [](std::uint32_t type, std::uint32_t temporal_id) -> bit_writer {
            auto writer = bit_writer{};
            writer.bits(type << 1, 8).bits(temporal_id + 1, 8);
            return writer;
        };
        const auto profile_tier_level = [](bit_writer& writer) -> void {
            writer.bits(1, 8).bits(0x60000000, 32).bits(9, 4).bits(0, 32).bits(0, 12).bits(30, 8).bits(0, 16);
        };

        auto video = unit_header(32, 0);
        video.bits(0, 4).bits(3, 2).bits(0, 6).bits(1, 3).bits(0, 1).bits(0xffff, 16);
        profile_tier_level(video);
        video.bits(1, 1).golomb(2).golomb(0).golomb(0).golomb(2).golomb(0).golomb(0);
        video.bits(0, 6).golomb(0).bits(0, 2);

        auto sequence = unit_header(33, 0);
        sequence.bits(0, 4).bits(1, 3).bits(0, 1);
        profile_tier_level(sequence);
        sequence.golomb(0).golomb(1).golomb(64).golomb(64).bits(0, 1).golomb(0).golomb(0).golomb(4);
        sequence.bits(1, 1).golomb(2).golomb(0).golomb(0).golomb(2).golomb(0).golomb(0);
        sequence.golomb(0).golomb(3).golomb(0).golomb(3).golomb(0).golomb(0).bits(0, 4);
        sequence.golomb(0).bits(0, 5);

        auto set = unit_header(34, 0);
        set.golomb(0).golomb(0).bits(0, 7).golomb(0).golomb(0).golomb(0).bits(0, 3).golomb(0).golomb(0);
        set.bits(0, 10).golomb(0).bits(0, 2);

        auto idr = unit_header(19, 0);
        idr.bits(1, 1).bits(0, 1).golomb(0).golomb(2).bits(0xff, 8);
        auto lower = unit_header(0, 0);
        lower.bits(1, 1).golomb(0).golomb(1).bits(1, 8).bits(0, 1).golomb(1).golomb(0).golomb(0).bits(1, 1);
        lower.bits(0xff, 8);
        auto higher = unit_header(1, 1);
        higher.bits(1, 1).golomb(0).golomb(1).bits(2, 8).bits(0, 1).golomb(2).golomb(0);
        higher.golomb(0).bits(1, 1).golomb(0).bits(1, 1).bits(0xff, 8);

        auto first = media::packet{};
        for (auto unit : {video.nal(), sequence.nal(), set.nal(), idr.nal()}) {
            first.data.append_range(length_prefixed(unit));
        }
        const auto packets = std::to_array<media::packet>({
            first,
            {.data = length_prefixed(lower.nal())},
            {.data = length_prefixed(higher.nal())},
        });
        auto record = std::vector<std::byte>(23);
        record[0] = std::byte{1};
        record[21] = std::byte{0x03};
        const auto stream = media::video_stream{.codec = "h265", .config = record, .frames = {}};

        auto decoder = media::h265::decoder::make(stream);
        ASSERT_TRUE(decoder) << decoder.error();
        const auto results = decoded(*decoder, packets);
        auto set_up = std::map<std::uint8_t, bool>{};
        auto lower_slot = std::optional<std::uint8_t>{};
        for (auto i = 0uz; i < packets.size(); i++) {
            const auto made = std::ranges::find_if(results[i], &std::optional<media::h265::decode>::has_value,
                                                   &media::h265::picture::decode);
            ASSERT_NE(made, results[i].end()) << "packet " << i;
            const auto& decode = *made->decode;
            for (const auto& reference : decode.references) {
                EXPECT_TRUE(set_up.at(reference.slot))
                    << "packet " << i << " refers to slot " << int{reference.slot}
                    << ", which a picture set up without IsReference";
            }
            if (i == 1) {
                lower_slot = made->slot;
            }
            if (i == 2) {
                EXPECT_EQ(decode.info.RefPicSetStCurrBefore[0], lower_slot)
                    << "the TRAIL_N picture of sub-layer 0 is the first reference of the sub-layer 1 picture";
            }
            set_up[made->slot] = decode.info.flags.IsReference != 0;
        }
    }

    TEST(
        media_h265,
        an_encoder_plans_idr_pictures_at_its_interval_when_asked_and_after_a_reset_and_p_pictures_on_the_last) {
        const auto read = read_clip("h265_tools.mp4");
        const auto parsed = media::h265::decoder::make(read.video);
        ASSERT_TRUE(parsed && parsed->sequence());
        const auto& sequence = *parsed->sequence();
        const auto& picture_set = sequence.picture_sets.front();
        const auto filtered = sequence.header.flags.sample_adaptive_offset_enabled_flag;
        const auto sets = annex_b(hevc_sets(read.video.config));

        auto encoder =
            media::h265::encoder::make({.key_interval = 5}, sets, {.numerator = 1, .denominator = 30});
        ASSERT_TRUE(encoder) << encoder.error();
        EXPECT_EQ(encoder->interval(), 5U);

        auto last_key = 0uz;
        for (auto i = 0uz; i < 300; i++) {
            SCOPED_TRACE(std::format("frame {}", i));
            const auto forced = i == 7 || i == 9;
            if (i == 200) {
                encoder->reset();
            }

            const auto plan = encoder->plan(forced);
            const auto key = i == 0 || forced || i == 200 || i - last_key == 5;
            last_key = key ? i : last_key;
            const auto order = static_cast<std::int32_t>(i - last_key);
            const auto slot = static_cast<std::uint8_t>(order % 2);
            const auto previous = static_cast<std::uint8_t>(slot ^ 1U);
            const auto type = key ? STD_VIDEO_H265_PICTURE_TYPE_IDR : STD_VIDEO_H265_PICTURE_TYPE_P;

            EXPECT_EQ(plan.time, static_cast<media::ticks>(i));
            EXPECT_EQ(plan.key, key);
            EXPECT_EQ(plan.slot, slot)
                << "a key frame is set up in slot 0, and the P pictures alternate from it";
            EXPECT_EQ(plan.reference, key ? std::nullopt : std::optional{previous});

            const auto& info = plan.info;
            EXPECT_EQ(info.pic_type, type);
            EXPECT_EQ(info.flags.is_reference, 1U);
            EXPECT_EQ(info.flags.IrapPicFlag, key ? 1U : 0U);
            EXPECT_EQ(info.flags.pic_output_flag, 1U);
            EXPECT_EQ(info.flags.used_for_long_term_reference, 0U);
            EXPECT_EQ(info.flags.no_output_of_prior_pics_flag, 0U);
            EXPECT_EQ(info.flags.short_term_ref_pic_set_sps_flag, 0U);
            EXPECT_EQ(info.flags.slice_temporal_mvp_enabled_flag, 0U);
            EXPECT_EQ(info.PicOrderCntVal, order) << "the order count is the frames since the IDR picture";
            EXPECT_EQ(info.TemporalId, 0U);
            EXPECT_EQ(info.sps_video_parameter_set_id, sequence.header.sps_video_parameter_set_id);
            EXPECT_EQ(info.pps_seq_parameter_set_id, sequence.header.sps_seq_parameter_set_id);
            EXPECT_EQ(info.pps_pic_parameter_set_id, picture_set.header.pps_pic_parameter_set_id);
            EXPECT_EQ(info.pRefLists, nullptr);
            EXPECT_EQ(info.pShortTermRefPicSet, nullptr);
            EXPECT_EQ(info.pLongTermRefPics, nullptr);

            const auto& lists = plan.lists;
            EXPECT_EQ(lists.num_ref_idx_l0_active_minus1, 0U);
            EXPECT_EQ(lists.num_ref_idx_l1_active_minus1, 0U);
            EXPECT_EQ(lists.flags.ref_pic_list_modification_flag_l0, 0U);
            EXPECT_EQ(lists.RefPicList0[0], key ? STD_VIDEO_H265_NO_REFERENCE_PICTURE : previous);
            EXPECT_TRUE(
                std::ranges::all_of(std::span{lists.RefPicList0}.subspan(1), [](std::uint8_t entry) -> bool {
                    return entry == STD_VIDEO_H265_NO_REFERENCE_PICTURE;
                }));
            EXPECT_TRUE(std::ranges::all_of(lists.RefPicList1, [](std::uint8_t entry) -> bool {
                return entry == STD_VIDEO_H265_NO_REFERENCE_PICTURE;
            }));

            const auto& short_term = plan.short_term;
            EXPECT_EQ(short_term.flags.inter_ref_pic_set_prediction_flag, 0U);
            EXPECT_EQ(short_term.num_negative_pics, key ? 0U : 1U) << "a P picture keeps the picture before";
            EXPECT_EQ(short_term.num_positive_pics, 0U);
            EXPECT_EQ(short_term.delta_poc_s0_minus1[0], 0U) << "one order count back";
            EXPECT_EQ(short_term.used_by_curr_pic_s0_flag, key ? 0U : 1U);

            const auto& slice = plan.slice;
            EXPECT_EQ(slice.slice_type, key ? STD_VIDEO_H265_SLICE_TYPE_I : STD_VIDEO_H265_SLICE_TYPE_P);
            EXPECT_EQ(slice.MaxNumMergeCand, 5U) << "RADV writes five_minus_max_num_merge_cand from it";
            EXPECT_EQ(slice.flags.first_slice_segment_in_pic_flag, 1U);
            EXPECT_EQ(slice.flags.slice_sao_luma_flag, filtered);
            EXPECT_EQ(slice.flags.slice_sao_chroma_flag, filtered);
            EXPECT_EQ(slice.flags.collocated_from_l0_flag, 1U);
            EXPECT_EQ(slice.flags.num_ref_idx_active_override_flag, 0U);
            EXPECT_EQ(slice.slice_segment_address, 0U);
            EXPECT_EQ(slice.slice_qp_delta, 0);

            EXPECT_EQ(plan.setup.pic_type, type);
            EXPECT_EQ(plan.setup.PicOrderCntVal, order);
            EXPECT_EQ(plan.setup.TemporalId, 0U);
            EXPECT_EQ(plan.setup.flags.used_for_long_term_reference, 0U);
        }

        auto distinct = media::h265::encoder::make({}, distinct_sets(), {.numerator = 1, .denominator = 30});
        ASSERT_TRUE(distinct) << distinct.error();
        for (const auto key : {true, false}) {
            const auto plan = distinct->plan(false);
            EXPECT_EQ(plan.key, key);
            EXPECT_EQ(plan.info.sps_video_parameter_set_id, 1U) << "the ids are the sets' own";
            EXPECT_EQ(plan.info.pps_seq_parameter_set_id, 2U);
            EXPECT_EQ(plan.info.pps_pic_parameter_set_id, 3U);
            EXPECT_EQ(plan.slice.flags.slice_sao_luma_flag, 0U) << "SAO only where the SPS enables it";
            EXPECT_EQ(plan.slice.flags.slice_sao_chroma_flag, 0U);
        }

        for (const auto& [tick, interval] : std::to_array<std::pair<media::time_base, std::uint32_t>>({
                 {{.numerator = 1001, .denominator = 30000}, 60},
                 {{.numerator = 1, .denominator = 60}, 120},
                 {{.numerator = 3, .denominator = 1}, 1},
                 {{.numerator = 1, .denominator = 4'294'967'295}, 2'147'483'647},
             })) {
            const auto made = media::h265::encoder::make({}, sets, tick);
            ASSERT_TRUE(made) << made.error();
            EXPECT_EQ(made->interval(), interval)
                << "two seconds' worth of frames at " << tick.numerator << "/" << tick.denominator
                << ", within the 32 bits of an order count";
        }
    }

    TEST(media_h265,
         an_encoder_describes_its_stream_with_an_hvcc_record_of_its_parameter_sets_that_reads_back) {
        auto described = 0uz;
        for (const std::string_view file : {"h265_tools.mp4", "h265_10bit.mp4", "h265_pq.mkv"}) {
            SCOPED_TRACE(file);
            const auto read = read_clip(file);
            const auto& source = read.video.config;
            const auto tick = media::time_base{.numerator = 1001, .denominator = 30000};
            const auto encoder = media::h265::encoder::make({}, annex_b(hevc_sets(source)), tick);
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
            const auto parsed = media::h265::decoder::make(bare);
            ASSERT_TRUE(parsed && parsed->sequence());
            const auto& sequence = *parsed->sequence();
            const auto& header = sequence.header;

            const auto& stream = encoder->stream();
            EXPECT_EQ(stream.codec, "h265");
            EXPECT_EQ(stream.frames.width, sequence.frames.width);
            EXPECT_EQ(stream.frames.height, sequence.frames.height);
            EXPECT_EQ(stream.frames.format, sequence.frames.format);
            EXPECT_EQ(stream.frames.color, sequence.frames.color);
            EXPECT_EQ(stream.frames.matrix, sequence.frames.matrix);
            EXPECT_EQ(stream.frames.range, sequence.frames.range);
            EXPECT_EQ(stream.orientation, media::orientation::upright);
            EXPECT_EQ(stream.time_base.numerator, tick.numerator);
            EXPECT_EQ(stream.time_base.denominator, tick.denominator);
            EXPECT_FALSE(stream.duration);

            const auto spatial = sequence.vui.min_spatial_segmentation_idc;
            const auto layers =
                std::max(sequence.video.header.vps_max_sub_layers_minus1, header.sps_max_sub_layers_minus1) +
                1U;
            auto expected = bytes_from({1});
            expected.append_range(std::span{source}.subspan(1, 12));
            expected.append_range(bytes_from({
                static_cast<std::uint8_t>(0xf0U | (spatial >> 8U)),
                static_cast<std::uint8_t>(spatial & 0xffU),
                0xfc,
                static_cast<std::uint8_t>(0xfcU | std::to_underlying(header.chroma_format_idc)),
                static_cast<std::uint8_t>(0xf8U | header.bit_depth_luma_minus8),
                static_cast<std::uint8_t>(0xf8U | header.bit_depth_chroma_minus8),
                0,
                0,
                static_cast<std::uint8_t>((layers << 3U) | (header.flags.sps_temporal_id_nesting_flag << 2U) |
                                          3U),
                3,
            }));
            const auto sets = hevc_sets(source);
            for (auto offset = 0uz; offset < sets.size();) {
                const auto size = (std::to_integer<std::size_t>(sets[offset + 2]) << 8) |
                                  std::to_integer<std::size_t>(sets[offset + 3]);
                const auto type = (std::to_integer<std::uint32_t>(sets[offset + 4]) >> 1) & 0x3f;
                expected.append_range(bytes_from({static_cast<std::uint8_t>(0x80U | type), 0, 1}));
                expected.append_range(std::span{sets}.subspan(offset + 2, 2 + size));
                offset += 4 + size;
            }
            EXPECT_EQ(stream.config, expected)
                << "profile, tier, compatibility, constraints and level as the SPS has them, no parallelism "
                   "or frame rate said, four-byte lengths, and the VPS, SPS and PPS each complete in an "
                   "array";

            auto again = media::h265::decoder::make(stream);
            auto original = media::h265::decoder::make(read.video);
            ASSERT_TRUE(again && original) << (again ? original.error() : again.error());
            const auto packets =
                std::span{read.packets}.first(std::min<std::size_t>(read.packets.size(), 12));
            EXPECT_EQ(shown_times(decoded(*again, packets), packets),
                      shown_times(decoded(*original, packets), packets))
                << "the stream's packets decode through the record as through the file's own";
            described++;
        }
        EXPECT_EQ(described, 3uz);

        const auto distinct =
            media::h265::encoder::make({}, distinct_sets(), {.numerator = 1, .denominator = 30});
        ASSERT_TRUE(distinct) << distinct.error();
        const auto& record = distinct->stream().config;
        ASSERT_GE(record.size(), 23U);
        EXPECT_EQ(record[13], std::byte{0xf0});
        EXPECT_EQ(record[14], std::byte{5}) << "min_spatial_segmentation_idc from the SPS's VUI";
        EXPECT_EQ(record[15], std::byte{0xfc}) << "parallelism left unsaid";
        EXPECT_EQ(record[21], std::byte{0x13}) << "two temporal layers, not nested, four-byte lengths";
        EXPECT_EQ(distinct->stream().frames.width, 64U);
        EXPECT_EQ(distinct->stream().frames.height, 64U);
        const auto again = media::h265::decoder::make(distinct->stream());
        ASSERT_TRUE(again && again->sequence()) << (again ? "no sequence" : again.error().detail());
        EXPECT_EQ(again->sequence()->header.sps_seq_parameter_set_id, 2U);
    }

    TEST(media_h265, reads_the_chroma_position_its_vui_says_and_left_where_it_says_none) {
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
                             .value_or("no chroma_loc_info"));
            const auto encoder = media::h265::encoder::make({}, distinct_sets(chroma_type), tick);
            ASSERT_TRUE(encoder) << encoder.error();
            EXPECT_EQ(encoder->stream().frames.siting, siting);

            auto bare = encoder->stream();
            bare.frames.siting = media::chroma_siting::unspecified;
            const auto read = media::h265::decoder::make(bare);
            ASSERT_TRUE(read) << read.error();
            ASSERT_TRUE(read->sequence());
            EXPECT_EQ(read->sequence()->frames.siting, siting) << "the record read back";
        }

        for (const auto clip : h265_clips) {
            SCOPED_TRACE(clip);
            auto read = read_clip(std::string{clip} + ".mp4");
            const auto decoder = media::h265::decoder::make(read.video);
            ASSERT_TRUE(decoder && decoder->sequence());
            EXPECT_EQ(decoder->sequence()->frames.siting, media::chroma_siting::left)
                << "a VUI without chroma_loc_info";

            read.video.frames.siting = media::chroma_siting::top_left;
            const auto stated = media::h265::decoder::make(read.video);
            ASSERT_TRUE(stated && stated->sequence());
            EXPECT_EQ(stated->sequence()->frames.siting, media::chroma_siting::top_left)
                << "a siting the container states stands, as its colour does";
        }
        EXPECT_EQ(read_clip("h265_pq.mkv").video.frames.siting, media::chroma_siting::left)
            << "ffmpeg's ChromaSitingHorz 1 and ChromaSitingVert 2";
    }

    TEST(media_h265, an_encoder_frames_the_driver_s_annex_b_picture_as_a_reader_gives_it_and_nothing_else) {
        const auto read = read_clip("h265_tools.mp4");
        ASSERT_EQ(std::to_integer<std::uint32_t>(read.video.config[21]) & 3U, 3U) << "four-byte lengths";
        const auto sets = annex_b(hevc_sets(read.video.config));
        auto encoder = media::h265::encoder::make({}, sets, {.numerator = 1, .denominator = 30});
        ASSERT_TRUE(encoder) << encoder.error();
        const auto key = encoder->plan(false);
        const auto inter = encoder->plan(false);
        const auto& coded = read.packets[1].data;
        auto started = annex_b(coded);
        started.append_range(bytes_from({0, 0}));

        const auto framed = encoder->packet(started, inter);
        ASSERT_TRUE(framed) << framed.error();
        EXPECT_EQ(framed->data, coded);
        EXPECT_EQ(framed->time, 1);
        EXPECT_EQ(framed->decode_time, 1) << "nothing is reordered, so each picture is decoded at its time";
        EXPECT_EQ(framed->duration, 1);
        EXPECT_FALSE(framed->key);

        const auto keyed = encoder->packet(started, key);
        ASSERT_TRUE(keyed) << keyed.error();
        EXPECT_EQ(keyed->data, coded) << "an IDR picture's packet holds no parameter sets";
        EXPECT_TRUE(keyed->key);
        EXPECT_EQ(keyed->time, 0);
        EXPECT_EQ(keyed->decode_time, 0);

        EXPECT_TRUE(has_error(encoder->packet({}, inter), media::error_code::invalid_data,
                              "the encoded picture at time 1 has 0 bytes and no slice segment"));
        EXPECT_TRUE(has_error(encoder->packet(bytes_from({0, 0, 1, 0x4e, 0x01, 0x05, 0x80}), inter),
                              media::error_code::invalid_data, "has 7 bytes and no slice segment"));
        EXPECT_TRUE(
            has_error(encoder->packet(joined({sets, started}).data, inter), media::error_code::invalid_data,
                      "the encoded picture at time 1 holds a parameter set (NAL unit type 32) at offset 4"));
        EXPECT_TRUE(has_error(
            encoder->packet(bytes_from({0x26, 0x01, 0xaf}), inter), media::error_code::invalid_data,
            "in the encoded picture at time 1, the Annex B stream doesn't begin with a start code"));
        EXPECT_TRUE(
            has_error(encoder->packet(bytes_from({0, 0, 1, 0x26}), inter), media::error_code::truncated,
                      "in the encoded picture at time 1, the NAL unit at offset 3 ends inside its header"));
    }

    TEST(media_h265,
         an_encoder_maps_quality_onto_the_qp_range_and_refuses_settings_and_parameter_sets_by_name) {
        const auto read = read_clip("h265_tools.mp4");
        const auto sets = annex_b(hevc_sets(read.video.config));
        const auto tick = media::time_base{.numerator = 1, .denominator = 30};
        const auto qp_of = [&](const media::h265& settings, std::uint32_t lowest,
                               std::uint32_t highest) -> std::optional<std::uint32_t> {
            const auto made = media::h265::encoder::make(settings, sets, tick);
            EXPECT_TRUE(made) << made.error();
            return made ? made->qp(lowest, highest) : std::nullopt;
        };

        EXPECT_EQ(qp_of({.quality = 0}, 0, 51), 51U);
        EXPECT_EQ(qp_of({.quality = 50}, 0, 51), 25U);
        EXPECT_EQ(qp_of({}, 0, 51), 13U) << "the default quality, 75";
        EXPECT_EQ(qp_of({.quality = 100}, 0, 51), 0U);
        EXPECT_EQ(qp_of({.quality = 0}, 10, 40), 40U);
        EXPECT_EQ(qp_of({.quality = 100}, 10, 40), 10U);
        EXPECT_EQ(qp_of({.quality = 80, .bitrate = 4'000'000}, 0, 51), std::nullopt)
            << "a bitrate hands the QP to rate control";

        auto previous = 52U;
        for (auto quality = 0U; quality <= 100; quality++) {
            const auto chosen = qp_of({.quality = static_cast<std::uint8_t>(quality)}, 0, 51).value_or(0);
            EXPECT_LE(chosen, previous) << "quality " << quality;
            previous = chosen;
        }

        const auto refused = std::to_array<std::tuple<media::h265, media::time_base, std::string_view>>({
            {{.quality = 101}, tick, "h265's quality goes from 0 to 100, and 101 was asked"},
            {{.bitrate = 0}, tick, "h265's bitrate is at least 1 bit a second, and 0 was asked"},
            {{.key_interval = 0}, tick, "h265's key frame interval is at least 1 frame, and 0 was asked"},
            {
                {.key_interval = 2'147'483'648},
                tick,
                "h265's key frame interval is at most 2147483647 frames, as picture order counts are 32-bit, "
                "and 2147483648 was asked",
            },
            {{}, {.numerator = 0, .denominator = 30}, "a frame lasts 0/30 s, which is no time"},
        });
        for (const auto& [settings, given, mentioned] : refused) {
            EXPECT_TRUE(has_error(media::h265::encoder::make(settings, sets, given),
                                  media::error_code::invalid_argument, mentioned));
        }

        const auto prefixed = hevc_sets(read.video.config);
        auto units = std::vector<std::vector<std::byte>>{};
        for (auto offset = 0uz; offset < prefixed.size();) {
            const auto size = (std::to_integer<std::size_t>(prefixed[offset + 2]) << 8) |
                              std::to_integer<std::size_t>(prefixed[offset + 3]);
            units.push_back(annex_b(std::span{prefixed}.subspan(offset, 4 + size)));
            offset += 4 + size;
        }
        ASSERT_EQ(units.size(), 3U);
        const auto& video = units[0];
        const auto& sequence = units[1];
        const auto& picture = units[2];
        auto other_set = bit_writer{};
        other_set.bits(34U << 1U, 8).bits(1, 8).golomb(0).golomb(1).bits(0, 7).golomb(0).golomb(0).golomb(0);
        other_set.bits(0, 3).golomb(0).golomb(0).bits(0, 10).golomb(0).bits(0, 2);
        const auto naming_another = joined({bytes_from({0, 0, 0, 1}), other_set.nal()}).data;

        const auto bad =
            std::to_array<std::tuple<std::vector<std::byte>, media::error_code, std::string_view>>({
                {{}, media::error_code::invalid_data, "the encoder's parameter sets are empty"},
                {
                    bytes_from({0x40, 0x01, 0x0c}),
                    media::error_code::invalid_data,
                    "in the encoder's parameter sets, the Annex B stream doesn't begin with a start code",
                },
                {
                    joined({video, sequence}).data,
                    media::error_code::invalid_data,
                    "the encoder's parameter sets hold 2 of a VPS, an SPS and a PPS, and rei takes all three",
                },
                {
                    joined({video, sequence, sequence, picture}).data,
                    media::error_code::invalid_data,
                    "hold a NAL unit of type 33 at offset",
                },
                {
                    joined({video, sequence, picture, bytes_from({0, 0, 0, 1, 0x26, 0x01, 0xaf})}).data,
                    media::error_code::invalid_data,
                    "hold a NAL unit of type 19 at offset",
                },
                {
                    joined({video, std::span{sequence}.first(sequence.size() / 2), picture}).data,
                    media::error_code::truncated,
                    "in the encoder's parameter sets, the SPS at offset",
                },
                {
                    joined({video, sequence, naming_another}).data,
                    media::error_code::invalid_data,
                    "the encoder's parameter sets don't chain: the PPS names SPS 1, the SPS is 0 and names "
                    "VPS 0, "
                    "and the VPS is 0",
                },
            });
        for (const auto& [given, code, mentioned] : bad) {
            SCOPED_TRACE(mentioned);
            EXPECT_TRUE(has_error(media::h265::encoder::make({}, given, tick), code, mentioned));
        }
    }
    TEST(media_h265,
         an_encoder_puts_both_records_in_one_prefix_sei_before_the_first_slice_of_key_packets_and_in_hvcc) {
        const auto read = read_clip("h265_10bit.mp4");
        const auto sets = annex_b(hevc_sets(read.video.config));
        const auto tick = media::time_base{.numerator = 1, .denominator = 30};
        auto encoder = media::h265::encoder::make({.key_interval = 2}, sets, tick, p3_display, thousand_nits);
        ASSERT_TRUE(encoder) << encoder.error();
        const auto plain = media::h265::encoder::make({.key_interval = 2}, sets, tick);
        ASSERT_TRUE(plain) << plain.error();

        const auto& stream = encoder->stream();
        EXPECT_EQ(stream.mastering, p3_display);
        EXPECT_EQ(stream.light_level, thousand_nits);
        auto record = plain->stream().config;
        ASSERT_EQ(record[22], std::byte{3});
        record[22] = std::byte{4};
        record.append_range(bytes_from({0x27, 0x00, 0x01, 0x00, 0x24}));
        record.append_range(records_sei);
        EXPECT_EQ(stream.config, record) << "a fourth array, of the prefix SEI unit, array_completeness 0";

        const auto sized = [](std::span<const std::byte> unit) -> std::vector<std::byte> {
            auto bytes = bytes_from({0, 0, 0, static_cast<std::uint8_t>(unit.size())});
            bytes.append_range(unit);
            return bytes;
        };
        const auto delimiter = bytes_from({0x46, 0x01, 0x10});
        const auto& picture = read.packets.front().data;
        ASSERT_EQ(std::to_integer<std::uint32_t>(picture[4]) >> 1U, 20U) << "the IDR slice alone";
        const auto coded = joined({bytes_from({0, 0, 1}), delimiter, annex_b(picture)}).data;
        for (auto index = 0U; index < 3; index++) {
            const auto planned = encoder->plan(false);
            EXPECT_EQ(planned.key, index % 2 == 0);
            const auto packet = encoder->packet(coded, planned);
            ASSERT_TRUE(packet) << packet.error();
            EXPECT_EQ(packet->data, planned.key ? joined({sized(delimiter), sized(records_sei), picture}).data
                                                : joined({sized(delimiter), picture}).data)
                << "packet " << index << ": the unit goes before the first slice, after the delimiter";
        }

        const auto lit = media::h265::encoder::make({}, sets, tick, std::nullopt, thousand_nits);
        ASSERT_TRUE(lit) << lit.error();
        EXPECT_TRUE(std::ranges::ends_with(lit->stream().config,
                                           bytes_from({0x27, 0x00, 0x01, 0x00, 0x09, 0x4e, 0x01, 0x90, 0x04,
                                                       0x03, 0xe8, 0x01, 0x90, 0x80})));
        const auto unknown = media::h265::encoder::make({}, sets, tick, media::mastering_display{},
                                                        media::content_light_level{});
        ASSERT_TRUE(unknown) << unknown.error();
        auto escaped =
            bytes_from({0x4e, 0x01, 0x90, 0x04, 0x00, 0x00, 0x03, 0x00, 0x00, 0x89, 0x18, 0x00, 0x00});
        for (auto pairs = 0U; pairs < 11; pairs++) {
            escaped.append_range(bytes_from({0x03, 0x00, 0x00}));
        }
        escaped.push_back(std::byte{0x80});
        EXPECT_TRUE(std::ranges::ends_with(unknown->stream().config, escaped))
            << "zeros taken, with an emulation prevention byte after every two";

        EXPECT_TRUE(
            has_error(media::h265::encoder::make(
                          {}, annex_b(hevc_sets(read_clip("h265_tools.mp4").video.config)), tick, p3_display),
                      media::error_code::not_supported,
                      "for the PQ transfer (16) only, and the stream's transfer is 2"));
        auto outside = p3_display;
        outside.green.y = 0.85;
        EXPECT_TRUE(has_error(media::h265::encoder::make({}, sets, tick, outside),
                              media::error_code::invalid_argument,
                              "the mastering display's green y is 0.85, neither 0"));

        auto plain_reader = media::h265::decoder::make(read.video);
        auto stepped = media::h265::decoder::make({
            .codec = "h265",
            .config = stream.config,
            .frames = read.video.frames,
        });
        ASSERT_TRUE(plain_reader && stepped);
        ASSERT_TRUE(stepped->sequence()) << "the record read back with its SEI array";
        EXPECT_EQ(stepped->sequence()->frames.color, media::rec2020_pq);
        auto spliced = read.packets.front();
        spliced.data = joined({sized(records_sei), picture}).data;
        const auto added = static_cast<std::uint32_t>(records_sei.size() + 4);
        const auto expected = plain_reader->decode(read.packets.front());
        const auto got = stepped->decode(spliced);
        ASSERT_TRUE(expected && got);
        ASSERT_EQ(got->size(), expected->size());
        for (auto i = 0uz; i < got->size(); i++) {
            const auto& made = (*got)[i];
            const auto& wanted = (*expected)[i];
            EXPECT_EQ(made.slot, wanted.slot);
            EXPECT_EQ(made.frame.width, wanted.frame.width);
            ASSERT_EQ(made.decode.has_value(), wanted.decode.has_value());
            if (!made.decode) {
                continue;
            }

            EXPECT_EQ(made.decode->info.PicOrderCntVal, wanted.decode->info.PicOrderCntVal);
            EXPECT_EQ(made.decode->type, wanted.decode->type);
            ASSERT_EQ(made.decode->slices.size(), wanted.decode->slices.size());
            for (auto j = 0uz; j < made.decode->slices.size(); j++) {
                const auto& slice = made.decode->slices[j];
                EXPECT_EQ(slice.offset, wanted.decode->slices[j].offset + added);
                EXPECT_EQ(slice.size, wanted.decode->slices[j].size);
                EXPECT_TRUE(std::ranges::equal(std::span{spliced.data}.subspan(slice.offset, slice.size),
                                               std::span{picture}.subspan(slice.offset - added, slice.size)))
                    << "slice " << j << " is the bytes it was";
            }
        }
    }
} // namespace rei::media::tests
