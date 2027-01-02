#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <map>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <vk_video/vulkan_video_codec_av1std_decode.h>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/clips.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/video/av1.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/matroska.hpp"
#include "rei/media/video/mp4.hpp"

namespace rei::media::tests {
    namespace {
        using pictures = std::vector<media::av1::picture>;

        static_assert(media::video_codec<media::av1>);
        static_assert(std::movable<media::av1::decoder> && !std::copyable<media::av1::decoder>);

        constexpr auto av1_clips = std::to_array<std::string_view>({
            "av1_8bit",
            "av1_10bit",
            "av1_odd",
            "av1_tools",
            "av1_hidden_key",
            "av1_lost_key",
        });

        auto decoded(media::av1::decoder& decoder, std::span<const media::packet> packets)
            -> std::vector<pictures> {
            auto all = std::vector<pictures>{};
            for (const auto& packet : packets) {
                auto made = decoder.decode(packet);
                EXPECT_TRUE(made) << made.error();
                all.push_back(std::move(made).value_or(pictures{}));
            }

            return all;
        }

        template <typename ValueType>
        auto bytes_of(const ValueType& value) -> std::array<std::byte, sizeof(ValueType)> {
            return std::bit_cast<std::array<std::byte, sizeof(ValueType)>>(value);
        }

        static_assert(std::has_unique_object_representations_v<StdVideoDecodeAV1PictureInfo> &&
                      std::has_unique_object_representations_v<StdVideoAV1TileInfo> &&
                      std::has_unique_object_representations_v<StdVideoAV1Segmentation> &&
                      std::has_unique_object_representations_v<StdVideoAV1CDEF> &&
                      std::has_unique_object_representations_v<StdVideoAV1GlobalMotion> &&
                      std::has_unique_object_representations_v<StdVideoEncodeAV1PictureInfo> &&
                      std::has_unique_object_representations_v<StdVideoEncodeAV1ReferenceInfo>);

        auto same(const media::av1::picture& left, const media::av1::picture& right) -> bool {
            const auto frame = [](const media::av1::picture& picture) -> auto {
                const auto& info = picture.frame;
                return std::tuple{
                    picture.slot, picture.shown, picture.new_sequence, info.width, info.height,
                    info.format,  info.color,    info.matrix,          info.range, picture.decode.has_value(),
                };
            };
            if (frame(left) != frame(right) || !left.decode) {
                return frame(left) == frame(right);
            }

            const auto content = [](const media::av1::decode& decode) -> auto {
                const auto& quantization = decode.quantization;
                const auto& filter = decode.loop_filter;
                const auto& restoration = decode.loop_restoration;
                const auto& setup = decode.setup;
                return std::tuple{
                    bytes_of(decode.info),
                    bytes_of(decode.tile_info),
                    bytes_of(decode.segmentation),
                    bytes_of(decode.cdef),
                    bytes_of(decode.global_motion),
                    decode.mi_col_starts,
                    decode.mi_row_starts,
                    decode.width_in_sbs_minus_1,
                    decode.height_in_sbs_minus_1,
                    std::tuple{
                        quantization.base_q_idx,
                        quantization.DeltaQYDc,
                        quantization.DeltaQUDc,
                        quantization.DeltaQUAc,
                        quantization.DeltaQVDc,
                        quantization.DeltaQVAc,
                    },
                    std::to_array(filter.loop_filter_level),
                    std::to_array(filter.loop_filter_ref_deltas),
                    std::to_array(filter.loop_filter_mode_deltas),
                    std::to_array(restoration.FrameRestorationType),
                    std::to_array(restoration.LoopRestorationSize),
                    std::tuple{decode.film_grain.grain_seed, decode.film_grain.num_y_points},
                    std::tuple{
                        setup.frame_type,
                        setup.RefFrameSignBias,
                        setup.OrderHint,
                        std::to_array(setup.SavedOrderHints),
                    },
                    decode.reference_slots,
                    decode.references |
                        std::views::transform([](const media::av1::reference& reference) -> auto {
                            return std::tuple{
                                reference.slot,
                                reference.info.OrderHint,
                                std::to_array(reference.info.SavedOrderHints),
                            };
                        }) |
                        std::ranges::to<std::vector>(),
                    decode.header_offset,
                    decode.tiles | std::views::transform([](const media::av1::tile& tile) -> auto {
                        return std::pair{tile.offset, tile.size};
                    }) | std::ranges::to<std::vector>(),
                };
            };

            return content(*left.decode) == content(*right.decode);
        }

        constexpr auto coded_restoration_types = std::to_array<StdVideoAV1FrameRestorationType>({
            STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE,
            STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SWITCHABLE,
            STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_WIENER,
            STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SGRPROJ,
        });

        using sequence_field = std::function<std::int64_t(const media::av1::sequence&, const element&)>;
        using frame_field = std::function<std::int64_t(const media::av1::sequence&,
                                                       const media::av1::picture&, const element&)>;

        const auto sequence_fields = std::map<std::string_view, sequence_field>{
            {
                "seq_profile",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.seq_profile; },
            },
            {
                "still_picture",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.flags.still_picture; },
            },
            {
                "reduced_still_picture_header",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.reduced_still_picture_header;
                },
            },
            {
                "timing_info_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.timing_info_present_flag;
                },
            },
            {
                "num_units_in_display_tick",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.timing.value().num_units_in_display_tick;
                },
            },
            {
                "time_scale",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.timing.value().time_scale; },
            },
            {
                "equal_picture_interval",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.timing.value().flags.equal_picture_interval;
                },
            },
            {
                "num_ticks_per_picture_minus_1",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.timing.value().num_ticks_per_picture_minus_1;
                },
            },
            {
                "initial_display_delay_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.initial_display_delay_present_flag;
                },
            },
            {
                "seq_level_idx",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.level ? std::int64_t{*seq.level} : 31;
                },
            },
            {
                "seq_tier",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.tier; },
            },
            {
                "frame_width_bits_minus_1",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.frame_width_bits_minus_1;
                },
            },
            {
                "frame_height_bits_minus_1",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.frame_height_bits_minus_1;
                },
            },
            {
                "max_frame_width_minus_1",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.max_frame_width_minus_1;
                },
            },
            {
                "max_frame_height_minus_1",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.max_frame_height_minus_1;
                },
            },
            {
                "frame_id_numbers_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.frame_id_numbers_present_flag;
                },
            },
            {
                "delta_frame_id_length_minus_2",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.delta_frame_id_length_minus_2;
                },
            },
            {
                "additional_frame_id_length_minus_1",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.additional_frame_id_length_minus_1;
                },
            },
            {
                "use_128x128_superblock",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.use_128x128_superblock;
                },
            },
            {
                "enable_filter_intra",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.enable_filter_intra;
                },
            },
            {
                "enable_intra_edge_filter",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.enable_intra_edge_filter;
                },
            },
            {
                "enable_interintra_compound",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.enable_interintra_compound;
                },
            },
            {
                "enable_masked_compound",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.enable_masked_compound;
                },
            },
            {
                "enable_warped_motion",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.enable_warped_motion;
                },
            },
            {
                "enable_dual_filter",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.enable_dual_filter;
                },
            },
            {
                "enable_order_hint",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.enable_order_hint;
                },
            },
            {
                "enable_jnt_comp",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.flags.enable_jnt_comp; },
            },
            {
                "enable_ref_frame_mvs",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.enable_ref_frame_mvs;
                },
            },
            {
                "seq_choose_screen_content_tools",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.seq_force_screen_content_tools ==
                           STD_VIDEO_AV1_SELECT_SCREEN_CONTENT_TOOLS;
                },
            },
            {
                "seq_force_screen_content_tools",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.seq_force_screen_content_tools;
                },
            },
            {
                "seq_choose_integer_mv",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.seq_force_integer_mv == STD_VIDEO_AV1_SELECT_INTEGER_MV;
                },
            },
            {
                "seq_force_integer_mv",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.seq_force_integer_mv; },
            },
            {
                "order_hint_bits_minus_1",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.order_hint_bits_minus_1;
                },
            },
            {
                "enable_superres",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.flags.enable_superres; },
            },
            {
                "enable_cdef",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.header.flags.enable_cdef; },
            },
            {
                "enable_restoration",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.enable_restoration;
                },
            },
            {
                "high_bitdepth",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.color.BitDepth == 10; },
            },
            {
                "mono_chrome",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.color.flags.mono_chrome; },
            },
            {
                "color_description_present_flag",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.color.flags.color_description_present_flag;
                },
            },
            {
                "color_primaries",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.color.color_primaries; },
            },
            {
                "transfer_characteristics",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.color.transfer_characteristics;
                },
            },
            {
                "matrix_coefficients",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.color.matrix_coefficients; },
            },
            {
                "color_range",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.color.flags.color_range; },
            },
            {
                "chroma_sample_position",
                [](const auto& seq, const auto&) -> std::int64_t { return seq.color.chroma_sample_position; },
            },
            {
                "separate_uv_delta_q",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.color.flags.separate_uv_delta_q;
                },
            },
            {
                "film_grain_params_present",
                [](const auto& seq, const auto&) -> std::int64_t {
                    return seq.header.flags.film_grain_params_present;
                },
            },

        };

        const auto frame_fields = std::map<std::string_view, frame_field>{
            {
                "show_existing_frame",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t { return pic.decode ? 0 : 1; },
            },
            {
                "frame_type",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.frame_type;
                },
            },
            {
                "show_frame",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t { return pic.shown; },
            },
            {
                "error_resilient_mode",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.error_resilient_mode;
                },
            },
            {
                "disable_cdf_update",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.disable_cdf_update;
                },
            },
            {
                "allow_screen_content_tools",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.allow_screen_content_tools;
                },
            },
            {
                "force_integer_mv",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    const auto& info = pic.decode->info;
                    const auto intra = info.frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY ||
                                       info.frame_type == STD_VIDEO_AV1_FRAME_TYPE_INTRA_ONLY;
                    if (intra) {
                        return info.flags.force_integer_mv == 1 ? coded.value : -1;
                    }
                    return info.flags.force_integer_mv;
                },
            },
            {
                "current_frame_id",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.current_frame_id;
                },
            },
            {
                "frame_size_override_flag",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.frame_size_override_flag;
                },
            },
            {
                "order_hint",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.OrderHint;
                },
            },
            {
                "primary_ref_frame",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.primary_ref_frame;
                },
            },
            {
                "buffer_removal_time_present_flag",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.buffer_removal_time_present_flag;
                },
            },
            {
                "refresh_frame_flags",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.refresh_frame_flags;
                },
            },
            {
                "frame_width_minus_1",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t { return pic.frame.width - 1; },
            },
            {
                "frame_height_minus_1",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.frame.height - 1;
                },
            },
            {
                "use_superres",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.use_superres;
                },
            },
            {
                "coded_denom",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.coded_denom;
                },
            },
            {
                "render_and_frame_size_different",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.render_and_frame_size_different;
                },
            },
            {
                "allow_intrabc",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.allow_intrabc;
                },
            },
            {
                "frame_refs_short_signaling",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.frame_refs_short_signaling;
                },
            },
            {
                "delta_frame_id_minus1",
                [](const auto& seq, const auto& pic, const auto& coded) -> std::int64_t {
                    const auto length = seq.header.additional_frame_id_length_minus_1 +
                                        seq.header.delta_frame_id_length_minus_2 + 3;
                    const auto ids = std::int64_t{1} << length;
                    const auto expected = pic.decode->info.expectedFrameId[coded.indices[0]];
                    return ((pic.decode->info.current_frame_id - expected + ids) % ids) - 1;
                },
            },
            {
                "allow_high_precision_mv",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.allow_high_precision_mv;
                },
            },
            {
                "is_filter_switchable",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.is_filter_switchable;
                },
            },
            {
                "interpolation_filter",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.interpolation_filter;
                },
            },
            {
                "is_motion_mode_switchable",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.is_motion_mode_switchable;
                },
            },
            {
                "use_ref_frame_mvs",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.use_ref_frame_mvs;
                },
            },
            {
                "disable_frame_end_update_cdf",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.disable_frame_end_update_cdf;
                },
            },
            {
                "uniform_tile_spacing_flag",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->tile_info.flags.uniform_tile_spacing_flag;
                },
            },
            {
                "width_in_sbs_minus_1",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->width_in_sbs_minus_1[coded.indices[0]];
                },
            },
            {
                "height_in_sbs_minus_1",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->height_in_sbs_minus_1[coded.indices[0]];
                },
            },
            {
                "context_update_tile_id",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->tile_info.context_update_tile_id;
                },
            },
            {
                "tile_size_bytes_minus1",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->tile_info.tile_size_bytes_minus_1;
                },
            },

        };

        const auto coding_fields = std::map<std::string_view, frame_field>{
            {
                "base_q_idx",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->quantization.base_q_idx;
                },
            },
            {
                "delta_q_y_dc.delta_q",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->quantization.DeltaQYDc;
                },
            },
            {
                "delta_q_u_dc.delta_q",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->quantization.DeltaQUDc;
                },
            },
            {
                "delta_q_u_ac.delta_q",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->quantization.DeltaQUAc;
                },
            },
            {
                "delta_q_v_dc.delta_q",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->quantization.DeltaQVDc;
                },
            },
            {
                "delta_q_v_ac.delta_q",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->quantization.DeltaQVAc;
                },
            },
            {
                "diff_uv_delta",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->quantization.flags.diff_uv_delta;
                },
            },
            {
                "using_qmatrix",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->quantization.flags.using_qmatrix;
                },
            },
            {
                "qm_y",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->quantization.qm_y;
                },
            },
            {
                "qm_u",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->quantization.qm_u;
                },
            },
            {
                "qm_v",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->quantization.qm_v;
                },
            },
            {
                "segmentation_enabled",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.segmentation_enabled;
                },
            },
            {
                "segmentation_update_map",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.segmentation_update_map;
                },
            },
            {
                "segmentation_temporal_update",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.segmentation_temporal_update;
                },
            },
            {
                "segmentation_update_data",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.segmentation_update_data;
                },
            },
            {
                "feature_enabled",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return (pic.decode->segmentation.FeatureEnabled[coded.indices[0]] >> coded.indices[1]) &
                           1;
                },
            },
            {
                "feature_value",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->segmentation.FeatureData[coded.indices[0]][coded.indices[1]];
                },
            },
            {
                "delta_q_present",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.delta_q_present;
                },
            },
            {
                "delta_q_res",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.delta_q_res;
                },
            },
            {
                "delta_lf_present",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.delta_lf_present;
                },
            },
            {
                "delta_lf_res",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.delta_lf_res;
                },
            },
            {
                "delta_lf_multi",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.delta_lf_multi;
                },
            },
            {
                "loop_filter_level",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->loop_filter.loop_filter_level[coded.indices[0]];
                },
            },
            {
                "loop_filter_sharpness",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->loop_filter.loop_filter_sharpness;
                },
            },
            {
                "loop_filter_delta_enabled",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->loop_filter.flags.loop_filter_delta_enabled;
                },
            },
            {
                "loop_filter_delta_update",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->loop_filter.flags.loop_filter_delta_update;
                },
            },
            {
                "update_ref_delta",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return (pic.decode->loop_filter.update_ref_delta >> coded.indices[0]) & 1;
                },
            },
            {
                "loop_filter_ref_deltas",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->loop_filter.loop_filter_ref_deltas[coded.indices[0]];
                },
            },
            {
                "update_mode_delta",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return (pic.decode->loop_filter.update_mode_delta >> coded.indices[0]) & 1;
                },
            },
            {
                "loop_filter_mode_deltas",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->loop_filter.loop_filter_mode_deltas[coded.indices[0]];
                },
            },
            {
                "cdef_damping_minus_3",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->cdef.cdef_damping_minus_3;
                },
            },
            {
                "cdef_bits",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->cdef.cdef_bits;
                },
            },
            {
                "cdef_y_pri_strength",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->cdef.cdef_y_pri_strength[coded.indices[0]];
                },
            },
            {
                "cdef_y_sec_strength",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->cdef.cdef_y_sec_strength[coded.indices[0]];
                },
            },
            {
                "cdef_uv_pri_strength",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->cdef.cdef_uv_pri_strength[coded.indices[0]];
                },
            },
            {
                "cdef_uv_sec_strength",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->cdef.cdef_uv_sec_strength[coded.indices[0]];
                },
            },
            {
                "lr_type",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    const auto type = pic.decode->loop_restoration.FrameRestorationType[coded.indices[0]];
                    return std::ranges::find(coded_restoration_types, type) - coded_restoration_types.begin();
                },
            },
            {
                "lr_unit_shift",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->loop_restoration.LoopRestorationSize[0] - 1;
                },
            },
            {
                "lr_uv_shift",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    const auto& sizes = pic.decode->loop_restoration.LoopRestorationSize;
                    return sizes[0] - sizes[1];
                },
            },
            {
                "tx_mode",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.TxMode;
                },
            },
            {
                "reference_select",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.reference_select;
                },
            },
            {
                "skip_mode_present",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.skip_mode_present;
                },
            },
            {
                "allow_warped_motion",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.allow_warped_motion;
                },
            },
            {
                "reduced_tx_set",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.reduced_tx_set;
                },
            },
            {
                "is_global",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->global_motion.GmType[coded.indices[0]] != 0;
                },
            },
            {
                "is_rot_zoom",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->global_motion.GmType[coded.indices[0]] == 2;
                },
            },
            {
                "is_translation",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->global_motion.GmType[coded.indices[0]] == 1;
                },
            },

        };

        const auto grain_fields = std::map<std::string_view, frame_field>{
            {
                "apply_grain",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->info.flags.apply_grain;
                },
            },
            {
                "grain_seed",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.grain_seed;
                },
            },
            {
                "update_grain",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.flags.update_grain;
                },
            },
            {
                "film_grain_params_ref_idx",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.film_grain_params_ref_idx;
                },
            },
            {
                "num_y_points",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.num_y_points;
                },
            },
            {
                "point_y_value",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->film_grain.point_y_value[coded.indices[0]];
                },
            },
            {
                "point_y_scaling",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->film_grain.point_y_scaling[coded.indices[0]];
                },
            },
            {
                "chroma_scaling_from_luma",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.flags.chroma_scaling_from_luma;
                },
            },
            {
                "num_cb_points",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.num_cb_points;
                },
            },
            {
                "point_cb_value",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->film_grain.point_cb_value[coded.indices[0]];
                },
            },
            {
                "point_cb_scaling",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->film_grain.point_cb_scaling[coded.indices[0]];
                },
            },
            {
                "num_cr_points",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.num_cr_points;
                },
            },
            {
                "point_cr_value",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->film_grain.point_cr_value[coded.indices[0]];
                },
            },
            {
                "point_cr_scaling",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return pic.decode->film_grain.point_cr_scaling[coded.indices[0]];
                },
            },
            {
                "grain_scaling_minus_8",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.grain_scaling_minus_8;
                },
            },
            {
                "ar_coeff_lag",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.ar_coeff_lag;
                },
            },
            {
                "ar_coeffs_y_plus_128",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return static_cast<std::uint8_t>(
                        pic.decode->film_grain.ar_coeffs_y_plus_128[coded.indices[0]]);
                },
            },
            {
                "ar_coeffs_cb_plus_128",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return static_cast<std::uint8_t>(
                        pic.decode->film_grain.ar_coeffs_cb_plus_128[coded.indices[0]]);
                },
            },
            {
                "ar_coeffs_cr_plus_128",
                [](const auto&, const auto& pic, const auto& coded) -> std::int64_t {
                    return static_cast<std::uint8_t>(
                        pic.decode->film_grain.ar_coeffs_cr_plus_128[coded.indices[0]]);
                },
            },
            {
                "ar_coeff_shift_minus_6",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.ar_coeff_shift_minus_6;
                },
            },
            {
                "grain_scale_shift",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.grain_scale_shift;
                },
            },
            {
                "cb_mult",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.cb_mult;
                },
            },
            {
                "cb_luma_mult",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.cb_luma_mult;
                },
            },
            {
                "cb_offset",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.cb_offset;
                },
            },
            {
                "cr_mult",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.cr_mult;
                },
            },
            {
                "cr_luma_mult",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.cr_luma_mult;
                },
            },
            {
                "cr_offset",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.cr_offset;
                },
            },
            {
                "overlap_flag",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.flags.overlap_flag;
                },
            },
            {
                "clip_to_restricted_range",
                [](const auto&, const auto& pic, const auto&) -> std::int64_t {
                    return pic.decode->film_grain.flags.clip_to_restricted_range;
                },
            },

        };

        constexpr auto not_held = std::to_array<std::string_view>({
            "decoder_model_info_present_flag",
            "buffer_delay_length_minus_1",
            "num_units_in_decoding_tick",
            "buffer_removal_time_length_minus_1",
            "frame_presentation_time_length_minus_1",
            "operating_points_cnt_minus_1",
            "operating_point_idc",
            "decoder_model_present_for_this_op",
            "decoder_buffer_delay",
            "encoder_buffer_delay",
            "low_delay_mode_flag",
            "initial_display_delay_present_for_this_op",
            "initial_display_delay_minus_1",
            "frame_to_show_map_idx",
            "display_frame_id",
            "frame_presentation_time",
            "buffer_removal_time",
            "showable_frame",
            "ref_order_hint",
            "last_frame_idx",
            "gold_frame_idx",
            "ref_frame_idx",
            "found_ref",
            "render_width_minus_1",
            "render_height_minus_1",
            "tile_cols_log2",
            "tile_rows_log2",
            "delta_q_y_dc.delta_coded",
            "delta_q_u_dc.delta_coded",
            "delta_q_u_ac.delta_coded",
            "delta_q_v_dc.delta_coded",
            "delta_q_v_ac.delta_coded",
            "subexp_more_bits",
            "subexp_bits",
            "subexp_final_bits",
            "gm_params",
            "tile_start_and_end_present_flag",
            "tg_start",
            "tg_end",
        });

        constexpr auto loaded_from_reference = std::to_array<std::string_view>({
            "update_grain",
            "film_grain_params_ref_idx",
        });

        auto frame_field_of(const std::string& name) -> std::optional<frame_field> {
            for (const auto& table :
                 {std::cref(frame_fields), std::cref(coding_fields), std::cref(grain_fields)}) {
                if (const auto found = table.get().find(name); found != table.get().end()) {
                    return found->second;
                }
            }

            return std::nullopt;
        }

        auto check_sequence(const unit& header, const media::av1::sequence& sequence) -> void {
            for (const auto& coded : header.elements) {
                SCOPED_TRACE(coded.name);
                const auto field = sequence_fields.find(coded.name);
                if (field != sequence_fields.end()) {
                    EXPECT_EQ(field->second(sequence, coded), coded.value);
                } else {
                    EXPECT_TRUE(std::ranges::contains(not_held, coded.name))
                        << "no table entry for this element";
                }
            }
        }

        auto with_bit(std::vector<std::byte> config, std::size_t position) -> media::video_stream {
            config[4 + (position / 8)] |= static_cast<std::byte>(0x80 >> (position % 8));
            return {.codec = "av1", .config = std::move(config), .frames = {}};
        }

        auto written_header(bool hints, std::optional<bool> equal_intervals) -> std::vector<std::byte> {
            auto bits = std::vector<bool>{};
            const auto put = [&](std::uint32_t value, std::uint32_t count) -> void {
                for (auto i = count; i > 0; i--) {
                    bits.push_back(((value >> (i - 1)) & 1U) != 0);
                }
            };
            if (equal_intervals) {
                put(0, 5);
                put(1, 1);
                put(1, 32);
                put(30, 32);
                put(*equal_intervals ? 3 : 0, *equal_intervals ? 2 : 1);
                put(1, 1);
                put(9, 5);
                put(1, 32);
                put(9, 5);
                put(9, 5);
                put(0, 24);
            } else {
                put(0, 29);
            }
            put(8, 4);
            put(6, 4);
            put(319, 9);
            put(127, 7);
            put(0, 8);
            put(hints ? 4 : 0, hints ? 3 : 1);
            put(0, 2);
            put(6, hints ? 3 : 0);
            put(0, 11);
            put(1, 1);
            put(0, (8 - (bits.size() % 8)) % 8);

            auto obu = bytes_from({0x0a, static_cast<std::uint8_t>(bits.size() / 8)});
            for (auto i = 0uz; i < bits.size(); i += 8) {
                auto value = 0U;
                for (auto bit = i; bit < i + 8; bit++) {
                    value = (value << 1) | (bits[bit] ? 1U : 0U);
                }
                obu.push_back(static_cast<std::byte>(value));
            }

            return obu;
        }
    } // namespace

    TEST(media_av1, fills_the_std_structures_with_every_element_the_trace_holds) {
        for (const auto name : av1_clips) {
            SCOPED_TRACE(name);
            const auto read = read_clip(std::string{name} + ".mp4");
            const auto headers = read_trace(name);
            auto decoder = media::av1::decoder::make(read.video);
            ASSERT_TRUE(decoder) << decoder.error();
            ASSERT_LE(headers.extradata.size(), 1uz);
            ASSERT_EQ(decoder->sequence().has_value(), !headers.extradata.empty());
            if (decoder->sequence()) {
                check_sequence(headers.extradata.front(), *decoder->sequence());
            }

            ASSERT_EQ(headers.packets.size(), read.packets.size());
            for (auto i = 0uz; i < read.packets.size(); i++) {
                SCOPED_TRACE(std::format("packet {}", i));
                const auto made = decoder->decode(read.packets[i]);
                ASSERT_TRUE(made) << made.error();

                const auto& sequence = *decoder->sequence();
                auto next = 0uz;
                for (const auto& coded_unit : headers.packets[i]) {
                    if (coded_unit.type == "sequence_header") {
                        check_sequence(coded_unit, sequence);
                    }
                    if (coded_unit.type != "frame" && coded_unit.type != "frame_header") {
                        continue;
                    }

                    ASSERT_LT(next, made->size());
                    const auto& picture = (*made)[next];
                    const auto loaded = value_of(coded_unit, "update_grain") == 0;
                    next++;
                    for (const auto& coded : coded_unit.elements) {
                        SCOPED_TRACE(coded.name);
                        const auto field = frame_field_of(coded.name);
                        if (loaded && std::ranges::contains(loaded_from_reference, coded.name)) {
                            continue;
                        }
                        if (!field) {
                            EXPECT_TRUE(std::ranges::contains(not_held, coded.name))
                                << "no table entry for this element";
                        } else if (picture.decode || coded.name == "show_existing_frame") {
                            EXPECT_EQ((*field)(sequence, picture, coded), coded.value);
                        } else {
                            ADD_FAILURE()
                                << "the picture shows an earlier one, where the trace decodes a frame";
                        }
                    }

                    if (coded_unit.size) {
                        ASSERT_TRUE(picture.decode);
                        const auto& info = picture.decode->info;
                        const auto denominator = info.flags.use_superres != 0 ? info.coded_denom + 9U : 8U;
                        EXPECT_EQ(coded_unit.size->upscaled, picture.frame.width);
                        EXPECT_EQ(coded_unit.size->height, picture.frame.height);
                        EXPECT_EQ(coded_unit.size->width,
                                  ((picture.frame.width * 8) + (denominator / 2)) / denominator);
                        EXPECT_EQ(coded_unit.size->columns, picture.decode->tile_info.TileCols);
                        EXPECT_EQ(coded_unit.size->rows, picture.decode->tile_info.TileRows);
                        EXPECT_EQ(picture.decode->tiles.size(),
                                  coded_unit.size->columns * coded_unit.size->rows);
                    }
                }

                EXPECT_EQ(next, made->size());
            }
        }
    }

    TEST(media_av1, references_order_hints_output_and_tiles_follow_a_model_replayed_from_the_trace) {
        for (const auto name : av1_clips) {
            SCOPED_TRACE(name);
            const auto read = read_clip(std::string{name} + ".mp4");
            const auto headers = read_trace(name);
            auto decoder = media::av1::decoder::make(read.video);
            ASSERT_TRUE(decoder) << decoder.error();
            ASSERT_EQ(headers.packets.size(), read.packets.size());

            auto keys = std::vector<bool>{};
            auto order_hints = std::vector<std::int64_t>{};
            auto entries = std::array<std::optional<std::size_t>, 8>{};
            auto owners = std::array<std::optional<std::size_t>, 9>{};
            for (auto i = 0uz; i < read.packets.size(); i++) {
                SCOPED_TRACE(std::format("packet {}", i));
                const auto& packet = read.packets[i];
                const auto made = decoder->decode(packet);
                ASSERT_TRUE(made) << made.error();

                auto next = 0uz;
                for (const auto& coded_unit : headers.packets[i]) {
                    if (coded_unit.type != "frame" && coded_unit.type != "frame_header") {
                        continue;
                    }

                    ASSERT_LT(next, made->size());
                    const auto& picture = (*made)[next];
                    next++;
                    ASSERT_LT(picture.slot, owners.size());
                    if (value_of(coded_unit, "show_existing_frame") == 1) {
                        const auto shown = entries.at(value_of(coded_unit, "frame_to_show_map_idx").value());
                        EXPECT_EQ(owners[picture.slot], shown);
                        EXPECT_TRUE(picture.shown);
                        EXPECT_FALSE(picture.decode);
                        if (shown && keys[*shown]) {
                            entries.fill(shown);
                        }

                        continue;
                    }

                    ASSERT_TRUE(picture.decode);
                    const auto& decode = *picture.decode;
                    const auto number = keys.size();
                    const auto type = value_of(coded_unit, "frame_type").value_or(0);
                    keys.push_back(type == 0);
                    order_hints.push_back(value_of(coded_unit, "order_hint").value_or(0));
                    EXPECT_EQ(picture.shown, value_of(coded_unit, "show_frame").value_or(1) == 1);

                    if (type == 0 || type == 2) {
                        EXPECT_TRUE(std::ranges::none_of(decode.reference_slots, has_value));
                        EXPECT_TRUE(decode.references.empty());
                    }
                    for (auto ref = 0uz; ref < decode.reference_slots.size() && type != 0 && type != 2;
                         ref++) {
                        const auto expected = entries.at(value_of(coded_unit, "ref_frame_idx", ref).value());
                        const auto slot = decode.reference_slots[ref];
                        ASSERT_TRUE(expected && slot);
                        EXPECT_EQ(owners.at(*slot), expected) << "reference " << ref;
                        EXPECT_EQ(decode.info.OrderHints[ref + 1], order_hints[*expected])
                            << "reference " << ref;

                        const auto bound =
                            std::ranges::find(decode.references, *slot, &media::av1::reference::slot);
                        ASSERT_NE(bound, decode.references.end());
                        EXPECT_EQ(bound->info.OrderHint, order_hints[*expected]);
                    }

                    auto slots = decode.references | std::views::transform(&media::av1::reference::slot) |
                                 std::ranges::to<std::vector>();
                    std::ranges::sort(slots);
                    EXPECT_EQ(std::ranges::adjacent_find(slots), slots.end());
                    EXPECT_EQ(decode.setup.OrderHint, order_hints[number]);

                    owners[picture.slot] = number;
                    const auto refresh = value_of(coded_unit, "refresh_frame_flags").value_or(0xff);
                    for (auto entry = 0uz; entry < entries.size(); entry++) {
                        if (((refresh >> entry) & 1) != 0) {
                            entries[entry] = number;
                        }
                    }
                }
                EXPECT_EQ(next, made->size());

                for (auto picture = 0uz; picture < made->size(); picture++) {
                    if (!(*made)[picture].decode) {
                        continue;
                    }

                    const auto& tiles = (*made)[picture].decode->tiles;
                    auto end = std::uint64_t{(*made)[picture].decode->header_offset};
                    for (const auto& tile : tiles) {
                        EXPECT_GE(tile.offset, end);
                        EXPECT_GT(tile.size, 0U);
                        end = std::uint64_t{tile.offset} + tile.size;
                        EXPECT_LE(end, packet.data.size());
                    }

                    const auto later = std::span{*made}.subspan(picture + 1);
                    const auto following =
                        std::ranges::find_if(later, [](const media::av1::picture& next) -> bool {
                            return next.decode.has_value();
                        });
                    const auto boundary =
                        following == later.end() ? packet.data.size() : following->decode->header_offset;
                    if (tiles.size() == 1) {
                        EXPECT_EQ(end, boundary);
                    }
                }
            }
        }
    }

    TEST(media_av1, makes_a_decoder_from_the_config_record_or_from_the_stream_and_refuses_other_codecs) {
        const auto read = read_clip("av1_8bit.mp4");
        auto configured = media::av1::decoder::make(read.video);
        ASSERT_TRUE(configured) << configured.error();
        ASSERT_TRUE(configured->sequence());
        EXPECT_EQ(configured->sequence()->frames.width, 176U);
        EXPECT_EQ(configured->sequence()->frames.format, media::frame_format::nv12);

        auto stream = read.video;
        stream.config.resize(4);
        auto described = media::av1::decoder::make(stream);
        stream.config.clear();
        auto bare = media::av1::decoder::make(stream);
        ASSERT_TRUE(described && bare);
        EXPECT_FALSE(described->sequence() || bare->sequence());
        EXPECT_TRUE(has_error(bare->decode(read.packets[1]), media::error_code::invalid_data,
                              "the frame header at offset 0 comes before any sequence header"));

        const auto from_config = configured->decode(read.packets[0]);
        const auto from_stream = bare->decode(read.packets[0]);
        ASSERT_TRUE(from_config && from_stream);
        EXPECT_FALSE(from_config->front().new_sequence);
        EXPECT_TRUE(from_stream->front().new_sequence);
        EXPECT_EQ(bytes_of(configured->sequence()->header), bytes_of(bare->sequence()->header));
        EXPECT_EQ(bytes_of(configured->sequence()->color), bytes_of(bare->sequence()->color));

        auto moved = std::move(*configured);
        EXPECT_TRUE(moved.decode(read.packets[1]).has_value());

        EXPECT_TRUE(has_error(media::av1::decoder::make({.codec = "h264", .config = {}, .frames = {}}),
                              media::error_code::invalid_argument, "the stream is h264, not av1"));
        const auto refused =
            std::to_array<std::tuple<std::vector<std::byte>, media::error_code, std::string_view>>({
                {bytes_from({0x81}), media::error_code::invalid_data, "the av1C record is 1 bytes"},
                {bytes_from({0x01, 0x00, 0x0c, 0x00}), media::error_code::invalid_data, "marker bit is 0"},
                {bytes_from({0x82, 0x00, 0x0c, 0x00}), media::error_code::not_supported, "version 2"},
                {
                    bytes_from({0x81, 0x20, 0x0c, 0x00}),
                    media::error_code::not_supported,
                    "a profile 1 stream",
                },
                {
                    bytes_from({0x81, 0x00, 0x1c, 0x00}),
                    media::error_code::not_supported,
                    "a profile 0 monochrome stream",
                },
                {
                    bytes_from({0x81, 0x00, 0x0c, 0x00, 0x0a, 0x0b, 0x00}),
                    media::error_code::truncated,
                    "in the av1C record, the OBU at offset 4 is 11 bytes, more than the 1 left",
                },
            });
        for (const auto& [config, code, mentioned] : refused) {
            EXPECT_TRUE(has_error(media::av1::decoder::make({.codec = "av1", .config = config, .frames = {}}),
                                  code, mentioned));
        }
    }

    TEST(media_av1, starts_a_new_sequence_only_where_a_coded_video_sequence_may_start) {
        const auto tools = read_clip("av1_tools.mp4");
        auto decoder = media::av1::decoder::make(tools.video);
        ASSERT_TRUE(decoder) << decoder.error();

        auto changes = std::vector<std::size_t>{};
        auto superres = std::vector<bool>{};
        for (auto i = 0uz; i < tools.packets.size(); i++) {
            const auto made = decoder->decode(tools.packets[i]);
            ASSERT_TRUE(made) << made.error();
            for (const auto& picture : *made) {
                if (picture.new_sequence) {
                    changes.push_back(i);
                    superres.push_back(decoder->sequence()->header.flags.enable_superres != 0);
                }
            }
        }
        EXPECT_EQ(changes, (std::vector<std::size_t>{8, 20}));
        EXPECT_EQ(superres, (std::vector<bool>{true, false}));

        const auto eight = read_clip("av1_8bit.mp4");
        const auto ten = read_clip("av1_10bit.mp4");
        const auto in_force = std::span{eight.video.config}.subspan(4);
        const auto other = std::span{ten.video.config}.subspan(4);
        auto repeated = media::av1::decoder::make(eight.video);
        ASSERT_TRUE(repeated) << repeated.error();
        ASSERT_TRUE(repeated->decode(eight.packets[0]).has_value());
        EXPECT_TRUE(repeated->decode(joined({in_force})).value().empty());
        EXPECT_FALSE(repeated->decode(eight.packets[1]).value().front().new_sequence);

        const auto refused = std::to_array<std::pair<media::packet, std::string_view>>({
            {
                joined({other, eight.packets[1].data}),
                "changes the sequence, and the frame there is no shown key frame",
            },
            {joined({eight.packets[1].data, other}), "follows a frame header and changes the sequence"},
            {joined({other}), "changes the sequence, and no shown key frame follows it"},
        });
        for (const auto& [packet, mentioned] : refused) {
            auto changed = media::av1::decoder::make(eight.video);
            ASSERT_TRUE(changed && changed->decode(eight.packets[0]));
            EXPECT_TRUE(has_error(changed->decode(packet), media::error_code::invalid_data, mentioned));
        }
    }

    TEST(media_av1, refuses_other_profiles_monochrome_spatial_layers_large_frames_and_tile_lists) {
        const auto read = read_clip("av1_8bit.mp4");
        const auto& config = read.video.config;
        const auto refused =
            std::to_array<std::tuple<media::video_stream, media::error_code, std::string_view>>({
                {with_bit(config, 18), media::error_code::not_supported, "is profile 1 (4:4:4)"},
                {with_bit(config, 89), media::error_code::not_supported, "is monochrome"},
                {
                    with_bit(with_bit(config, 30).config, 31),
                    media::error_code::not_supported,
                    "puts 2 spatial layers",
                },
                {with_bit(config, 45), media::error_code::limit_exceeded, "more than the 16384x8704"},
            });
        for (const auto& [stream, code, mentioned] : refused) {
            EXPECT_TRUE(has_error(media::av1::decoder::make(stream), code, mentioned));
        }

        auto decoder = media::av1::decoder::make(read.video);
        ASSERT_TRUE(decoder) << decoder.error();
        EXPECT_TRUE(has_error(decoder->decode(joined({bytes_from({0x42, 0x00})})),
                              media::error_code::not_supported, "rei doesn't decode large scale tiles"));
    }

    TEST(media_av1, reports_cut_off_and_corrupted_packets_and_resumes_at_the_next_key_frame) {
        const auto read = read_clip("av1_tools.mp4");
        const auto first_key = 0uz;
        const auto next_key = 8uz;
        auto fresh = media::av1::decoder::make(read.video);
        ASSERT_TRUE(fresh) << fresh.error();
        const auto expected = decoded(*fresh, std::span{read.packets}.subspan(next_key));
        const auto& damaged = read.packets[first_key + 1];

        const auto resumes = [&](const media::packet& packet) -> std::optional<rei::error> {
            auto decoder = media::av1::decoder::make(read.video);
            EXPECT_TRUE(decoder && decoder->decode(read.packets[first_key]));
            auto made = decoder->decode(packet);
            if (made) {
                return std::nullopt;
            }

            for (auto i = first_key + 2; i < next_key; i++) {
                const auto skipped = decoder->decode(read.packets[i]);
                EXPECT_TRUE(skipped && skipped->empty()) << "packet " << i;
            }

            const auto resumed = decoded(*decoder, std::span{read.packets}.subspan(next_key));
            EXPECT_TRUE(std::ranges::equal(resumed, expected,
                                           [](const pictures& left, const pictures& right) -> bool {
                                               return std::ranges::equal(left, right, same);
                                           }));
            return made.error();
        };

        auto cut = 0uz;
        for (auto length = 0uz; length < damaged.data.size(); length++) {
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

        auto probe = media::av1::decoder::make(read.video);
        ASSERT_TRUE(probe && probe->decode(read.packets[first_key]));
        const auto header_end = probe->decode(damaged).value().front().decode.value().tiles.front().offset;
        auto corrupted = 0uz;
        for (auto bit = 0uz; bit < header_end * 8uz; bit++) {
            auto packet = damaged;
            packet.data[bit / 8] ^= static_cast<std::byte>(0x80 >> (bit % 8));
            corrupted += resumes(packet) ? 1 : 0;
        }
        EXPECT_GT(corrupted, header_end * 8uz / 4);
    }

    TEST(media_av1, a_hidden_key_frame_ends_the_wait_once_it_is_shown_unless_a_dropped_frame_replaced_it) {
        const auto hidden = read_clip("av1_hidden_key.mp4");
        auto decoder = media::av1::decoder::make(hidden.video);
        ASSERT_TRUE(decoder) << decoder.error();
        const auto resumed = decoded(*decoder, std::span{hidden.packets}.subspan(3));
        ASSERT_EQ(resumed.size(), 6uz);
        ASSERT_EQ(resumed[0].size(), 1uz);
        const auto& key = resumed[0].front();
        ASSERT_TRUE(key.decode && !key.shown);
        EXPECT_EQ(key.decode->info.frame_type, STD_VIDEO_AV1_FRAME_TYPE_KEY);
        EXPECT_TRUE(resumed[1].empty() && resumed[2].empty());

        ASSERT_EQ(resumed[3].size(), 1uz);
        const auto& again = resumed[3].front();
        EXPECT_TRUE(again.shown && !again.decode);
        EXPECT_EQ(again.slot, key.slot);

        ASSERT_EQ(resumed[4].size(), 1uz);
        ASSERT_EQ(resumed[5].size(), 1uz);
        const auto& after = resumed[4].front();
        ASSERT_TRUE(after.decode && after.shown && resumed[5].front().decode);
        EXPECT_TRUE(
            std::ranges::all_of(after.decode->reference_slots,
                                [&](std::optional<std::uint8_t> slot) -> bool { return slot == key.slot; }));

        const auto lost = read_clip("av1_lost_key.mp4");
        auto waiting = media::av1::decoder::make(lost.video);
        ASSERT_TRUE(waiting) << waiting.error();
        const auto kept = decoded(*waiting, std::span{lost.packets}.subspan(2));
        ASSERT_EQ(kept.size(), 6uz);
        ASSERT_EQ(kept[0].size(), 1uz);
        EXPECT_TRUE(kept[0].front().decode && !kept[0].front().shown);
        EXPECT_TRUE(kept[1].empty() && kept[2].empty() && kept[3].empty());

        ASSERT_EQ(kept[4].size(), 1uz);
        const auto& next = kept[4].front();
        ASSERT_TRUE(next.decode && next.shown);
        EXPECT_EQ(next.decode->info.frame_type, STD_VIDEO_AV1_FRAME_TYPE_KEY);
        ASSERT_EQ(kept[5].size(), 1uz);
        EXPECT_TRUE(kept[5].front().decode && kept[5].front().shown);
    }

    TEST(media_av1, reset_forgets_the_references_and_waits_for_the_next_key_frame) {
        const auto read = read_clip("av1_8bit.mp4");
        auto decoder = media::av1::decoder::make(read.video);
        auto fresh = media::av1::decoder::make(read.video);
        ASSERT_TRUE(decoder && fresh);
        decoder->reset();
        decoded(*decoder, std::span{read.packets}.first(5));

        decoder->reset();
        EXPECT_TRUE(decoder->sequence());
        for (auto i = 5uz; i < 8uz; i++) {
            const auto skipped = decoder->decode(read.packets[i]);
            EXPECT_TRUE(skipped && skipped->empty()) << "packet " << i;
        }

        const auto resumed = decoded(*decoder, std::span{read.packets}.subspan(8));
        const auto expected = decoded(*fresh, std::span{read.packets}.subspan(8));
        EXPECT_TRUE(
            std::ranges::equal(resumed, expected, [](const pictures& left, const pictures& right) -> bool {
                return std::ranges::equal(left, right, same);
            }));
    }

    TEST(media_av1,
         an_encoder_plans_key_frames_at_its_interval_when_asked_and_after_a_reset_and_p_frames_on_the_last) {
        const auto read = read_clip("av1_8bit.mp4");
        const auto parsed = media::av1::decoder::make(read.video);
        ASSERT_TRUE(parsed && parsed->sequence());
        const auto hints = 1U << (parsed->sequence()->header.order_hint_bits_minus_1 + 1U);
        const auto header = std::span{read.video.config}.subspan(4);

        auto encoder =
            media::av1::encoder::make({.key_interval = 5}, header, {.numerator = 1, .denominator = 30});
        ASSERT_TRUE(encoder) << encoder.error();
        EXPECT_EQ(encoder->interval(), 5U);

        auto held = std::array<std::uint8_t, 8>{};
        auto last_key = 0uz;
        auto wrapped = false;
        for (auto i = 0uz; i < 300; i++) {
            SCOPED_TRACE(std::format("frame {}", i));
            const auto forced = i == 7 || i == 9;
            if (i == 200) {
                encoder->reset();
            }

            const auto plan = encoder->plan(forced);
            const auto key = i == 0 || forced || i == 200 || i - last_key == 5;
            last_key = key ? i : last_key;
            const auto slot = static_cast<std::uint8_t>(i % 2);
            const auto hint = static_cast<std::uint8_t>(i % hints);
            wrapped = wrapped || (i > 0 && hint == 0);

            const auto& info = plan.info;
            EXPECT_EQ(plan.time, static_cast<media::ticks>(i));
            EXPECT_EQ(plan.key, key);
            EXPECT_EQ(plan.slot, slot);
            EXPECT_EQ(plan.reference,
                      key ? std::nullopt : std::optional{static_cast<std::uint8_t>(slot ^ 1U)});
            EXPECT_EQ(info.frame_type, key ? STD_VIDEO_AV1_FRAME_TYPE_KEY : STD_VIDEO_AV1_FRAME_TYPE_INTER);
            EXPECT_EQ(info.order_hint, hint);
            EXPECT_EQ(info.refresh_frame_flags, key ? 0xffU : 1U << slot);
            EXPECT_EQ(info.primary_ref_frame, key ? STD_VIDEO_AV1_PRIMARY_REF_NONE : 0U);
            EXPECT_EQ(info.flags.error_resilient_mode, key ? 1U : 0U);
            EXPECT_EQ(info.flags.show_frame, 1U);
            EXPECT_EQ(info.flags.showable_frame, key ? 0U : 1U);
            EXPECT_EQ(info.flags.frame_size_override_flag, 0U);
            EXPECT_EQ(info.flags.segmentation_enabled, 0U);
            EXPECT_TRUE(std::ranges::equal(info.ref_order_hint, held)) << "the hints the eight entries hold";
            if (!key) {
                EXPECT_TRUE(std::ranges::all_of(info.ref_frame_idx, [&](std::int8_t index) -> bool {
                    return index == (slot ^ 1);
                })) << "every reference name is the frame before";
            }
            EXPECT_EQ(plan.setup.frame_type, info.frame_type);
            EXPECT_EQ(plan.setup.OrderHint, hint);
            EXPECT_EQ(info.pQuantization, nullptr);

            for (auto entry = 0uz; entry < held.size(); entry++) {
                held[entry] = ((info.refresh_frame_flags >> entry) & 1U) != 0 ? hint : held[entry];
            }
        }
        EXPECT_TRUE(wrapped) << "the order hints wrap at " << hints;

        for (const auto& [tick, interval] : std::to_array<std::pair<media::time_base, std::uint32_t>>({
                 {{.numerator = 1001, .denominator = 30000}, 60},
                 {{.numerator = 1, .denominator = 60}, 120},
                 {{.numerator = 1, .denominator = 25}, 50},
                 {{.numerator = 3, .denominator = 1}, 1},
             })) {
            const auto made = media::av1::encoder::make({}, header, tick);
            ASSERT_TRUE(made) << made.error();
            EXPECT_EQ(made->interval(), interval)
                << "two seconds' worth of frames at " << tick.numerator << "/" << tick.denominator;
        }
    }

    TEST(media_av1, an_encoder_describes_its_stream_with_the_record_a_reader_gives_for_the_same_header) {
        auto described = 0uz;
        for (const std::string_view file : {
                 "av1_8bit.mp4",
                 "av1_10bit.mp4",
                 "av1_odd.mp4",
                 "av1_tools.mp4",
                 "av1_groups.mkv",
                 "av1_live.webm",
             }) {
            SCOPED_TRACE(file);
            const auto read = read_clip(file);
            const auto tick = media::time_base{.numerator = 1001, .denominator = 30000};
            const auto encoder = media::av1::encoder::make({}, std::span{read.video.config}.subspan(4), tick);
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
            const auto parsed = media::av1::decoder::make(bare);
            ASSERT_TRUE(parsed && parsed->sequence());
            const auto& expected = parsed->sequence()->frames;

            const auto& stream = encoder->stream();
            EXPECT_EQ(stream.codec, "av1");
            EXPECT_EQ(stream.config, read.video.config);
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
            described++;
        }
        EXPECT_EQ(described, 6uz);
    }

    TEST(media_av1,
         reads_the_chroma_position_its_sequence_header_says_and_unspecified_for_unknown_or_reserved) {
        const auto left_header = bytes_from({
            0x0a,
            0x8e,
            0x00,
            0x00,
            0x00,
            0x00,
            0x04,
            0x3c,
            0xfd,
            0xfc,
            0x02,
            0x1c,
            0x10,
            0x10,
            0x10,
            0x12,
            0x40,
        });
        const auto tick = media::time_base{.numerator = 1, .denominator = 30};
        for (const auto& [position, siting] : std::to_array<std::pair<std::uint32_t, media::chroma_siting>>({
                 {0, media::chroma_siting::unspecified},
                 {1, media::chroma_siting::left},
                 {2, media::chroma_siting::top_left},
                 {3, media::chroma_siting::unspecified},
             })) {
            SCOPED_TRACE(std::format("chroma_sample_position {}", position));
            auto header = left_header;
            header[15] = static_cast<std::byte>(0x10U | (position << 1U));
            const auto encoder = media::av1::encoder::make({}, header, tick);
            ASSERT_TRUE(encoder) << encoder.error();
            const auto& stream = encoder->stream();
            EXPECT_EQ(stream.frames.siting, siting);
            ASSERT_GE(stream.config.size(), 4U);
            EXPECT_EQ(std::to_integer<std::uint32_t>(stream.config[2]) & 3U, position)
                << "av1C says the position its sequence header says";

            auto bare = stream;
            bare.frames.siting = media::chroma_siting::unspecified;
            const auto read = media::av1::decoder::make(bare);
            ASSERT_TRUE(read) << read.error();
            ASSERT_TRUE(read->sequence());
            EXPECT_EQ(read->sequence()->frames.siting, siting) << "the record read back";

            const auto path = scratch() / "sited.mkv";
            auto writer = media::basic_muxer<media::matroska>::create(path, stream);
            ASSERT_TRUE(writer) << writer.error();
            ASSERT_TRUE(writer->close());
            const auto copy = video_of<media::basic_demuxer<media::mp4, media::matroska>>(path);
            ASSERT_TRUE(copy) << copy.error();
            EXPECT_EQ(copy->stream().frames.siting, siting) << "Matroska says what the encoder's stream says";
        }

        auto unknown = read_clip("av1_8bit.mp4");
        unknown.video.frames.siting = media::chroma_siting::top_left;
        const auto path = scratch() / "unknown_under_top_left.mkv";
        auto writer = media::basic_muxer<media::matroska>::create(path, unknown.video);
        ASSERT_TRUE(writer) << writer.error();
        ASSERT_TRUE(writer->write(unknown.packets.front()));
        ASSERT_TRUE(writer->close());
        auto contained = video_of<media::basic_demuxer<media::mp4, media::matroska>>(path);
        ASSERT_TRUE(contained) << contained.error();
        auto decoder = media::av1::decoder::make(contained->stream());
        ASSERT_TRUE(decoder) << decoder.error();
        const auto first = contained->read();
        ASSERT_TRUE(first && *first);
        ASSERT_TRUE(decoder->decode(**first));
        ASSERT_TRUE(decoder->sequence());
        EXPECT_EQ(decoder->sequence()->frames.siting, media::chroma_siting::top_left)
            << "a stream that says unknown, sited by its Matroska container";

        for (const std::string_view file :
             {"av1_8bit.mp4", "av1_10bit.mp4", "av1_odd.mp4", "av1_tools.mp4"}) {
            SCOPED_TRACE(file);
            auto read = read_clip(file);
            const auto decoder = media::av1::decoder::make(read.video);
            ASSERT_TRUE(decoder && decoder->sequence());
            EXPECT_EQ(decoder->sequence()->frames.siting, media::chroma_siting::unspecified)
                << "chroma_sample_position 0";

            read.video.frames.siting = media::chroma_siting::center;
            const auto stated = media::av1::decoder::make(read.video);
            ASSERT_TRUE(stated && stated->sequence());
            EXPECT_EQ(stated->sequence()->frames.siting, media::chroma_siting::center)
                << "a siting the container states stands, as its colour does";
        }
    }

    TEST(media_av1, an_encoder_maps_quality_onto_the_q_index_range_and_refuses_settings_by_name) {
        const auto read = read_clip("av1_8bit.mp4");
        const auto header = std::span{read.video.config}.subspan(4);
        const auto tick = media::time_base{.numerator = 1, .denominator = 30};
        const auto index = [&](const media::av1& settings, std::uint32_t lowest,
                               std::uint32_t highest) -> std::optional<std::uint32_t> {
            const auto made = media::av1::encoder::make(settings, header, tick);
            EXPECT_TRUE(made) << made.error();
            return made ? made->q_index(lowest, highest) : std::nullopt;
        };

        EXPECT_EQ(index({.quality = 0}, 1, 255), 255U);
        EXPECT_EQ(index({.quality = 50}, 1, 255), 128U);
        EXPECT_EQ(index({}, 1, 255), 64U) << "the default quality, 75";
        EXPECT_EQ(index({.quality = 100}, 1, 255), 1U);
        EXPECT_EQ(index({.quality = 0}, 20, 200), 200U);
        EXPECT_EQ(index({.quality = 100}, 20, 200), 20U);
        EXPECT_EQ(index({.quality = 80, .bitrate = 4'000'000}, 1, 255), std::nullopt)
            << "a bitrate hands the q index to rate control";

        auto previous = 256U;
        for (auto quality = 0U; quality <= 100; quality++) {
            const auto chosen = index({.quality = static_cast<std::uint8_t>(quality)}, 1, 255).value_or(0);
            EXPECT_LE(chosen, previous) << "quality " << quality;
            previous = chosen;
        }

        const auto refused = std::to_array<std::tuple<media::av1, media::time_base, std::string_view>>({
            {{.quality = 101}, tick, "av1's quality goes from 0 to 100, and 101 was asked"},
            {{.bitrate = 0}, tick, "av1's bitrate is at least 1 bit a second, and 0 was asked"},
            {{.key_interval = 0}, tick, "av1's key frame interval is at least 1 frame, and 0 was asked"},
            {{}, {.numerator = 0, .denominator = 30}, "a frame lasts 0/30 s, which is no time"},
        });
        for (const auto& [settings, given, mentioned] : refused) {
            EXPECT_TRUE(has_error(media::av1::encoder::make(settings, header, given),
                                  media::error_code::invalid_argument, mentioned));
        }

        EXPECT_TRUE(has_error(media::av1::encoder::make({}, {}, tick), media::error_code::invalid_data,
                              "the encoder's sequence header is empty"));
        EXPECT_TRUE(has_error(media::av1::encoder::make({}, bytes_from({0x12, 0x00}), tick),
                              media::error_code::invalid_data,
                              "begins with an OBU of type 2, not a sequence header"));
        EXPECT_TRUE(has_error(media::av1::encoder::make({}, header.first(header.size() - 1), tick),
                              media::error_code::truncated,
                              "in the encoder's sequence header, the OBU at offset 0"));

        const auto plain = media::av1::encoder::make({}, written_header(true, std::nullopt), tick);
        ASSERT_TRUE(plain) << plain.error();
        EXPECT_EQ(plain->stream().config,
                  joined({bytes_from({0x81, 0x00, 0x0c, 0x00}), written_header(true, std::nullopt)}).data);
        EXPECT_EQ(plain->stream().frames.width, 320U);
        EXPECT_EQ(plain->stream().frames.height, 128U);
        EXPECT_TRUE(has_error(media::av1::encoder::make({}, written_header(false, std::nullopt), tick),
                              media::error_code::not_supported,
                              "has enable_order_hint 0, reduced_still_picture_header 0 and "
                              "frame_id_numbers_present_flag 0, and rei plans frames with order hints"));
    }

    TEST(media_av1,
         an_encoder_frames_each_packet_as_a_reader_gives_it_with_the_sequence_header_on_key_frames) {
        const auto read = read_clip("av1_8bit.mp4");
        const auto header = std::span{read.video.config}.subspan(4);
        auto encoder = media::av1::encoder::make({}, header, {.numerator = 1, .denominator = 30});
        ASSERT_TRUE(encoder) << encoder.error();
        const auto key = encoder->plan(false);
        const auto inter = encoder->plan(false);
        const auto& coded = read.packets[1].data;

        auto unsized = std::vector<std::byte>{};
        for (auto offset = 0uz; offset < coded.size();) {
            const auto first = std::to_integer<std::uint32_t>(coded[offset]);
            const auto extended = (first & 0x04) != 0;
            ASSERT_NE(first & 0x02, 0U) << "the reader's packet has a size field";
            auto size = 0uz;
            auto cursor = offset + (extended ? 2uz : 1uz);
            for (auto shift = 0uz;; shift += 7) {
                const auto part = std::to_integer<std::size_t>(coded[cursor++]);
                size |= (part & 0x7f) << shift;
                if ((part & 0x80) == 0) {
                    break;
                }
            }

            if (cursor + size < coded.size()) {
                unsized.append_range(std::span{coded}.subspan(offset, cursor + size - offset));
            } else {
                unsized.push_back(static_cast<std::byte>(first & ~0x02U));
                if (extended) {
                    unsized.push_back(coded[offset + 1]);
                }
                unsized.append_range(std::span{coded}.subspan(cursor, size));
            }
            offset = cursor + size;
        }
        ASSERT_LT(unsized.size(), coded.size());

        const auto as_is = encoder->packet(coded, inter);
        ASSERT_TRUE(as_is) << as_is.error();
        EXPECT_EQ(as_is->data, coded);
        EXPECT_EQ(as_is->time, 1);
        EXPECT_EQ(as_is->duration, 1);
        EXPECT_FALSE(as_is->decode_time);
        EXPECT_FALSE(as_is->key);

        const auto sized = encoder->packet(unsized, inter);
        ASSERT_TRUE(sized) << sized.error();
        EXPECT_EQ(sized->data, coded) << "the last OBU, without a size field, gets one";
        const auto delimited = encoder->packet(joined({bytes_from({0x12, 0x00}), unsized}).data, inter);
        ASSERT_TRUE(delimited) << delimited.error();
        EXPECT_EQ(delimited->data, coded) << "temporal delimiters are left out";

        const auto keyed = encoder->packet(coded, key);
        ASSERT_TRUE(keyed) << keyed.error();
        EXPECT_EQ(keyed->data, joined({header, coded}).data);
        EXPECT_TRUE(keyed->key);
        EXPECT_EQ(keyed->time, 0);

        EXPECT_TRUE(has_error(encoder->packet({}, inter), media::error_code::invalid_data,
                              "the encoded frame at time 1 has 0 bytes and no frame OBU"));
        EXPECT_TRUE(has_error(encoder->packet(bytes_from({0x12, 0x00, 0x7a, 0x01, 0x00}), inter),
                              media::error_code::invalid_data, "has 5 bytes and no frame OBU"));
        EXPECT_TRUE(has_error(encoder->packet(std::span{coded}.first(coded.size() - 1), inter),
                              media::error_code::truncated,
                              "in the encoded frame at time 1, the OBU at offset 967"));
    }
    TEST(media_av1, an_encoder_shows_the_last_p_frame_again_in_three_bytes_and_never_a_key_frame) {
        const auto read = read_clip("av1_8bit.mp4");
        const auto header = std::span{read.video.config}.subspan(4);
        const auto tick = media::time_base{.numerator = 1, .denominator = 30};
        auto encoder = media::av1::encoder::make({.key_interval = 6}, header, tick);
        ASSERT_TRUE(encoder) << encoder.error();
        const auto expect_shown_again = [&](std::uint8_t entry, media::ticks time) -> void {
            const auto again = encoder->repeat();
            ASSERT_TRUE(again) << again.error();
            EXPECT_EQ(again->data, bytes_from({0x1a, 0x01, static_cast<std::uint8_t>(0x88U | (entry << 4U))}))
                << "a frame header OBU with a size field: show_existing_frame, entry " << +entry
                << ", trailing bits";
            EXPECT_EQ(again->time, time);
            EXPECT_EQ(again->duration, 1);
            EXPECT_FALSE(again->decode_time);
            EXPECT_FALSE(again->key);
        };
        const auto expect_key_refused = [&](media::ticks time) -> void {
            EXPECT_TRUE(has_error(encoder->repeat(), media::error_code::invalid_argument,
                                  std::format("the frame at time {} is a key frame, which av1 can't show "
                                              "again: give the picture again",
                                              time)));
        };

        EXPECT_TRUE(has_error(encoder->repeat(), media::error_code::invalid_argument,
                              "there is no frame to show again at time 0: none has been given yet"));
        EXPECT_TRUE(encoder->plan(false).key);
        expect_key_refused(0);
        EXPECT_EQ(encoder->plan(false).slot, 1U);
        expect_shown_again(1, 2);
        expect_shown_again(1, 3);
        const auto after = encoder->plan(false);
        EXPECT_EQ(after.time, 4);
        EXPECT_EQ(after.slot, 0U);
        expect_shown_again(0, 5);

        const auto due = encoder->plan(false);
        EXPECT_EQ(due.time, 6);
        EXPECT_TRUE(due.key) << "the interval of 6 counts the three repeats";
        expect_key_refused(6);
        EXPECT_FALSE(encoder->plan(false).key);
        EXPECT_TRUE(encoder->plan(true).key);
        expect_key_refused(8);
        EXPECT_FALSE(encoder->plan(false).key);
        expect_shown_again(0, 10);
        encoder->reset();
        EXPECT_TRUE(has_error(encoder->repeat(), media::error_code::invalid_argument,
                              "there is no frame to show again at time 11"))
            << "after a lost frame the next must be a key frame";
        EXPECT_TRUE(encoder->plan(false).key);

        auto timed = media::av1::encoder::make({}, written_header(true, false), tick);
        auto even = media::av1::encoder::make({}, written_header(true, true), tick);
        ASSERT_TRUE(timed && even);
        for (auto i = 0U; i < 2; i++) {
            timed->plan(false);
            even->plan(false);
        }
        EXPECT_TRUE(has_error(timed->repeat(), media::error_code::not_supported,
                              "has a decoder model that times every frame"));
        const auto untimed = even->repeat();
        ASSERT_TRUE(untimed) << untimed.error();
        EXPECT_EQ(untimed->data, bytes_from({0x1a, 0x01, 0x98}))
            << "a decoder model with equal picture intervals puts no time into a frame header";
    }

    TEST(media_av1, a_repeat_takes_a_tick_and_leaves_the_frames_after_it_planned_as_they_are_without_it) {
        const auto read = read_clip("av1_8bit.mp4");
        const auto header = std::span{read.video.config}.subspan(4);
        const auto tick = media::time_base{.numerator = 1, .denominator = 30};
        auto repeating = media::av1::encoder::make({.key_interval = 1000}, header, tick);
        auto plain = media::av1::encoder::make({.key_interval = 1000}, header, tick);
        ASSERT_TRUE(repeating && plain);

        auto time = media::ticks{};
        auto wrapped = false;
        for (auto i = 0uz; i < 300; i++) {
            SCOPED_TRACE(std::format("frame {}", i));
            const auto with = repeating->plan(false);
            const auto without = plain->plan(false);
            EXPECT_EQ(with.time, time);
            EXPECT_EQ(without.time, static_cast<media::ticks>(i));
            EXPECT_EQ(with.key, without.key);
            EXPECT_EQ(with.slot, without.slot);
            EXPECT_EQ(with.reference, without.reference);
            EXPECT_EQ(bytes_of(with.info), bytes_of(without.info)) << "order hint and references included";
            EXPECT_EQ(bytes_of(with.setup), bytes_of(without.setup));
            wrapped = wrapped || (i > 0 && with.info.order_hint == 0);
            time++;

            for (auto again = 0uz; i > 0 && again < (i * 7) % 4; again++) {
                const auto shown = repeating->repeat();
                ASSERT_TRUE(shown) << shown.error();
                EXPECT_EQ(shown->time, time);
                time++;
            }
        }
        EXPECT_TRUE(wrapped) << "the order hints wrap with repeats between the frames";
        EXPECT_GT(time, 600);

        auto keyed = media::av1::encoder::make({.key_interval = 4}, header, tick);
        ASSERT_TRUE(keyed) << keyed.error();
        for (auto i = 0U; i < 4; i++) {
            EXPECT_EQ(keyed->plan(false).key, i == 0) << "frame " << i;
        }
        const auto on_the_key = keyed->repeat();
        ASSERT_TRUE(on_the_key) << on_the_key.error();
        EXPECT_EQ(on_the_key->time, 4);
        EXPECT_FALSE(on_the_key->key);
        const auto moved = keyed->plan(false);
        EXPECT_EQ(moved.time, 5);
        EXPECT_TRUE(moved.key) << "a key frame due on a repeat is the next frame planned";
        EXPECT_FALSE(keyed->plan(false).key);
    }

    TEST(media_av1,
         rei_s_decoder_reads_a_repeat_as_the_frame_before_shown_again_and_refuses_one_of_a_key_frame) {
        const auto read = read_clip("av1_8bit.mp4");
        auto writer = media::av1::encoder::make({}, std::span{read.video.config}.subspan(4),
                                                {.numerator = 1, .denominator = 30});
        ASSERT_TRUE(writer) << writer.error();
        writer->plan(false);
        writer->plan(false);
        const auto entry_one = writer->repeat();
        writer->plan(false);
        const auto entry_zero = writer->repeat();
        ASSERT_TRUE(entry_one && entry_zero);

        auto plain = media::av1::decoder::make(read.video);
        ASSERT_TRUE(plain) << plain.error();
        const auto expected = decoded(*plain, read.packets);
        auto spliced = std::vector<media::packet>{};
        auto origins = std::vector<std::optional<std::size_t>>{};
        for (auto i = 0uz; i < read.packets.size(); i++) {
            spliced.push_back(read.packets[i]);
            origins.emplace_back(i);
            const auto last = i + 1 == read.packets.size();
            const auto& pictures = expected[i];
            const auto shows_entry_one = pictures.size() == 1 && pictures.front().shown &&
                                         !pictures.front().decode && (last || read.packets[i + 1].key);
            for (auto again = 0uz; shows_entry_one && again < (last ? 1uz : 2uz); again++) {
                spliced.push_back(*entry_one);
                origins.emplace_back();
            }
        }
        ASSERT_EQ(spliced.size(), read.packets.size() + 5)
            << "two repeats in each of two groups, one at the end";

        auto decoder = media::av1::decoder::make(read.video);
        ASSERT_TRUE(decoder) << decoder.error();
        const auto got = decoded(*decoder, spliced);
        auto last_shown = std::optional<std::uint8_t>{};
        for (auto i = 0uz; i < spliced.size(); i++) {
            SCOPED_TRACE(std::format("packet {}", i));
            if (origins[i]) {
                EXPECT_TRUE(std::ranges::equal(got[i], expected[*origins[i]], same))
                    << "a repeat leaves every other packet's pictures as they are";
            } else {
                ASSERT_EQ(got[i].size(), 1uz);
                EXPECT_TRUE(got[i].front().shown && !got[i].front().decode);
                EXPECT_EQ(got[i].front().slot, last_shown) << "the picture shown last, shown again";
            }
            for (const auto& picture : got[i]) {
                last_shown = picture.shown ? std::optional{picture.slot} : last_shown;
            }
        }

        auto keyed = media::av1::decoder::make(read.video);
        ASSERT_TRUE(keyed) << keyed.error();
        ASSERT_TRUE(read.packets.front().key);
        ASSERT_TRUE(keyed->decode(read.packets.front()));
        EXPECT_TRUE(has_error(keyed->decode(*entry_zero), media::error_code::invalid_data,
                              "shows reference entry 0, whose frame isn't showable"))
            << "a shown key frame can't be shown again, so the encoder never writes this";
    }
    TEST(media_av1, an_encoder_puts_both_records_after_the_sequence_header_of_every_key_packet_and_in_av1c) {
        const auto header = bytes_from({
            0x0a,
            0x8e,
            0x00,
            0x00,
            0x00,
            0x00,
            0x0c,
            0xc4,
            0xff,
            0x6f,
            0x00,
            0x87,
            0x14,
            0x24,
            0x40,
            0x24,
            0x90,
        });
        const auto front = bytes_from({0x81, 0x01, 0x4d, 0x00});
        const auto tick = media::time_base{.numerator = 1, .denominator = 30};
        const auto frame = bytes_from({0x32, 0x02, 0x12, 0x34});

        auto encoder =
            media::av1::encoder::make({.key_interval = 2}, header, tick, p3_display, thousand_nits);
        ASSERT_TRUE(encoder) << encoder.error();
        const auto& stream = encoder->stream();
        EXPECT_EQ(stream.mastering, p3_display);
        EXPECT_EQ(stream.light_level, thousand_nits);
        EXPECT_EQ(stream.config, joined({front, header, light_level_obu, mastering_obu}).data);
        for (auto index = 0U; index < 5; index++) {
            const auto planned = encoder->plan(false);
            EXPECT_EQ(planned.key, index % 2 == 0);
            const auto packet = encoder->packet(frame, planned);
            ASSERT_TRUE(packet) << packet.error();
            EXPECT_EQ(packet->data,
                      planned.key ? joined({header, light_level_obu, mastering_obu, frame}).data : frame)
                << "packet " << index;
        }

        const auto lit = media::av1::encoder::make({}, header, tick, std::nullopt, thousand_nits);
        ASSERT_TRUE(lit) << lit.error();
        EXPECT_EQ(lit->stream().config, joined({front, header, light_level_obu}).data);
        EXPECT_FALSE(lit->stream().mastering);
        const auto shown = media::av1::encoder::make({}, header, tick, p3_display);
        ASSERT_TRUE(shown) << shown.error();
        EXPECT_EQ(shown->stream().config, joined({front, header, mastering_obu}).data);
        EXPECT_FALSE(shown->stream().light_level);

        const auto unknown = media::av1::encoder::make({}, header, tick, media::mastering_display{},
                                                       media::content_light_level{});
        ASSERT_TRUE(unknown) << unknown.error();
        auto zeros = bytes_from({0x2a, 0x1a, 0x02});
        zeros.resize(zeros.size() + 24);
        zeros.push_back(std::byte{0x80});
        EXPECT_EQ(unknown->stream().config,
                  joined({front, header, bytes_from({0x2a, 0x06, 0x01, 0, 0, 0, 0, 0x80}), zeros}).data)
            << "0, which CTA-861 reads as unknown, is taken in every field";

        const auto changed = [](auto change) -> media::mastering_display {
            auto display = p3_display;
            change(display);
            return display;
        };
        const auto refused = std::to_array<std::pair<media::mastering_display, std::string_view>>({
            {
                changed([](media::mastering_display& display) -> void { display.red.x = 0.75; }),
                "the mastering display's red x is 0.75, neither 0, which says it is unknown, nor in the "
                "0.0001 to 0.74",
            },
            {
                changed([](media::mastering_display& display) -> void { display.blue.y = 0.00005; }),
                "the mastering display's blue y is 5e-05",
            },
            {
                changed([](media::mastering_display& display) -> void { display.white.y = std::nan(""); }),
                "the mastering display's white y is nan",
            },
            {
                changed([](media::mastering_display& display) -> void { display.max_luminance = 10001.0; }),
                "max_luminance is 10001, neither 0, which says it is unknown, nor in the 5 to 10000 cd/m2",
            },
            {
                changed([](media::mastering_display& display) -> void { display.min_luminance = -0.5; }),
                "min_luminance is -0.5",
            },
            {
                changed([](media::mastering_display& display) -> void {
                    display.max_luminance = 5.0;
                    display.min_luminance = 5.0;
                }),
                "min_luminance of 5 cd/m2 isn't below its max_luminance of 5 cd/m2",
            },
            {
                changed([](media::mastering_display& display) -> void {
                    display.max_luminance = 5.0;
                    display.min_luminance = 4.99999;
                }),
                "min_luminance of 4.99999 cd/m2 isn't below its max_luminance of 5 cd/m2 in H.265's steps",
            },
        });
        for (const auto& [display, mentioned] : refused) {
            EXPECT_TRUE(has_error(media::av1::encoder::make({}, header, tick, display),
                                  media::error_code::invalid_argument, mentioned));
        }
        const auto bt709 = read_clip("av1_10bit.mp4");
        ASSERT_EQ(bt709.video.frames.color.transfer, media::transfer::bt709);
        EXPECT_TRUE(has_error(
            media::av1::encoder::make({}, std::span{bt709.video.config}.subspan(4), tick, p3_display),
            media::error_code::not_supported, "and the stream's transfer is 1"));
        const auto edges = std::to_array<std::pair<std::string_view, double media::chromaticity::*>>({
            {"x", &media::chromaticity::x},
            {"y", &media::chromaticity::y},
        });
        for (const auto point : {
                 &media::mastering_display::red,
                 &media::mastering_display::green,
                 &media::mastering_display::blue,
                 &media::mastering_display::white,
             }) {
            for (const auto& [axis, member] : edges) {
                const auto most = axis == "x" ? 0.74 : 0.84;
                auto display = p3_display;
                (display.*point).*member = most;
                EXPECT_TRUE(media::av1::encoder::make({}, header, tick, display)) << axis << " at " << most;
                (display.*point).*member = most + 0.001;
                EXPECT_TRUE(has_error(media::av1::encoder::make({}, header, tick, display),
                                      media::error_code::invalid_argument, "neither 0"))
                    << axis << " past " << most;
            }
        }
        const auto sdr = read_clip("av1_8bit.mp4");
        EXPECT_TRUE(
            has_error(media::av1::encoder::make({}, std::span{sdr.video.config}.subspan(4), tick,
                                                std::nullopt, thousand_nits),
                      media::error_code::not_supported,
                      "rei writes a mastering display and a content light level for the PQ transfer (16) "
                      "only, and the stream's transfer is 2"));

        auto read = media::av1::decoder::make(stream);
        ASSERT_TRUE(read && read->sequence()) << "av1C read back with its metadata OBUs";
        EXPECT_EQ(read->sequence()->frames.color, media::rec2020_pq);

        const auto clip = read_clip("av1_8bit.mp4");
        const auto& key = clip.packets.front();
        ASSERT_TRUE(key.key);
        ASSERT_EQ(std::to_integer<std::uint32_t>(key.data[0]), 0x0aU) << "a sized sequence header first";
        const auto ending = 2uz + std::to_integer<std::size_t>(key.data[1]);
        auto spliced = key;
        spliced.data.insert(spliced.data.begin() + static_cast<std::ptrdiff_t>(ending),
                            light_level_obu.begin(), light_level_obu.end());
        spliced.data.insert(spliced.data.begin() +
                                static_cast<std::ptrdiff_t>(ending + light_level_obu.size()),
                            mastering_obu.begin(), mastering_obu.end());
        const auto added = static_cast<std::uint32_t>(light_level_obu.size() + mastering_obu.size());
        auto config = clip.video;
        config.config.append_range(light_level_obu);
        config.config.append_range(mastering_obu);

        auto plain = media::av1::decoder::make(clip.video);
        auto stepped = media::av1::decoder::make(config);
        ASSERT_TRUE(plain && stepped);
        const auto expected = plain->decode(key);
        auto got = stepped->decode(spliced);
        ASSERT_TRUE(expected && got);
        ASSERT_EQ(got->size(), expected->size());
        ASSERT_FALSE(got->empty());
        for (auto i = 0uz; i < got->size(); i++) {
            auto& picture = (*got)[i];
            ASSERT_TRUE(picture.decode);
            auto& coded = *picture.decode;
            EXPECT_GE(coded.header_offset, ending + added);
            coded.header_offset -= added;
            for (auto& tile : coded.tiles) {
                tile.offset -= added;
            }
            EXPECT_TRUE(same(picture, (*expected)[i]))
                << "the same frame and tiles, each the bytes it was, " << added << " bytes later";
        }
        EXPECT_TRUE(std::ranges::equal(std::span{spliced.data}.subspan(ending + added),
                                       std::span{key.data}.subspan(ending)));
    }
} // namespace rei::media::tests
