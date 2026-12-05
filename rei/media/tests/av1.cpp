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
#include "rei/media/tests/support.hpp"
#include "rei/media/video/av1.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/mp4.hpp"

namespace rei::media::tests {
    namespace {
        using demuxer = media::basic_demuxer<media::mp4>;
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

        struct clip {
            media::video_stream video;
            std::vector<media::packet> packets;
        };

        struct element {
            std::string name;
            std::vector<std::size_t> indices;
            std::int64_t value{};
        };

        struct coded_size {
            std::uint32_t width{};
            std::uint32_t height{};
            std::uint32_t upscaled{};
            std::uint32_t columns{};
            std::uint32_t rows{};
        };

        struct unit {
            std::string type;
            std::vector<element> elements;
            std::optional<coded_size> size;
        };

        struct trace {
            std::vector<unit> extradata;
            std::vector<std::vector<unit>> packets;
        };

        auto read_clip(std::string_view name) -> clip {
            auto opened = demuxer::open(fixture(std::string{name} + ".mp4"));
            EXPECT_TRUE(opened) << opened.error();
            if (!opened) {
                return {};
            }

            auto read = clip{.video = opened->video(), .packets = {}};
            while (true) {
                auto packet = opened->read();
                EXPECT_TRUE(packet) << packet.error();
                if (!packet || !*packet) {
                    return read;
                }

                read.packets.push_back(std::move(**packet));
            }
        }

        auto read_trace(std::string_view name) -> trace {
            auto lines = std::ifstream{fixture(std::string{name} + ".headers")};
            auto read = trace{};
            auto in_extradata = false;
            const auto units = [&] -> std::vector<unit>& {
                return in_extradata ? read.extradata : read.packets.back();
            };

            for (auto line = std::string{}; std::getline(lines, line);) {
                auto words = std::istringstream{line};
                auto first = std::string{};
                words >> first;
                if (first == "extradata") {
                    in_extradata = true;
                } else if (first == "packet") {
                    in_extradata = false;
                    read.packets.emplace_back();
                } else if (first == "obu") {
                    auto type = std::string{};
                    words >> type;
                    units().push_back({.type = type, .elements = {}});
                } else if (first == "size") {
                    std::ranges::replace(line, 'x', ' ');
                    auto numbers = std::istringstream{line};
                    auto size = coded_size{};
                    auto label = std::string{};
                    auto render = std::uint32_t{};
                    numbers >> label >> size.width >> size.height >> label >> size.upscaled >> label >>
                        render >> render >> label >> size.rows >> label >> size.columns;
                    units().back().size = size;
                } else {
                    auto parsed = element{.name = first.substr(0, first.find('[')), .indices = {}};
                    for (auto bracket = first.find('['); bracket != std::string::npos;
                         bracket = first.find('[', bracket + 1)) {
                        parsed.indices.push_back(std::stoul(first.substr(bracket + 1)));
                    }

                    words >> parsed.value;
                    units().back().elements.push_back(std::move(parsed));
                }
            }

            return read;
        }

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
                      std::has_unique_object_representations_v<StdVideoAV1GlobalMotion>);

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

        auto value_of(const unit& coded_unit, std::string_view name, std::size_t index = 0)
            -> std::optional<std::int64_t> {
            const auto found = std::ranges::find_if(coded_unit.elements, [&](const element& coded) -> bool {
                return coded.name == name && (coded.indices.empty() || coded.indices[0] == index);
            });
            return found == coded_unit.elements.end() ? std::nullopt : std::optional{found->value};
        }

        auto bytes_from(std::initializer_list<std::uint8_t> values) -> std::vector<std::byte> {
            return values |
                   std::views::transform([](std::uint8_t value) -> std::byte { return std::byte{value}; }) |
                   std::ranges::to<std::vector>();
        }

        auto joined(std::initializer_list<std::span<const std::byte>> parts) -> media::packet {
            auto packet = media::packet{};
            for (const auto part : parts) {
                packet.data.append_range(part);
            }

            return packet;
        }

        auto with_bit(std::vector<std::byte> config, std::size_t position) -> media::video_stream {
            config[4 + (position / 8)] |= static_cast<std::byte>(0x80 >> (position % 8));
            return {.codec = "av1", .config = std::move(config), .frames = {}};
        }
    } // namespace

    TEST(media_av1, fills_the_std_structures_with_every_element_the_trace_holds) {
        for (const auto name : av1_clips) {
            SCOPED_TRACE(name);
            const auto read = read_clip(name);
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
            const auto read = read_clip(name);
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
                        EXPECT_TRUE(std::ranges::none_of(decode.reference_slots,
                                                         &std::optional<std::uint8_t>::has_value));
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
        const auto read = read_clip("av1_8bit");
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
        const auto tools = read_clip("av1_tools");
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

        const auto eight = read_clip("av1_8bit");
        const auto ten = read_clip("av1_10bit");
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
        const auto read = read_clip("av1_8bit");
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
        const auto read = read_clip("av1_tools");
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
        const auto hidden = read_clip("av1_hidden_key");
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

        const auto lost = read_clip("av1_lost_key");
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
        const auto read = read_clip("av1_8bit");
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
} // namespace rei::media::tests
