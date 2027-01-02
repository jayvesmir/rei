#include <algorithm>
#include <array>
#include <bit>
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
#include <tuple>
#include <utility>
#include <vector>

#include <vk_video/vulkan_video_codec_h265std_decode.h>

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/detail.hpp"
#include "rei/media/video/h265.hpp"

namespace rei::media {
    namespace {
        constexpr auto nal_rasl_n = std::uint32_t{8};
        constexpr auto nal_rasl_r = std::uint32_t{9};
        constexpr auto nal_radl_n = std::uint32_t{6};
        constexpr auto nal_bla_w_lp = std::uint32_t{16};
        constexpr auto nal_idr_w_radl = std::uint32_t{19};
        constexpr auto nal_idr_n_lp = std::uint32_t{20};
        constexpr auto nal_cra = std::uint32_t{21};
        constexpr auto nal_video_set = std::uint32_t{32};
        constexpr auto nal_sequence = std::uint32_t{33};
        constexpr auto nal_picture_set = std::uint32_t{34};
        constexpr auto nal_end_of_sequence = std::uint32_t{36};
        constexpr auto nal_prefix_sei = std::uint32_t{39};
        constexpr auto sei_mastering = std::uint32_t{137};
        constexpr auto sei_light_level = std::uint32_t{144};

        constexpr auto slice_b = std::uint32_t{0};
        constexpr auto slice_p = std::uint32_t{1};
        constexpr auto slice_i = std::uint32_t{2};

        constexpr auto header_limit = 4096uz;
        constexpr auto most_pictures = 16U;
        constexpr auto most_current = 8U;
        constexpr auto largest_side = 16888U;
        constexpr auto largest_area = 35651584U;
        constexpr auto largest_order_count = std::int64_t{std::numeric_limits<std::int32_t>::max()};
        constexpr auto smallest_order_count = std::int64_t{std::numeric_limits<std::int32_t>::min()};

        struct level {
            std::uint32_t idc;
            StdVideoH265LevelIdc vulkan;
        };

        constexpr auto levels = std::to_array<level>({
            {.idc = 30, .vulkan = STD_VIDEO_H265_LEVEL_IDC_1_0},
            {.idc = 60, .vulkan = STD_VIDEO_H265_LEVEL_IDC_2_0},
            {.idc = 63, .vulkan = STD_VIDEO_H265_LEVEL_IDC_2_1},
            {.idc = 90, .vulkan = STD_VIDEO_H265_LEVEL_IDC_3_0},
            {.idc = 93, .vulkan = STD_VIDEO_H265_LEVEL_IDC_3_1},
            {.idc = 120, .vulkan = STD_VIDEO_H265_LEVEL_IDC_4_0},
            {.idc = 123, .vulkan = STD_VIDEO_H265_LEVEL_IDC_4_1},
            {.idc = 150, .vulkan = STD_VIDEO_H265_LEVEL_IDC_5_0},
            {.idc = 153, .vulkan = STD_VIDEO_H265_LEVEL_IDC_5_1},
            {.idc = 156, .vulkan = STD_VIDEO_H265_LEVEL_IDC_5_2},
            {.idc = 180, .vulkan = STD_VIDEO_H265_LEVEL_IDC_6_0},
            {.idc = 183, .vulkan = STD_VIDEO_H265_LEVEL_IDC_6_1},
            {.idc = 186, .vulkan = STD_VIDEO_H265_LEVEL_IDC_6_2},
        });

        constexpr auto default_intra = std::to_array<std::uint8_t>({
            16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 16, 17, 16, 17, 18, 17, 18, 18, 17,  18, 21,
            19, 20, 21, 20, 19, 21, 24, 22, 22, 24, 24, 22, 22, 24, 25, 25, 27, 30, 27, 25,  25, 29,
            31, 35, 35, 31, 29, 36, 41, 44, 41, 36, 47, 54, 54, 47, 65, 70, 65, 88, 88, 115,
        });
        constexpr auto default_inter = std::to_array<std::uint8_t>({
            16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 20,
            20, 20, 20, 20, 20, 20, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 28,
            28, 28, 28, 28, 28, 33, 33, 33, 33, 33, 41, 41, 41, 41, 54, 54, 54, 71, 71, 91,
        });

        struct stored_video_set {
            h265::video_set described;
            std::vector<std::byte> bytes;
        };

        struct stored_sequence {
            h265::sequence described;
            std::vector<std::byte> bytes;
        };

        struct stored_set {
            std::uint32_t sequence_id;
            std::vector<std::byte> rbsp;
            std::vector<std::byte> bytes;
        };

        struct deltas {
            std::array<std::int32_t, STD_VIDEO_H265_MAX_DPB_SIZE> before{};
            std::array<std::int32_t, STD_VIDEO_H265_MAX_DPB_SIZE> after{};
            std::uint32_t negative{};
            std::uint32_t positive{};
            std::uint32_t used_before{};
            std::uint32_t used_after{};
        };

        struct long_term_entry {
            std::uint32_t lsb;
            std::int64_t cycle;
            bool full;
            bool used;
        };

        struct slice_header {
            std::size_t offset;
            std::size_t size;
            std::uint32_t nal_type;
            std::uint32_t temporal_id;
            bool first;
            bool dependent;
            bool no_output_of_prior;
            std::uint32_t picture_set_id;
            std::uint32_t type;
            bool output;
            std::uint32_t order_lsb;
            bool sequence_set;
            std::uint32_t set_index;
            std::uint32_t set_bits;
            std::uint32_t reference_deltas;
            deltas short_term;
            std::vector<long_term_entry> long_term;
        };

        struct entry {
            std::uint8_t slot;
            std::int32_t order;
            bool short_term;
            bool long_term;
            bool pending;
            std::uint32_t latency;
            media::frame_info frame;
        };

        struct context {
            media::frame_info container;
            std::uint32_t length_size{4};
            std::array<std::optional<stored_video_set>, 16> video_sets{};
            std::array<std::optional<stored_sequence>, 16> sequences{};
            std::array<std::optional<stored_set>, 64> sets{};
            std::optional<h265::sequence> active;
            std::vector<std::byte> active_bytes;
            bool changed{};
            std::vector<entry> dpb;
            std::int64_t previous_msb{};
            std::int64_t previous_lsb{};
            bool waiting_for_irap{true};
            bool skipping_leading{};
            bool after_end{};
        };

        auto is_reference(const entry& picture) noexcept -> bool {
            return picture.short_term || picture.long_term;
        }

        auto ceil_log2(std::uint32_t value) noexcept -> std::uint32_t {
            return value <= 1 ? 0 : static_cast<std::uint32_t>(std::bit_width(value - 1));
        }

        auto deltas_of(const StdVideoH265ShortTermRefPicSet& set) noexcept -> deltas {
            auto found = deltas{
                .before = {},
                .after = {},
                .negative = set.num_negative_pics,
                .positive = set.num_positive_pics,
                .used_before = set.used_by_curr_pic_s0_flag,
                .used_after = set.used_by_curr_pic_s1_flag,
            };
            auto order = std::int32_t{};
            for (auto i = 0U; i < found.negative; i++) {
                order -= set.delta_poc_s0_minus1[i] + 1;
                found.before[i] = order;
            }
            order = 0;
            for (auto i = 0U; i < found.positive; i++) {
                order += set.delta_poc_s1_minus1[i] + 1;
                found.after[i] = order;
            }

            return found;
        }

        auto read_short_term_set(detail::syntax_reader& fields, std::uint32_t index, std::uint32_t count,
                                 std::span<const StdVideoH265ShortTermRefPicSet> earlier, std::uint32_t most)
            -> StdVideoH265ShortTermRefPicSet {
            auto set = StdVideoH265ShortTermRefPicSet{};
            set.flags.inter_ref_pic_set_prediction_flag = index != 0 && fields.flag() ? 1U : 0U;
            if (set.flags.inter_ref_pic_set_prediction_flag == 0) {
                set.num_negative_pics = static_cast<std::uint8_t>(fields.golomb("num_negative_pics", most));
                set.num_positive_pics = static_cast<std::uint8_t>(
                    fields.golomb("num_positive_pics", most - set.num_negative_pics));
                for (auto i = 0U; i < set.num_negative_pics; i++) {
                    set.delta_poc_s0_minus1[i] =
                        static_cast<std::uint16_t>(fields.golomb("delta_poc_s0_minus1", 32767));
                    set.used_by_curr_pic_s0_flag |=
                        static_cast<std::uint16_t>((fields.flag() ? 1U : 0U) << i);
                }
                for (auto i = 0U; i < set.num_positive_pics; i++) {
                    set.delta_poc_s1_minus1[i] =
                        static_cast<std::uint16_t>(fields.golomb("delta_poc_s1_minus1", 32767));
                    set.used_by_curr_pic_s1_flag |=
                        static_cast<std::uint16_t>((fields.flag() ? 1U : 0U) << i);
                }
                set.used_by_curr_pic_flag = static_cast<std::uint16_t>(
                    set.used_by_curr_pic_s0_flag | (set.used_by_curr_pic_s1_flag << set.num_negative_pics));
                set.use_delta_flag =
                    static_cast<std::uint16_t>((1U << (set.num_negative_pics + set.num_positive_pics)) - 1);
                return set;
            }

            if (index == count) {
                set.delta_idx_minus1 = fields.golomb("delta_idx_minus1", index - 1);
            }
            set.flags.delta_rps_sign = fields.bits(1);
            set.abs_delta_rps_minus1 =
                static_cast<std::uint16_t>(fields.golomb("abs_delta_rps_minus1", 32767));

            const auto reference = deltas_of(earlier[index - (set.delta_idx_minus1 + 1)]);
            const auto total = reference.negative + reference.positive;
            auto used = std::array<bool, STD_VIDEO_H265_MAX_DPB_SIZE + 1>{};
            auto use = std::array<bool, STD_VIDEO_H265_MAX_DPB_SIZE + 1>{};
            for (auto j = 0U; j <= total; j++) {
                used[j] = fields.flag();
                use[j] = used[j] || fields.flag();
                set.used_by_curr_pic_flag |= static_cast<std::uint16_t>((used[j] ? 1U : 0U) << j);
                set.use_delta_flag |= static_cast<std::uint16_t>((use[j] ? 1U : 0U) << j);
            }

            const auto change =
                (set.flags.delta_rps_sign != 0 ? -1 : 1) * (std::int32_t{set.abs_delta_rps_minus1} + 1);
            auto before = std::vector<std::pair<std::int32_t, bool>>{};
            auto after = std::vector<std::pair<std::int32_t, bool>>{};
            for (auto j = reference.positive; j > 0; j--) {
                const auto order = reference.after[j - 1] + change;
                if (order < 0 && use[reference.negative + j - 1]) {
                    before.emplace_back(order, used[reference.negative + j - 1]);
                }
            }
            if (change < 0 && use[total]) {
                before.emplace_back(change, used[total]);
            }
            for (auto j = 0U; j < reference.negative; j++) {
                const auto order = reference.before[j] + change;
                if (order < 0 && use[j]) {
                    before.emplace_back(order, used[j]);
                }
            }
            for (auto j = reference.negative; j > 0; j--) {
                const auto order = reference.before[j - 1] + change;
                if (order > 0 && use[j - 1]) {
                    after.emplace_back(order, used[j - 1]);
                }
            }
            if (change > 0 && use[total]) {
                after.emplace_back(change, used[total]);
            }
            for (auto j = 0U; j < reference.positive; j++) {
                const auto order = reference.after[j] + change;
                if (order > 0 && use[reference.negative + j]) {
                    after.emplace_back(order, used[reference.negative + j]);
                }
            }

            if (before.size() + after.size() > most) {
                fields.fail(rei::error{
                    media::error_code::invalid_data,
                    std::format("{} predicts a short-term reference picture set of {} pictures, more than {}",
                                fields.where(), before.size() + after.size(), most),
                });
                return set;
            }

            set.num_negative_pics = static_cast<std::uint8_t>(before.size());
            set.num_positive_pics = static_cast<std::uint8_t>(after.size());
            auto previous = std::int32_t{};
            for (auto i = 0uz; i < before.size(); i++) {
                const auto step = previous - before[i].first - 1;
                if (step < 0 || step > 32767) {
                    fields.fail(rei::error{
                        media::error_code::invalid_data,
                        std::format("{} predicts short-term reference pictures out of order", fields.where()),
                    });
                    return set;
                }
                set.delta_poc_s0_minus1[i] = static_cast<std::uint16_t>(step);
                set.used_by_curr_pic_s0_flag |= static_cast<std::uint16_t>((before[i].second ? 1U : 0U) << i);
                previous = before[i].first;
            }
            previous = 0;
            for (auto i = 0uz; i < after.size(); i++) {
                const auto step = after[i].first - previous - 1;
                if (step < 0 || step > 32767) {
                    fields.fail(rei::error{
                        media::error_code::invalid_data,
                        std::format("{} predicts short-term reference pictures out of order", fields.where()),
                    });
                    return set;
                }
                set.delta_poc_s1_minus1[i] = static_cast<std::uint16_t>(step);
                set.used_by_curr_pic_s1_flag |= static_cast<std::uint16_t>((after[i].second ? 1U : 0U) << i);
                previous = after[i].first;
            }

            return set;
        }

        auto read_scaling_list_data(detail::syntax_reader& fields, StdVideoH265ScalingLists& lists) -> void {
            for (auto size = 0uz; size < 4; size++) {
                for (auto matrix = 0uz; matrix < 6; matrix += size == 3 ? 3 : 1) {
                    const auto list = [&](std::size_t which) -> std::span<std::uint8_t> {
                        switch (size) {
                        case 0:
                            return lists.ScalingList4x4[which];
                        case 1:
                            return lists.ScalingList8x8[which];
                        case 2:
                            return lists.ScalingList16x16[which];
                        default:
                            return lists.ScalingList32x32[which / 3];
                        }
                    };
                    const auto dc_coefficient = [&](std::size_t which) -> std::uint8_t& {
                        return size == 2 ? lists.ScalingListDCCoef16x16[which]
                                         : lists.ScalingListDCCoef32x32[which / 3];
                    };
                    const auto target = list(matrix);

                    if (!fields.flag()) {
                        const auto step = size == 3 ? 3uz : 1uz;
                        const auto delta = fields.golomb("scaling_list_pred_matrix_id_delta",
                                                         static_cast<std::uint32_t>(matrix / step));
                        if (delta == 0) {
                            const auto& defaults = matrix < 3 ? default_intra : default_inter;
                            std::ranges::fill(target, std::uint8_t{16});
                            if (size > 0) {
                                std::ranges::copy(defaults, target.begin());
                            }
                            if (size > 1) {
                                dc_coefficient(matrix) = 16;
                            }
                        } else {
                            const auto reference = matrix - (delta * step);
                            std::ranges::copy(list(reference), target.begin());
                            if (size > 1) {
                                dc_coefficient(matrix) = dc_coefficient(reference);
                            }
                        }
                        continue;
                    }

                    auto next = 8;
                    if (size > 1) {
                        next = fields.signed_golomb("scaling_list_dc_coef_minus8", -7, 247) + 8;
                        dc_coefficient(matrix) = static_cast<std::uint8_t>(next);
                    }
                    for (auto& coefficient : target) {
                        next =
                            (next + fields.signed_golomb("scaling_list_delta_coef", -128, 127) + 256) % 256;
                        coefficient = static_cast<std::uint8_t>(next);
                    }
                }
            }
        }

        auto default_scaling_lists() -> StdVideoH265ScalingLists {
            auto lists = StdVideoH265ScalingLists{};
            for (auto& list : lists.ScalingList4x4) {
                std::ranges::fill(list, std::uint8_t{16});
            }
            for (auto matrix = 0uz; matrix < 6; matrix++) {
                const auto& defaults = matrix < 3 ? default_intra : default_inter;
                std::ranges::copy(defaults, std::begin(lists.ScalingList8x8[matrix]));
                std::ranges::copy(defaults, std::begin(lists.ScalingList16x16[matrix]));
                lists.ScalingListDCCoef16x16[matrix] = 16;
            }
            std::ranges::copy(default_intra, std::begin(lists.ScalingList32x32[0]));
            std::ranges::copy(default_inter, std::begin(lists.ScalingList32x32[1]));
            std::ranges::fill(lists.ScalingListDCCoef32x32, std::uint8_t{16});
            return lists;
        }

        auto read_sub_layer_hrd(detail::syntax_reader& fields, std::uint32_t count, bool sub_picture)
            -> void {
            constexpr auto largest = std::numeric_limits<std::uint32_t>::max() - 1;
            for (auto i = 0U; i <= count; i++) {
                fields.golomb("bit_rate_value_minus1", largest);
                fields.golomb("cpb_size_value_minus1", largest);
                if (sub_picture) {
                    fields.golomb("cpb_size_du_value_minus1", largest);
                    fields.golomb("bit_rate_du_value_minus1", largest);
                }
                fields.bits(1);
            }
        }

        auto read_hrd(detail::syntax_reader& fields, bool common, std::uint32_t sub_layers) -> void {
            auto network = false;
            auto coding = false;
            auto sub_picture = false;
            if (common) {
                network = fields.flag();
                coding = fields.flag();
                if (network || coding) {
                    sub_picture = fields.flag();
                    if (sub_picture) {
                        fields.bits(8 + 5 + 1 + 5);
                    }
                    fields.bits(4 + 4);
                    if (sub_picture) {
                        fields.bits(4);
                    }
                    fields.bits(5 + 5 + 5);
                }
            }

            for (auto i = 0U; i <= sub_layers; i++) {
                const auto general = fields.flag();
                const auto within = general || fields.flag();
                auto low_delay = false;
                if (within) {
                    fields.golomb("elemental_duration_in_tc_minus1", 2047);
                } else {
                    low_delay = fields.flag();
                }
                const auto count = low_delay ? 0U : fields.golomb("cpb_cnt_minus1", 31);
                if (network) {
                    read_sub_layer_hrd(fields, count, sub_picture);
                }
                if (coding) {
                    read_sub_layer_hrd(fields, count, sub_picture);
                }
            }
        }

        struct coded_profile {
            std::uint32_t idc;
            std::uint32_t compatibility;
            std::uint32_t level;
        };

        auto read_profile_tier_level(detail::syntax_reader& fields, StdVideoH265ProfileTierLevel& level,
                                     std::uint32_t sub_layers) -> coded_profile {
            fields.bits("general_profile_space", 2, 0, 0);
            level.flags.general_tier_flag = fields.bits(1);
            const auto profile = fields.bits(5);
            const auto compatibility = fields.bits(32);
            level.flags.general_progressive_source_flag = fields.bits(1);
            level.flags.general_interlaced_source_flag = fields.bits(1);
            level.flags.general_non_packed_constraint_flag = fields.bits(1);
            level.flags.general_frame_only_constraint_flag = fields.bits(1);
            fields.bits(32);
            fields.bits(12);
            const auto level_idc = fields.bits(8);

            auto present = std::array<std::pair<bool, bool>, 8>{};
            for (auto i = 0U; i < sub_layers; i++) {
                present[i] = {fields.flag(), fields.flag()};
            }
            if (sub_layers > 0) {
                for (auto i = sub_layers; i < 8; i++) {
                    fields.bits(2);
                }
            }
            for (auto i = 0U; i < sub_layers; i++) {
                if (present[i].first) {
                    fields.bits(32);
                    fields.bits(32);
                    fields.bits(24);
                }
                if (present[i].second) {
                    fields.bits(8);
                }
            }

            level.general_profile_idc = static_cast<StdVideoH265ProfileIdc>(profile);
            const auto found = std::ranges::find(levels, level_idc, &level::idc);
            level.general_level_idc =
                found == levels.end() ? STD_VIDEO_H265_LEVEL_IDC_INVALID : found->vulkan;
            return {.idc = profile, .compatibility = compatibility, .level = level_idc};
        }

        auto read_buffering(detail::syntax_reader& fields, StdVideoH265DecPicBufMgr& buffering, bool every,
                            std::uint32_t sub_layers, std::string_view prefix) -> void {
            for (auto i = every ? 0U : sub_layers; i <= sub_layers; i++) {
                buffering.max_dec_pic_buffering_minus1[i] = static_cast<std::uint8_t>(
                    fields.golomb(std::format("{}_max_dec_pic_buffering_minus1", prefix), most_pictures - 1));
                buffering.max_num_reorder_pics[i] =
                    static_cast<std::uint8_t>(fields.golomb(std::format("{}_max_num_reorder_pics", prefix),
                                                            buffering.max_dec_pic_buffering_minus1[i]));
                buffering.max_latency_increase_plus1[i] =
                    fields.golomb(std::format("{}_max_latency_increase_plus1", prefix),
                                  std::numeric_limits<std::uint32_t>::max() - 1);
            }
            for (auto i = 0U; !every && i < sub_layers; i++) {
                buffering.max_dec_pic_buffering_minus1[i] =
                    buffering.max_dec_pic_buffering_minus1[sub_layers];
                buffering.max_num_reorder_pics[i] = buffering.max_num_reorder_pics[sub_layers];
                buffering.max_latency_increase_plus1[i] = buffering.max_latency_increase_plus1[sub_layers];
            }
        }

        auto read_video_set(std::span<const std::byte> rbsp, std::size_t offset)
            -> std::expected<h265::video_set, rei::error> {
            auto fields = detail::syntax_reader{rbsp.subspan(2), std::format("the VPS at offset {}", offset)};
            auto set = h265::video_set{};
            auto& header = set.header;

            header.vps_video_parameter_set_id = static_cast<std::uint8_t>(fields.bits(4));
            fields.bits(2);
            fields.bits(6);
            header.vps_max_sub_layers_minus1 =
                static_cast<std::uint8_t>(fields.bits("vps_max_sub_layers_minus1", 3, 0, 6));
            header.flags.vps_temporal_id_nesting_flag = fields.bits(1);
            fields.bits(16);
            read_profile_tier_level(fields, set.profile, header.vps_max_sub_layers_minus1);
            header.flags.vps_sub_layer_ordering_info_present_flag = fields.bits(1);
            read_buffering(fields, set.buffering, header.flags.vps_sub_layer_ordering_info_present_flag != 0,
                           header.vps_max_sub_layers_minus1, "vps");
            const auto most_layer = fields.bits(6);
            const auto layer_sets = fields.golomb("vps_num_layer_sets_minus1", 1023);
            for (auto i = 0U; i < layer_sets; i++) {
                for (auto j = 0U; j <= most_layer; j++) {
                    fields.bits(1);
                }
            }
            header.flags.vps_timing_info_present_flag = fields.bits(1);
            if (header.flags.vps_timing_info_present_flag != 0) {
                header.vps_num_units_in_tick = fields.bits(32);
                header.vps_time_scale = fields.bits(32);
                header.flags.vps_poc_proportional_to_timing_flag = fields.bits(1);
                if (header.flags.vps_poc_proportional_to_timing_flag != 0) {
                    header.vps_num_ticks_poc_diff_one_minus1 = fields.golomb(
                        "vps_num_ticks_poc_diff_one_minus1", std::numeric_limits<std::uint32_t>::max() - 1);
                }
                const auto hrds = fields.golomb("vps_num_hrd_parameters", layer_sets + 1);
                for (auto i = 0U; i < hrds; i++) {
                    fields.golomb("hrd_layer_set_idx", layer_sets);
                    read_hrd(fields, i == 0 || fields.flag(), header.vps_max_sub_layers_minus1);
                }
            }

            if (auto finished = fields.finish(); !finished) {
                return std::unexpected(finished.error());
            }

            return set;
        }

        auto read_vui(detail::syntax_reader& fields, h265::sequence& sequence) -> void {
            auto& vui = sequence.vui;
            auto& flags = vui.flags;

            flags.aspect_ratio_info_present_flag = fields.bits(1);
            if (flags.aspect_ratio_info_present_flag != 0) {
                const auto idc = fields.bits(8);
                vui.aspect_ratio_idc = idc <= 16 || idc == 255 ? static_cast<StdVideoH265AspectRatioIdc>(idc)
                                                               : STD_VIDEO_H265_ASPECT_RATIO_IDC_UNSPECIFIED;
                if (idc == 255) {
                    vui.sar_width = static_cast<std::uint16_t>(fields.bits(16));
                    vui.sar_height = static_cast<std::uint16_t>(fields.bits(16));
                }
            }
            flags.overscan_info_present_flag = fields.bits(1);
            if (flags.overscan_info_present_flag != 0) {
                flags.overscan_appropriate_flag = fields.bits(1);
            }

            vui.video_format = 5;
            vui.colour_primaries = 2;
            vui.transfer_characteristics = 2;
            vui.matrix_coeffs = 2;
            flags.video_signal_type_present_flag = fields.bits(1);
            if (flags.video_signal_type_present_flag != 0) {
                vui.video_format = static_cast<std::uint8_t>(std::min(fields.bits(3), 5U));
                flags.video_full_range_flag = fields.bits(1);
                flags.colour_description_present_flag = fields.bits(1);
                if (flags.colour_description_present_flag != 0) {
                    vui.colour_primaries = static_cast<std::uint8_t>(fields.bits(8));
                    vui.transfer_characteristics = static_cast<std::uint8_t>(fields.bits(8));
                    vui.matrix_coeffs = static_cast<std::uint8_t>(fields.bits(8));
                }
            }
            flags.chroma_loc_info_present_flag = fields.bits(1);
            if (flags.chroma_loc_info_present_flag != 0) {
                vui.chroma_sample_loc_type_top_field =
                    static_cast<std::uint8_t>(fields.golomb("chroma_sample_loc_type_top_field", 5));
                vui.chroma_sample_loc_type_bottom_field =
                    static_cast<std::uint8_t>(fields.golomb("chroma_sample_loc_type_bottom_field", 5));
            }
            flags.neutral_chroma_indication_flag = fields.bits(1);
            flags.field_seq_flag = fields.bits(1);
            flags.frame_field_info_present_flag = fields.bits(1);
            flags.default_display_window_flag = fields.bits(1);
            if (flags.default_display_window_flag != 0) {
                vui.def_disp_win_left_offset =
                    static_cast<std::uint16_t>(fields.golomb("def_disp_win_left_offset", 65535));
                vui.def_disp_win_right_offset =
                    static_cast<std::uint16_t>(fields.golomb("def_disp_win_right_offset", 65535));
                vui.def_disp_win_top_offset =
                    static_cast<std::uint16_t>(fields.golomb("def_disp_win_top_offset", 65535));
                vui.def_disp_win_bottom_offset =
                    static_cast<std::uint16_t>(fields.golomb("def_disp_win_bottom_offset", 65535));
            }
            flags.vui_timing_info_present_flag = fields.bits(1);
            if (flags.vui_timing_info_present_flag != 0) {
                vui.vui_num_units_in_tick = fields.bits(32);
                vui.vui_time_scale = fields.bits(32);
                flags.vui_poc_proportional_to_timing_flag = fields.bits(1);
                if (flags.vui_poc_proportional_to_timing_flag != 0) {
                    vui.vui_num_ticks_poc_diff_one_minus1 = fields.golomb(
                        "vui_num_ticks_poc_diff_one_minus1", std::numeric_limits<std::uint32_t>::max() - 1);
                }
                flags.vui_hrd_parameters_present_flag = fields.bits(1);
                if (flags.vui_hrd_parameters_present_flag != 0) {
                    read_hrd(fields, true, sequence.header.sps_max_sub_layers_minus1);
                }
            }
            flags.bitstream_restriction_flag = fields.bits(1);
            if (flags.bitstream_restriction_flag != 0) {
                flags.tiles_fixed_structure_flag = fields.bits(1);
                flags.motion_vectors_over_pic_boundaries_flag = fields.bits(1);
                flags.restricted_ref_pic_lists_flag = fields.bits(1);
                vui.min_spatial_segmentation_idc =
                    static_cast<std::uint16_t>(fields.golomb("min_spatial_segmentation_idc", 4095));
                vui.max_bytes_per_pic_denom =
                    static_cast<std::uint8_t>(fields.golomb("max_bytes_per_pic_denom", 16));
                vui.max_bits_per_min_cu_denom =
                    static_cast<std::uint8_t>(fields.golomb("max_bits_per_min_cu_denom", 16));
                vui.log2_max_mv_length_horizontal =
                    static_cast<std::uint8_t>(fields.golomb("log2_max_mv_length_horizontal", 16));
                vui.log2_max_mv_length_vertical =
                    static_cast<std::uint8_t>(fields.golomb("log2_max_mv_length_vertical", 16));
            }
        }

        auto read_sequence(std::span<const std::byte> rbsp, std::size_t offset,
                           const media::frame_info& container) -> std::expected<h265::sequence, rei::error> {
            auto fields = detail::syntax_reader{rbsp.subspan(2), std::format("the SPS at offset {}", offset)};
            auto sequence = h265::sequence{};
            auto& header = sequence.header;
            auto& flags = header.flags;

            header.sps_video_parameter_set_id = static_cast<std::uint8_t>(fields.bits(4));
            header.sps_max_sub_layers_minus1 =
                static_cast<std::uint8_t>(fields.bits("sps_max_sub_layers_minus1", 3, 0, 6));
            flags.sps_temporal_id_nesting_flag = fields.bits(1);
            const auto coded =
                read_profile_tier_level(fields, sequence.profile, header.sps_max_sub_layers_minus1);
            const auto level_idc = coded.level;
            const auto conforms = [&](std::uint32_t profile) -> bool {
                return coded.idc == profile || ((coded.compatibility >> (31 - profile)) & 1U) != 0;
            };
            header.sps_seq_parameter_set_id =
                static_cast<std::uint8_t>(fields.golomb("sps_seq_parameter_set_id", 15));
            const auto chroma_format = fields.golomb("chroma_format_idc", 3);
            if (chroma_format == 3) {
                flags.separate_colour_plane_flag = fields.bits(1);
            }
            header.chroma_format_idc = static_cast<StdVideoH265ChromaFormatIdc>(chroma_format);
            header.pic_width_in_luma_samples = fields.golomb("pic_width_in_luma_samples", 65535);
            header.pic_height_in_luma_samples = fields.golomb("pic_height_in_luma_samples", 65535);
            flags.conformance_window_flag = fields.bits(1);
            if (flags.conformance_window_flag != 0) {
                const auto widest = header.pic_width_in_luma_samples / 2;
                const auto tallest = header.pic_height_in_luma_samples / 2;
                header.conf_win_left_offset = fields.golomb("conf_win_left_offset", widest);
                header.conf_win_right_offset = fields.golomb("conf_win_right_offset", widest);
                header.conf_win_top_offset = fields.golomb("conf_win_top_offset", tallest);
                header.conf_win_bottom_offset = fields.golomb("conf_win_bottom_offset", tallest);
            }
            header.bit_depth_luma_minus8 =
                static_cast<std::uint8_t>(fields.golomb("bit_depth_luma_minus8", 8));
            header.bit_depth_chroma_minus8 =
                static_cast<std::uint8_t>(fields.golomb("bit_depth_chroma_minus8", 8));
            header.log2_max_pic_order_cnt_lsb_minus4 =
                static_cast<std::uint8_t>(fields.golomb("log2_max_pic_order_cnt_lsb_minus4", 12));
            flags.sps_sub_layer_ordering_info_present_flag = fields.bits(1);
            read_buffering(fields, sequence.buffering, flags.sps_sub_layer_ordering_info_present_flag != 0,
                           header.sps_max_sub_layers_minus1, "sps");

            header.log2_min_luma_coding_block_size_minus3 =
                static_cast<std::uint8_t>(fields.golomb("log2_min_luma_coding_block_size_minus3", 3));
            const auto smallest_block = header.log2_min_luma_coding_block_size_minus3 + 3U;
            header.log2_diff_max_min_luma_coding_block_size = static_cast<std::uint8_t>(
                fields.golomb("log2_diff_max_min_luma_coding_block_size", 6 - smallest_block));
            const auto tree = smallest_block + header.log2_diff_max_min_luma_coding_block_size;
            header.log2_min_luma_transform_block_size_minus2 = static_cast<std::uint8_t>(
                fields.golomb("log2_min_luma_transform_block_size_minus2", smallest_block - 3));
            const auto smallest_transform = header.log2_min_luma_transform_block_size_minus2 + 2U;
            header.log2_diff_max_min_luma_transform_block_size = static_cast<std::uint8_t>(fields.golomb(
                "log2_diff_max_min_luma_transform_block_size", std::min(tree, 5U) - smallest_transform));
            header.max_transform_hierarchy_depth_inter = static_cast<std::uint8_t>(
                fields.golomb("max_transform_hierarchy_depth_inter", tree - smallest_transform));
            header.max_transform_hierarchy_depth_intra = static_cast<std::uint8_t>(
                fields.golomb("max_transform_hierarchy_depth_intra", tree - smallest_transform));

            flags.scaling_list_enabled_flag = fields.bits(1);
            if (flags.scaling_list_enabled_flag != 0) {
                sequence.scaling = default_scaling_lists();
                flags.sps_scaling_list_data_present_flag = fields.bits(1);
                if (flags.sps_scaling_list_data_present_flag != 0) {
                    read_scaling_list_data(fields, sequence.scaling);
                }
            }
            flags.amp_enabled_flag = fields.bits(1);
            flags.sample_adaptive_offset_enabled_flag = fields.bits(1);
            flags.pcm_enabled_flag = fields.bits(1);
            if (flags.pcm_enabled_flag != 0) {
                header.pcm_sample_bit_depth_luma_minus1 = static_cast<std::uint8_t>(
                    fields.bits("pcm_sample_bit_depth_luma_minus1", 4, 0, header.bit_depth_luma_minus8 + 7U));
                header.pcm_sample_bit_depth_chroma_minus1 = static_cast<std::uint8_t>(fields.bits(
                    "pcm_sample_bit_depth_chroma_minus1", 4, 0, header.bit_depth_chroma_minus8 + 7U));
                const auto pcm_top = std::min(tree, 5U);
                header.log2_min_pcm_luma_coding_block_size_minus3 = static_cast<std::uint8_t>(
                    fields.golomb("log2_min_pcm_luma_coding_block_size_minus3", pcm_top - 3));
                header.log2_diff_max_min_pcm_luma_coding_block_size = static_cast<std::uint8_t>(
                    fields.golomb("log2_diff_max_min_pcm_luma_coding_block_size",
                                  pcm_top - 3 - header.log2_min_pcm_luma_coding_block_size_minus3));
                flags.pcm_loop_filter_disabled_flag = fields.bits(1);
            }

            const auto top = header.sps_max_sub_layers_minus1;
            const auto most = std::uint32_t{sequence.buffering.max_dec_pic_buffering_minus1[top]};
            header.num_short_term_ref_pic_sets = static_cast<std::uint8_t>(
                fields.golomb("num_short_term_ref_pic_sets", STD_VIDEO_H265_MAX_SHORT_TERM_REF_PIC_SETS));
            for (auto i = 0U; i < header.num_short_term_ref_pic_sets; i++) {
                sequence.short_term_sets[i] = read_short_term_set(
                    fields, i, header.num_short_term_ref_pic_sets, sequence.short_term_sets, most);
            }
            flags.long_term_ref_pics_present_flag = fields.bits(1);
            if (flags.long_term_ref_pics_present_flag != 0) {
                header.num_long_term_ref_pics_sps = static_cast<std::uint8_t>(
                    fields.golomb("num_long_term_ref_pics_sps", STD_VIDEO_H265_MAX_LONG_TERM_REF_PICS_SPS));
                for (auto i = 0U; i < header.num_long_term_ref_pics_sps; i++) {
                    sequence.long_term.lt_ref_pic_poc_lsb_sps[i] =
                        fields.bits(header.log2_max_pic_order_cnt_lsb_minus4 + 4U);
                    sequence.long_term.used_by_curr_pic_lt_sps_flag |= (fields.flag() ? 1U : 0U) << i;
                }
            }
            flags.sps_temporal_mvp_enabled_flag = fields.bits(1);
            flags.strong_intra_smoothing_enabled_flag = fields.bits(1);
            flags.vui_parameters_present_flag = fields.bits(1);
            if (flags.vui_parameters_present_flag != 0) {
                read_vui(fields, sequence);
            }
            flags.sps_extension_present_flag = fields.bits(1);
            if (flags.sps_extension_present_flag != 0) {
                flags.sps_range_extension_flag = fields.bits(1);
                fields.bits(2);
                flags.sps_scc_extension_flag = fields.bits(1);
                fields.bits(4);
            }

            const auto where = fields.where();
            const auto extended = flags.sps_extension_present_flag != 0;
            if (auto finished = extended ? fields.finish() : fields.finish_trailing(); !finished) {
                return std::unexpected(finished.error());
            }

            if (!conforms(1) && !conforms(2)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "{} has general_profile_idc {} and no compatibility flag of Main or Main 10, the "
                        "profiles rei decodes",
                        where, coded.idc),
                });
            }
            if (flags.sps_range_extension_flag != 0 || flags.sps_scc_extension_flag != 0) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("{} uses the {} extension, which rei doesn't decode", where,
                                flags.sps_range_extension_flag != 0 ? "range" : "screen content coding"),
                });
            }
            if (chroma_format != 1 || header.bit_depth_luma_minus8 != header.bit_depth_chroma_minus8 ||
                header.bit_depth_luma_minus8 > (conforms(2) ? 2 : 0)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "{} has chroma_format_idc {} with {}-bit luma and {}-bit chroma, and rei decodes "
                        "4:2:0 at 8 bits in Main and at 8 or 10 bits in Main 10",
                        where, chroma_format, header.bit_depth_luma_minus8 + 8,
                        header.bit_depth_chroma_minus8 + 8),
                });
            }
            if (flags.vui_parameters_present_flag != 0 && sequence.vui.flags.field_seq_flag != 0) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("{} codes fields as pictures (field_seq_flag 1), and rei decodes frames only",
                                where),
                });
            }
            if (header.conf_win_left_offset != 0 || header.conf_win_top_offset != 0) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "{} crops its pictures on the left or the top, and rei shows a frame from its "
                        "picture's top left corner",
                        where),
                });
            }
            if (level_idc == 255) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "{} is level 8.5, without limits, which Vulkan Video's H.265 levels don't include",
                        where),
                });
            }
            if (sequence.profile.general_level_idc == STD_VIDEO_H265_LEVEL_IDC_INVALID) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("{} has general_level_idc {}, a value H.265 doesn't define", where,
                                level_idc),
                });
            }

            const auto block = 1U << smallest_block;
            const auto width = header.pic_width_in_luma_samples;
            const auto height = header.pic_height_in_luma_samples;
            if (width == 0 || height == 0 || width % block != 0 || height % block != 0 ||
                (header.conf_win_left_offset + header.conf_win_right_offset) * 2 >= width ||
                (header.conf_win_top_offset + header.conf_win_bottom_offset) * 2 >= height) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format(
                        "{} has pictures of {}x{} with a conformance window that doesn't fit its {}-sample "
                        "coding blocks",
                        where, width, height, block),
                });
            }
            if (width > largest_side || height > largest_side ||
                std::uint64_t{width} * height > largest_area) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("{} has pictures of {}x{}, more than H.265's largest level allows", where,
                                width, height),
                });
            }

            const auto& buffering = sequence.buffering;
            sequence.buffered_pictures = buffering.max_dec_pic_buffering_minus1[top] + 1U;
            sequence.reordered_pictures = buffering.max_num_reorder_pics[top];
            if (buffering.max_latency_increase_plus1[top] != 0) {
                sequence.latency_pictures =
                    buffering.max_num_reorder_pics[top] + buffering.max_latency_increase_plus1[top] - 1U;
            }

            const auto& vui = sequence.vui;
            const auto signalled =
                flags.vui_parameters_present_flag != 0 && vui.flags.video_signal_type_present_flag != 0;
            sequence.frames =
                detail::coded_colour(container,
                                     {
                                         vui.colour_primaries,
                                         vui.transfer_characteristics,
                                         vui.matrix_coeffs,
                                     },
                                     signalled && vui.flags.video_full_range_flag != 0,
                                     static_cast<media::chroma_siting>(vui.chroma_sample_loc_type_top_field));
            sequence.frames.width = width - (header.conf_win_right_offset * 2);
            sequence.frames.height = height - (header.conf_win_bottom_offset * 2);
            sequence.frames.format =
                header.bit_depth_luma_minus8 == 0 ? media::frame_format::nv12 : media::frame_format::p010;

            return sequence;
        }

        auto read_picture_set(std::span<const std::byte> rbsp, std::size_t offset,
                              const h265::sequence& sequence)
            -> std::expected<h265::picture_set, rei::error> {
            const auto& described = sequence.header;
            auto fields = detail::syntax_reader{rbsp.subspan(2), std::format("the PPS at offset {}", offset)};
            auto set = h265::picture_set{};
            auto& header = set.header;
            auto& flags = header.flags;

            const auto tree = described.log2_min_luma_coding_block_size_minus3 + 3U +
                              described.log2_diff_max_min_luma_coding_block_size;
            const auto ctb = 1U << tree;
            const auto columns = (described.pic_width_in_luma_samples + ctb - 1) / ctb;
            const auto rows = (described.pic_height_in_luma_samples + ctb - 1) / ctb;

            header.pps_pic_parameter_set_id =
                static_cast<std::uint8_t>(fields.golomb("pps_pic_parameter_set_id", 63));
            header.pps_seq_parameter_set_id =
                static_cast<std::uint8_t>(fields.golomb("pps_seq_parameter_set_id", 15));
            header.sps_video_parameter_set_id = described.sps_video_parameter_set_id;
            flags.dependent_slice_segments_enabled_flag = fields.bits(1);
            flags.output_flag_present_flag = fields.bits(1);
            header.num_extra_slice_header_bits = static_cast<std::uint8_t>(fields.bits(3));
            flags.sign_data_hiding_enabled_flag = fields.bits(1);
            flags.cabac_init_present_flag = fields.bits(1);
            header.num_ref_idx_l0_default_active_minus1 =
                static_cast<std::uint8_t>(fields.golomb("num_ref_idx_l0_default_active_minus1", 14));
            header.num_ref_idx_l1_default_active_minus1 =
                static_cast<std::uint8_t>(fields.golomb("num_ref_idx_l1_default_active_minus1", 14));
            const auto offset_y = 6 * std::int32_t{described.bit_depth_luma_minus8};
            header.init_qp_minus26 =
                static_cast<std::int8_t>(fields.signed_golomb("init_qp_minus26", -(26 + offset_y), 25));
            flags.constrained_intra_pred_flag = fields.bits(1);
            flags.transform_skip_enabled_flag = fields.bits(1);
            flags.cu_qp_delta_enabled_flag = fields.bits(1);
            if (flags.cu_qp_delta_enabled_flag != 0) {
                header.diff_cu_qp_delta_depth = static_cast<std::uint8_t>(fields.golomb(
                    "diff_cu_qp_delta_depth", described.log2_diff_max_min_luma_coding_block_size));
            }
            header.pps_cb_qp_offset =
                static_cast<std::int8_t>(fields.signed_golomb("pps_cb_qp_offset", -12, 12));
            header.pps_cr_qp_offset =
                static_cast<std::int8_t>(fields.signed_golomb("pps_cr_qp_offset", -12, 12));
            flags.pps_slice_chroma_qp_offsets_present_flag = fields.bits(1);
            flags.weighted_pred_flag = fields.bits(1);
            flags.weighted_bipred_flag = fields.bits(1);
            flags.transquant_bypass_enabled_flag = fields.bits(1);
            flags.tiles_enabled_flag = fields.bits(1);
            flags.entropy_coding_sync_enabled_flag = fields.bits(1);
            if (flags.tiles_enabled_flag != 0) {
                header.num_tile_columns_minus1 = static_cast<std::uint8_t>(fields.golomb(
                    "num_tile_columns_minus1",
                    std::min(columns, STD_VIDEO_H265_CHROMA_QP_OFFSET_TILE_COLS_LIST_SIZE + 1) - 1));
                header.num_tile_rows_minus1 = static_cast<std::uint8_t>(fields.golomb(
                    "num_tile_rows_minus1",
                    std::min(rows, STD_VIDEO_H265_CHROMA_QP_OFFSET_TILE_ROWS_LIST_SIZE + 1) - 1));
                flags.uniform_spacing_flag = fields.bits(1);

                const auto spacing = [&](std::span<std::uint16_t> widths, std::uint32_t count,
                                         std::uint32_t total, std::string_view name) -> void {
                    auto used = 0U;
                    for (auto i = 0U; i < count; i++) {
                        if (flags.uniform_spacing_flag != 0) {
                            widths[i] = static_cast<std::uint16_t>(((i + 1) * total / (count + 1)) -
                                                                   (i * total / (count + 1)) - 1);
                        } else {
                            widths[i] = static_cast<std::uint16_t>(fields.golomb(name, total - 1));
                        }
                        used += widths[i] + 1U;
                    }
                    if (used >= total) {
                        fields.fail(rei::error{
                            media::error_code::invalid_data,
                            std::format("{} has tiles {} CTBs wide or tall in a picture of {}",
                                        fields.where(), used, total),
                        });
                    }
                };
                spacing(header.column_width_minus1, header.num_tile_columns_minus1, columns,
                        "column_width_minus1");
                spacing(header.row_height_minus1, header.num_tile_rows_minus1, rows, "row_height_minus1");
                flags.loop_filter_across_tiles_enabled_flag = fields.bits(1);
            }
            flags.pps_loop_filter_across_slices_enabled_flag = fields.bits(1);
            flags.deblocking_filter_control_present_flag = fields.bits(1);
            if (flags.deblocking_filter_control_present_flag != 0) {
                flags.deblocking_filter_override_enabled_flag = fields.bits(1);
                flags.pps_deblocking_filter_disabled_flag = fields.bits(1);
                if (flags.pps_deblocking_filter_disabled_flag == 0) {
                    header.pps_beta_offset_div2 =
                        static_cast<std::int8_t>(fields.signed_golomb("pps_beta_offset_div2", -6, 6));
                    header.pps_tc_offset_div2 =
                        static_cast<std::int8_t>(fields.signed_golomb("pps_tc_offset_div2", -6, 6));
                }
            }
            flags.pps_scaling_list_data_present_flag = fields.bits(1);
            if (flags.pps_scaling_list_data_present_flag != 0) {
                set.scaling = default_scaling_lists();
                read_scaling_list_data(fields, set.scaling);
            }
            flags.lists_modification_present_flag = fields.bits(1);
            header.log2_parallel_merge_level_minus2 =
                static_cast<std::uint8_t>(fields.golomb("log2_parallel_merge_level_minus2", tree - 2));
            flags.slice_segment_header_extension_present_flag = fields.bits(1);
            flags.pps_extension_present_flag = fields.bits(1);
            if (flags.pps_extension_present_flag != 0) {
                flags.pps_range_extension_flag = fields.bits(1);
                fields.bits(2);
                const auto screen = fields.flag();
                fields.bits(4);
                if (flags.pps_range_extension_flag != 0 || screen) {
                    fields.fail(rei::error{
                        media::error_code::not_supported,
                        std::format("{} uses the {} extension, which rei doesn't decode", fields.where(),
                                    flags.pps_range_extension_flag != 0 ? "range" : "screen content coding"),
                    });
                }
            }

            const auto extended = flags.pps_extension_present_flag != 0;
            if (auto finished = extended ? fields.finish() : fields.finish_trailing(); !finished) {
                return std::unexpected(finished.error());
            }

            return set;
        }

        auto read_slice(std::span<const std::byte> rbsp, const detail::nal_unit& unit, std::uint32_t nal_type,
                        std::uint32_t temporal_id, const h265::sequence& sequence,
                        const h265::picture_set& set) -> std::expected<slice_header, rei::error> {
            const auto& header = sequence.header;
            const auto& flags = set.header.flags;
            auto fields = detail::syntax_reader{rbsp.subspan(2),
                                                std::format("the slice segment at offset {}", unit.offset)};
            auto slice = slice_header{
                .offset = unit.offset,
                .size = unit.bytes.size(),
                .nal_type = nal_type,
                .temporal_id = temporal_id,
                .first = fields.flag(),
                .dependent = false,
                .no_output_of_prior = false,
                .picture_set_id = 0,
                .type = slice_i,
                .output = true,
                .order_lsb = 0,
                .sequence_set = false,
                .set_index = 0,
                .set_bits = 0,
                .reference_deltas = 0,
                .short_term = {},
                .long_term = {},
            };
            if (nal_type >= nal_bla_w_lp && nal_type <= 23) {
                slice.no_output_of_prior = fields.flag();
            }
            slice.picture_set_id = fields.golomb("slice_pic_parameter_set_id", 63);

            const auto tree = header.log2_min_luma_coding_block_size_minus3 + 3U +
                              header.log2_diff_max_min_luma_coding_block_size;
            const auto ctb = 1U << tree;
            const auto size_in_ctbs = ((header.pic_width_in_luma_samples + ctb - 1) / ctb) *
                                      ((header.pic_height_in_luma_samples + ctb - 1) / ctb);
            if (!slice.first) {
                if (flags.dependent_slice_segments_enabled_flag != 0) {
                    slice.dependent = fields.flag();
                }
                fields.bits("slice_segment_address", ceil_log2(size_in_ctbs), 1, size_in_ctbs - 1);
            }
            if (slice.dependent) {
                if (auto finished = fields.finish(); !finished) {
                    return std::unexpected(finished.error());
                }
                return slice;
            }

            fields.bits(set.header.num_extra_slice_header_bits);
            slice.type = fields.golomb("slice_type", 2);
            if (flags.output_flag_present_flag != 0) {
                slice.output = fields.flag();
            }
            const auto idr = nal_type == nal_idr_w_radl || nal_type == nal_idr_n_lp;
            if (!idr) {
                slice.order_lsb = fields.bits(header.log2_max_pic_order_cnt_lsb_minus4 + 4U);
                slice.sequence_set = fields.flag();
                const auto most = std::uint32_t{
                    sequence.buffering.max_dec_pic_buffering_minus1[header.sps_max_sub_layers_minus1],
                };
                auto chosen = StdVideoH265ShortTermRefPicSet{};
                if (!slice.sequence_set) {
                    const auto start = fields.position();
                    chosen = read_short_term_set(fields, header.num_short_term_ref_pic_sets,
                                                 header.num_short_term_ref_pic_sets, sequence.short_term_sets,
                                                 most);
                    slice.set_bits = static_cast<std::uint32_t>(fields.position() - start);
                    if (chosen.flags.inter_ref_pic_set_prediction_flag != 0) {
                        const auto& source = sequence.short_term_sets[header.num_short_term_ref_pic_sets -
                                                                      (chosen.delta_idx_minus1 + 1)];
                        slice.reference_deltas =
                            std::uint32_t{source.num_negative_pics} + source.num_positive_pics;
                    }
                } else {
                    if (header.num_short_term_ref_pic_sets == 0) {
                        fields.fail(rei::error{
                            media::error_code::invalid_data,
                            std::format(
                                "{} takes a short-term reference picture set from an SPS that has none",
                                fields.where()),
                        });
                    } else {
                        slice.set_index = fields.bits("short_term_ref_pic_set_idx",
                                                      ceil_log2(header.num_short_term_ref_pic_sets), 0,
                                                      header.num_short_term_ref_pic_sets - 1U);
                    }
                    chosen = sequence.short_term_sets[slice.set_index];
                    if (chosen.flags.inter_ref_pic_set_prediction_flag != 0) {
                        const auto& source =
                            sequence.short_term_sets[slice.set_index - (chosen.delta_idx_minus1 + 1)];
                        slice.reference_deltas =
                            std::uint32_t{source.num_negative_pics} + source.num_positive_pics;
                    }
                }
                slice.short_term = deltas_of(chosen);

                if (header.flags.long_term_ref_pics_present_flag != 0) {
                    const auto from_sequence =
                        header.num_long_term_ref_pics_sps > 0
                            ? fields.golomb("num_long_term_sps", header.num_long_term_ref_pics_sps)
                            : 0U;
                    const auto room = most - std::min(most, slice.short_term.negative +
                                                                slice.short_term.positive + from_sequence);
                    const auto coded = fields.golomb("num_long_term_pics", room);
                    auto cycle = std::int64_t{};
                    for (auto i = 0U; i < from_sequence + coded; i++) {
                        auto lsb = std::uint32_t{};
                        auto used = false;
                        if (i < from_sequence) {
                            const auto index =
                                header.num_long_term_ref_pics_sps > 1
                                    ? fields.bits("lt_idx_sps", ceil_log2(header.num_long_term_ref_pics_sps),
                                                  0, header.num_long_term_ref_pics_sps - 1U)
                                    : 0U;
                            lsb = sequence.long_term.lt_ref_pic_poc_lsb_sps[index];
                            used = ((sequence.long_term.used_by_curr_pic_lt_sps_flag >> index) & 1U) != 0;
                        } else {
                            lsb = fields.bits(header.log2_max_pic_order_cnt_lsb_minus4 + 4U);
                            used = fields.flag();
                        }
                        const auto full = fields.flag();
                        const auto step =
                            full ? std::int64_t{fields.golomb("delta_poc_msb_cycle_lt", 65535)} : 0;
                        cycle = i == 0 || i == from_sequence ? step : cycle + step;
                        slice.long_term.push_back({.lsb = lsb, .cycle = cycle, .full = full, .used = used});
                    }
                }
                if (header.flags.sps_temporal_mvp_enabled_flag != 0) {
                    fields.bits(1);
                }
            }

            if (auto finished = fields.finish(); !finished) {
                return std::unexpected(finished.error());
            }

            return slice;
        }

        auto bump(context& current, std::vector<h265::picture>& pictures) -> bool {
            const auto next =
                std::ranges::min_element(current.dpb, [](const entry& left, const entry& right) -> bool {
                    if (left.pending != right.pending) {
                        return left.pending;
                    }

                    return left.order < right.order;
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

        auto due(const context& current, const h265::sequence& sequence) -> bool {
            const auto pending =
                static_cast<std::size_t>(std::ranges::count_if(current.dpb, &entry::pending));
            const auto late = sequence.latency_pictures &&
                              std::ranges::any_of(current.dpb, [&](const entry& picture) -> bool {
                                  return picture.pending && picture.latency >= *sequence.latency_pictures;
                              });
            return pending > sequence.reordered_pictures || late;
        }

        auto activate(context& current, std::uint32_t sequence_id, std::size_t offset)
            -> std::expected<void, rei::error> {
            const auto& stored = *current.sequences[sequence_id];
            auto active = stored.described;
            const auto& video = current.video_sets[active.header.sps_video_parameter_set_id];
            if (!video) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("SPS {} refers to VPS {}, which the stream hasn't sent", sequence_id,
                                active.header.sps_video_parameter_set_id),
                });
            }
            active.video = video->described;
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
            current.active_bytes.append_range(video->bytes);
            current.changed = true;
            return {};
        }

        auto store_set(context& current, std::span<const std::byte> rbsp, const detail::nal_unit& unit)
            -> std::expected<void, rei::error> {
            auto fields =
                detail::syntax_reader{rbsp.subspan(2), std::format("the PPS at offset {}", unit.offset)};
            const auto set_id = fields.golomb("pps_pic_parameter_set_id", 63);
            const auto sequence_id = fields.golomb("pps_seq_parameter_set_id", 15);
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
            if (current.active && current.active->header.sps_seq_parameter_set_id == sequence_id) {
                const auto by_id = [](const h265::picture_set& set) -> std::uint32_t {
                    return set.header.pps_pic_parameter_set_id;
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

        auto store_parameters(context& current, std::uint32_t type, std::span<const std::byte> rbsp,
                              const detail::nal_unit& unit) -> std::expected<void, rei::error> {
            if (type == nal_picture_set) {
                return store_set(current, rbsp, unit);
            }
            if (type == nal_video_set) {
                auto parsed = read_video_set(rbsp, unit.offset);
                if (!parsed) {
                    return std::unexpected(parsed.error());
                }

                auto& stored = current.video_sets[parsed->header.vps_video_parameter_set_id];
                if (!stored || !std::ranges::equal(stored->bytes, unit.bytes)) {
                    stored = stored_video_set{
                        .described = *std::move(parsed),
                        .bytes = unit.bytes | std::ranges::to<std::vector>(),
                    };
                }
                return {};
            }

            auto parsed = read_sequence(rbsp, unit.offset, current.container);
            if (!parsed) {
                return std::unexpected(parsed.error());
            }

            auto& stored = current.sequences[parsed->header.sps_seq_parameter_set_id];
            if (!stored || !std::ranges::equal(stored->bytes, unit.bytes)) {
                stored = stored_sequence{
                    .described = *std::move(parsed),
                    .bytes = unit.bytes | std::ranges::to<std::vector>(),
                };
            }

            return {};
        }
        auto same_picture(const slice_header& first, const slice_header& other) noexcept -> bool {
            const auto marking = [](const slice_header& slice) -> auto {
                return std::tuple{
                    slice.sequence_set,
                    slice.set_index,
                    slice.set_bits,
                    slice.short_term.negative,
                    slice.short_term.positive,
                    slice.short_term.before,
                    slice.short_term.after,
                    slice.short_term.used_before,
                    slice.short_term.used_after,
                    slice.long_term | std::views::transform([](const long_term_entry& each) -> auto {
                        return std::tuple{each.lsb, each.cycle, each.full, each.used};
                    }) | std::ranges::to<std::vector>(),
                };
            };

            return first.nal_type == other.nal_type && first.picture_set_id == other.picture_set_id &&
                   first.order_lsb == other.order_lsb && first.output == other.output &&
                   first.no_output_of_prior == other.no_output_of_prior && marking(first) == marking(other);
        }

        auto read_slices(context& current, std::span<const detail::nal_unit> units)
            -> std::expected<std::vector<slice_header>, rei::error> {
            auto slices = std::vector<slice_header>{};
            auto skipped = false;
            for (const auto& unit : units) {
                if (unit.bytes.size() < 2) {
                    return std::unexpected(rei::error{
                        media::error_code::truncated,
                        std::format("the NAL unit at offset {} ends inside its header", unit.offset),
                    });
                }

                const auto first_byte = std::to_integer<std::uint32_t>(unit.bytes[0]);
                const auto second_byte = std::to_integer<std::uint32_t>(unit.bytes[1]);
                const auto type = (first_byte >> 1) & 0x3f;
                const auto layer = ((first_byte & 1) << 5) | (second_byte >> 3);
                const auto temporal = second_byte & 0x07;
                if ((first_byte & 0x80) != 0 || temporal == 0) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format(
                            "the NAL unit at offset {} has forbidden_zero_bit set or nuh_temporal_id_plus1 0",
                            unit.offset),
                    });
                }
                if (layer != 0) {
                    continue;
                }

                if (type == nal_video_set || type == nal_sequence || type == nal_picture_set) {
                    if (!slices.empty() || skipped) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("the parameter set at offset {} follows the picture's slices",
                                        unit.offset),
                        });
                    }
                    if (auto stored = store_parameters(
                            current, type, detail::unescaped(unit.bytes, unit.bytes.size()), unit);
                        !stored) {
                        return std::unexpected(stored.error());
                    }
                    continue;
                }
                if (type == nal_end_of_sequence) {
                    current.after_end = true;
                    continue;
                }

                const auto irap = type >= nal_bla_w_lp && type <= nal_cra;
                const auto leading = type == nal_rasl_n || type == nal_rasl_r;
                if (type > nal_rasl_r && !irap) {
                    continue;
                }
                if ((current.waiting_for_irap && !irap) || (leading && current.skipping_leading)) {
                    skipped = true;
                    continue;
                }

                const auto rbsp = detail::unescaped(unit.bytes, header_limit);
                auto probe = detail::syntax_reader{
                    std::span{rbsp}.subspan(2), std::format("the slice segment at offset {}", unit.offset)};
                probe.bits(1);
                if (irap) {
                    probe.bits(1);
                }
                const auto set_id = probe.golomb("slice_pic_parameter_set_id", 63);
                if (auto finished = probe.finish(); !finished) {
                    return std::unexpected(finished.error());
                }

                const auto& set = current.sets[set_id];
                if (!set) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format(
                            "the slice segment at offset {} refers to PPS {}, which the stream hasn't sent",
                            unit.offset, set_id),
                    });
                }

                const auto starts = type <= nal_idr_n_lp || current.waiting_for_irap || current.after_end;
                const auto in_force = [&] -> bool {
                    const auto& stored = current.sequences[set->sequence_id];
                    const auto& video =
                        current.video_sets[stored->described.header.sps_video_parameter_set_id];
                    auto bytes = stored->bytes;
                    if (video) {
                        bytes.append_range(video->bytes);
                    }
                    return current.active &&
                           current.active->header.sps_seq_parameter_set_id == set->sequence_id &&
                           current.active_bytes == bytes;
                };
                if (irap && starts && slices.empty() && !in_force()) {
                    if (auto activated = activate(current, set->sequence_id, unit.offset); !activated) {
                        return std::unexpected(activated.error());
                    }
                }
                if (!in_force()) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the slice segment at offset {} uses SPS {}, which no IRAP picture has "
                                    "put in force",
                                    unit.offset, set->sequence_id),
                    });
                }

                const auto& sequence = *current.active;
                const auto found =
                    std::ranges::find_if(sequence.picture_sets, [&](const h265::picture_set& each) -> bool {
                        return each.header.pps_pic_parameter_set_id == set_id;
                    });
                if (found == sequence.picture_sets.end()) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the slice segment at offset {} refers to PPS {}, which isn't for the "
                                    "SPS in force",
                                    unit.offset, set_id),
                    });
                }

                auto slice = read_slice(rbsp, unit, type, temporal - 1, sequence, *found);
                if (!slice) {
                    return std::unexpected(slice.error());
                }
                if (slices.empty() != slice->first) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the slice segment at offset {} {}", unit.offset,
                                    slice->first ? "starts another picture, and a packet holds one"
                                                 : "continues a picture whose start isn't in the packet"),
                    });
                }
                if (!slices.empty() && !slice->dependent && !same_picture(slices.front(), *slice)) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format(
                            "the slice segment at offset {} differs from its picture's first in a field that "
                            "is the same in all of them",
                            unit.offset),
                    });
                }

                slices.push_back(*std::move(slice));
            }

            return slices;
        }

        auto decode_packet(context& current, const media::packet& packet)
            -> std::expected<std::vector<h265::picture>, rei::error> {
            const auto data = std::span{packet.data};
            if (data.size() > std::numeric_limits<std::uint32_t>::max()) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the packet is {} bytes, more than the 2^32 - 1 H.265 decoding takes",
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

            auto pictures = std::vector<h265::picture>{};
            if (slices->empty()) {
                return pictures;
            }

            const auto& first = slices->front();
            const auto& sequence = *current.active;
            const auto& header = sequence.header;
            const auto type = first.nal_type;
            const auto irap = type >= nal_bla_w_lp && type <= nal_cra;
            const auto idr = type == nal_idr_w_radl || type == nal_idr_n_lp;
            const auto restart =
                irap && (type <= nal_idr_n_lp || current.waiting_for_irap || current.after_end);
            const auto most_lsb = std::int64_t{1} << (header.log2_max_pic_order_cnt_lsb_minus4 + 4);

            auto msb = std::int64_t{};
            if (!restart) {
                const auto lsb = std::int64_t{first.order_lsb};
                msb = current.previous_msb;
                if (lsb < current.previous_lsb && current.previous_lsb - lsb >= most_lsb / 2) {
                    msb += most_lsb;
                } else if (lsb > current.previous_lsb && lsb - current.previous_lsb > most_lsb / 2) {
                    msb -= most_lsb;
                }
            }
            const auto order = msb + first.order_lsb;
            if (order < smallest_order_count || order > largest_order_count) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format(
                        "the picture at offset {} has a picture order count of {}, beyond the 32 bits H.265 "
                        "allows",
                        first.offset, order),
                });
            }

            if (irap && restart) {
                for (auto& picture : current.dpb) {
                    picture.short_term = false;
                    picture.long_term = false;
                }
            }

            auto current_before = std::vector<std::uint8_t>{};
            auto current_after = std::vector<std::uint8_t>{};
            auto current_long = std::vector<std::uint8_t>{};
            auto kept = std::vector<std::uint8_t>{};
            if (!idr && !(irap && restart)) {
                for (const auto& coded : first.long_term) {
                    const auto wanted =
                        coded.full ? order - (coded.cycle * most_lsb) - (order & (most_lsb - 1)) + coded.lsb
                                   : coded.lsb;
                    const auto found = std::ranges::find_if(current.dpb, [&](const entry& picture) -> bool {
                        return is_reference(picture) &&
                               (coded.full ? picture.order == wanted
                                           : (picture.order & (most_lsb - 1)) == wanted);
                    });
                    if (found == current.dpb.end()) {
                        if (coded.used) {
                            return std::unexpected(rei::error{
                                media::error_code::invalid_data,
                                std::format(
                                    "the picture at offset {} refers to a long-term picture {} {}, which the "
                                    "DPB doesn't hold",
                                    first.offset, coded.full ? "of order count" : "with order count LSBs",
                                    wanted),
                            });
                        }
                        continue;
                    }

                    found->short_term = false;
                    found->long_term = true;
                    (coded.used ? current_long : kept).push_back(found->slot);
                }

                const auto& short_term = first.short_term;
                const auto find_short =
                    [&](std::int64_t wanted, bool used,
                        std::vector<std::uint8_t>& into) -> std::expected<void, rei::error> {
                    const auto found = std::ranges::find_if(current.dpb, [&](const entry& picture) -> bool {
                        return picture.short_term && picture.order == wanted;
                    });
                    if (found != current.dpb.end()) {
                        (used ? into : kept).push_back(found->slot);
                    } else if (used) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format(
                                "the picture at offset {} refers to the picture of order count {}, which the "
                                "DPB doesn't hold",
                                first.offset, wanted),
                        });
                    }

                    return {};
                };
                for (auto i = 0U; i < short_term.negative; i++) {
                    if (auto found = find_short(order + short_term.before[i],
                                                ((short_term.used_before >> i) & 1U) != 0, current_before);
                        !found) {
                        return std::unexpected(found.error());
                    }
                }
                for (auto i = 0U; i < short_term.positive; i++) {
                    if (auto found = find_short(order + short_term.after[i],
                                                ((short_term.used_after >> i) & 1U) != 0, current_after);
                        !found) {
                        return std::unexpected(found.error());
                    }
                }
            }

            for (auto& picture : current.dpb) {
                if (!std::ranges::contains(current_before, picture.slot) &&
                    !std::ranges::contains(current_after, picture.slot) &&
                    !std::ranges::contains(current_long, picture.slot) &&
                    !std::ranges::contains(kept, picture.slot)) {
                    picture.short_term = false;
                    picture.long_term = false;
                }
            }
            if (current_before.size() + current_after.size() + current_long.size() > most_current) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format(
                        "the picture at offset {} refers to {} pictures, more than the 8 H.265 allows",
                        first.offset, current_before.size() + current_after.size() + current_long.size()),
                });
            }

            if (irap && restart) {
                const auto drop = type == nal_cra || first.no_output_of_prior;
                while (!drop && bump(current, pictures)) {
                }
                current.dpb.clear();
            } else {
                std::erase_if(current.dpb, [](const entry& picture) -> bool {
                    return !picture.pending && !is_reference(picture);
                });
                while (due(current, sequence) || current.dpb.size() >= sequence.buffered_pictures) {
                    if (!bump(current, pictures)) {
                        break;
                    }
                }
                if (current.dpb.size() >= sequence.buffered_pictures) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format(
                            "the picture at offset {} finds the DPB of {} pictures full of references",
                            first.offset, sequence.buffered_pictures),
                    });
                }
            }

            auto slot = std::uint8_t{};
            while (std::ranges::contains(current.dpb, slot, &entry::slot)) {
                slot++;
            }

            auto decode = h265::decode{
                .info =
                    {
                        .flags =
                            {
                                .IrapPicFlag = irap ? 1U : 0U,
                                .IdrPicFlag = idr ? 1U : 0U,
                                .IsReference = 1U,
                                .short_term_ref_pic_set_sps_flag = first.sequence_set ? 1U : 0U,
                            },
                        .sps_video_parameter_set_id = header.sps_video_parameter_set_id,
                        .pps_seq_parameter_set_id = header.sps_seq_parameter_set_id,
                        .pps_pic_parameter_set_id = static_cast<std::uint8_t>(first.picture_set_id),
                        .NumDeltaPocsOfRefRpsIdx = static_cast<std::uint8_t>(first.reference_deltas),
                        .PicOrderCntVal = static_cast<std::int32_t>(order),
                        .NumBitsForSTRefPicSetInSlice =
                            static_cast<std::uint16_t>(first.sequence_set ? 0 : first.set_bits),
                        .reserved = 0,
                        .RefPicSetStCurrBefore = {},
                        .RefPicSetStCurrAfter = {},
                        .RefPicSetLtCurr = {},
                    },
                .type = STD_VIDEO_H265_PICTURE_TYPE_I,
                .setup = {.flags = {}, .PicOrderCntVal = static_cast<std::int32_t>(order)},
                .references = {},
                .slices = *slices | std::views::transform([](const slice_header& slice) -> h265::slice {
                    return {
                        .offset = static_cast<std::uint32_t>(slice.offset),
                        .size = static_cast<std::uint32_t>(slice.size),
                    };
                }) | std::ranges::to<std::vector>(),
            };
            std::ranges::fill(decode.info.RefPicSetStCurrBefore, STD_VIDEO_H265_NO_REFERENCE_PICTURE);
            std::ranges::fill(decode.info.RefPicSetStCurrAfter, STD_VIDEO_H265_NO_REFERENCE_PICTURE);
            std::ranges::fill(decode.info.RefPicSetLtCurr, STD_VIDEO_H265_NO_REFERENCE_PICTURE);
            std::ranges::copy(current_before, std::begin(decode.info.RefPicSetStCurrBefore));
            std::ranges::copy(current_after, std::begin(decode.info.RefPicSetStCurrAfter));
            std::ranges::copy(current_long, std::begin(decode.info.RefPicSetLtCurr));

            const auto has = [&](std::uint32_t slice_type) -> bool {
                return std::ranges::any_of(*slices, [&](const slice_header& slice) -> bool {
                    return !slice.dependent && slice.type == slice_type;
                });
            };
            if (idr) {
                decode.type = STD_VIDEO_H265_PICTURE_TYPE_IDR;
            } else if (has(slice_b)) {
                decode.type = STD_VIDEO_H265_PICTURE_TYPE_B;
            } else if (has(slice_p)) {
                decode.type = STD_VIDEO_H265_PICTURE_TYPE_P;
            }
            for (const auto& picture : current.dpb) {
                if (is_reference(picture)) {
                    decode.references.push_back({
                        .slot = picture.slot,
                        .info =
                            {
                                .flags =
                                    {
                                        .used_for_long_term_reference = picture.long_term ? 1U : 0U,
                                        .unused_for_reference = 0,
                                    },
                                .PicOrderCntVal = picture.order,
                            },
                    });
                }
            }

            pictures.push_back({
                .slot = slot,
                .shown = false,
                .new_sequence = false,
                .frame = sequence.frames,
                .decode = std::move(decode),
            });

            const auto output = first.output;
            for (auto& picture : current.dpb) {
                if (output && picture.pending && picture.order > order) {
                    picture.latency++;
                }
            }
            current.dpb.push_back({
                .slot = slot,
                .order = static_cast<std::int32_t>(order),
                .short_term = true,
                .long_term = false,
                .pending = output,
                .latency = 0,
                .frame = sequence.frames,
            });
            while (due(current, sequence) && bump(current, pictures)) {
            }

            const auto sub_layer_non_reference = type < 16 && (type % 2) == 0;
            const auto leading = type >= nal_radl_n && type <= nal_rasl_r;
            if (first.temporal_id == 0 && !leading && !sub_layer_non_reference) {
                current.previous_msb = msb;
                current.previous_lsb = first.order_lsb;
            }
            if (irap) {
                current.skipping_leading = restart;
            }
            current.waiting_for_irap = false;
            current.after_end = false;
            pictures.front().new_sequence = std::exchange(current.changed, false);
            return pictures;
        }

        auto nal_type_of(const detail::nal_unit& unit) -> std::expected<std::uint32_t, rei::error> {
            if (unit.bytes.size() < 2) {
                return std::unexpected(rei::error{
                    media::error_code::truncated,
                    std::format("the NAL unit at offset {} ends inside its header", unit.offset),
                });
            }

            return (std::to_integer<std::uint32_t>(unit.bytes[0]) >> 1) & 0x3f;
        }
    } // namespace

    struct h265::decoder::state {
        context current;
    };

    h265::decoder::decoder(std::unique_ptr<decoder::state> state) noexcept : m_state(std::move(state)) {}
    h265::decoder::decoder(decoder&& other) noexcept = default;
    auto h265::decoder::operator=(decoder&& other) noexcept -> decoder& = default;
    h265::decoder::~decoder() = default;

    auto h265::decoder::make(const media::video_stream& stream) -> std::expected<decoder, rei::error> {
        if (!h265::matches(stream)) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the stream is {}, not h265", stream.codec),
            });
        }

        const auto record = std::span{stream.config};
        if (record.size() < 23) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the hvcC record has {} bytes, too few for its fields", record.size()),
            });
        }
        if (record[0] != std::byte{1}) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the hvcC record is version {}, rei reads version 1",
                            std::to_integer<std::uint32_t>(record[0])),
            });
        }

        auto made = std::make_unique<decoder::state>();
        auto& current = made->current;
        current.container = stream.frames;
        current.length_size = (std::to_integer<std::uint32_t>(record[21]) & 0x03) + 1;
        if (current.length_size == 3) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the hvcC record gives NAL units 3-byte lengths, which ISO/IEC 14496-15 doesn't allow",
            });
        }

        const auto overrun = rei::error{
            media::error_code::invalid_data,
            std::format("the hvcC record's parameter sets run past its {} bytes", record.size()),
        };
        auto first = std::optional<std::uint32_t>{};
        auto rest = record.subspan(23);
        const auto arrays = std::to_integer<std::uint32_t>(record[22]);
        for (auto i = 0U; i < arrays; i++) {
            if (rest.size() < 3) {
                return std::unexpected(overrun);
            }

            const auto count = detail::big_endian<std::uint16_t>(rest, 1);
            rest = rest.subspan(3);
            for (auto j = 0U; j < count; j++) {
                const auto size = rest.size() < 2 ? 0uz : detail::big_endian<std::uint16_t>(rest, 0);
                if (rest.size() < 2 || rest.size() - 2 < size) {
                    return std::unexpected(overrun);
                }

                const auto bytes = rest.subspan(2, size);
                rest = rest.subspan(2 + size);
                if (bytes.size() < 2) {
                    return std::unexpected(rei::error{media::error_code::invalid_data,
                                                      "the hvcC record holds an empty NAL unit"});
                }

                const auto type = (std::to_integer<std::uint32_t>(bytes[0]) >> 1) & 0x3f;
                if (type != nal_video_set && type != nal_sequence && type != nal_picture_set) {
                    continue;
                }

                if (auto stored = store_parameters(current, type, detail::unescaped(bytes, bytes.size()),
                                                   {.offset = 0, .bytes = bytes});
                    !stored) {
                    return std::unexpected(rei::error{
                        stored.error().code(),
                        "in the hvcC record, " + stored.error().detail(),
                        stored.error().location(),
                    });
                }
                if (type == nal_sequence && !first) {
                    first = static_cast<std::uint32_t>(
                        std::ranges::find_if(current.sequences,
                                             [&](const std::optional<stored_sequence>& each) -> bool {
                                                 return each && std::ranges::equal(each->bytes, bytes);
                                             }) -
                        current.sequences.begin());
                }
            }
        }

        if (first) {
            if (auto activated = activate(current, *first, 0); !activated) {
                return std::unexpected(rei::error{
                    activated.error().code(),
                    "in the hvcC record, " + activated.error().detail(),
                    activated.error().location(),
                });
            }
            current.changed = false;
        }

        return decoder{std::move(made)};
    }

    auto h265::decoder::sequence() const noexcept -> const std::optional<h265::sequence>& {
        return m_state->current.active;
    }

    auto h265::decoder::decode(const media::packet& packet)
        -> std::expected<std::vector<h265::picture>, rei::error> {
        auto pictures = decode_packet(m_state->current, packet);
        if (!pictures) {
            reset();
        }

        return pictures;
    }

    auto h265::decoder::flush() -> std::vector<h265::picture> {
        auto pictures = std::vector<h265::picture>{};
        while (bump(m_state->current, pictures)) {
        }

        reset();
        return pictures;
    }

    auto h265::decoder::reset() noexcept -> void {
        auto& current = m_state->current;
        current.dpb.clear();
        current.previous_msb = 0;
        current.previous_lsb = 0;
        current.waiting_for_irap = true;
        current.skipping_leading = false;
        current.after_end = false;
    }

    struct h265::encoder::state {
        h265 settings;
        media::video_stream stream;
        std::uint32_t interval;
        std::uint8_t video_set;
        std::uint8_t sequence_set;
        std::uint8_t picture_set;
        bool sample_adaptive_offset;
        std::optional<std::vector<std::byte>> sei;
        media::ticks next{};
        std::optional<std::uint32_t> since_key{};
    };

    h265::encoder::encoder(std::unique_ptr<encoder::state> state) noexcept : m_state(std::move(state)) {}
    h265::encoder::encoder(encoder&& other) noexcept = default;
    auto h265::encoder::operator=(encoder&& other) noexcept -> encoder& = default;
    h265::encoder::~encoder() = default;

    auto h265::encoder::make(const h265& settings, std::span<const std::byte> parameter_sets,
                             media::time_base tick, const std::optional<media::mastering_display>& mastering,
                             std::optional<media::content_light_level> light_level)
        -> std::expected<encoder, rei::error> {
        constexpr auto most_interval = std::uint32_t{std::numeric_limits<std::int32_t>::max()};

        if (settings.quality > 100) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("h265's quality goes from 0 to 100, and {} was asked", settings.quality),
            });
        }
        if (settings.bitrate == 0U) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "h265's bitrate is at least 1 bit a second, and 0 was asked",
            });
        }
        if (settings.key_interval == 0U) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "h265's key frame interval is at least 1 frame, and 0 was asked",
            });
        }
        if (settings.key_interval > most_interval) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "h265's key frame interval is at most {} frames, as picture order counts are 32-bit, "
                    "and {} was asked",
                    most_interval, *settings.key_interval),
            });
        }
        if (tick.numerator == 0 || tick.denominator == 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a frame lasts {}/{} s, which is no time", tick.numerator, tick.denominator),
            });
        }
        if (parameter_sets.empty()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the encoder's parameter sets are empty",
            });
        }

        const auto within = [](const rei::error& error) -> rei::error {
            return rei::error{error.code(), "in the encoder's parameter sets, " + error.detail(),
                              error.location()};
        };

        const auto units = detail::annex_b_units(parameter_sets);
        if (!units) {
            return std::unexpected(within(units.error()));
        }

        auto sets = std::array<std::optional<detail::nal_unit>, 3>{};
        for (const auto& unit : *units) {
            const auto type = nal_type_of(unit);
            if (!type) {
                return std::unexpected(within(type.error()));
            }
            if (*type < nal_video_set || *type > nal_picture_set || sets[*type - nal_video_set]) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format(
                        "the encoder's parameter sets hold a NAL unit of type {} at offset {}, and rei "
                        "takes one VPS (32), one SPS (33) and one PPS (34)",
                        *type, unit.offset),
                });
            }

            sets[*type - nal_video_set] = unit;
        }
        if (units->size() != sets.size()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the encoder's parameter sets hold {} of a VPS, an SPS and a PPS, and rei takes "
                            "all three",
                            units->size()),
            });
        }

        const auto& [video_unit, sequence_unit, picture_unit] = sets;
        const auto unspecified = media::frame_info{
            .color = {.primaries = media::primaries::unspecified, .transfer = media::transfer::unspecified},
            .matrix = media::matrix::unspecified,
        };
        const auto sequence_rbsp = detail::unescaped(sequence_unit->bytes, sequence_unit->bytes.size());
        const auto video = read_video_set(detail::unescaped(video_unit->bytes, video_unit->bytes.size()),
                                          video_unit->offset);
        if (!video) {
            return std::unexpected(within(video.error()));
        }
        const auto sequence = read_sequence(sequence_rbsp, sequence_unit->offset, unspecified);
        if (!sequence) {
            return std::unexpected(within(sequence.error()));
        }
        const auto picture =
            read_picture_set(detail::unescaped(picture_unit->bytes, picture_unit->bytes.size()),
                             picture_unit->offset, *sequence);
        if (!picture) {
            return std::unexpected(within(picture.error()));
        }

        if (auto checked = detail::check_records(sequence->frames.color.transfer, mastering, light_level);
            !checked) {
            return std::unexpected(checked.error());
        }

        auto sei = std::optional<std::vector<std::byte>>{};
        if (mastering || light_level) {
            auto messages = std::vector<std::byte>{};
            if (light_level) {
                detail::append_big_endian(messages, sei_light_level, 1);
                detail::append_big_endian(messages, 4, 1);
                detail::append_big_endian(messages, light_level->max_content, 2);
                detail::append_big_endian(messages, light_level->max_frame_average, 2);
            }
            if (mastering) {
                const auto payload = detail::mastering_payload(*mastering);
                if (!payload) {
                    return std::unexpected(payload.error());
                }

                detail::append_big_endian(messages, sei_mastering, 1);
                detail::append_big_endian(messages, payload->size(), 1);
                messages.append_range(*payload);
            }
            detail::append_big_endian(messages, 0x80, 1);

            auto unit = std::vector<std::byte>{};
            detail::append_big_endian(unit, (nal_prefix_sei << 9) | 1U, 2);
            auto zeros = 0uz;
            for (const auto byte : messages) {
                if (zeros >= 2 && std::to_integer<std::uint32_t>(byte) <= 3) {
                    unit.push_back(std::byte{3});
                    zeros = 0;
                }

                unit.push_back(byte);
                zeros = byte == std::byte{} ? zeros + 1 : 0;
            }
            sei = std::move(unit);
        }

        const auto& header = sequence->header;
        if (picture->header.pps_seq_parameter_set_id != header.sps_seq_parameter_set_id ||
            header.sps_video_parameter_set_id != video->header.vps_video_parameter_set_id) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format(
                    "the encoder's parameter sets don't chain: the PPS names SPS {}, the SPS is {} and names "
                    "VPS {}, and the VPS is {}",
                    picture->header.pps_seq_parameter_set_id, header.sps_seq_parameter_set_id,
                    header.sps_video_parameter_set_id, video->header.vps_video_parameter_set_id),
            });
        }

        auto config = std::vector<std::byte>{std::byte{1}};
        config.append_range(std::span{sequence_rbsp}.subspan(3, 12));
        detail::append_big_endian(config, 0xf000U | sequence->vui.min_spatial_segmentation_idc, 2);
        config.push_back(std::byte{0xfc});
        config.push_back(static_cast<std::byte>(0xfcU | std::to_underlying(header.chroma_format_idc)));
        config.push_back(static_cast<std::byte>(0xf8U | header.bit_depth_luma_minus8));
        config.push_back(static_cast<std::byte>(0xf8U | header.bit_depth_chroma_minus8));
        detail::append_big_endian(config, 0, 2);
        const auto layers =
            std::max(video->header.vps_max_sub_layers_minus1, header.sps_max_sub_layers_minus1) + 1U;
        config.push_back(
            static_cast<std::byte>((layers << 3) | (header.flags.sps_temporal_id_nesting_flag << 2) | 3U));
        config.push_back(static_cast<std::byte>(sets.size() + (sei ? 1 : 0)));
        for (auto i = 0uz; i < sets.size(); i++) {
            const auto bytes = sets[i]->bytes;
            if (bytes.size() > 0xffff) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the encoder's NAL unit of type {} is {} bytes, more than the 65535 an hvcC "
                                "record holds",
                                nal_video_set + i, bytes.size()),
                });
            }

            config.push_back(static_cast<std::byte>(0x80U | (nal_video_set + i)));
            detail::append_big_endian(config, 1, 2);
            detail::append_big_endian(config, bytes.size(), 2);
            config.append_range(bytes);
        }
        if (sei) {
            config.push_back(static_cast<std::byte>(nal_prefix_sei));
            detail::append_big_endian(config, 1, 2);
            detail::append_big_endian(config, sei->size(), 2);
            config.append_range(*sei);
        }

        const auto two_seconds =
            ((2 * std::uint64_t{tick.denominator}) + (tick.numerator / 2)) / tick.numerator;
        const auto interval = settings.key_interval.value_or(
            static_cast<std::uint32_t>(std::clamp<std::uint64_t>(two_seconds, 1, most_interval)));

        return encoder{std::make_unique<encoder::state>(encoder::state{
            .settings = settings,
            .stream =
                {
                    .codec = std::string{h265::name()},
                    .config = std::move(config),
                    .frames = sequence->frames,
                    .orientation = media::orientation::upright,
                    .time_base = tick,
                    .rate = media::frame_rate{.numerator = tick.denominator, .denominator = tick.numerator},
                    .duration = std::nullopt,
                    .mastering = mastering,
                    .light_level = light_level,
                },
            .interval = interval,
            .video_set = video->header.vps_video_parameter_set_id,
            .sequence_set = header.sps_seq_parameter_set_id,
            .picture_set = picture->header.pps_pic_parameter_set_id,
            .sample_adaptive_offset = header.flags.sample_adaptive_offset_enabled_flag != 0,
            .sei = std::move(sei),
        })};
    }

    auto h265::encoder::stream() const noexcept -> const media::video_stream& {
        return m_state->stream;
    }

    auto h265::encoder::interval() const noexcept -> std::uint32_t {
        return m_state->interval;
    }

    auto h265::encoder::qp(std::uint32_t lowest, std::uint32_t highest) const noexcept
        -> std::optional<std::uint32_t> {
        if (m_state->settings.bitrate) {
            return std::nullopt;
        }

        const auto span = std::max(highest, lowest) - lowest;
        return lowest + span - (((m_state->settings.quality * span) + 50) / 100);
    }

    auto h265::encoder::plan(bool key) -> h265::plan {
        auto& self = *m_state;
        const auto time = self.next++;
        const auto keyed = key || !self.since_key || *self.since_key >= self.interval;
        const auto order = static_cast<std::int32_t>(keyed ? 0U : *self.since_key);
        const auto slot = static_cast<std::uint8_t>(order % 2);
        const auto previous = static_cast<std::uint8_t>(slot ^ 1U);
        const auto type = keyed ? STD_VIDEO_H265_PICTURE_TYPE_IDR : STD_VIDEO_H265_PICTURE_TYPE_P;
        const auto filtered = self.sample_adaptive_offset ? 1U : 0U;

        auto made = h265::plan{
            .time = time,
            .key = keyed,
            .slot = slot,
            .reference = keyed ? std::nullopt : std::optional{previous},
            .info =
                {
                    .flags =
                        {
                            .is_reference = 1,
                            .IrapPicFlag = keyed ? 1U : 0U,
                            .pic_output_flag = 1,
                        },
                    .pic_type = type,
                    .sps_video_parameter_set_id = self.video_set,
                    .pps_seq_parameter_set_id = self.sequence_set,
                    .pps_pic_parameter_set_id = self.picture_set,
                    .PicOrderCntVal = order,
                },
            .lists = {},
            .short_term = {},
            .slice =
                {
                    .flags =
                        {
                            .first_slice_segment_in_pic_flag = 1,
                            .slice_sao_luma_flag = filtered,
                            .slice_sao_chroma_flag = filtered,
                            .collocated_from_l0_flag = 1,
                        },
                    .slice_type = keyed ? STD_VIDEO_H265_SLICE_TYPE_I : STD_VIDEO_H265_SLICE_TYPE_P,
                    .MaxNumMergeCand = 5,
                },
            .setup = {.pic_type = type, .PicOrderCntVal = order},
        };
        std::ranges::fill(made.lists.RefPicList0, STD_VIDEO_H265_NO_REFERENCE_PICTURE);
        std::ranges::fill(made.lists.RefPicList1, STD_VIDEO_H265_NO_REFERENCE_PICTURE);
        if (!keyed) {
            made.lists.RefPicList0[0] = previous;
            made.short_term.num_negative_pics = 1;
            made.short_term.used_by_curr_pic_s0_flag = 1;
        }

        self.since_key = keyed ? 1U : *self.since_key + 1;
        return made;
    }

    auto h265::encoder::packet(std::span<const std::byte> coded, const h265::plan& planned) const
        -> std::expected<media::packet, rei::error> {
        const auto within = [&](const rei::error& error) -> rei::error {
            return rei::error{
                error.code(),
                std::format("in the encoded picture at time {}, {}", planned.time, error.detail()),
                error.location(),
            };
        };

        const auto units = detail::annex_b_units(coded);
        if (!units) {
            return std::unexpected(within(units.error()));
        }

        const auto& sei = m_state->sei;
        auto data = std::vector<std::byte>{};
        auto slices = 0uz;
        auto placed = !planned.key || !sei;
        for (const auto& unit : *units) {
            const auto type = nal_type_of(unit);
            if (!type) {
                return std::unexpected(within(type.error()));
            }
            if (!placed && *type < nal_video_set) {
                detail::append_big_endian(data, sei->size(), 4);
                data.append_range(*sei);
                placed = true;
            }
            if (*type >= nal_video_set && *type <= nal_picture_set) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format(
                        "the encoded picture at time {} holds a parameter set (NAL unit type {}) at offset "
                        "{}, and its parameter sets are the record's",
                        planned.time, *type, unit.offset),
                });
            }

            slices += *type < nal_video_set ? 1 : 0;
            detail::append_big_endian(data, unit.bytes.size(), 4);
            data.append_range(unit.bytes);
        }
        if (slices == 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the encoded picture at time {} has {} bytes and no slice segment", planned.time,
                            coded.size()),
            });
        }

        return media::packet{
            .data = std::move(data),
            .time = planned.time,
            .decode_time = planned.time,
            .duration = 1,
            .key = planned.key,
        };
    }

    auto h265::encoder::reset() noexcept -> void {
        m_state->since_key.reset();
    }

    auto h265::name() noexcept -> std::string_view {
        return "h265";
    }

    auto h265::matches(const media::video_stream& stream) noexcept -> bool {
        return stream.codec == "h265";
    }

    static_assert(media::video_codec<media::h265>);
} // namespace rei::media
