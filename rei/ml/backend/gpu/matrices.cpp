#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <ranges>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/kernels/matmul.hpp"
#include "rei/ml/backend/gpu/matrices.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend {
    namespace {
        namespace matmul = kernels::matmul;

        constexpr auto wanted_lanes = 64U;
        constexpr auto fewest_lanes_of_a_strip = 4U;
        constexpr auto most_strips_of_a_group = std::uint64_t{8};
        constexpr auto rows_of_a_strip = std::uint64_t{8};
        constexpr auto widths_of_a_lane = std::array<std::uint64_t, 3>{4, 2, 1};
        constexpr auto turns_of_a_line = std::uint64_t{matmul::specializations{}.line};
        constexpr auto few_strips = std::uint64_t{96};
        constexpr auto enough_results = std::uint64_t{1} << 20U;
        constexpr auto enough_results_for_wide_lanes = enough_results / 12;
    } // namespace

    auto turned(backend::tensor stack) -> backend::tensor {
        const auto rows = stack.extents.size() - 2;
        std::swap(stack.extents[rows], stack.extents[rows + 1]);
        std::swap(stack.storage.strides[rows], stack.storage.strides[rows + 1]);

        return stack;
    }

    auto multiplies(const backend::facts& facts, std::uint32_t side, ml::dtype element, ml::dtype total,
                    ml::dtype result) -> bool {
        if (!facts.multiplied.contains(element) || !backend::check_words(facts, element) ||
            (!facts.lanes.selectable && facts.lanes.min != facts.lanes.max)) {
            return false;
        }

        auto has_product = false;
        auto has_store = false;
        for (const auto& unit : facts.matrices) {
            if (unit.rows != side || unit.columns != side) {
                continue;
            }

            has_store = has_store || unit.addend == result || unit.result == result;
            has_product =
                has_product || (unit.inner == side && unit.left == element && unit.right == element &&
                                unit.addend == total && unit.result == total);
        }

        return has_product && has_store;
    }

    auto tiled_candidate(std::string_view kernel, std::uint32_t variant, std::uint32_t lanes)
        -> backend::candidate {
        return {
            .choice =
                {
                    .kernel = kernel,
                    .path = ml::path::hardware,
                    .variant = variant,
                    .lanes = lanes,
                },
        };
    }

    auto lanes_of(const backend::facts& facts, std::uint32_t wanted, std::uint32_t fewest)
        -> std::vector<std::uint32_t> {
        const auto& [least, most, selectable] = facts.lanes;
        auto lanes = std::vector{std::clamp(wanted, least, most)};
        for (const auto other : {least, most}) {
            if (selectable && other >= fewest && !std::ranges::contains(lanes, other)) {
                lanes.push_back(other);
            }
        }

        return lanes;
    }

    auto subgroups_within(const backend::facts& facts, std::uint32_t lanes) noexcept -> std::uint64_t {
        return std::min(facts.threads_of_a_group / lanes, facts.subgroups_of_a_group);
    }

    auto is_one_matrix(const ml::array& stack) -> bool {
        if (stack.evaluated()) {
            return false;
        }

        const auto& source = ml::detail::operation::of(stack);
        const auto front = stack.shape().extents().size() - 2;
        if (const auto* const turned = std::get_if<nodes::transpose>(&source.node())) {
            return std::ranges::all_of(turned->order | std::views::take(front),
                                       [&](std::uint32_t axis) -> bool { return axis < front; }) &&
                   backend::is_one_matrix(source.inputs()[0]);
        }
        if (!std::holds_alternative<nodes::broadcast>(source.node())) {
            return false;
        }

        const auto given = source.inputs()[0].shape().extents();
        return given.size() <= 2 || backend::elements(given.first(given.size() - 2)) == 1;
    }

    auto strips_of(const backend::facts& facts, const backend::product_size& size, backend::dense right,
                   std::uint64_t bytes_of_a_sum) -> backend::strips {
        const auto& offered = facts.lanes;
        const auto pinned =
            (offered.selectable || offered.min == offered.max) && offered.max >= fewest_lanes_of_a_strip;
        const auto lanes = pinned ? std::clamp(wanted_lanes, offered.min, offered.max) : wanted_lanes;
        const auto most_subgroups =
            pinned ? backend::subgroups_within(facts, lanes) : facts.threads_of_a_group / lanes;
        const auto bytes_of_a_column = lanes * bytes_of_a_sum;
        const auto most_columns = facts.shared_memory / (turns_of_a_line * bytes_of_a_column);

        const auto results = size.rows * size.columns;
        const auto all_results = size.layers.result * results;
        const auto narrow_blocks = backend::parts(size.columns, lanes);
        const auto is_short_of_strips =
            backend::parts(size.rows, rows_of_a_strip) * narrow_blocks <= few_strips ||
            results < size.inner * wanted_lanes;
        const auto most_parts = is_short_of_strips ? 8U : 4U;
        const auto adds_parts = results < enough_results || lanes < wanted_lanes;
        const auto wanted_parts = std::uint64_t{adds_parts ? most_parts : 1U};
        const auto lines = std::bit_ceil(backend::parts(size.inner, turns_of_a_line));
        const auto split = std::bit_floor(
            std::max(std::min({wanted_parts, lines, most_subgroups, most_columns}), std::uint64_t{1}));

        const auto widest = *std::ranges::find_if(widths_of_a_lane, [&](std::uint64_t width) -> bool {
            const auto blocks = width * backend::parts(size.columns, width * lanes);
            return 4 * blocks <= 5 * narrow_blocks;
        });
        const auto is_large =
            split == 1 && size.columns >= widths_of_a_lane.front() * lanes && all_results >= enough_results;
        const auto packs = (is_large || right == backend::dense::in_columns) && most_columns > 0;
        const auto is_wide = is_large || (!packs && all_results >= enough_results_for_wide_lanes);
        const auto rows = std::bit_floor(std::min(size.rows, rows_of_a_strip));
        const auto widest_held = packs ? std::min(widest, most_columns) : widest;
        const auto columns = std::bit_floor(is_wide ? widest_held : std::uint64_t{1});
        const auto most_sums = facts.shared_memory / (split * rows_of_a_strip * bytes_of_a_column);
        const auto most_below = split > 1 ? most_sums : most_strips_of_a_group;
        const auto strips_below =
            packs ? std::min({most_subgroups / split, most_strips_of_a_group, most_below}) : 1;

        return {
            .lanes = lanes,
            .subgroups = static_cast<std::uint32_t>(split * std::bit_floor(strips_below)),
            .split = static_cast<std::uint32_t>(split),
            .rows = static_cast<std::uint32_t>(rows),
            .columns = static_cast<std::uint32_t>(columns),
            .packs = packs,
            .pinned = pinned,
        };
    }
} // namespace rei::ml::backend
