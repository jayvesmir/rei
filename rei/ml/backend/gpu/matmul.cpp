#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/choices.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/kernels/matmul.hpp"
#include "rei/ml/backend/gpu/kernels/matrices.hpp"
#include "rei/ml/backend/gpu/matrices.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/rules.hpp"
#include "rei/ml/backend/gpu/scaling.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"

namespace rei::ml::backend {
    namespace {
        namespace matmul = kernels::matmul;
        namespace matrices = kernels::matrices;

        constexpr auto enough_results_for_wide_blocks = std::uint64_t{1} << 21U;
        constexpr auto tile_alignment = std::uint64_t{16};
        constexpr auto rows_for_a_spare_one = std::uint64_t{8};
        constexpr auto speed_of_tiles = std::uint64_t{2};
        constexpr auto layers_of_a_node = std::uint64_t{1};

        auto size_of(std::span<const std::uint64_t> left, std::span<const std::uint64_t> result) noexcept
            -> backend::product_size {
            const auto stack = result.first(result.size() - 2);
            const auto layers = backend::elements(stack);
            return {
                .layers = {.left = layers, .right = layers, .result = layers},
                .rows = result[stack.size()],
                .columns = result.back(),
                .inner = left.back(),
            };
        }

        auto size_of(const ml::array& product) -> backend::product_size {
            const auto operands = ml::detail::operation::of(product).inputs();
            auto size = size_of(operands[0].shape().extents(), product.shape().extents());
            size.layers.left = backend::is_one_matrix(operands[0]) ? 1 : size.layers.left;
            size.layers.right = backend::is_one_matrix(operands[1]) ? 1 : size.layers.right;

            return size;
        }

        auto block_of_a_group(const backend::product_tiling& tiling) noexcept -> backend::block {
            return {
                .rows = tiling.side * tiling.tiles.rows,
                .columns = tiling.side * tiling.tiles.columns * tiling.subgroups,
                .inner = tiling.side * tiling.tiles.inner,
            };
        }

        auto in_whole_blocks(const backend::product_size& size, const backend::block& block) noexcept
            -> backend::product_size {
            return {
                .layers = size.layers,
                .rows = backend::parts(size.rows, block.rows) * block.rows,
                .columns = backend::parts(size.columns, block.columns) * block.columns,
                .inner = backend::parts(size.inner, block.inner) * block.inner,
            };
        }

        auto tiling_of(const backend::facts& facts, const backend::choice& choice)
            -> const backend::product_tiling& {
            return *std::ranges::find(facts.rules.products, choice.variant, &product_tiling::variant);
        }

        auto blocks_of_a_layer(const backend::product_tiling& tiling,
                               const backend::product_size& size) noexcept -> std::uint64_t {
            const auto block = block_of_a_group(tiling);

            return backend::parts(size.rows, block.rows) * backend::parts(size.columns, block.columns);
        }

        auto has_enough_blocks(const backend::product_tiling& tiling, const backend::product_size& size,
                               std::uint64_t layers) noexcept -> bool {
            const auto whole = in_whole_blocks(size, block_of_a_group(tiling));

            return tiling.fewest_blocks == 0 ||
                   (layers * blocks_of_a_layer(tiling, size) >= tiling.fewest_blocks &&
                    (whole.rows - size.rows) * rows_for_a_spare_one <= size.rows);
        }

        auto pays_on_tiles(const backend::facts& facts, const backend::choice& tiled,
                           const backend::product_size& size) -> bool {
            const auto whole = in_whole_blocks(size, block_of_a_group(tiling_of(facts, tiled)));
            const auto& filling = facts.rules.cost_of_filling_up;
            if (!filling || whole == size) {
                return true;
            }

            const auto fills_rows = whole.rows != size.rows;
            const auto fills_columns = whole.columns != size.columns;
            const auto fills_inner = whole.inner != size.inner;
            const auto copied = (fills_rows || fills_inner ? whole.rows * whole.inner : 0) +
                                (fills_columns || fills_inner ? whole.inner * whole.columns : 0) +
                                (fills_rows || fills_columns ? size.rows * size.columns : 0);

            return (whole.rows * whole.columns * whole.inner) + (*filling * copied) <=
                   speed_of_tiles * size.rows * size.columns * size.inner;
        }

        auto splits_of(const backend::facts& facts, const backend::product_tiling& tiling,
                       const backend::choice& choice, const backend::product_size& whole,
                       std::uint64_t layers) -> std::uint32_t {
            const auto block = block_of_a_group(tiling);
            const auto blocks = layers * blocks_of_a_layer(tiling, whole);
            const auto cells =
                std::uint64_t{tiling.side} * tiling.side * tiling.tiles.rows * tiling.tiles.columns;
            const auto most = std::min({
                std::uint64_t{tiling.most_splits},
                whole.inner / block.inner,
                backend::subgroups_within(facts, *choice.lanes),
                facts.shared_memory / (cells * ml::bits(tiling.total) / 8),
            });
            const auto for_short_sums = choice.adds_in_parts && tiling.longest_sum_in_parts
                                            ? backend::parts(whole.inner, *tiling.longest_sum_in_parts)
                                            : std::uint64_t{1};
            const auto wanted = std::max(backend::parts(tiling.enough_subgroups, blocks), for_short_sums);

            return static_cast<std::uint32_t>(std::max(std::min(wanted, most), std::uint64_t{1}));
        }

        auto fits(const backend::facts& facts, const backend::product_tiling& tiling,
                  const backend::product_size& size, ml::dtype result) -> bool {
            const auto [layers, rows, columns, inner] = in_whole_blocks(size, block_of_a_group(tiling));
            const auto largest = std::max({
                layers.left * rows * inner * ml::bits(tiling.dtype) / 8,
                layers.right * inner * columns * ml::bits(tiling.dtype) / 8,
                layers.result * rows * columns * ml::bits(result) / 8,
            });

            return largest <= facts.largest_buffer;
        }

        auto tiled_candidates(const backend::facts& facts, const backend::product_size& size,
                              std::uint64_t layers, ml::dtype dtype, ml::dtype result)
            -> std::vector<backend::candidate> {
            auto usable =
                facts.rules.products | std::views::filter([&](const backend::product_tiling& tiling) -> bool {
                    return tiling.dtype == dtype && tiling.fewest_lanes <= facts.lanes.max &&
                           backend::multiplies(facts, tiling.side, dtype, tiling.total, result) &&
                           has_enough_blocks(tiling, size, layers) && fits(facts, tiling, size, result);
                }) |
                std::ranges::to<std::vector>();
            const auto columns_of = [](const backend::product_tiling& tiling) -> std::uint32_t {
                return block_of_a_group(tiling).columns;
            };
            const auto results = size.layers.result * size.rows * size.columns;
            const auto first = results < enough_results_for_wide_blocks
                                   ? std::ranges::min_element(usable, {}, columns_of)
                                   : std::ranges::find_if(
                                         usable,
                                         [&](const backend::product_tiling& tiling) -> bool {
                                             return size.columns % columns_of(tiling) == 0;
                                         });
            if (first != usable.end()) {
                std::ranges::rotate(usable.begin(), first, std::next(first));
            }

            auto found = std::vector<backend::candidate>{};
            for (const auto& tiling : usable) {
                for (const auto lanes : backend::lanes_of(facts, tiling.lanes, tiling.fewest_lanes)) {
                    auto& added =
                        found.emplace_back(backend::tiled_candidate("matrices", tiling.variant, lanes));
                    added.choice.adds_in_parts =
                        tiling.variant_in_parts.has_value() && facts.prefer == ml::preference::accuracy;
                }
            }

            return found;
        }

        auto dense_in(const backend::tensor& operand) -> backend::dense {
            const auto& strides = operand.storage.strides;
            if (strides.back() == 1) {
                return backend::dense::in_rows;
            }

            return strides[strides.size() - 2] == 1 ? backend::dense::in_columns : backend::dense::in_neither;
        }

        auto layers_of(std::span<const backend::tensor> operands) -> backend::layout {
            const auto without_sides = [](backend::tensor operand) -> backend::tensor {
                operand.extents.resize(operand.extents.size() - 2);
                operand.storage.strides.resize(operand.extents.size());

                return operand;
            };

            return backend::merged(operands | std::views::transform(without_sides) |
                                   std::ranges::to<std::vector>());
        }

        auto multiply(backend::recorder& recorder, const backend::choice& choice,
                      std::span<const backend::tensor> operands, const backend::tensor& result)
            -> backend::recorded {
            const auto size = size_of(operands[0].extents, result.extents);
            const auto is_stacked = size.layers.result > 1;
            const auto layers = is_stacked ? layers_of(operands) : backend::layout{};
            const auto variant = static_cast<matmul::variant>(choice.variant);
            const auto dense_right = dense_in(operands[1]);
            const auto strips = backend::strips_of(recorder.facts(), size, dense_right,
                                                   variant == matmul::variant::float64 ? 8 : 4);
            const auto constants = matmul::specializations{
                .rank = layers.rank(),
                .lanes = strips.lanes,
                .width = strips.lanes * strips.subgroups,
                .pinned = strips.pinned,
                .split = strips.split,
                .packs = strips.packs,
                .block_rows = strips.rows,
                .lane_columns = strips.columns,
                .left_dense = std::to_underlying(dense_in(operands[0])),
                .right_dense = std::to_underlying(dense_right),
                .adds_in_parts = choice.adds_in_parts,
            };

            const auto left = recorder.bind(operands[0]);
            const auto right = recorder.bind(operands[1]);
            const auto across = backend::parts(size.columns, std::uint64_t{strips.columns} * strips.lanes);
            const auto down =
                backend::parts(size.rows, std::uint64_t{strips.rows} * (strips.subgroups / strips.split));
            const auto grid = backend::grid_over(recorder.facts(), size.layers.result * down, across);
            const auto placed = [](const backend::tensor& operand,
                                   const backend::binding& bound) -> matmul::operand {
                const auto& strides = operand.storage.strides;
                return {
                    .offset = bound.offset,
                    .row = static_cast<std::uint32_t>(strides[strides.size() - 2]),
                    .column = static_cast<std::uint32_t>(strides.back()),
                };
            };

            auto sizes = matmul::constants{
                .rows = static_cast<std::uint32_t>(size.rows),
                .inner = static_cast<std::uint32_t>(size.inner),
                .columns = static_cast<std::uint32_t>(size.columns),
                .row = grid.row,
                .across = static_cast<std::uint32_t>(across),
                .left = placed(operands[0], left),
                .right = placed(operands[1], right),
                .blocks = static_cast<std::uint32_t>(down * across),
                .layers = static_cast<std::uint32_t>(size.layers.result),
                .extents = {},
                .left_layers = {},
                .right_layers = {},
            };
            if (is_stacked) {
                sizes.extents = backend::words(layers.extents);
                sizes.left_layers = {.offset = left.offset, .strides = backend::words(layers.strides[0])};
                sizes.right_layers = {.offset = right.offset, .strides = backend::words(layers.strides[1])};
            }

            return recorder.run(
                {
                    .kernel = "matmul",
                    .variant = choice.variant,
                    .constants = constants.values(),
                    .lanes = strips.pinned ? std::optional{strips.lanes} : std::nullopt,
                },
                matmul::arrays{
                    .left = left.range,
                    .right = right.range,
                    .result = recorder.bind(result).range,
                },
                sizes, grid.groups, operands, result);
        }

        auto with_sides(backend::extents extents, std::uint64_t rows, std::uint64_t columns)
            -> backend::extents {
            extents[extents.size() - 2] = rows;
            extents.back() = columns;

            return extents;
        }

        auto without_repeats(backend::tensor operand) -> backend::tensor {
            auto& extents = operand.extents;
            auto& strides = operand.storage.strides;
            const auto front = static_cast<std::ptrdiff_t>(extents.size() - 2);
            if (std::ranges::all_of(backend::strides_of(operand) | std::views::take(front),
                                    [](std::uint32_t stride) -> bool { return stride == 0; })) {
                extents.erase(extents.begin(), extents.begin() + front);
                strides.erase(strides.begin(), strides.begin() + front);
            }

            return operand;
        }

        auto filled_up(backend::recorder& recorder, const backend::tensor& source, std::uint64_t rows,
                       std::uint64_t columns) -> std::expected<backend::tensor, rei::error> {
            const auto& strides = source.storage.strides;
            if (strides[strides.size() - 2] < strides.back()) {
                auto filled = filled_up(recorder, backend::turned(source), columns, rows);
                if (filled) {
                    filled = backend::turned(std::move(*filled));
                }

                return filled;
            }

            auto whole = with_sides(source.extents, rows, columns);
            const auto bound = recorder.bind(source);
            if (source.extents == whole && backend::contiguous(source) && bound.offset == 0 &&
                bound.range.offset % tile_alignment == 0) {
                return source;
            }

            return backend::copied(recorder, source, std::move(whole));
        }

        auto in_blocks(backend::recorder& recorder, std::span<const backend::tensor> operands,
                       const backend::product_size& size)
            -> std::expected<std::array<backend::tensor, 2>, rei::error> {
            auto left = filled_up(recorder, without_repeats(operands[0]), size.rows, size.inner);
            if (!left) {
                return std::unexpected(std::move(left).error());
            }
            auto right = filled_up(recorder, without_repeats(operands[1]), size.inner, size.columns);
            if (!right) {
                return std::unexpected(std::move(right).error());
            }

            return std::array{std::move(*left), std::move(*right)};
        }

        auto multiply_tiles(backend::recorder& recorder, const backend::choice& choice,
                            std::span<const backend::tensor> operands, std::uint64_t layers_that_count,
                            const backend::tensor& result) -> backend::recorded {
            const auto& facts = recorder.facts();
            const auto& tiling = tiling_of(facts, choice);
            const auto block = block_of_a_group(tiling);
            const auto size = in_whole_blocks(size_of(operands[0].extents, result.extents), block);
            const auto& [layers, rows, columns, inner] = size;
            const auto down = rows / block.rows;
            const auto across = columns / block.columns;

            const auto tiled = in_blocks(recorder, operands, size);
            if (!tiled) {
                return std::unexpected(tiled.error());
            }

            const auto& [left, right] = *tiled;
            const auto constants = matrices::specializations{
                .lanes = *choice.lanes,
                .width = *choice.lanes * tiling.subgroups *
                         splits_of(facts, tiling, choice, size, layers_that_count),
                .band = tiling.band,
                .left_by_columns = left.storage.strides.back() != 1,
                .right_by_columns = right.storage.strides.back() != 1,
                .stacked = layers.result > 1,
            };

            const auto extents = with_sides(result.extents, rows, columns);
            const auto whole = result.extents == extents;
            auto product = result;
            if (!whole) {
                recorder.ready(*tiled);
                auto padded = recorder.scratch(result.dtype, extents);
                if (!padded) {
                    return std::unexpected(std::move(padded).error());
                }
                product = std::move(*padded);
            }

            const auto step_of = [](const backend::tensor& operand) -> std::uint32_t {
                const auto& sides = operand.extents;
                return sides.size() == 2 ? 0
                                         : static_cast<std::uint32_t>(sides[sides.size() - 2] * sides.back());
            };
            const auto grid = backend::grid_over(facts, layers.result * down, across);
            const auto recorded = recorder.run(
                {
                    .kernel = "matrices",
                    .variant = choice.adds_in_parts ? tiling.variant_in_parts.value_or(choice.variant)
                                                    : choice.variant,
                    .constants = constants.values(),
                    .lanes = choice.lanes,
                },
                matrices::arrays{
                    .left = recorder.bind(left).range,
                    .right = recorder.bind(right).range,
                    .result = recorder.bind(product).range,
                },
                matrices::constants{
                    .inner = static_cast<std::uint32_t>(inner),
                    .columns = static_cast<std::uint32_t>(columns),
                    .row = grid.row,
                    .across = static_cast<std::uint32_t>(across),
                    .down = static_cast<std::uint32_t>(down),
                    .layers = static_cast<std::uint32_t>(layers.result),
                    .left_step = step_of(left),
                    .right_step = step_of(right),
                    .result_step = static_cast<std::uint32_t>(rows * columns),
                },
                grid.groups, *tiled, product);
            if (!recorded || whole) {
                return recorded;
            }

            return backend::copy(
                recorder, {.dtype = result.dtype, .extents = result.extents, .storage = product.storage},
                result);
        }

        auto widened(backend::recorder& recorder, const backend::tensor& operand, ml::dtype dtype)
            -> std::expected<backend::tensor, rei::error> {
            auto once = operand;
            for (const auto [extent, stride] : std::views::zip(once.extents, once.storage.strides)) {
                extent = stride == 0 ? 1 : extent;
            }

            return backend::converted(recorder, once, dtype)
                .transform([&](backend::tensor held) -> backend::tensor {
                    for (const auto [extent, stride] : std::views::zip(once.extents, held.storage.strides)) {
                        stride = extent == 1 ? 0 : stride;
                    }
                    held.extents = operand.extents;

                    return held;
                });
        }
    } // namespace

    auto candidates(const backend::facts& facts, [[maybe_unused]] const nodes::matmul& node,
                    const ml::array& array) -> std::vector<backend::candidate> {
        const auto operands = ml::detail::operation::of(array).inputs();
        const auto dtype = operands[0].dtype();
        const auto size = size_of(array);

        auto found = tiled_candidates(facts, size, layers_of_a_node, dtype, array.dtype());
        const auto words = backend::check_words(facts, dtype);
        const auto path = dtype == array.dtype() ? backend::arithmetic(facts, dtype)
                                                 : std::expected<ml::path, rei::error>{ml::path::converted};
        if (path && (words || dtype != array.dtype())) {
            const auto taken = *path == ml::path::converted ? *path : ml::path::generic;
            const auto variant = backend::variant_of<matmul::variant>(array.dtype(), taken);
            const auto is_small =
                std::min({size.rows, size.columns, size.inner}) < facts.rules.smallest_tiled_extent ||
                (!found.empty() && !pays_on_tiles(facts, found.front().choice, size));
            found.insert(is_small ? found.begin() : found.end(),
                         {
                             .choice =
                                 {
                                     .kernel = "matmul",
                                     .path = taken,
                                     .variant = std::to_underlying(variant),
                                     .adds_in_parts = facts.prefer == ml::preference::accuracy,
                                 },
                         });
        }

        return found;
    }

    auto describe(const backend::facts& facts, [[maybe_unused]] const nodes::matmul& node,
                  const backend::choice& choice) -> std::string {
        if (choice.path != ml::path::hardware) {
            return "plain";
        }

        const auto& tiling = tiling_of(facts, choice);
        return std::format("{}x{} tiles of {}, {} lanes", tiling.tiles.rows, tiling.tiles.columns,
                           tiling.side, *choice.lanes);
    }

    auto choose_for_stacks(const backend::facts& facts, const backend::product_size& size, bool adds_in_parts)
        -> backend::choice {
        const auto tiled =
            tiled_candidates(facts, size, size.layers.result, ml::dtype::float32, ml::dtype::float32);
        const auto whole = std::ranges::find_if(tiled, [&](const backend::candidate& each) -> bool {
            return in_whole_blocks(size, block_of_a_group(tiling_of(facts, each.choice))) == size;
        });

        auto choice = backend::choice{
            .path = ml::path::generic,
            .variant = std::to_underlying(matmul::variant::float32),
        };
        if (facts.matrix_units != ml::matrix_units::never && whole != tiled.end()) {
            choice = whole->choice;
        }
        choice.adds_in_parts = adds_in_parts;

        return choice;
    }

    auto multiply_stacks(backend::recorder& recorder, std::span<const backend::tensor> operands,
                         bool adds_in_parts, const backend::tensor& result) -> backend::recorded {
        const auto size = size_of(operands[0].extents, result.extents);
        const auto choice = backend::choose_for_stacks(recorder.facts(), size, adds_in_parts);

        return choice.path == ml::path::hardware
                   ? multiply_tiles(recorder, choice, operands, size.layers.result, result)
                   : multiply(recorder, choice, operands, result);
    }

    auto choose(const backend::facts& facts, const nodes::matmul& node, const ml::array& array)
        -> backend::chosen {
        const auto operands = ml::detail::operation::of(array).inputs();
        const auto dtype = operands[0].dtype();
        const auto size = size_of(array);

        if (size.inner > std::numeric_limits<std::uint32_t>::max()) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("a kernel adds {} products at most", std::numeric_limits<std::uint32_t>::max()),
            });
        }

        const auto found = backend::candidates(facts, node, array);
        if (!found.empty()) {
            return backend::pick(facts, array, found);
        }
        if (const auto words = backend::check_words(facts, dtype); !words) {
            return std::unexpected(words.error());
        }

        return std::unexpected(backend::arithmetic(facts, dtype).error());
    }

    auto record(backend::recorder& recorder, [[maybe_unused]] const nodes::matmul& node,
                const backend::choice& choice, std::span<const backend::tensor> inputs,
                const backend::tensor& result) -> backend::recorded {
        if (choice.path == ml::path::hardware) {
            return multiply_tiles(recorder, choice, inputs, layers_of_a_node, result);
        }

        if (std::ranges::all_of(
                inputs, [&](const backend::tensor& input) -> bool { return input.dtype == result.dtype; })) {
            return multiply(recorder, choice, inputs, result);
        }

        auto operands = std::ranges::to<std::vector>(inputs);
        for (auto& operand : operands) {
            if (operand.dtype == result.dtype) {
                continue;
            }

            auto held = widened(recorder, operand, result.dtype);
            if (!held) {
                return std::unexpected(std::move(held).error());
            }
            operand = std::move(*held);
        }

        return multiply(recorder, choice, operands, result);
    }
} // namespace rei::ml::backend
