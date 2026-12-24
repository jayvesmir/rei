#include <algorithm>
#include <array>
#include <bit>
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
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/pipeline.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/vk/detail/choices.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/matrices.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/detail/scaling.hpp"
#include "rei/ml/vk/kernels/copy.hpp"
#include "rei/ml/vk/kernels/matmul.hpp"
#include "rei/ml/vk/kernels/matrices.hpp"

namespace rei::ml::vk::detail {
    namespace {
        namespace matmul = kernels::matmul;
        namespace matrices = kernels::matrices;

        constexpr auto lanes_id = 0U;
        constexpr auto width_id = 1U;
        constexpr auto band_id = 2U;
        constexpr auto left_by_columns_id = 3U;
        constexpr auto right_by_columns_id = 4U;
        constexpr auto stacked_id = 5U;

        constexpr auto wanted_lanes = 64U;
        constexpr auto fewest_lanes_of_a_strip = 4U;
        constexpr auto most_strips_of_a_group = std::uint64_t{8};
        constexpr auto rows_of_a_strip = std::uint64_t{8};
        constexpr auto widths_of_a_lane = std::array<std::uint64_t, 3>{4, 2, 1};
        constexpr auto turns_of_a_line = std::uint64_t{32};
        constexpr auto few_strips = std::uint64_t{96};
        constexpr auto enough_results = std::uint64_t{1} << 20U;
        constexpr auto enough_results_for_wide_lanes = enough_results / 12;
        constexpr auto enough_results_for_wide_blocks = std::uint64_t{1} << 21U;
        constexpr auto smallest_tiled_extent = std::uint64_t{32};
        constexpr auto tile_alignment = std::uint64_t{16};

        struct tiling {
            matrices::variant variant;
            ml::dtype dtype;
            ml::dtype total;
            detail::block tile;
            detail::block tiles;
            std::uint32_t lanes;
            std::uint32_t fewest_lanes{1};
            std::uint32_t subgroups{1};
            std::uint32_t band{1};
        };

        constexpr auto tile_of_16 = block{.rows = 16, .columns = 16, .inner = 16};
        constexpr auto tile_of_8 = block{.rows = 8, .columns = 8, .inner = 8};
        constexpr auto four_by_eight = block{.rows = 4, .columns = 8, .inner = 4};
        constexpr auto four_by_four = block{.rows = 4, .columns = 4, .inner = 4};

        constexpr auto tilings = std::array{
            tiling{
                .variant = matrices::variant::float16_16,
                .dtype = ml::dtype::float16,
                .total = ml::dtype::float32,
                .tile = tile_of_16,
                .tiles = four_by_eight,
                .lanes = 64,
                .fewest_lanes = 64,
            },
            tiling{
                .variant = matrices::variant::bfloat16_16,
                .dtype = ml::dtype::bfloat16,
                .total = ml::dtype::float32,
                .tile = tile_of_16,
                .tiles = four_by_eight,
                .lanes = 64,
                .fewest_lanes = 64,
            },
            tiling{
                .variant = matrices::variant::float8_e4m3_16,
                .dtype = ml::dtype::float8_e4m3,
                .total = ml::dtype::float32,
                .tile = tile_of_16,
                .tiles = four_by_eight,
                .lanes = 64,
                .fewest_lanes = 64,
            },
            tiling{
                .variant = matrices::variant::float8_e5m2_16,
                .dtype = ml::dtype::float8_e5m2,
                .total = ml::dtype::float32,
                .tile = tile_of_16,
                .tiles = four_by_eight,
                .lanes = 64,
                .fewest_lanes = 64,
            },
            tiling{
                .variant = matrices::variant::int8_16,
                .dtype = ml::dtype::int8,
                .total = ml::dtype::int32,
                .tile = tile_of_16,
                .tiles = four_by_eight,
                .lanes = 64,
                .fewest_lanes = 64,
            },
            tiling{
                .variant = matrices::variant::uint8_16,
                .dtype = ml::dtype::uint8,
                .total = ml::dtype::uint32,
                .tile = tile_of_16,
                .tiles = four_by_eight,
                .lanes = 64,
                .fewest_lanes = 64,
            },
            tiling{
                .variant = matrices::variant::float16_16_narrow,
                .dtype = ml::dtype::float16,
                .total = ml::dtype::float32,
                .tile = tile_of_16,
                .tiles = four_by_four,
                .lanes = 32,
            },
            tiling{
                .variant = matrices::variant::bfloat16_16_narrow,
                .dtype = ml::dtype::bfloat16,
                .total = ml::dtype::float32,
                .tile = tile_of_16,
                .tiles = four_by_four,
                .lanes = 32,
            },
            tiling{
                .variant = matrices::variant::float8_e4m3_16_narrow,
                .dtype = ml::dtype::float8_e4m3,
                .total = ml::dtype::float32,
                .tile = tile_of_16,
                .tiles = four_by_four,
                .lanes = 32,
            },
            tiling{
                .variant = matrices::variant::float8_e5m2_16_narrow,
                .dtype = ml::dtype::float8_e5m2,
                .total = ml::dtype::float32,
                .tile = tile_of_16,
                .tiles = four_by_four,
                .lanes = 32,
            },
            tiling{
                .variant = matrices::variant::int8_16_narrow,
                .dtype = ml::dtype::int8,
                .total = ml::dtype::int32,
                .tile = tile_of_16,
                .tiles = four_by_four,
                .lanes = 32,
            },
            tiling{
                .variant = matrices::variant::uint8_16_narrow,
                .dtype = ml::dtype::uint8,
                .total = ml::dtype::uint32,
                .tile = tile_of_16,
                .tiles = four_by_four,
                .lanes = 32,
            },
            tiling{
                .variant = matrices::variant::float16_8,
                .dtype = ml::dtype::float16,
                .total = ml::dtype::float32,
                .tile = tile_of_8,
                .tiles = {.rows = 2, .columns = 4, .inner = 2},
                .lanes = 8,
            },
            tiling{
                .variant = matrices::variant::int8_8,
                .dtype = ml::dtype::int8,
                .total = ml::dtype::int32,
                .tile = tile_of_8,
                .tiles = {.rows = 2, .columns = 2, .inner = 1},
                .lanes = 8,
                .subgroups = 2,
                .band = 3,
            },
            tiling{
                .variant = matrices::variant::uint8_8,
                .dtype = ml::dtype::uint8,
                .total = ml::dtype::uint32,
                .tile = tile_of_8,
                .tiles = {.rows = 1, .columns = 2, .inner = 2},
                .lanes = 8,
                .band = 2,
            },
        };

        auto size_of(std::span<const std::uint64_t> left, std::span<const std::uint64_t> result) noexcept
            -> detail::product_size {
            const auto stack = result.first(result.size() - 2);
            const auto layers = detail::elements(stack);
            return {
                .layers = {.left = layers, .right = layers, .result = layers},
                .rows = result[stack.size()],
                .columns = result.back(),
                .inner = left.back(),
            };
        }

        auto size_of(const ml::array& product) -> detail::product_size {
            const auto operands = ml::detail::operation::of(product).inputs();
            auto size = size_of(operands[0].shape().extents(), product.shape().extents());
            size.layers.left = is_one_matrix(operands[0]) ? 1 : size.layers.left;
            size.layers.right = is_one_matrix(operands[1]) ? 1 : size.layers.right;

            return size;
        }

        auto block_of_a_group(const detail::tiling& tiling, std::uint32_t subgroups) noexcept
            -> detail::block {
            return {
                .rows = tiling.tile.rows * tiling.tiles.rows,
                .columns = tiling.tile.columns * tiling.tiles.columns * subgroups,
                .inner = tiling.tile.inner * tiling.tiles.inner,
            };
        }

        auto in_whole_blocks(const detail::product_size& size, const detail::block& block) noexcept
            -> detail::product_size {
            return {
                .layers = size.layers,
                .rows = parts(size.rows, block.rows) * block.rows,
                .columns = parts(size.columns, block.columns) * block.columns,
                .inner = parts(size.inner, block.inner) * block.inner,
            };
        }

        auto fits(const detail::facts& facts, const detail::tiling& tiling, const detail::product_size& size,
                  ml::dtype result) -> bool {
            const auto [layers, rows, columns, inner] =
                in_whole_blocks(size, block_of_a_group(tiling, tiling.subgroups));
            const auto largest = std::max({
                layers.left * rows * inner * ml::bits(tiling.dtype) / 8,
                layers.right * inner * columns * ml::bits(tiling.dtype) / 8,
                layers.result * rows * columns * ml::bits(result) / 8,
            });

            return largest <= facts.largest_buffer;
        }

        auto tiled_candidates(const detail::facts& facts, const detail::product_size& size, ml::dtype dtype,
                              ml::dtype result) -> std::vector<detail::candidate> {
            auto usable = tilings | std::views::filter([&](const detail::tiling& tiling) -> bool {
                              return tiling.dtype == dtype && tiling.fewest_lanes <= facts.subgroups.max &&
                                     detail::multiplies(facts, tiling.tile, dtype, tiling.total, result) &&
                                     fits(facts, tiling, size, result);
                          }) |
                          std::ranges::to<std::vector>();
            const auto columns_of = [](const detail::tiling& tiling) -> std::uint32_t {
                return block_of_a_group(tiling, tiling.subgroups).columns;
            };
            const auto results = size.layers.result * size.rows * size.columns;
            const auto first = results < enough_results_for_wide_blocks
                                   ? std::ranges::min_element(usable, {}, columns_of)
                                   : std::ranges::find_if(
                                         usable,
                                         [&](const detail::tiling& tiling) -> bool {
                                             return size.columns % columns_of(tiling) == 0;
                                         });
            if (first != usable.end()) {
                std::ranges::rotate(usable.begin(), first, std::next(first));
            }

            auto found = std::vector<detail::candidate>{};
            for (const auto& tiling : usable) {
                for (const auto lanes : detail::lanes_of(facts, tiling.lanes, tiling.fewest_lanes)) {
                    found.push_back({
                        .kernel = "matrices",
                        .choice =
                            {
                                .path = ml::path::hardware,
                                .variant = std::to_underlying(tiling.variant),
                                .constants =
                                    {
                                        {lanes_id, lanes},
                                        {width_id, lanes * tiling.subgroups},
                                        {band_id, tiling.band},
                                    },
                            },
                    });
                }
            }

            return found;
        }

        auto dense_in(const detail::tensor& operand) -> detail::dense {
            const auto& strides = operand.storage.strides;
            if (strides.back() == 1) {
                return dense::in_rows;
            }

            return strides[strides.size() - 2] == 1 ? dense::in_columns : dense::in_neither;
        }

        auto multiply(detail::recorder& recorder, const detail::choice& choice,
                      std::span<const detail::tensor> operands, const detail::tensor& result)
            -> detail::recorded {
            const auto size = size_of(operands[0].extents, result.extents);
            const auto is_stacked = size.layers.result > 1;
            const auto stacks =
                operands | std::views::transform([](detail::tensor operand) -> detail::tensor {
                    operand.extents.resize(operand.extents.size() - 2);
                    operand.storage.strides.resize(operand.extents.size());

                    return operand;
                });
            const auto layers =
                is_stacked ? detail::merged(std::ranges::to<std::vector>(stacks)) : detail::layout{};
            const auto variant = static_cast<matmul::variant>(choice.variant);
            const auto dense_right = dense_in(operands[1]);
            const auto strips = detail::strips_of(recorder.facts(), size, dense_right,
                                                  variant == matmul::variant::float64 ? 8 : 4);
            const auto constants = matmul::specializations{
                .rank = static_cast<std::uint32_t>(layers.extents.size()),
                .lanes = strips.lanes,
                .width = strips.lanes * strips.subgroups,
                .pinned = strips.pinned,
                .split = strips.split,
                .packs = strips.packs,
                .block_rows = strips.rows,
                .lane_columns = strips.columns,
                .left_dense = std::to_underlying(dense_in(operands[0])),
                .right_dense = std::to_underlying(dense_right),
                .adds_in_parts = choice.scheme == detail::scheme::winograd ||
                                 recorder.facts().prefer == vk::preference::accuracy,
            };
            const auto pipeline = detail::pipeline_of<matmul::set_0, matmul::constants>(
                recorder, "matmul", variant, constants.values(),
                strips.pinned ? std::optional{strips.lanes} : std::nullopt);
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto left = recorder.bind(operands[0]);
            const auto right = recorder.bind(operands[1]);
            const auto across = parts(size.columns, std::uint64_t{strips.columns} * strips.lanes);
            const auto down =
                parts(size.rows, std::uint64_t{strips.rows} * (strips.subgroups / strips.split));
            const auto grid = grid_over(recorder.device(), size.layers.result * down, across);
            const auto placed = [](const detail::tensor& operand,
                                   const detail::binding& bound) -> matmul::operand {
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
                sizes.extents = detail::words(layers.extents);
                sizes.left_layers = {.offset = left.offset, .strides = detail::words(layers.strides[0])};
                sizes.right_layers = {.offset = right.offset, .strides = detail::words(layers.strides[1])};
            }

            auto& pass = recorder.pass(operands, result);
            pass.bind(*pipeline);
            pass.push_descriptors(matmul::set_0{
                .left = left.range,
                .right = right.range,
                .result = recorder.bind(result).range,
            });
            pass.push_constants(sizes);
            pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

            return {};
        }

        auto with_sides(detail::extents extents, std::uint64_t rows, std::uint64_t columns)
            -> detail::extents {
            extents[extents.size() - 2] = rows;
            extents.back() = columns;

            return extents;
        }

        auto turned(detail::tensor tensor) -> detail::tensor {
            const auto rows = tensor.extents.size() - 2;
            std::swap(tensor.extents[rows], tensor.extents[rows + 1]);
            std::swap(tensor.storage.strides[rows], tensor.storage.strides[rows + 1]);

            return tensor;
        }

        auto without_repeats(detail::tensor operand) -> detail::tensor {
            auto& extents = operand.extents;
            auto& strides = operand.storage.strides;
            const auto front = static_cast<std::ptrdiff_t>(extents.size() - 2);
            const auto steps = detail::steps_of(operand);
            if (std::ranges::all_of(steps | std::views::take(front),
                                    [](std::uint32_t step) -> bool { return step == 0; })) {
                extents.erase(extents.begin(), extents.begin() + front);
                strides.erase(strides.begin(), strides.begin() + front);
            }

            return operand;
        }

        auto filled_up(detail::recorder& recorder, const detail::tensor& source, std::uint64_t rows,
                       std::uint64_t columns) -> std::expected<detail::tensor, rei::error> {
            const auto& strides = source.storage.strides;
            if (strides[strides.size() - 2] < strides.back()) {
                auto filled = filled_up(recorder, turned(source), columns, rows);
                if (filled) {
                    filled = turned(std::move(*filled));
                }

                return filled;
            }

            auto whole = with_sides(source.extents, rows, columns);
            const auto layout = detail::merged({&source, 1});
            const auto bound = recorder.bind(source);
            if (source.extents == whole && layout.extents.size() == 1 && layout.strides[0][0] == 1 &&
                bound.offset == 0 && bound.range.offset % tile_alignment == 0) {
                return source;
            }

            auto padded = recorder.scratch(source.dtype, std::move(whole));
            if (padded) {
                if (auto copied = detail::copy(recorder, source, *padded); !copied) {
                    return std::unexpected(std::move(copied).error());
                }
            }

            return padded;
        }

        auto multiply_tiles(detail::recorder& recorder, const detail::choice& choice,
                            std::span<const detail::tensor> operands, const detail::tensor& result)
            -> detail::recorded {
            const auto variant = static_cast<matrices::variant>(choice.variant);
            const auto& tiling = *std::ranges::find(tilings, variant, &tiling::variant);
            const auto lanes = choice.constants[lanes_id].bits;
            const auto subgroups = choice.constants[width_id].bits / lanes;
            const auto block = block_of_a_group(tiling, subgroups);
            const auto [layers, rows, columns, inner] =
                in_whole_blocks(size_of(operands[0].extents, result.extents), block);
            const auto down = rows / block.rows;
            const auto across = columns / block.columns;

            auto left = filled_up(recorder, without_repeats(operands[0]), rows, inner);
            if (!left) {
                return std::unexpected(std::move(left).error());
            }
            auto right = filled_up(recorder, without_repeats(operands[1]), inner, columns);
            if (!right) {
                return std::unexpected(std::move(right).error());
            }

            const auto tiled = std::array{std::move(*left), std::move(*right)};
            auto constants = choice.constants;
            constants.emplace_back(left_by_columns_id, tiled[0].storage.strides.back() != 1);
            constants.emplace_back(right_by_columns_id, tiled[1].storage.strides.back() != 1);
            if (layers.result > 1) {
                constants.emplace_back(stacked_id, true);
            }

            const auto pipeline = detail::pipeline_of<matrices::set_0, matrices::constants>(
                recorder, "matrices", variant, constants, lanes);
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto extents = with_sides(result.extents, rows, columns);
            const auto whole = result.extents == extents;
            auto product = result;
            if (!whole) {
                recorder.ready(tiled);
                auto padded = recorder.scratch(result.dtype, extents);
                if (!padded) {
                    return std::unexpected(std::move(padded).error());
                }
                product = std::move(*padded);
            }

            const auto step_of = [](const detail::tensor& operand) -> std::uint32_t {
                const auto& sides = operand.extents;
                return sides.size() == 2 ? 0
                                         : static_cast<std::uint32_t>(sides[sides.size() - 2] * sides.back());
            };
            const auto grid = grid_over(recorder.device(), layers.result * down, across);
            auto& pass = recorder.pass(tiled, product);
            pass.bind(*pipeline);
            pass.push_descriptors(matrices::set_0{
                .left = recorder.bind(tiled[0]).range,
                .right = recorder.bind(tiled[1]).range,
                .result = recorder.bind(product).range,
            });
            pass.push_constants(matrices::constants{
                .inner = static_cast<std::uint32_t>(inner),
                .columns = static_cast<std::uint32_t>(columns),
                .row = grid.row,
                .across = static_cast<std::uint32_t>(across),
                .down = static_cast<std::uint32_t>(down),
                .layers = static_cast<std::uint32_t>(layers.result),
                .left_step = step_of(tiled[0]),
                .right_step = step_of(tiled[1]),
                .result_step = static_cast<std::uint32_t>(rows * columns),
            });
            pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

            if (whole) {
                return {};
            }

            return detail::copy(
                recorder, {.dtype = result.dtype, .extents = result.extents, .storage = product.storage},
                result);
        }
    } // namespace

    auto is_one_matrix(const ml::array& stack) -> bool {
        if (stack.evaluated()) {
            return false;
        }

        const auto& source = ml::detail::operation::of(stack);
        const auto front = stack.shape().extents().size() - 2;
        if (const auto* const turned = std::get_if<nodes::transpose>(&source.node())) {
            return std::ranges::all_of(turned->order | std::views::take(front),
                                       [&](std::uint32_t axis) -> bool { return axis < front; }) &&
                   is_one_matrix(source.inputs()[0]);
        }
        if (!std::holds_alternative<nodes::broadcast>(source.node())) {
            return false;
        }

        const auto given = source.inputs()[0].shape().extents();
        return given.size() <= 2 || detail::elements(given.first(given.size() - 2)) == 1;
    }

    auto strips_of(const detail::facts& facts, const detail::product_size& size, detail::dense right,
                   std::uint64_t bytes_of_a_sum) -> detail::strips {
        const auto& offered = facts.subgroups;
        const auto pinned =
            (offered.selectable || offered.min == offered.max) && offered.max >= fewest_lanes_of_a_strip;
        const auto lanes = pinned ? std::clamp(wanted_lanes, offered.min, offered.max) : wanted_lanes;
        const auto subgroups_that_fit = facts.threads_of_a_group / lanes;
        const auto subgroups_that_run =
            pinned ? std::min(subgroups_that_fit, facts.subgroups_of_a_group) : subgroups_that_fit;
        const auto most_subgroups = std::uint64_t{subgroups_that_run};
        const auto bytes_of_a_column = lanes * bytes_of_a_sum;
        const auto most_columns = facts.shared_memory / (turns_of_a_line * bytes_of_a_column);

        const auto results = size.rows * size.columns;
        const auto all_results = size.layers.result * results;
        const auto narrow_blocks = parts(size.columns, lanes);
        const auto is_short_of_strips = parts(size.rows, rows_of_a_strip) * narrow_blocks <= few_strips ||
                                        results < size.inner * wanted_lanes;
        const auto most_parts = is_short_of_strips ? 8U : 4U;
        const auto wanted_parts = std::uint64_t{results < enough_results ? most_parts : 1U};
        const auto lines = std::bit_ceil(parts(size.inner, turns_of_a_line));
        const auto split = std::bit_floor(
            std::max(std::min({wanted_parts, lines, most_subgroups, most_columns}), std::uint64_t{1}));

        const auto widest = *std::ranges::find_if(widths_of_a_lane, [&](std::uint64_t width) -> bool {
            const auto blocks = width * parts(size.columns, width * lanes);
            return 4 * blocks <= 5 * narrow_blocks;
        });
        const auto is_large =
            split == 1 && size.columns >= widths_of_a_lane.front() * lanes && all_results >= enough_results;
        const auto packs = (is_large || right == dense::in_columns) && most_columns > 0;
        const auto is_wide = is_large || (!packs && all_results >= enough_results_for_wide_lanes);
        const auto rows = std::bit_floor(std::min(size.rows, rows_of_a_strip));
        const auto columns =
            std::bit_floor(is_wide ? std::min(widest, packs ? most_columns : widest) : std::uint64_t{1});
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

    auto candidates(const detail::facts& facts, [[maybe_unused]] const nodes::matmul& node,
                    const ml::array& array) -> std::vector<detail::candidate> {
        const auto operands = ml::detail::operation::of(array).inputs();
        const auto dtype = operands[0].dtype();
        const auto size = size_of(array);

        auto found = tiled_candidates(facts, size, dtype, array.dtype());
        const auto words = detail::word_variant_of<kernels::copy::variant>(facts, dtype);
        const auto path = dtype == array.dtype() ? detail::arithmetic(facts, dtype)
                                                 : std::expected<ml::path, rei::error>{ml::path::converted};
        if (path && (words || dtype != array.dtype())) {
            const auto taken = *path == ml::path::converted ? *path : ml::path::generic;
            const auto variant = detail::plain_variant<matmul::variant>(array.dtype(), taken);
            const auto is_small = std::min({size.rows, size.columns, size.inner}) < smallest_tiled_extent;
            found.insert(is_small ? found.begin() : found.end(),
                         {
                             .kernel = "matmul",
                             .choice = {.path = taken, .variant = std::to_underlying(variant)},
                         });
        }

        return found;
    }

    auto describe([[maybe_unused]] const nodes::matmul& node, const detail::choice& choice) -> std::string {
        if (choice.path != ml::path::hardware) {
            return "plain";
        }

        const auto variant = static_cast<matrices::variant>(choice.variant);
        const auto& tiling = *std::ranges::find(tilings, variant, &tiling::variant);
        return std::format("{}x{} tiles of {}, {} lanes", tiling.tiles.rows, tiling.tiles.columns,
                           tiling.tile.rows, choice.constants[lanes_id].bits);
    }

    auto choose(const detail::facts& facts, const nodes::matmul& node, const ml::array& array)
        -> detail::chosen {
        const auto operands = ml::detail::operation::of(array).inputs();
        const auto dtype = operands[0].dtype();
        const auto size = size_of(array);

        if (size.inner > std::numeric_limits<std::uint32_t>::max()) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("a kernel adds {} products at most", std::numeric_limits<std::uint32_t>::max()),
            });
        }

        const auto found = detail::candidates(facts, node, array);
        if (!found.empty()) {
            return detail::pick(facts, array, found);
        }
        if (const auto words = detail::word_variant_of<kernels::copy::variant>(facts, dtype); !words) {
            return std::unexpected(words.error());
        }

        return std::unexpected(detail::arithmetic(facts, dtype).error());
    }

    auto record(detail::recorder& recorder, [[maybe_unused]] const nodes::matmul& node,
                const detail::choice& choice, std::span<const detail::tensor> inputs,
                const detail::tensor& result) -> detail::recorded {
        if (choice.path == ml::path::hardware) {
            return multiply_tiles(recorder, choice, inputs, result);
        }

        if (std::ranges::all_of(
                inputs, [&](const detail::tensor& input) -> bool { return input.dtype == result.dtype; })) {
            return multiply(recorder, choice, inputs, result);
        }

        auto operands = std::ranges::to<std::vector>(inputs);
        for (auto& operand : operands) {
            if (operand.dtype == result.dtype) {
                continue;
            }

            auto once = operand;
            for (const auto [extent, stride] : std::views::zip(once.extents, once.storage.strides)) {
                extent = stride == 0 ? 1 : extent;
            }
            auto widened = detail::converted(recorder, once, result.dtype);
            if (!widened) {
                return std::unexpected(std::move(widened).error());
            }
            for (const auto [extent, stride] : std::views::zip(once.extents, widened->storage.strides)) {
                stride = extent == 1 ? 0 : stride;
            }
            operand.dtype = result.dtype;
            operand.storage = std::move(widened->storage);
        }

        return multiply(recorder, choice, operands, result);
    }
} // namespace rei::ml::vk::detail
