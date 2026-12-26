#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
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
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/kernels/copy.hpp"
#include "rei/ml/vk/kernels/matmul.hpp"
#include "rei/ml/vk/kernels/matrices.hpp"
#include "rei/ml/vk/support.hpp"

namespace rei::ml::vk::detail {
    namespace {
        namespace matmul = kernels::matmul;
        namespace matrices = kernels::matrices;

        constexpr auto lanes_id = 0U;
        constexpr auto width_id = 1U;
        constexpr auto band_id = 2U;
        constexpr auto left_by_columns_id = 3U;
        constexpr auto right_by_columns_id = 4U;

        constexpr auto cells_of_a_thread = std::uint64_t{4};
        constexpr auto smallest_tiled_extent = std::uint64_t{32};
        constexpr auto tile_alignment = std::uint64_t{16};

        struct block {
            std::uint32_t rows;
            std::uint32_t columns;
            std::uint32_t inner;
        };

        struct product_size {
            std::uint64_t rows;
            std::uint64_t columns;
            std::uint64_t inner;
        };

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

        auto parts(std::uint64_t whole, std::uint64_t part) noexcept -> std::uint64_t {
            return (whole + part - 1) / part;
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
                .rows = parts(size.rows, block.rows) * block.rows,
                .columns = parts(size.columns, block.columns) * block.columns,
                .inner = parts(size.inner, block.inner) * block.inner,
            };
        }

        auto fits(const detail::facts& facts, const detail::tiling& tiling, const detail::product_size& size,
                  ml::dtype result) -> bool {
            const auto [rows, columns, inner] =
                in_whole_blocks(size, block_of_a_group(tiling, tiling.subgroups));
            const auto largest = std::max({
                rows * inner * ml::bits(tiling.dtype) / 8,
                inner * columns * ml::bits(tiling.dtype) / 8,
                rows * columns * ml::bits(result) / 8,
            });

            return largest <= facts.largest_buffer;
        }

        auto lists(const detail::facts& facts, const detail::tiling& tiling, ml::dtype result) -> bool {
            const auto element = vk::component(tiling.dtype);
            const auto total = vk::component(tiling.total);
            const auto stored = vk::component(result);

            auto multiplies = false;
            auto stores = false;
            for (const auto& entry : facts.matrices) {
                if (entry.rows != tiling.tile.rows || entry.columns != tiling.tile.columns ||
                    entry.scope != gpu::vk::scope::subgroup) {
                    continue;
                }

                stores = stores || entry.addend == stored || entry.result == stored;
                multiplies = multiplies || (entry.inner == tiling.tile.inner && entry.left == element &&
                                            entry.right == element && entry.addend == total &&
                                            entry.result == total && !entry.saturating);
            }

            return multiplies && stores;
        }

        auto choose_tiling(const detail::facts& facts, const detail::product_size& size, ml::dtype dtype,
                           ml::dtype result) -> std::optional<detail::choice> {
            const auto& subgroups = facts.subgroups;
            const auto needed = vk::matrix_features(dtype);
            const auto supported =
                needed &&
                std::ranges::all_of(*needed,
                                    [&](gpu::vk::feature feature) -> bool {
                                        return std::ranges::contains(facts.features, feature);
                                    }) &&
                detail::word_variant_of<kernels::copy::variant>(facts, dtype) &&
                (subgroups.selectable || subgroups.min == subgroups.max);
            if (!supported) {
                return std::nullopt;
            }

            auto usable = tilings | std::views::filter([&](const detail::tiling& tiling) -> bool {
                              return tiling.dtype == dtype && tiling.fewest_lanes <= subgroups.max &&
                                     lists(facts, tiling, result) && fits(facts, tiling, size, result);
                          });
            const auto whole = std::ranges::find_if(usable, [&](const detail::tiling& tiling) -> bool {
                return size.columns % block_of_a_group(tiling, tiling.subgroups).columns == 0;
            });
            const auto chosen = whole == usable.end() ? usable.begin() : whole;
            if (chosen == usable.end()) {
                return std::nullopt;
            }

            const auto lanes = std::clamp(chosen->lanes, subgroups.min, subgroups.max);
            return detail::choice{
                .path = ml::path::hardware,
                .variant = std::to_underlying(chosen->variant),
                .constants =
                    {
                        {lanes_id, lanes},
                        {width_id, lanes * chosen->subgroups},
                        {band_id, chosen->band},
                    },
            };
        }

        auto plain_variant(ml::dtype dtype, ml::path path) -> matmul::variant {
            switch (dtype) {
            case ml::dtype::float16:
                return matmul::variant::float16;
            case ml::dtype::bfloat16:
                return matmul::variant::bfloat16;
            case ml::dtype::float64:
                return path == ml::path::converted ? matmul::variant::float64_narrowed
                                                   : matmul::variant::float64;
            case ml::dtype::int32:
            case ml::dtype::uint32:
                return matmul::variant::int32;
            default:
                return matmul::variant::float32;
            }
        }

        auto grid_over(const gpu::vk::device& device, std::uint64_t down, std::uint64_t across)
            -> detail::grid {
            const auto& most = device.limits().maxComputeWorkGroupCount;
            if (across > most[0] || down > most[1]) {
                return detail::grid_of(down * across, 1);
            }

            const auto row = static_cast<std::uint32_t>(across);
            return {.row = row, .groups = {row, static_cast<std::uint32_t>(down), 1}};
        }

        auto multiply(detail::recorder& recorder, const detail::choice& choice,
                      std::span<const detail::tensor> operands, const detail::tensor& result)
            -> detail::recorded {
            const auto pipeline = detail::pipeline_of<matmul::set_0, matmul::constants>(
                recorder, "matmul", static_cast<matmul::variant>(choice.variant), choice.constants);
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto left = recorder.bind(operands[0]);
            const auto right = recorder.bind(operands[1]);
            const auto across = parts(result.extents[1], matmul::local_size.width * cells_of_a_thread);
            const auto down = parts(result.extents[0], matmul::local_size.height * cells_of_a_thread);
            const auto grid = grid_over(recorder.device(), down, across);

            auto& pass = recorder.pass(operands, result);
            pass.bind(*pipeline);
            pass.push_descriptors(matmul::set_0{
                .left = left.range,
                .right = right.range,
                .result = recorder.bind(result).range,
            });
            pass.push_constants(matmul::constants{
                .rows = static_cast<std::uint32_t>(result.extents[0]),
                .inner = static_cast<std::uint32_t>(operands[0].extents[1]),
                .columns = static_cast<std::uint32_t>(result.extents[1]),
                .row = grid.row,
                .across = static_cast<std::uint32_t>(across),
                .left =
                    {
                        .offset = left.offset,
                        .row = static_cast<std::uint32_t>(operands[0].storage.strides[0]),
                        .column = static_cast<std::uint32_t>(operands[0].storage.strides[1]),
                    },
                .right =
                    {
                        .offset = right.offset,
                        .row = static_cast<std::uint32_t>(operands[1].storage.strides[0]),
                        .column = static_cast<std::uint32_t>(operands[1].storage.strides[1]),
                    },
            });
            pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

            return {};
        }

        auto turned(detail::tensor tensor) -> detail::tensor {
            std::ranges::reverse(tensor.extents);
            std::ranges::reverse(tensor.storage.strides);

            return tensor;
        }

        auto filled_up(detail::recorder& recorder, const detail::tensor& source, std::uint64_t rows,
                       std::uint64_t columns) -> std::expected<detail::tensor, rei::error> {
            if (source.storage.strides[0] < source.storage.strides[1]) {
                auto filled = filled_up(recorder, turned(source), columns, rows);
                if (filled) {
                    filled = turned(std::move(*filled));
                }

                return filled;
            }

            const auto bound = recorder.bind(source);
            if (source.extents == std::vector{rows, columns} &&
                source.storage.strides == std::vector{columns, std::uint64_t{1}} && bound.offset == 0 &&
                bound.range.offset % tile_alignment == 0) {
                return source;
            }

            auto padded = recorder.scratch(source.dtype, {rows, columns});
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
            const auto [rows, columns, inner] = in_whole_blocks(
                {
                    .rows = result.extents[0],
                    .columns = result.extents[1],
                    .inner = operands[0].extents[1],
                },
                block);
            const auto down = rows / block.rows;
            const auto across = columns / block.columns;

            auto left = filled_up(recorder, operands[0], rows, inner);
            if (!left) {
                return std::unexpected(std::move(left).error());
            }
            auto right = filled_up(recorder, operands[1], inner, columns);
            if (!right) {
                return std::unexpected(std::move(right).error());
            }

            const auto tiled = std::array{std::move(*left), std::move(*right)};
            auto constants = choice.constants;
            constants.emplace_back(left_by_columns_id, tiled[0].storage.strides[0] == 1);
            constants.emplace_back(right_by_columns_id, tiled[1].storage.strides[0] == 1);

            const auto pipeline = detail::pipeline_of<matrices::set_0, matrices::constants>(
                recorder, "matrices", variant, constants, lanes);
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto whole = result.extents == std::vector{rows, columns};
            auto product = result;
            if (!whole) {
                recorder.ready(tiled);
                auto padded = recorder.scratch(result.dtype, {rows, columns});
                if (!padded) {
                    return std::unexpected(std::move(padded).error());
                }
                product = std::move(*padded);
            }

            const auto grid = grid_over(recorder.device(), down, across);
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

    auto choose(const detail::facts& facts, [[maybe_unused]] const nodes::matmul& node,
                const ml::array& array) -> detail::chosen {
        const auto operands = ml::detail::operation::of(array).inputs();
        const auto dtype = operands[0].dtype();
        const auto size = product_size{
            .rows = array.shape().extents()[0],
            .columns = array.shape().extents()[1],
            .inner = operands[0].shape().extents()[1],
        };

        if (size.inner > std::numeric_limits<std::uint32_t>::max()) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("a kernel adds {} products at most", std::numeric_limits<std::uint32_t>::max()),
            });
        }

        if (std::min({size.rows, size.columns, size.inner}) >= smallest_tiled_extent) {
            if (auto tiled = choose_tiling(facts, size, dtype, array.dtype())) {
                return std::move(*tiled);
            }
        }

        const auto chosen = [&](ml::path path) -> detail::choice {
            return {
                .path = path,
                .variant = std::to_underlying(plain_variant(array.dtype(), path)),
            };
        };
        if (dtype != array.dtype()) {
            return chosen(ml::path::converted);
        }
        if (const auto words = detail::word_variant_of<kernels::copy::variant>(facts, dtype); !words) {
            return std::unexpected(words.error());
        }

        return detail::arithmetic(facts, dtype).transform([&](ml::path path) -> detail::choice {
            return chosen(path == ml::path::converted ? path : ml::path::generic);
        });
    }

    auto record(detail::recorder& recorder, [[maybe_unused]] const nodes::matmul& node,
                const detail::choice& choice, std::span<const detail::tensor> inputs,
                const detail::tensor& result) -> detail::recorded {
        if (choice.path == ml::path::hardware) {
            return multiply_tiles(recorder, choice, inputs, result);
        }

        auto operands = std::ranges::to<std::vector>(inputs);
        for (auto& operand : operands) {
            if (operand.dtype == result.dtype) {
                continue;
            }

            auto widened = recorder.scratch(result.dtype, operand.extents);
            if (!widened) {
                return std::unexpected(std::move(widened).error());
            }
            if (auto converted = detail::convert(recorder, operand, *widened); !converted) {
                return converted;
            }
            operand = std::move(*widened);
        }

        return multiply(recorder, choice, operands, result);
    }
} // namespace rei::ml::vk::detail
