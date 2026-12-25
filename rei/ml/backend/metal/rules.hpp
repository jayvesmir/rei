#pragma once

#include <array>
#include <cstdint>
#include <utility>

#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels/convolve_tiles.hpp"
#include "rei/ml/backend/gpu/kernels/matrices.hpp"
#include "rei/ml/backend/gpu/rules.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::metal {
    namespace table {
        namespace matrices = kernels::matrices;
        namespace tiled = kernels::convolve_tiles;
        using ml::detail::nodes::role;

        inline constexpr auto side_of_a_tile = 8U;
        inline constexpr auto lanes_of_a_tile = 32U;
        inline constexpr auto largest_sheet = std::uint64_t{32} << 20U;
        inline constexpr auto longest_sum = std::uint64_t{1024};

        constexpr auto for_many_blocks(matrices::variant variant, ml::dtype dtype) noexcept
            -> backend::product_tiling {
            return {
                .variant = std::to_underlying(variant),
                .dtype = dtype,
                .total = ml::dtype::float32,
                .side = side_of_a_tile,
                .tiles = {.rows = 4, .columns = 4, .inner = 2},
                .lanes = lanes_of_a_tile,
                .fewest_blocks = 128,
            };
        }

        constexpr auto for_few_blocks(matrices::variant variant, ml::dtype dtype) noexcept
            -> backend::product_tiling {
            return {
                .variant = std::to_underlying(variant),
                .dtype = dtype,
                .total = ml::dtype::float32,
                .side = side_of_a_tile,
                .tiles = {.rows = 2, .columns = 4, .inner = 2},
                .lanes = lanes_of_a_tile,
                .most_splits = 8,
                .enough_subgroups = 64,
            };
        }

        constexpr auto in_parts(backend::product_tiling tiling, matrices::variant variant,
                                std::uint32_t most_splits) noexcept -> backend::product_tiling {
            tiling.most_splits = most_splits;
            tiling.longest_sum_in_parts = longest_sum;
            tiling.variant_in_parts = std::to_underlying(variant);

            return tiling;
        }

        inline constexpr auto products = std::array{
            in_parts(for_many_blocks(matrices::variant::float32_8_tall, ml::dtype::float32),
                     matrices::variant::float32_8_tall_in_parts, 4),
            in_parts(for_few_blocks(matrices::variant::float32_8, ml::dtype::float32),
                     matrices::variant::float32_8_in_parts, 8),
            for_many_blocks(matrices::variant::float16_8_tall, ml::dtype::float16),
            for_few_blocks(matrices::variant::float16_8_split, ml::dtype::float16),
            for_many_blocks(matrices::variant::bfloat16_8_tall, ml::dtype::bfloat16),
            for_few_blocks(matrices::variant::bfloat16_8, ml::dtype::bfloat16),
        };

        constexpr auto in_four_lines(tiled::variant variant, ml::dtype dtype, ml::dtype result) noexcept
            -> backend::convolution_tiling {
            return {
                .variant = std::to_underlying(variant),
                .dtype = dtype,
                .sum = ml::dtype::float32,
                .result = result,
                .side = side_of_a_tile,
                .lines = 4,
                .lanes = lanes_of_a_tile,
                .fewest_tiles = 2,
                .most_places_of_a_pixel = 3,
                .largest_box = 8192,
            };
        }

        inline constexpr auto convolutions = std::array{
            in_four_lines(tiled::variant::float32_8_tall, ml::dtype::float32, ml::dtype::float32),
            in_four_lines(tiled::variant::float16_8_tall, ml::dtype::float16, ml::dtype::float16),
            in_four_lines(tiled::variant::bfloat16_8_tall, ml::dtype::bfloat16, ml::dtype::bfloat16),
            in_four_lines(tiled::variant::float16_8_tall_to_float32, ml::dtype::float16, ml::dtype::float32),
            in_four_lines(tiled::variant::bfloat16_8_tall_to_float32, ml::dtype::bfloat16,
                          ml::dtype::float32),
        };

        inline constexpr auto unfoldings = std::array{
            backend::unfolding{
                .target = role::result,
                .fewest_stride = 2,
                .fewest_outputs = 256,
                .most_bytes = largest_sheet,
            },
            backend::unfolding{
                .target = role::first,
                .fewest_stride = 2,
                .fewest_outputs = 256,
                .most_bytes = largest_sheet,
            },
            backend::unfolding{
                .target = role::second,
                .fewest_stride = 1,
                .fewest_outputs = 64,
                .most_bytes = largest_sheet,
            },
        };

        inline constexpr auto winograd_before_tiles = std::array{
            backend::convolution_kind{.target = role::result, .stride = 1},
            backend::convolution_kind{.target = role::first, .stride = 1},
            backend::convolution_kind{.target = role::second, .stride = 1},
        };
    } // namespace table

    inline constexpr auto rules = backend::rules{
        .products = table::products,
        .convolutions = table::convolutions,
        .unfoldings = table::unfoldings,
        .smallest_tiled_extent = 1,
        .cost_of_filling_up = 60,
        .most_channels_of_a_plain_sum = 64,
        .winograd_before_tiles = table::winograd_before_tiles,
    };

    inline auto add_matrices_of(const backend::product_tiling& tiling, backend::facts& facts) -> void {
        facts.multiplied.add(tiling.dtype);
        for (const auto sum : {tiling.total, tiling.dtype}) {
            facts.matrices.push_back({
                .rows = tiling.side,
                .columns = tiling.side,
                .inner = tiling.side,
                .left = tiling.dtype,
                .right = tiling.dtype,
                .addend = sum,
                .result = sum,
            });
        }
    }
} // namespace rei::ml::backend::metal
