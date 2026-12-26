#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>

#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels/convolve_tiles.hpp"
#include "rei/ml/backend/gpu/kernels/correlate_tiles.hpp"
#include "rei/ml/backend/gpu/kernels/matrices.hpp"
#include "rei/ml/backend/gpu/rules.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/vk/support.hpp"

namespace rei::ml::backend::vk {
    namespace {
        namespace matrices = kernels::matrices;
        namespace summed_tiles = kernels::correlate_tiles;
        namespace tiled = kernels::convolve_tiles;
        using enum ml::dtype;

        constexpr auto number_of_dtypes = std::to_underlying(ml::dtype::uint64) + 1U;

        struct tile_shape {
            std::uint32_t side;
            std::uint32_t lines;
            std::uint32_t lanes;
        };

        constexpr auto in_64_lanes = tile_shape{.side = 16, .lines = 4, .lanes = 64};
        constexpr auto in_32_lanes = tile_shape{.side = 16, .lines = 1, .lanes = 32};
        constexpr auto in_8_lanes = tile_shape{.side = 8, .lines = 1, .lanes = 8};

        constexpr auto sum_of(ml::dtype dtype) noexcept -> ml::dtype {
            switch (dtype) {
            case int8:
                return int32;
            case uint8:
                return uint32;
            default:
                return float32;
            }
        }

        constexpr auto product_in_64_lanes(matrices::variant variant, ml::dtype dtype) noexcept
            -> backend::product_tiling {
            return {
                .variant = std::to_underlying(variant),
                .dtype = dtype,
                .total = sum_of(dtype),
                .side = 16,
                .tiles = {.rows = 4, .columns = 8, .inner = 4},
                .lanes = 64,
                .fewest_lanes = 64,
            };
        }

        constexpr auto product_in_32_lanes(matrices::variant variant, ml::dtype dtype) noexcept
            -> backend::product_tiling {
            return {
                .variant = std::to_underlying(variant),
                .dtype = dtype,
                .total = sum_of(dtype),
                .side = 16,
                .tiles = {.rows = 4, .columns = 4, .inner = 4},
                .lanes = 32,
            };
        }

        constexpr auto products = std::array{
            product_in_64_lanes(matrices::variant::float16_16, float16),
            product_in_64_lanes(matrices::variant::bfloat16_16, bfloat16),
            product_in_64_lanes(matrices::variant::float8_e4m3_16, float8_e4m3),
            product_in_64_lanes(matrices::variant::float8_e5m2_16, float8_e5m2),
            product_in_64_lanes(matrices::variant::int8_16, int8),
            product_in_64_lanes(matrices::variant::uint8_16, uint8),
            product_in_32_lanes(matrices::variant::float16_16_narrow, float16),
            product_in_32_lanes(matrices::variant::bfloat16_16_narrow, bfloat16),
            product_in_32_lanes(matrices::variant::float8_e4m3_16_narrow, float8_e4m3),
            product_in_32_lanes(matrices::variant::float8_e5m2_16_narrow, float8_e5m2),
            product_in_32_lanes(matrices::variant::int8_16_narrow, int8),
            product_in_32_lanes(matrices::variant::uint8_16_narrow, uint8),
            backend::product_tiling{
                .variant = std::to_underlying(matrices::variant::float16_8),
                .dtype = float16,
                .total = float32,
                .side = 8,
                .tiles = {.rows = 2, .columns = 4, .inner = 2},
                .lanes = 8,
            },
            backend::product_tiling{
                .variant = std::to_underlying(matrices::variant::int8_8),
                .dtype = int8,
                .total = int32,
                .side = 8,
                .tiles = {.rows = 2, .columns = 2, .inner = 1},
                .lanes = 8,
                .subgroups = 2,
                .band = 3,
            },
            backend::product_tiling{
                .variant = std::to_underlying(matrices::variant::uint8_8),
                .dtype = uint8,
                .total = uint32,
                .side = 8,
                .tiles = {.rows = 1, .columns = 2, .inner = 2},
                .lanes = 8,
                .band = 2,
            },
        };

        constexpr auto convolution(const tile_shape& shape, tiled::variant variant, ml::dtype dtype,
                                   ml::dtype result) noexcept -> backend::convolution_tiling {
            return {
                .variant = std::to_underlying(variant),
                .dtype = dtype,
                .sum = sum_of(dtype),
                .result = result,
                .side = shape.side,
                .lines = shape.lines,
                .lanes = shape.lanes,
            };
        }

        constexpr auto convolutions = std::array{
            convolution(in_64_lanes, tiled::variant::float16_16_tall, float16, float16),
            convolution(in_64_lanes, tiled::variant::bfloat16_16_tall, bfloat16, bfloat16),
            convolution(in_64_lanes, tiled::variant::float8_e4m3_16_tall, float8_e4m3, float32),
            convolution(in_64_lanes, tiled::variant::float8_e5m2_16_tall, float8_e5m2, float32),
            convolution(in_64_lanes, tiled::variant::int8_16_tall, int8, int32),
            convolution(in_64_lanes, tiled::variant::uint8_16_tall, uint8, uint32),
            convolution(in_64_lanes, tiled::variant::float16_16_tall_to_float32, float16, float32),
            convolution(in_64_lanes, tiled::variant::bfloat16_16_tall_to_float32, bfloat16, float32),
            convolution(in_64_lanes, tiled::variant::int8_16_tall_to_float32, int8, float32),
            convolution(in_32_lanes, tiled::variant::float16_16, float16, float16),
            convolution(in_32_lanes, tiled::variant::bfloat16_16, bfloat16, bfloat16),
            convolution(in_32_lanes, tiled::variant::float8_e4m3_16, float8_e4m3, float32),
            convolution(in_32_lanes, tiled::variant::float8_e5m2_16, float8_e5m2, float32),
            convolution(in_32_lanes, tiled::variant::int8_16, int8, int32),
            convolution(in_32_lanes, tiled::variant::uint8_16, uint8, uint32),
            convolution(in_32_lanes, tiled::variant::float16_16_to_float32, float16, float32),
            convolution(in_32_lanes, tiled::variant::bfloat16_16_to_float32, bfloat16, float32),
            convolution(in_32_lanes, tiled::variant::int8_16_to_float32, int8, float32),
            convolution(in_8_lanes, tiled::variant::float16_8, float16, float16),
            convolution(in_8_lanes, tiled::variant::int8_8, int8, int32),
            convolution(in_8_lanes, tiled::variant::uint8_8, uint8, uint32),
            convolution(in_8_lanes, tiled::variant::float16_8_to_float32, float16, float32),
            convolution(in_8_lanes, tiled::variant::int8_8_to_float32, int8, float32),
        };

        constexpr auto slope(const tile_shape& shape, summed_tiles::variant variant, ml::dtype dtype) noexcept
            -> backend::slope_tiling {
            return {
                .variant = std::to_underlying(variant),
                .dtype = dtype,
                .sum = sum_of(dtype),
                .side = shape.side,
                .lanes = shape.lanes,
            };
        }

        constexpr auto slopes = std::array{
            slope(in_64_lanes, summed_tiles::variant::float16_16, float16),
            slope(in_64_lanes, summed_tiles::variant::bfloat16_16, bfloat16),
            slope(in_64_lanes, summed_tiles::variant::float8_e4m3_16, float8_e4m3),
            slope(in_64_lanes, summed_tiles::variant::float8_e5m2_16, float8_e5m2),
            slope(in_64_lanes, summed_tiles::variant::int8_16, int8),
            slope(in_8_lanes, summed_tiles::variant::float16_8, float16),
            slope(in_8_lanes, summed_tiles::variant::int8_8, int8),
        };

        auto dtype_of(gpu::vk::component_type component) -> std::optional<ml::dtype> {
            for (auto i = 0U; i < number_of_dtypes; i++) {
                const auto dtype = static_cast<ml::dtype>(i);
                if (ml::vk::component(dtype) == component) {
                    return dtype;
                }
            }

            return std::nullopt;
        }
    } // namespace

    auto facts_of(std::span<const gpu::vk::feature> features,
                  std::span<const gpu::vk::cooperative_matrix_properties> matrices) -> backend::facts {
        const auto has = [&](gpu::vk::feature feature) -> bool {
            return std::ranges::contains(features, feature);
        };
        const auto offers = [&](std::optional<std::span<const gpu::vk::feature>> needed) -> bool {
            return needed && std::ranges::all_of(*needed, has);
        };

        const auto reaches_the_device = has(gpu::vk::feature::vulkan_memory_model_device_scope);
        const auto adds_together = reaches_the_device || !has(gpu::vk::feature::vulkan_memory_model);
        auto facts = backend::facts{
            .adds_int64 = adds_together && has(gpu::vk::feature::shader_int64) &&
                          has(gpu::vk::feature::shader_buffer_int64_atomics),
            .adds_float32 = adds_together && has(gpu::vk::feature::shader_buffer_float32_atomic_add_ext),
            .rules = {.products = products},
        };
        if (reaches_the_device) {
            facts.rules.convolutions = convolutions;
            facts.rules.slopes = slopes;
        }

        for (auto i = 0U; i < number_of_dtypes; i++) {
            const auto dtype = static_cast<ml::dtype>(i);
            if (offers(ml::vk::features(dtype, ml::vk::level::storage))) {
                facts.stored.add(dtype);
            }
            if (offers(ml::vk::features(dtype, ml::vk::level::arithmetic))) {
                facts.computed.add(dtype);
            }
            if (offers(ml::vk::matrix_features(dtype))) {
                facts.multiplied.add(dtype);
            }
        }
        for (const auto& entry : matrices) {
            const auto left = dtype_of(entry.left);
            const auto right = dtype_of(entry.right);
            const auto addend = dtype_of(entry.addend);
            const auto result = dtype_of(entry.result);
            if (entry.scope == gpu::vk::scope::subgroup && !entry.saturating && left && right && addend &&
                result) {
                facts.matrices.push_back({
                    .rows = entry.rows,
                    .columns = entry.columns,
                    .inner = entry.inner,
                    .left = *left,
                    .right = *right,
                    .addend = *addend,
                    .result = *result,
                });
            }
        }

        return facts;
    }
} // namespace rei::ml::backend::vk
