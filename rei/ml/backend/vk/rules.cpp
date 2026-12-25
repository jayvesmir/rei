#include <algorithm>
#include <array>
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

        constexpr auto number_of_dtypes = std::to_underlying(ml::dtype::uint64) + 1U;

        constexpr auto product_in_64_lanes(matrices::variant variant, ml::dtype dtype,
                                           ml::dtype total) noexcept -> backend::product_tiling {
            return {
                .variant = std::to_underlying(variant),
                .dtype = dtype,
                .total = total,
                .side = 16,
                .tiles = {.rows = 4, .columns = 8, .inner = 4},
                .lanes = 64,
                .fewest_lanes = 64,
            };
        }

        constexpr auto product_in_32_lanes(matrices::variant variant, ml::dtype dtype,
                                           ml::dtype total) noexcept -> backend::product_tiling {
            return {
                .variant = std::to_underlying(variant),
                .dtype = dtype,
                .total = total,
                .side = 16,
                .tiles = {.rows = 4, .columns = 4, .inner = 4},
                .lanes = 32,
            };
        }

        constexpr auto products = std::array{
            product_in_64_lanes(matrices::variant::float16_16, ml::dtype::float16, ml::dtype::float32),
            product_in_64_lanes(matrices::variant::bfloat16_16, ml::dtype::bfloat16, ml::dtype::float32),
            product_in_64_lanes(matrices::variant::float8_e4m3_16, ml::dtype::float8_e4m3,
                                ml::dtype::float32),
            product_in_64_lanes(matrices::variant::float8_e5m2_16, ml::dtype::float8_e5m2,
                                ml::dtype::float32),
            product_in_64_lanes(matrices::variant::int8_16, ml::dtype::int8, ml::dtype::int32),
            product_in_64_lanes(matrices::variant::uint8_16, ml::dtype::uint8, ml::dtype::uint32),
            product_in_32_lanes(matrices::variant::float16_16_narrow, ml::dtype::float16, ml::dtype::float32),
            product_in_32_lanes(matrices::variant::bfloat16_16_narrow, ml::dtype::bfloat16,
                                ml::dtype::float32),
            product_in_32_lanes(matrices::variant::float8_e4m3_16_narrow, ml::dtype::float8_e4m3,
                                ml::dtype::float32),
            product_in_32_lanes(matrices::variant::float8_e5m2_16_narrow, ml::dtype::float8_e5m2,
                                ml::dtype::float32),
            product_in_32_lanes(matrices::variant::int8_16_narrow, ml::dtype::int8, ml::dtype::int32),
            product_in_32_lanes(matrices::variant::uint8_16_narrow, ml::dtype::uint8, ml::dtype::uint32),
            backend::product_tiling{
                .variant = std::to_underlying(matrices::variant::float16_8),
                .dtype = ml::dtype::float16,
                .total = ml::dtype::float32,
                .side = 8,
                .tiles = {.rows = 2, .columns = 4, .inner = 2},
                .lanes = 8,
            },
            backend::product_tiling{
                .variant = std::to_underlying(matrices::variant::int8_8),
                .dtype = ml::dtype::int8,
                .total = ml::dtype::int32,
                .side = 8,
                .tiles = {.rows = 2, .columns = 2, .inner = 1},
                .lanes = 8,
                .subgroups = 2,
                .band = 3,
            },
            backend::product_tiling{
                .variant = std::to_underlying(matrices::variant::uint8_8),
                .dtype = ml::dtype::uint8,
                .total = ml::dtype::uint32,
                .side = 8,
                .tiles = {.rows = 1, .columns = 2, .inner = 2},
                .lanes = 8,
                .band = 2,
            },
        };

        constexpr auto in_64_lanes(tiled::variant variant, ml::dtype dtype, ml::dtype sum,
                                   ml::dtype result) noexcept -> backend::convolution_tiling {
            return {
                .variant = std::to_underlying(variant),
                .dtype = dtype,
                .sum = sum,
                .result = result,
                .side = 16,
                .lines = 4,
                .lanes = 64,
            };
        }

        constexpr auto in_32_lanes(tiled::variant variant, ml::dtype dtype, ml::dtype sum,
                                   ml::dtype result) noexcept -> backend::convolution_tiling {
            return {
                .variant = std::to_underlying(variant),
                .dtype = dtype,
                .sum = sum,
                .result = result,
                .side = 16,
                .lines = 1,
                .lanes = 32,
            };
        }

        constexpr auto in_8_lanes(tiled::variant variant, ml::dtype dtype, ml::dtype sum,
                                  ml::dtype result) noexcept -> backend::convolution_tiling {
            return {
                .variant = std::to_underlying(variant),
                .dtype = dtype,
                .sum = sum,
                .result = result,
                .side = 8,
                .lines = 1,
                .lanes = 8,
            };
        }

        constexpr auto convolutions = std::array{
            in_64_lanes(tiled::variant::float16_16_tall, ml::dtype::float16, ml::dtype::float32,
                        ml::dtype::float16),
            in_64_lanes(tiled::variant::bfloat16_16_tall, ml::dtype::bfloat16, ml::dtype::float32,
                        ml::dtype::bfloat16),
            in_64_lanes(tiled::variant::float8_e4m3_16_tall, ml::dtype::float8_e4m3, ml::dtype::float32,
                        ml::dtype::float32),
            in_64_lanes(tiled::variant::float8_e5m2_16_tall, ml::dtype::float8_e5m2, ml::dtype::float32,
                        ml::dtype::float32),
            in_64_lanes(tiled::variant::int8_16_tall, ml::dtype::int8, ml::dtype::int32, ml::dtype::int32),
            in_64_lanes(tiled::variant::uint8_16_tall, ml::dtype::uint8, ml::dtype::uint32,
                        ml::dtype::uint32),
            in_64_lanes(tiled::variant::float16_16_tall_to_float32, ml::dtype::float16, ml::dtype::float32,
                        ml::dtype::float32),
            in_64_lanes(tiled::variant::bfloat16_16_tall_to_float32, ml::dtype::bfloat16, ml::dtype::float32,
                        ml::dtype::float32),
            in_64_lanes(tiled::variant::int8_16_tall_to_float32, ml::dtype::int8, ml::dtype::int32,
                        ml::dtype::float32),
            in_32_lanes(tiled::variant::float16_16, ml::dtype::float16, ml::dtype::float32,
                        ml::dtype::float16),
            in_32_lanes(tiled::variant::bfloat16_16, ml::dtype::bfloat16, ml::dtype::float32,
                        ml::dtype::bfloat16),
            in_32_lanes(tiled::variant::float8_e4m3_16, ml::dtype::float8_e4m3, ml::dtype::float32,
                        ml::dtype::float32),
            in_32_lanes(tiled::variant::float8_e5m2_16, ml::dtype::float8_e5m2, ml::dtype::float32,
                        ml::dtype::float32),
            in_32_lanes(tiled::variant::int8_16, ml::dtype::int8, ml::dtype::int32, ml::dtype::int32),
            in_32_lanes(tiled::variant::uint8_16, ml::dtype::uint8, ml::dtype::uint32, ml::dtype::uint32),
            in_32_lanes(tiled::variant::float16_16_to_float32, ml::dtype::float16, ml::dtype::float32,
                        ml::dtype::float32),
            in_32_lanes(tiled::variant::bfloat16_16_to_float32, ml::dtype::bfloat16, ml::dtype::float32,
                        ml::dtype::float32),
            in_32_lanes(tiled::variant::int8_16_to_float32, ml::dtype::int8, ml::dtype::int32,
                        ml::dtype::float32),
            in_8_lanes(tiled::variant::float16_8, ml::dtype::float16, ml::dtype::float32, ml::dtype::float16),
            in_8_lanes(tiled::variant::int8_8, ml::dtype::int8, ml::dtype::int32, ml::dtype::int32),
            in_8_lanes(tiled::variant::uint8_8, ml::dtype::uint8, ml::dtype::uint32, ml::dtype::uint32),
            in_8_lanes(tiled::variant::float16_8_to_float32, ml::dtype::float16, ml::dtype::float32,
                       ml::dtype::float32),
            in_8_lanes(tiled::variant::int8_8_to_float32, ml::dtype::int8, ml::dtype::int32,
                       ml::dtype::float32),
        };

        constexpr auto slope_in_64_lanes(summed_tiles::variant variant, ml::dtype dtype,
                                         ml::dtype sum) noexcept -> backend::slope_tiling {
            return {
                .variant = std::to_underlying(variant),
                .dtype = dtype,
                .sum = sum,
                .side = 16,
                .lanes = 64,
            };
        }

        constexpr auto slope_in_8_lanes(summed_tiles::variant variant, ml::dtype dtype,
                                        ml::dtype sum) noexcept -> backend::slope_tiling {
            return {
                .variant = std::to_underlying(variant),
                .dtype = dtype,
                .sum = sum,
                .side = 8,
                .lanes = 8,
            };
        }

        constexpr auto slopes = std::array{
            slope_in_64_lanes(summed_tiles::variant::float16_16, ml::dtype::float16, ml::dtype::float32),
            slope_in_64_lanes(summed_tiles::variant::bfloat16_16, ml::dtype::bfloat16, ml::dtype::float32),
            slope_in_64_lanes(summed_tiles::variant::float8_e4m3_16, ml::dtype::float8_e4m3,
                              ml::dtype::float32),
            slope_in_64_lanes(summed_tiles::variant::float8_e5m2_16, ml::dtype::float8_e5m2,
                              ml::dtype::float32),
            slope_in_64_lanes(summed_tiles::variant::int8_16, ml::dtype::int8, ml::dtype::int32),
            slope_in_8_lanes(summed_tiles::variant::float16_8, ml::dtype::float16, ml::dtype::float32),
            slope_in_8_lanes(summed_tiles::variant::int8_8, ml::dtype::int8, ml::dtype::int32),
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
