#include <array>
#include <cstdint>
#include <future>
#include <limits>
#include <optional>
#include <ranges>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/gpu/metal/device.hpp"
#include "rei/gpu/metal/pipeline.hpp"
#include "rei/gpu/metal/shader.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels/convolve_tiles.hpp"
#include "rei/ml/backend/gpu/kernels/matrices.hpp"
#include "rei/ml/backend/gpu/kernels/take_slope.hpp"
#include "rei/ml/backend/gpu/rules.hpp"
#include "rei/ml/backend/metal/device.hpp"
#include "rei/ml/backend/metal/shaders.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::metal {
    namespace {
        namespace matrices = kernels::matrices;
        namespace tiled = kernels::convolve_tiles;
        using ml::detail::nodes::role;

        constexpr auto widest_alignment = std::uint64_t{16};
        constexpr auto side_of_a_tile = 8U;
        constexpr auto lanes_of_a_tile = 32U;
        constexpr auto largest_sheet = std::uint64_t{32} << 20U;
        constexpr auto longest_sum = std::uint64_t{1024};
        constexpr auto dtypes = backend::dtype_set{
            ml::dtype::boolean, ml::dtype::int8,      ml::dtype::uint8, ml::dtype::int16,
            ml::dtype::uint16,  ml::dtype::float16,   ml::dtype::int32, ml::dtype::uint32,
            ml::dtype::float32, ml::dtype::complex64, ml::dtype::int64, ml::dtype::uint64,
        };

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

        constexpr auto products = std::array{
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

        constexpr auto convolutions = std::array{
            in_four_lines(tiled::variant::float32_8_tall, ml::dtype::float32, ml::dtype::float32),
            in_four_lines(tiled::variant::float16_8_tall, ml::dtype::float16, ml::dtype::float16),
            in_four_lines(tiled::variant::bfloat16_8_tall, ml::dtype::bfloat16, ml::dtype::bfloat16),
            in_four_lines(tiled::variant::float16_8_tall_to_float32, ml::dtype::float16, ml::dtype::float32),
            in_four_lines(tiled::variant::bfloat16_8_tall_to_float32, ml::dtype::bfloat16,
                          ml::dtype::float32),
        };

        constexpr auto unfoldings = std::array{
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

        constexpr auto winograd_before_tiles = std::array{
            backend::convolution_kind{.target = role::result, .stride = 1},
            backend::convolution_kind{.target = role::first, .stride = 1},
            backend::convolution_kind{.target = role::second, .stride = 1},
        };

        auto runs(const gpu::metal::device& device, std::string_view kernel, std::uint32_t variant) -> bool {
            return metal::text_of(kernel, variant)
                .and_then([&](const gpu::metal::shader_text& text) -> auto {
                    return gpu::metal::compute_pipeline::make(device, gpu::metal::specialized(text, {}));
                })
                .has_value();
        }
    } // namespace

    auto facts_of(const gpu::metal::device& device) -> backend::facts {
        const auto& limits = device.limits();
        const auto most_groups = std::numeric_limits<std::uint32_t>::max() / limits.threads_of_a_group;
        auto facts = backend::facts{
            .stored = dtypes,
            .computed = dtypes,
            .lanes = {.min = limits.lanes, .max = limits.lanes},
            .offset_alignment = widest_alignment,
            .shared_memory = limits.shared_memory,
            .threads_of_a_group = limits.threads_of_a_group,
            .subgroups_of_a_group = limits.threads_of_a_group / limits.lanes,
            .most_groups = {most_groups, most_groups, most_groups},
            .rules =
                {
                    .products = products,
                    .convolutions = convolutions,
                    .unfoldings = unfoldings,
                    .smallest_tiled_extent = 1,
                    .cost_of_filling_up = 60,
                    .most_channels_of_a_plain_sum = 64,
                    .winograd_before_tiles = winograd_before_tiles,
                },
        };

        const auto asked = [&](std::string_view kernel, std::uint32_t variant) -> std::future<bool> {
            return std::async(std::launch::async | std::launch::deferred,
                              [&device, kernel, variant] -> bool { return runs(device, kernel, variant); });
        };
        auto sums = asked("take_slope", std::to_underlying(kernels::take_slope::variant::float32));
        auto tiles = products | std::views::transform([&](const backend::product_tiling& tiling) -> auto {
                         return asked("matrices", tiling.variant);
                     }) |
                     std::ranges::to<std::vector>();

        facts.adds_float32 = sums.get();
        for (const auto& [tiling, answer] : std::views::zip(products, tiles)) {
            if (!answer.get() || limits.lanes != tiling.lanes) {
                continue;
            }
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

        return facts;
    }
} // namespace rei::ml::backend::metal
