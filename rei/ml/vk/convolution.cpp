#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/vk/detail/choices.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/matrices.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/detail/scaling.hpp"
#include "rei/ml/vk/kernels/convolve.hpp"
#include "rei/ml/vk/kernels/convolve_tiles.hpp"
#include "rei/ml/vk/kernels/copy.hpp"
#include "rei/ml/vk/kernels/correlate.hpp"
#include "rei/ml/vk/kernels/correlate_tiles.hpp"

namespace rei::ml::vk::detail {
    namespace {
        namespace plain = kernels::convolve;
        namespace tiled = kernels::convolve_tiles;
        namespace summed = kernels::correlate;
        namespace summed_tiles = kernels::correlate_tiles;

        constexpr auto lanes_id = 0U;
        constexpr auto most_subgroups = std::uint64_t{32};
        constexpr auto most_tiles = std::uint64_t{2};
        constexpr auto pixels_of_a_store = 8U;
        constexpr auto fewest_pixels_of_a_tall = std::uint64_t{2048};
        constexpr auto inputs_of_a_step = 4U;
        constexpr auto outputs_of_a_lane = 8U;
        constexpr auto taps_of_a_burst = std::uint64_t{16};
        constexpr auto tiled_taps_of_a_burst = 32U;
        constexpr auto most_channels_of_a_lane = std::uint64_t{8};
        constexpr auto bytes_of_a_sum = std::uint64_t{4};
        constexpr auto fewest_groups = std::uint64_t{1024};
        constexpr auto most_chunks = std::uint64_t{128};
        constexpr auto fewest_subgroups = std::uint64_t{384};
        constexpr auto most_subgroups_of_a_slope = std::uint64_t{2};
        constexpr auto fewest_lines = std::uint64_t{8};
        constexpr auto most_chunks_for_a_full_one = std::uint64_t{4};
        constexpr auto most_outputs_of_a_subgroup = std::uint64_t{4};
        constexpr auto most_tiles_of_a_box = std::uint64_t{16};
        constexpr auto registers_of_sums = std::uint64_t{144};
        constexpr auto longest_axis = std::uint64_t{std::numeric_limits<std::int32_t>::max()};
        constexpr auto longest_tile = std::uint64_t{std::numeric_limits<std::uint32_t>::max()};
        constexpr auto most_products_in_int8 = longest_axis / (127 * 127);

        struct axis {
            std::uint32_t stride;
            std::uint32_t padding;
            std::uint32_t dilation;
            std::uint32_t taps;
            std::uint32_t apart;
            std::uint32_t phases;
            std::uint64_t pixels;
        };

        struct reach {
            std::uint64_t taps;
            std::uint64_t gap;
            std::uint64_t step;
            std::uint64_t spread;
            std::int64_t low;
        };

        struct tiling {
            tiled::variant variant;
            ml::dtype dtype;
            ml::dtype sum;
            ml::dtype result;
            std::uint32_t side;
            std::uint32_t lines;
            std::uint32_t lanes;
        };

        struct slope_tiling {
            summed_tiles::variant variant;
            ml::dtype dtype;
            ml::dtype sum;
            std::uint32_t side;
            std::uint32_t lanes;
        };

        struct share {
            std::uint64_t outputs;
            std::uint64_t inputs;
            std::uint64_t rows;
            std::uint64_t columns;
        };

        struct work {
            detail::reach down;
            detail::reach across;
            std::uint64_t phases;
            std::uint64_t units;
            std::uint64_t tiles;
            std::uint64_t steps;
        };

        struct cover {
            std::uint32_t band;
            std::uint32_t cells;
            bool joined;
        };

        struct portions {
            detail::cover down;
            detail::cover across;
            bool gathered;
            std::uint32_t subgroups;
            std::uint32_t steps;
        };

        constexpr auto tilings = std::array{
            tiling{
                .variant = tiled::variant::float16_16_tall,
                .dtype = ml::dtype::float16,
                .sum = ml::dtype::float32,
                .result = ml::dtype::float16,
                .side = 16,
                .lines = 4,
                .lanes = 64,
            },
            tiling{
                .variant = tiled::variant::bfloat16_16_tall,
                .dtype = ml::dtype::bfloat16,
                .sum = ml::dtype::float32,
                .result = ml::dtype::bfloat16,
                .side = 16,
                .lines = 4,
                .lanes = 64,
            },
            tiling{
                .variant = tiled::variant::float8_e4m3_16_tall,
                .dtype = ml::dtype::float8_e4m3,
                .sum = ml::dtype::float32,
                .result = ml::dtype::float32,
                .side = 16,
                .lines = 4,
                .lanes = 64,
            },
            tiling{
                .variant = tiled::variant::float8_e5m2_16_tall,
                .dtype = ml::dtype::float8_e5m2,
                .sum = ml::dtype::float32,
                .result = ml::dtype::float32,
                .side = 16,
                .lines = 4,
                .lanes = 64,
            },
            tiling{
                .variant = tiled::variant::int8_16_tall,
                .dtype = ml::dtype::int8,
                .sum = ml::dtype::int32,
                .result = ml::dtype::int32,
                .side = 16,
                .lines = 4,
                .lanes = 64,
            },
            tiling{
                .variant = tiled::variant::uint8_16_tall,
                .dtype = ml::dtype::uint8,
                .sum = ml::dtype::uint32,
                .result = ml::dtype::uint32,
                .side = 16,
                .lines = 4,
                .lanes = 64,
            },
            tiling{
                .variant = tiled::variant::float16_16_tall_to_float32,
                .dtype = ml::dtype::float16,
                .sum = ml::dtype::float32,
                .result = ml::dtype::float32,
                .side = 16,
                .lines = 4,
                .lanes = 64,
            },
            tiling{
                .variant = tiled::variant::bfloat16_16_tall_to_float32,
                .dtype = ml::dtype::bfloat16,
                .sum = ml::dtype::float32,
                .result = ml::dtype::float32,
                .side = 16,
                .lines = 4,
                .lanes = 64,
            },
            tiling{
                .variant = tiled::variant::int8_16_tall_to_float32,
                .dtype = ml::dtype::int8,
                .sum = ml::dtype::int32,
                .result = ml::dtype::float32,
                .side = 16,
                .lines = 4,
                .lanes = 64,
            },
            tiling{
                .variant = tiled::variant::float16_16,
                .dtype = ml::dtype::float16,
                .sum = ml::dtype::float32,
                .result = ml::dtype::float16,
                .side = 16,
                .lines = 1,
                .lanes = 32,
            },
            tiling{
                .variant = tiled::variant::bfloat16_16,
                .dtype = ml::dtype::bfloat16,
                .sum = ml::dtype::float32,
                .result = ml::dtype::bfloat16,
                .side = 16,
                .lines = 1,
                .lanes = 32,
            },
            tiling{
                .variant = tiled::variant::float8_e4m3_16,
                .dtype = ml::dtype::float8_e4m3,
                .sum = ml::dtype::float32,
                .result = ml::dtype::float32,
                .side = 16,
                .lines = 1,
                .lanes = 32,
            },
            tiling{
                .variant = tiled::variant::float8_e5m2_16,
                .dtype = ml::dtype::float8_e5m2,
                .sum = ml::dtype::float32,
                .result = ml::dtype::float32,
                .side = 16,
                .lines = 1,
                .lanes = 32,
            },
            tiling{
                .variant = tiled::variant::int8_16,
                .dtype = ml::dtype::int8,
                .sum = ml::dtype::int32,
                .result = ml::dtype::int32,
                .side = 16,
                .lines = 1,
                .lanes = 32,
            },
            tiling{
                .variant = tiled::variant::uint8_16,
                .dtype = ml::dtype::uint8,
                .sum = ml::dtype::uint32,
                .result = ml::dtype::uint32,
                .side = 16,
                .lines = 1,
                .lanes = 32,
            },
            tiling{
                .variant = tiled::variant::float16_16_to_float32,
                .dtype = ml::dtype::float16,
                .sum = ml::dtype::float32,
                .result = ml::dtype::float32,
                .side = 16,
                .lines = 1,
                .lanes = 32,
            },
            tiling{
                .variant = tiled::variant::bfloat16_16_to_float32,
                .dtype = ml::dtype::bfloat16,
                .sum = ml::dtype::float32,
                .result = ml::dtype::float32,
                .side = 16,
                .lines = 1,
                .lanes = 32,
            },
            tiling{
                .variant = tiled::variant::int8_16_to_float32,
                .dtype = ml::dtype::int8,
                .sum = ml::dtype::int32,
                .result = ml::dtype::float32,
                .side = 16,
                .lines = 1,
                .lanes = 32,
            },
            tiling{
                .variant = tiled::variant::float16_8,
                .dtype = ml::dtype::float16,
                .sum = ml::dtype::float32,
                .result = ml::dtype::float16,
                .side = 8,
                .lines = 1,
                .lanes = 8,
            },
            tiling{
                .variant = tiled::variant::int8_8,
                .dtype = ml::dtype::int8,
                .sum = ml::dtype::int32,
                .result = ml::dtype::int32,
                .side = 8,
                .lines = 1,
                .lanes = 8,
            },
            tiling{
                .variant = tiled::variant::uint8_8,
                .dtype = ml::dtype::uint8,
                .sum = ml::dtype::uint32,
                .result = ml::dtype::uint32,
                .side = 8,
                .lines = 1,
                .lanes = 8,
            },
            tiling{
                .variant = tiled::variant::float16_8_to_float32,
                .dtype = ml::dtype::float16,
                .sum = ml::dtype::float32,
                .result = ml::dtype::float32,
                .side = 8,
                .lines = 1,
                .lanes = 8,
            },
            tiling{
                .variant = tiled::variant::int8_8_to_float32,
                .dtype = ml::dtype::int8,
                .sum = ml::dtype::int32,
                .result = ml::dtype::float32,
                .side = 8,
                .lines = 1,
                .lanes = 8,
            },
        };

        constexpr auto slope_tilings = std::array{
            slope_tiling{
                .variant = summed_tiles::variant::float16_16,
                .dtype = ml::dtype::float16,
                .sum = ml::dtype::float32,
                .side = 16,
                .lanes = 64,
            },
            slope_tiling{
                .variant = summed_tiles::variant::bfloat16_16,
                .dtype = ml::dtype::bfloat16,
                .sum = ml::dtype::float32,
                .side = 16,
                .lanes = 64,
            },
            slope_tiling{
                .variant = summed_tiles::variant::float8_e4m3_16,
                .dtype = ml::dtype::float8_e4m3,
                .sum = ml::dtype::float32,
                .side = 16,
                .lanes = 64,
            },
            slope_tiling{
                .variant = summed_tiles::variant::float8_e5m2_16,
                .dtype = ml::dtype::float8_e5m2,
                .sum = ml::dtype::float32,
                .side = 16,
                .lanes = 64,
            },
            slope_tiling{
                .variant = summed_tiles::variant::int8_16,
                .dtype = ml::dtype::int8,
                .sum = ml::dtype::int32,
                .side = 16,
                .lanes = 64,
            },
            slope_tiling{
                .variant = summed_tiles::variant::float16_8,
                .dtype = ml::dtype::float16,
                .sum = ml::dtype::float32,
                .side = 8,
                .lanes = 8,
            },
            slope_tiling{
                .variant = summed_tiles::variant::int8_8,
                .dtype = ml::dtype::int8,
                .sum = ml::dtype::int32,
                .side = 8,
                .lanes = 8,
            },
        };

        auto axis_of(const nodes::convolve& node, std::size_t place, std::uint64_t taps, std::uint64_t extent)
            -> detail::axis {
            const auto stride = node.options.stride[place];
            const auto dilation = node.options.dilation[place];
            const auto is_transposed = node.target == nodes::role::first;

            return {
                .stride = stride,
                .padding = node.options.padding[place],
                .dilation = dilation,
                .taps = static_cast<std::uint32_t>(taps),
                .apart = is_transposed ? stride / std::gcd(stride, dilation) : 1,
                .phases =
                    is_transposed ? static_cast<std::uint32_t>(std::min<std::uint64_t>(stride, extent)) : 1,
                .pixels = is_transposed ? parts(extent, stride) : extent,
            };
        }

        auto largest_part(std::uint64_t whole, std::uint32_t most) noexcept -> std::uint32_t {
            auto part = most;
            while (whole % part != 0) {
                part--;
            }

            return part;
        }

        auto burst_of(std::uint64_t taps, std::uint64_t row) noexcept -> std::uint32_t {
            for (const auto count : {taps, row}) {
                if (count <= taps_of_a_burst) {
                    return static_cast<std::uint32_t>(count);
                }
            }

            return 1;
        }

        auto packed(detail::recorder& recorder, const detail::tensor& source)
            -> std::expected<detail::tensor, rei::error> {
            if (detail::merged({&source, 1}).strides.front() == std::vector{std::uint64_t{1}}) {
                return source;
            }

            auto result = recorder.scratch(source.dtype, source.extents);
            if (result) {
                if (auto copied = detail::copy(recorder, source, *result); !copied) {
                    return std::unexpected(std::move(copied).error());
                }
            }

            return result;
        }

        auto reach_of(const detail::axis& axis, bool is_transposed) -> detail::reach {
            if (!is_transposed) {
                return {
                    .taps = axis.taps,
                    .gap = axis.dilation,
                    .step = axis.stride,
                    .spread = 0,
                    .low = -std::int64_t{axis.padding},
                };
            }

            const auto taps = parts(axis.taps, axis.apart);
            const auto gap = std::uint64_t{axis.dilation} * axis.apart / axis.stride;
            const auto back = std::uint64_t{std::min(axis.apart, axis.taps) - 1} * axis.dilation;
            const auto high = parts(axis.padding, axis.stride);
            const auto behind = back > axis.padding ? (back - axis.padding) / axis.stride : 0;
            const auto ahead = back > axis.padding ? 0 : parts(axis.padding - back, axis.stride);

            return {
                .taps = taps,
                .gap = gap,
                .step = 1,
                .spread = high + behind - ahead,
                .low =
                    static_cast<std::int64_t>(ahead) - static_cast<std::int64_t>(behind + ((taps - 1) * gap)),
            };
        }

        auto cells_of(const detail::reach& reach, std::uint64_t pixels, std::uint64_t band, bool gathered)
            -> std::pair<std::uint64_t, bool> {
            const auto spread = gathered ? reach.spread : 0;
            const auto joined = ((pixels - 1) * reach.step) + ((band - 1) * reach.gap) + 1 + spread;
            const auto separate = band * (pixels + spread);

            return {std::min(joined, separate), joined <= separate};
        }

        auto evenly(std::uint64_t whole, std::uint64_t most) noexcept -> std::uint64_t {
            return parts(whole, parts(whole, most));
        }

        auto portions_of(const gpu::vk::device& device, const detail::tiling& tiling, std::uint32_t lanes,
                         const detail::work& work) -> detail::portions {
            const auto& limits = device.limits();
            const auto width = std::uint64_t{ml::bits(tiling.dtype)} / 8;
            const auto width_of_a_result = std::uint64_t{ml::bits(tiling.result)} / 8;
            const auto shared = std::uint64_t{limits.maxComputeSharedMemorySize};
            const auto of_a_subgroup = tiling.side * ((tiling.lines * tiling.side * width_of_a_result) +
                                                      (work.tiles * sizeof(float)));
            const auto box_of = [&](std::uint64_t rows, std::uint64_t columns,
                                    bool gathered) -> std::uint64_t {
                const auto down = cells_of(work.down, tiling.lines, rows, gathered).first;
                const auto across = cells_of(work.across, tiling.side, columns, gathered).first;
                return std::min(down, shared) * std::min(across, shared) * tiling.side * width;
            };

            auto rows = work.down.taps;
            auto columns = work.across.taps;
            const auto gathered = box_of(rows, columns, true) + of_a_subgroup <= shared;
            while (box_of(rows, columns, gathered) + of_a_subgroup > shared) {
                auto& band = rows > 1 ? rows : columns;
                band = parts(band, 2);
            }

            const auto box = box_of(rows, columns, gathered);
            const auto subgroups = evenly(gathered ? work.units * work.phases : work.units,
                                          std::min({
                                              most_subgroups,
                                              std::uint64_t{limits.maxComputeWorkGroupInvocations / lanes},
                                              std::uint64_t{limits.maxComputeWorkGroupSize[1]},
                                              (shared - box) / of_a_subgroup,
                                          }));
            const auto cover_of = [&](const detail::reach& reach, std::uint64_t pixels,
                                      std::uint64_t band) -> detail::cover {
                const auto [cells, joined] = cells_of(reach, pixels, band, gathered);
                return {
                    .band = static_cast<std::uint32_t>(band),
                    .cells = static_cast<std::uint32_t>(cells),
                    .joined = joined,
                };
            };

            return {
                .down = cover_of(work.down, tiling.lines, rows),
                .across = cover_of(work.across, tiling.side, columns),
                .gathered = gathered,
                .subgroups = static_cast<std::uint32_t>(subgroups),
                .steps = static_cast<std::uint32_t>(
                    evenly(work.steps, (shared - (subgroups * of_a_subgroup)) / box)),
            };
        }

        auto tiles_of(const nodes::convolve& node, std::span<const std::uint64_t> weight, std::uint64_t side)
            -> std::vector<std::uint64_t> {
            const auto is_transposed = node.target == nodes::role::first;
            const auto outputs = parts(weight[is_transposed ? 1 : 0], side);
            const auto inputs = parts(weight[is_transposed ? 0 : 1], side);
            const auto of_a_unit = std::min(outputs, most_tiles);

            return {parts(outputs, of_a_unit) * of_a_unit, inputs, weight[2], weight[3], side, side};
        }

        auto cut(detail::recorder& recorder, const nodes::convolve& node, detail::tensor weight,
                 std::uint64_t side) -> std::expected<detail::tensor, rei::error> {
            const auto output_axis = node.target == nodes::role::first ? 1uz : 0uz;
            const auto input_axis = 1 - output_axis;
            const auto extents = tiles_of(node, weight.extents, side);

            auto whole = weight.extents;
            whole[output_axis] = extents[0] * side;
            whole[input_axis] = extents[1] * side;
            if (whole != weight.extents) {
                auto filled = recorder.scratch(weight.dtype, std::move(whole));
                if (!filled) {
                    return filled;
                }
                if (auto copied = detail::copy(recorder, weight, *filled); !copied) {
                    return std::unexpected(std::move(copied).error());
                }
                weight = std::move(*filled);
                recorder.ready({&weight, 1});
            }

            auto tiles = recorder.scratch(weight.dtype, extents);
            if (!tiles) {
                return tiles;
            }

            const auto& strides = weight.storage.strides;
            const auto outputs = strides[output_axis];
            const auto inputs = strides[input_axis];
            weight.extents = extents;
            weight.storage.strides = {outputs * side, inputs * side, strides[2], strides[3], outputs, inputs};
            if (auto copied = detail::copy(recorder, weight, *tiles); !copied) {
                return std::unexpected(std::move(copied).error());
            }

            return tiles;
        }

        auto function_of(const detail::tail& tail) noexcept -> std::uint32_t {
            if (!tail.function) {
                return 0;
            }

            return tail.function->function == nodes::function::relu ? 1 : 2;
        }

        auto leak_of(const detail::tail& tail, ml::dtype dtype) -> std::expected<double, rei::error> {
            if (!tail.function) {
                return 0.0;
            }

            const auto& leak = tail.function->parameter;
            const auto given =
                ml::tensor_view::make(ml::dtype::float64, {}, std::as_bytes(std::span{&leak, 1}));

            return ml::convert(*given, dtype)
                .and_then([](const ml::tensor& rounded) -> std::expected<ml::tensor, rei::error> {
                    return ml::convert(rounded.view(), ml::dtype::float64);
                })
                .transform([](const ml::tensor& wide) -> double { return wide.values<double>()->front(); });
        }

        auto convolve_tiles(detail::recorder& recorder, const nodes::convolve& node,
                            const detail::tiling& tiling, std::uint32_t lanes,
                            std::span<const detail::tensor> operands, const detail::scaling& scaling,
                            const detail::tail& tail, const detail::tensor& result) -> detail::recorded {
            const auto& tiles = operands[1].extents;
            const auto is_transposed = node.target == nodes::role::first;
            const auto down = axis_of(node, 0, tiles[2], result.extents[2]);
            const auto across = axis_of(node, 1, tiles[3], result.extents[3]);
            const auto tiles_of_a_unit = std::min(tiles[0], most_tiles);
            const auto work = detail::work{
                .down = reach_of(down, is_transposed),
                .across = reach_of(across, is_transposed),
                .phases = std::uint64_t{down.phases} * across.phases,
                .units = tiles[0] / tiles_of_a_unit,
                .tiles = tiles_of_a_unit,
                .steps = tiles[1],
            };
            const auto portions = portions_of(recorder.device(), tiling, lanes, work);
            const auto unrolled = tiling.side == 16 ? tiled_taps_of_a_burst : 1U;

            const auto constants = tiled::specializations{
                .lanes = lanes,
                .subgroups = portions.subgroups,
                .tiles = static_cast<std::uint32_t>(work.tiles),
                .transposed = is_transposed,
                .biased = operands.size() == 3,
                .filled_up = operands[0].extents[1] % tiling.side == 0,
                .straight = !is_transposed && result.extents[3] % pixels_of_a_store == 0,
                .steps = portions.steps,
                .rounds = static_cast<std::uint32_t>(parts(work.steps, portions.steps)),
                .rows = down.taps,
                .columns = across.taps,
                .stride_down = down.stride,
                .stride_across = across.stride,
                .dilation_down = down.dilation,
                .dilation_across = across.dilation,
                .apart_down = down.apart,
                .apart_across = across.apart,
                .band_down = portions.down.band,
                .band_across = portions.across.band,
                .joined_down = portions.down.joined,
                .joined_across = portions.across.joined,
                .box_height = portions.down.cells,
                .box_width = portions.across.cells,
                .gathered = portions.gathered,
                .burst = largest_part(portions.across.band, std::max(unrolled / portions.down.band, 1U)),
                .scaled = !scaling.exponents.empty(),
                .top = scaling.top,
                .hides_nan = scaling.hides_nan,
                .has_factor = tail.factor.has_value(),
                .has_addend = tail.addend.has_value(),
                .function = function_of(tail),
            };
            const auto pipeline = detail::pipeline_of<tiled::set_0, tiled::constants>(
                recorder, "convolve_tiles", tiling.variant, constants.values(), lanes);
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }
            const auto has_tail = tail.factor || tail.addend || tail.function;
            const auto leak = leak_of(tail, result.dtype);
            if (!leak) {
                return std::unexpected(leak.error());
            }

            const auto blocks =
                result.extents[0] * parts(down.pixels, tiling.lines) * parts(across.pixels, tiling.side);
            const auto turns = portions.gathered ? parts(work.phases * work.units, portions.subgroups)
                                                 : work.phases * parts(work.units, portions.subgroups);
            const auto grid = grid_over(recorder.device(), turns, blocks);
            const auto value = recorder.bind(operands[0]);
            const auto bias = recorder.bind(operands.back());
            const auto exponents = scaling.exponents.empty() ? operands : std::span{scaling.exponents};
            const auto factor = tail.factor.value_or(operands[0]);
            const auto addend = tail.addend.value_or(operands[0]);
            const auto bound_factor = recorder.bind(factor);
            const auto bound_addend = recorder.bind(addend);
            recorder.ready(exponents);

            auto read = std::ranges::to<std::vector>(operands);
            read.append_range(std::array{factor, addend});
            auto& pass = recorder.pass(read, result);
            pass.bind(*pipeline);
            pass.push_descriptors(tiled::set_0{
                .value = value.range,
                .weight = recorder.bind(operands[1]).range,
                .value_exponent = recorder.bind(exponents.front()).range,
                .weight_exponent = recorder.bind(exponents.back()).range,
                .bias = bias.range,
                .factor = bound_factor.range,
                .addend = bound_addend.range,
                .result = recorder.bind(result).range,
            });
            pass.push_constants(tiled::constants{
                .row = grid.row,
                .pictures = static_cast<std::uint32_t>(result.extents[0]),
                .from =
                    {
                        .channels = static_cast<std::uint32_t>(operands[0].extents[1]),
                        .height = static_cast<std::uint32_t>(operands[0].extents[2]),
                        .width = static_cast<std::uint32_t>(operands[0].extents[3]),
                    },
                .to =
                    {
                        .channels = static_cast<std::uint32_t>(result.extents[1]),
                        .height = static_cast<std::uint32_t>(result.extents[2]),
                        .width = static_cast<std::uint32_t>(result.extents[3]),
                    },
                .padding_down = down.padding,
                .padding_across = across.padding,
                .low_down = static_cast<std::uint32_t>(work.down.low),
                .low_across = static_cast<std::uint32_t>(work.across.low),
                .value = detail::operand_of<tiled::operand>(operands[0], value),
                .bias = bias.offset,
                .bias_stride = static_cast<std::uint32_t>(operands.back().storage.strides[0]),
                .factor = bound_factor.offset,
                .factor_stride = detail::steps_of(factor)[1],
                .addend = detail::operand_of<tiled::operand>(addend, bound_addend),
                .leak = static_cast<float>(*leak),
                .stores_tiles = has_tail ? 0U : 1U,
            });
            pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

            return {};
        }

        auto lanes_of(const detail::facts& facts, std::uint32_t wanted) -> std::vector<std::uint32_t> {
            const auto& subgroups = facts.subgroups;
            auto lanes = std::vector{std::clamp(wanted, subgroups.min, subgroups.max)};
            for (const auto other : {subgroups.min, subgroups.max}) {
                if (subgroups.selectable && !std::ranges::contains(lanes, other)) {
                    lanes.push_back(other);
                }
            }

            return lanes;
        }

        auto tiled_candidate(std::string_view kernel, std::uint32_t variant, std::uint32_t lanes)
            -> detail::candidate {
            return {
                .kernel = kernel,
                .choice =
                    {
                        .path = ml::path::hardware,
                        .variant = variant,
                        .constants = {{lanes_id, lanes}},
                    },
            };
        }

        auto tiled_candidates(const detail::facts& facts, const nodes::convolve& node, const ml::array& array)
            -> std::vector<detail::candidate> {
            const auto& options = node.options;
            if (options.groups != 1 ||
                !std::ranges::contains(facts.features, gpu::vk::feature::vulkan_memory_model_device_scope)) {
                return {};
            }

            const auto inputs = ml::detail::operation::of(array).inputs();
            const auto dtype = options.multiply_in.value_or(inputs[0].dtype());
            const auto result = options.multiply_in ? ml::dtype::float32 : array.dtype();
            const auto weight = inputs[1].shape().extents();
            const auto extents = array.shape().extents();
            const auto down = axis_of(node, 0, weight[2], extents[2]);
            const auto across = axis_of(node, 1, weight[3], extents[3]);
            const auto pixels = extents[0] * down.pixels * across.pixels;
            const auto is_transposed = node.target == nodes::role::first;
            const auto taps = parts(down.taps, down.apart) * parts(across.taps, across.apart);
            if (options.multiply_in == ml::dtype::int8 &&
                taps * weight[is_transposed ? 0 : 1] > most_products_in_int8) {
                return {};
            }

            const auto stride = std::uint64_t{std::ranges::max(options.stride)};
            const auto is_tall = pixels >= fewest_pixels_of_a_tall && (is_transposed || stride == 1);
            const auto fits = [&](const detail::tiling& tiling) -> bool {
                if (tiling.dtype != dtype || tiling.result != result) {
                    return false;
                }

                const auto tile = detail::block{
                    .rows = tiling.side,
                    .columns = tiling.side,
                    .inner = tiling.side,
                };
                const auto elements = ml::shape{tiles_of(node, weight, tiling.side)}.elements();

                return (!is_transposed || stride * tiling.side <= longest_tile) &&
                       detail::multiplies(facts, tile, dtype, tiling.sum, result) && elements &&
                       *elements <= facts.largest_buffer * 8 / ml::bits(dtype);
            };

            auto usable = tilings | std::views::filter(fits) | std::ranges::to<std::vector>();
            std::ranges::stable_partition(
                usable, [&](const detail::tiling& tiling) -> bool { return is_tall || tiling.lines == 1; });

            auto found = std::vector<detail::candidate>{};
            for (const auto& tiling : usable) {
                for (const auto lanes : lanes_of(facts, tiling.lanes)) {
                    found.push_back(
                        tiled_candidate("convolve_tiles", std::to_underlying(tiling.variant), lanes));
                }
            }

            return found;
        }

        auto convolve(detail::recorder& recorder, const nodes::convolve& node, const detail::choice& choice,
                      std::span<const detail::tensor> inputs, const detail::tail& tail,
                      const detail::tensor& result) -> detail::recorded {
            auto weight = packed(recorder, inputs[1]);
            if (!weight) {
                return std::unexpected(std::move(weight).error());
            }

            auto operands = std::vector{inputs[0], std::move(*weight)};
            operands.append_range(inputs | std::views::drop(2));

            const auto groups = node.options.groups;
            const auto taken = operands[0].extents[1] / groups;
            const auto made = result.extents[1] / groups;
            const auto down = axis_of(node, 0, operands[1].extents[2], result.extents[2]);
            const auto across = axis_of(node, 1, operands[1].extents[3], result.extents[3]);
            const auto row_of_taps = parts(across.taps, across.apart);
            const auto taps = parts(down.taps, down.apart) * row_of_taps;
            const auto outputs = largest_part(made, outputs_of_a_lane);

            const auto constants = plain::specializations{
                .transposed = node.target == nodes::role::first,
                .biased = operands.size() == 3,
                .inputs = largest_part(taken, inputs_of_a_step),
                .outputs = outputs,
                .burst = burst_of(taps, row_of_taps),
                .rows = down.taps,
                .columns = across.taps,
                .stride_down = down.stride,
                .stride_across = across.stride,
                .dilation_down = down.dilation,
                .dilation_across = across.dilation,
                .apart_down = down.apart,
                .apart_across = across.apart,
                .has_factor = tail.factor.has_value(),
                .has_addend = tail.addend.has_value(),
                .function = function_of(tail),
            };
            const auto pipeline = detail::pipeline_of<plain::set_0, plain::constants>(
                recorder, "convolve", static_cast<plain::variant>(choice.variant), constants.values());
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }
            const auto leak = leak_of(tail, result.dtype);
            if (!leak) {
                return std::unexpected(leak.error());
            }

            const auto runs = parts(result.extents[0] * down.pixels * across.pixels, plain::local_size.width);
            const auto units = std::uint64_t{down.phases} * across.phases * groups * (made / outputs);
            const auto grid = grid_over(recorder.device(), units, runs);
            const auto value = recorder.bind(operands[0]);
            const auto weights = recorder.bind(operands[1]);
            const auto bias = recorder.bind(operands.back());
            const auto factor = tail.factor.value_or(operands[0]);
            const auto addend = tail.addend.value_or(operands[0]);
            const auto bound_factor = recorder.bind(factor);
            const auto bound_addend = recorder.bind(addend);

            auto read = operands;
            read.append_range(std::array{factor, addend});
            auto& pass = recorder.pass(read, result);
            pass.bind(*pipeline);
            pass.push_descriptors(plain::set_0{
                .value = value.range,
                .weight = weights.range,
                .bias = bias.range,
                .factor = bound_factor.range,
                .addend = bound_addend.range,
                .result = recorder.bind(result).range,
            });
            pass.push_constants(plain::constants{
                .row = grid.row,
                .pictures = static_cast<std::uint32_t>(result.extents[0]),
                .groups = groups,
                .from =
                    {
                        .channels = static_cast<std::uint32_t>(taken),
                        .height = static_cast<std::uint32_t>(operands[0].extents[2]),
                        .width = static_cast<std::uint32_t>(operands[0].extents[3]),
                    },
                .to =
                    {
                        .channels = static_cast<std::uint32_t>(made),
                        .height = static_cast<std::uint32_t>(result.extents[2]),
                        .width = static_cast<std::uint32_t>(result.extents[3]),
                    },
                .padding_down = down.padding,
                .padding_across = across.padding,
                .value = detail::operand_of<plain::operand>(operands[0], value),
                .weight = weights.offset,
                .bias = bias.offset,
                .bias_stride = static_cast<std::uint32_t>(operands.back().storage.strides[0]),
                .factor = bound_factor.offset,
                .factor_stride = detail::steps_of(factor)[1],
                .addend = detail::operand_of<plain::operand>(addend, bound_addend),
                .leak = std::bit_cast<std::array<std::uint32_t, 2>>(*leak),
            });
            pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

            return {};
        }

        auto correlate(detail::recorder& recorder, const nodes::convolve& node, const detail::choice& choice,
                       std::span<const detail::tensor> pictures, const detail::tensor& result)
            -> detail::recorded {
            const auto& options = node.options;
            const auto& small = pictures[0];
            const auto& large = pictures[1];
            const auto total = result.dtype == ml::dtype::float64 && choice.path != ml::path::converted
                                   ? ml::dtype::float64
                                   : ml::dtype::float32;

            const auto made = result.extents[0] / options.groups;
            const auto taken = result.extents[1];
            const auto outputs = std::min(made, most_channels_of_a_lane);
            const auto inputs =
                std::min(taken, most_channels_of_a_lane * bytes_of_a_sum * 8 / ml::bits(total));
            const auto shares = result.extents[2] * result.extents[3] * options.groups *
                                parts(made, outputs) * parts(taken, inputs);
            const auto runs =
                parts(small.extents[0] * small.extents[2] * small.extents[3], summed::local_size.width);
            const auto runs_of_a_chunk = parts(runs, std::min(parts(fewest_groups, shares), most_chunks));
            const auto chunks = parts(runs, runs_of_a_chunk);

            auto sums = result;
            const auto is_whole = chunks == 1 && total == result.dtype;
            if (!is_whole) {
                auto extents = result.extents;
                extents.insert(extents.begin(), chunks);
                auto chunked = recorder.scratch(total, std::move(extents));
                if (!chunked) {
                    return std::unexpected(std::move(chunked).error());
                }
                sums = std::move(*chunked);
            }

            const auto constants = summed::specializations{
                .outputs = static_cast<std::uint32_t>(outputs),
                .inputs = static_cast<std::uint32_t>(inputs),
            };
            const auto pipeline = detail::pipeline_of<summed::set_0, summed::constants>(
                recorder, "correlate", static_cast<summed::variant>(choice.variant), constants.values());
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto grid = grid_over(recorder.device(), shares, chunks);
            const auto from_small = recorder.bind(small);
            const auto from_large = recorder.bind(large);

            auto& pass = recorder.pass(pictures, sums);
            pass.bind(*pipeline);
            pass.push_descriptors(summed::set_0{
                .small = from_small.range,
                .large = from_large.range,
                .result = recorder.bind(sums).range,
            });
            pass.push_constants(summed::constants{
                .row = grid.row,
                .chunks = static_cast<std::uint32_t>(chunks),
                .positions = static_cast<std::uint32_t>(runs_of_a_chunk * summed::local_size.width),
                .groups = options.groups,
                .outputs = static_cast<std::uint32_t>(made),
                .inputs = static_cast<std::uint32_t>(taken),
                .rows = static_cast<std::uint32_t>(result.extents[2]),
                .columns = static_cast<std::uint32_t>(result.extents[3]),
                .pictures = static_cast<std::uint32_t>(small.extents[0]),
                .small_height = static_cast<std::uint32_t>(small.extents[2]),
                .small_width = static_cast<std::uint32_t>(small.extents[3]),
                .large_height = static_cast<std::uint32_t>(large.extents[2]),
                .large_width = static_cast<std::uint32_t>(large.extents[3]),
                .stride_down = options.stride[0],
                .stride_across = options.stride[1],
                .padding_down = options.padding[0],
                .padding_across = options.padding[1],
                .dilation_down = options.dilation[0],
                .dilation_across = options.dilation[1],
                .small = detail::operand_of<summed::operand>(small, from_small),
                .large = detail::operand_of<summed::operand>(large, from_large),
            });
            pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

            return is_whole ? detail::recorded{} : detail::add_up(recorder, sums, result);
        }

        auto share_of(std::span<const std::uint64_t> weight, std::uint32_t side, std::uint32_t lanes)
            -> detail::share {
            const auto most =
                std::max(registers_of_sums * lanes / (std::uint64_t{side} * side), std::uint64_t{1});
            const auto outputs = evenly(parts(weight[0], side), std::min(most, most_outputs_of_a_subgroup));
            const auto tiles = std::min(most / outputs, most_tiles_of_a_box);
            const auto columns = evenly(weight[3], tiles);
            const auto rows = evenly(weight[2], tiles / columns);

            return {
                .outputs = outputs,
                .inputs = evenly(parts(weight[1], side), tiles / columns / rows),
                .rows = rows,
                .columns = columns,
            };
        }

        auto sums_of(std::span<const std::uint64_t> weight, std::uint32_t side, const detail::share& share)
            -> std::vector<std::uint64_t> {
            const auto outputs = share.outputs * side;
            const auto inputs = share.inputs * side;

            return {
                parts(weight[2], share.rows) * share.rows,
                parts(weight[3], share.columns) * share.columns,
                parts(weight[1], inputs) * inputs,
                parts(weight[0], outputs) * outputs,
            };
        }

        auto most_products(ml::dtype dtype) noexcept -> std::uint64_t {
            return dtype == ml::dtype::int8 ? most_products_in_int8 : longest_axis;
        }

        auto slope_candidates(const detail::facts& facts, const nodes::convolve& node, const ml::array& array)
            -> std::vector<detail::candidate> {
            if (node.options.groups != 1 ||
                !std::ranges::contains(facts.features, gpu::vk::feature::vulkan_memory_model_device_scope)) {
                return {};
            }

            const auto dtype = node.options.multiply_in.value_or(array.dtype());
            const auto small = ml::detail::operation::of(array).inputs()[0].shape().extents();
            const auto weight = array.shape().extents();
            const auto fits = [&](const detail::slope_tiling& tiling, std::uint32_t lanes) -> bool {
                if (tiling.dtype != dtype) {
                    return false;
                }

                const auto tile = detail::block{
                    .rows = tiling.side,
                    .columns = tiling.side,
                    .inner = tiling.side,
                };
                const auto share = share_of(weight, tiling.side, lanes);
                const auto sums = ml::shape{sums_of(weight, tiling.side, share)}.elements();
                const auto positions = small[0] * small[2] * parts(small[3], tiling.side) * tiling.side;
                const auto chunks = parts(positions * most_chunks_for_a_full_one, most_products(dtype));

                return detail::multiplies(facts, tile, dtype, tiling.sum, ml::dtype::float32) && sums &&
                       *sums <= facts.largest_buffer / sizeof(float) / chunks;
            };

            auto found = std::vector<detail::candidate>{};
            for (const auto& tiling : slope_tilings) {
                for (const auto lanes : lanes_of(facts, tiling.lanes)) {
                    if (fits(tiling, lanes)) {
                        found.push_back(
                            tiled_candidate("correlate_tiles", std::to_underlying(tiling.variant), lanes));
                    }
                }
            }

            return found;
        }

        auto correlate_tiles(detail::recorder& recorder, const nodes::convolve& node,
                             const detail::slope_tiling& tiling, std::uint32_t lanes,
                             std::span<const detail::tensor> pictures, const detail::scaling& scaling,
                             const detail::tensor& result) -> detail::recorded {
            auto operands = std::vector<detail::tensor>{};
            for (const auto& picture : pictures) {
                auto operand = picture.storage.strides[3] == 1
                                   ? std::expected<detail::tensor, rei::error>{picture}
                                   : packed(recorder, picture);
                if (!operand) {
                    return std::unexpected(std::move(operand).error());
                }
                operands.push_back(std::move(*operand));
            }

            const auto& options = node.options;
            const auto& small = operands[0];
            const auto& large = operands[1];
            const auto share = share_of(result.extents, tiling.side, lanes);
            const auto whole = sums_of(result.extents, tiling.side, share);
            const auto bands_down = whole[0] / share.rows;
            const auto bands_across = whole[1] / share.columns;
            const auto pieces_in = whole[2] / tiling.side / share.inputs;
            const auto pieces_out = whole[3] / tiling.side / share.outputs;

            const auto& limits = recorder.device().limits();
            const auto of_a_tile = std::uint64_t{tiling.side} * tiling.side * ml::bits(tiling.dtype) / 8;
            const auto box = share.rows * share.columns * share.inputs * of_a_tile;
            const auto subgroups = evenly(
                pieces_out, std::min({
                                most_subgroups_of_a_slope,
                                std::uint64_t{limits.maxComputeWorkGroupInvocations / lanes},
                                std::uint64_t{limits.maxComputeWorkGroupSize[1]},
                                (limits.maxComputeSharedMemorySize - box) / (share.outputs * of_a_tile),
                            }));

            const auto shares = bands_down * bands_across * pieces_in * parts(pieces_out, subgroups);
            const auto height = small.extents[2];
            const auto strips = small.extents[0] * parts(small.extents[3], tiling.side);
            const auto wanted = parts(fewest_subgroups, shares * subgroups);
            const auto most = most_products(tiling.dtype) / tiling.side;
            const auto lines = std::min(
                std::max(parts(height, parts(wanted, strips)), std::min(fewest_lines, height)), most);
            const auto walks = strips * parts(height, lines);
            const auto chunks = parts(walks, std::min(parts(walks, wanted), most / lines));

            auto extents = whole;
            extents.insert(extents.begin(), chunks);
            auto sums = recorder.scratch(ml::dtype::float32, std::move(extents));
            if (!sums) {
                return std::unexpected(std::move(sums).error());
            }

            const auto stride = options.stride[0];
            const auto dilation = options.dilation[0];
            const auto constants = summed_tiles::specializations{
                .lanes = lanes,
                .subgroups = static_cast<std::uint32_t>(subgroups),
                .outputs = static_cast<std::uint32_t>(share.outputs),
                .inputs = static_cast<std::uint32_t>(share.inputs),
                .rows = static_cast<std::uint32_t>(share.rows),
                .columns = static_cast<std::uint32_t>(share.columns),
                .new_rows = static_cast<std::uint32_t>(
                    stride % dilation == 0 ? std::min<std::uint64_t>(stride / dilation, share.rows)
                                           : share.rows),
                .stride_across = options.stride[1],
            };
            const auto pipeline = detail::pipeline_of<summed_tiles::set_0, summed_tiles::constants>(
                recorder, "correlate_tiles", tiling.variant, constants.values(), lanes);
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto grid = grid_over(recorder.device(), shares, chunks);
            const auto from_small = recorder.bind(small);
            const auto from_large = recorder.bind(large);

            auto& pass = recorder.pass(operands, *sums);
            pass.bind(*pipeline);
            pass.push_descriptors(summed_tiles::set_0{
                .small = from_small.range,
                .large = from_large.range,
                .result = recorder.bind(*sums).range,
            });
            pass.push_constants(summed_tiles::constants{
                .row = grid.row,
                .chunks = static_cast<std::uint32_t>(chunks),
                .lines = static_cast<std::uint32_t>(lines),
                .walks = static_cast<std::uint32_t>(walks),
                .parts_out = static_cast<std::uint32_t>(pieces_out),
                .parts_in = static_cast<std::uint32_t>(pieces_in),
                .bands_down = static_cast<std::uint32_t>(bands_down),
                .bands_across = static_cast<std::uint32_t>(bands_across),
                .small =
                    {
                        .channels = static_cast<std::uint32_t>(small.extents[1]),
                        .height = static_cast<std::uint32_t>(small.extents[2]),
                        .width = static_cast<std::uint32_t>(small.extents[3]),
                    },
                .large =
                    {
                        .channels = static_cast<std::uint32_t>(large.extents[1]),
                        .height = static_cast<std::uint32_t>(large.extents[2]),
                        .width = static_cast<std::uint32_t>(large.extents[3]),
                    },
                .stride_down = stride,
                .padding_down = options.padding[0],
                .padding_across = options.padding[1],
                .dilation_down = dilation,
                .dilation_across = options.dilation[1],
                .from_small =
                    {
                        .offset = from_small.offset,
                        .picture = static_cast<std::uint32_t>(small.storage.strides[0]),
                        .channel = static_cast<std::uint32_t>(small.storage.strides[1]),
                        .row = static_cast<std::uint32_t>(small.storage.strides[2]),
                    },
                .from_large =
                    {
                        .offset = from_large.offset,
                        .picture = static_cast<std::uint32_t>(large.storage.strides[0]),
                        .channel = static_cast<std::uint32_t>(large.storage.strides[1]),
                        .row = static_cast<std::uint32_t>(large.storage.strides[2]),
                    },
            });
            pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

            if (chunks > 1) {
                auto added = recorder.scratch(ml::dtype::float32, whole);
                if (!added) {
                    return std::unexpected(std::move(added).error());
                }
                if (auto folded = detail::add_up(recorder, *sums, *added); !folded) {
                    return folded;
                }
                sums = std::move(added);
            }

            const auto of_a_column = whole[2] * whole[3];
            sums->extents = result.extents;
            sums->storage.strides = {1, whole[3], whole[1] * of_a_column, of_a_column};
            return detail::convert(recorder, *sums, result, scaling);
        }

        auto exponent_of_the_top(ml::dtype dtype) noexcept -> std::optional<std::uint32_t> {
            switch (dtype) {
            case ml::dtype::float16:
            case ml::dtype::float8_e5m2:
                return 127 + 14;
            case ml::dtype::float8_e4m3:
                return 127 + 7;
            case ml::dtype::int8:
                return 127 + 6;
            default:
                return std::nullopt;
            }
        }

        auto narrow_operands(detail::recorder& recorder, std::span<detail::tensor> operands, ml::dtype dtype,
                             ml::path path) -> std::expected<detail::scaling, rei::error> {
            auto scaling = detail::scaling{};
            if (const auto top = exponent_of_the_top(dtype)) {
                auto exponents = detail::largest_exponents(recorder, operands);
                if (!exponents) {
                    return std::unexpected(std::move(exponents).error());
                }
                scaling = {
                    .exponents = std::move(*exponents),
                    .top = *top,
                    .way = detail::way::back,
                    .hides_nan = dtype == ml::dtype::int8,
                };
            }

            const auto convert_to = [&](ml::dtype target, detail::way way) -> detail::recorded {
                for (auto i = 0uz; i < operands.size(); i++) {
                    auto own = detail::scaling{};
                    if (!scaling.exponents.empty()) {
                        own = {.exponents = {scaling.exponents[i]}, .top = scaling.top, .way = way};
                    }
                    auto held = converted(recorder, operands[i], target, own);
                    if (!held) {
                        return std::unexpected(std::move(held).error());
                    }
                    operands[i] = std::move(*held);
                }

                return {};
            };
            if (auto recorded = convert_to(dtype, detail::way::up); !recorded) {
                return std::unexpected(std::move(recorded).error());
            }
            if (path == ml::path::hardware) {
                return scaling;
            }

            return convert_to(ml::dtype::float32, detail::way::back).transform([&] -> detail::scaling {
                scaling.way = detail::way::none;
                return std::move(scaling);
            });
        }
    } // namespace

    auto candidates(const detail::facts& facts, const nodes::convolve& node, const ml::array& array)
        -> std::vector<detail::candidate> {
        const auto is_slope = node.target == nodes::role::second;
        const auto dtype = node.options.multiply_in ? ml::dtype::float32 : array.dtype();
        const auto is_converted =
            node.options.multiply_in || ml::detail::operation::of(array).inputs()[0].dtype() != dtype;

        auto found = is_slope ? slope_candidates(facts, node, array) : tiled_candidates(facts, node, array);
        if (const auto path = detail::arithmetic(facts, dtype)) {
            const auto taken =
                is_converted || *path == ml::path::converted ? ml::path::converted : ml::path::generic;
            found.push_back({
                .kernel = is_slope ? "correlate" : "convolve",
                .choice =
                    {
                        .path = taken,
                        .variant =
                            is_slope
                                ? std::to_underlying(detail::plain_variant<summed::variant>(dtype, taken))
                                : std::to_underlying(detail::plain_variant<plain::variant>(dtype, taken)),
                    },
            });
        }

        return found;
    }

    auto describe(const nodes::convolve& node, const detail::choice& choice) -> std::string {
        if (choice.path != ml::path::hardware) {
            return "plain";
        }

        const auto lanes = choice.constants[lanes_id].bits;
        if (node.target == nodes::role::second) {
            const auto variant = static_cast<summed_tiles::variant>(choice.variant);
            const auto& tiling = *std::ranges::find(slope_tilings, variant, &slope_tiling::variant);
            return std::format("tiles of {}, {} lanes", tiling.side, lanes);
        }

        const auto variant = static_cast<tiled::variant>(choice.variant);
        const auto& tiling = *std::ranges::find(tilings, variant, &tiling::variant);
        return std::format("tiles of {} in {} lines, {} lanes", tiling.side, tiling.lines, lanes);
    }

    auto takes_a_tail(const nodes::convolve& node, const detail::choice& choice, const ml::array& array)
        -> bool {
        const auto dtype = array.dtype();
        const auto is_floating = dtype == ml::dtype::float16 || dtype == ml::dtype::bfloat16 ||
                                 dtype == ml::dtype::float32 || dtype == ml::dtype::float64;
        const auto is_direct = !node.options.multiply_in ||
                               (dtype == ml::dtype::float32 && (choice.path == ml::path::hardware ||
                                                                node.options.multiply_in != ml::dtype::int8));

        return is_floating && is_direct && node.target != nodes::role::second;
    }

    auto choose(const detail::facts& facts, const nodes::convolve& node, const ml::array& array)
        -> detail::chosen {
        const auto narrow = node.options.multiply_in;
        const auto inputs = ml::detail::operation::of(array).inputs();
        const auto is_slope = node.target == nodes::role::second;
        const auto& large = node.target == nodes::role::first ? array : inputs[is_slope ? 1 : 0];
        for (const auto [extent, padding] :
             std::views::zip(large.shape().extents() | std::views::drop(2), node.options.padding)) {
            if (extent + (2 * std::uint64_t{padding}) > longest_axis) {
                return std::unexpected(rei::error{
                    ml::error_code::too_large,
                    std::format("a picture has at most {} pixels an axis with its padding", longest_axis),
                });
            }
        }

        if (is_slope) {
            const auto small = inputs[0].shape().extents();
            if (small[0] * small[2] * small[3] > longest_axis) {
                return std::unexpected(rei::error{
                    ml::error_code::too_large,
                    std::format("a kernel adds {} products at most", longest_axis),
                });
            }
        }
        for (const auto written : {array.dtype(), narrow.value_or(array.dtype())}) {
            if (const auto words = detail::word_variant_of<kernels::copy::variant>(facts, written); !words) {
                return std::unexpected(words.error());
            }
        }

        const auto found = detail::candidates(facts, node, array);
        if (found.empty()) {
            return std::unexpected(
                detail::arithmetic(facts, narrow ? ml::dtype::float32 : array.dtype()).error());
        }

        return detail::pick(facts, array, found);
    }

    auto record(detail::recorder& recorder, const nodes::convolve& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded {
        return detail::record(recorder, node, choice, inputs, detail::tail{}, result);
    }

    auto record(detail::recorder& recorder, const nodes::convolve& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tail& tail,
                const detail::tensor& result) -> detail::recorded {
        const auto narrow = node.options.multiply_in;
        const auto dtype = narrow ? ml::dtype::float32 : result.dtype;
        auto operands = std::ranges::to<std::vector>(inputs);
        if (narrow || choice.path != ml::path::hardware) {
            for (auto& operand : operands) {
                if (operand.dtype == dtype) {
                    continue;
                }

                auto held = converted(recorder, operand, dtype);
                if (!held) {
                    return std::unexpected(std::move(held).error());
                }
                operand = std::move(*held);
            }
        }
        if (result.dtype != dtype) {
            const auto held = recorder.scratch(dtype, result.extents);
            if (!held) {
                return std::unexpected(held.error());
            }

            return detail::record(recorder, node, choice, operands, *held).and_then([&] -> detail::recorded {
                return detail::convert(recorder, *held, result);
            });
        }

        auto scaling = detail::scaling{};
        if (narrow) {
            auto taken_up = narrow_operands(recorder, std::span{operands}.first(2), *narrow, *choice.path);
            if (!taken_up) {
                return std::unexpected(std::move(taken_up).error());
            }
            scaling = std::move(*taken_up);
        }

        const auto is_slope = node.target == nodes::role::second;
        if (choice.path != ml::path::hardware) {
            const auto compute = [&](const detail::tensor& sums) -> detail::recorded {
                return is_slope ? correlate(recorder, node, choice, operands, sums)
                                : convolve(recorder, node, choice, operands, tail, sums);
            };
            if (!scaling.hides_nan) {
                return compute(result);
            }

            const auto held = recorder.scratch(dtype, result.extents);
            if (!held) {
                return std::unexpected(held.error());
            }

            return compute(*held).and_then(
                [&] -> detail::recorded { return detail::convert(recorder, *held, result, scaling); });
        }

        const auto lanes = choice.constants[lanes_id].bits;
        if (is_slope) {
            const auto variant = static_cast<summed_tiles::variant>(choice.variant);
            const auto& tiling = *std::ranges::find(slope_tilings, variant, &slope_tiling::variant);
            return correlate_tiles(recorder, node, tiling, lanes, operands, scaling, result);
        }

        const auto variant = static_cast<tiled::variant>(choice.variant);
        const auto& tiling = *std::ranges::find(tilings, variant, &tiling::variant);
        auto weight = cut(recorder, node, operands[1], tiling.side);
        if (!weight) {
            return std::unexpected(std::move(weight).error());
        }
        operands[1] = std::move(*weight);

        return convolve_tiles(recorder, node, tiling, lanes, operands, scaling, tail, result);
    }
} // namespace rei::ml::vk::detail
