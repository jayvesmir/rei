#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/matrices.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/detail/scaling.hpp"
#include "rei/ml/vk/kernels/convolve.hpp"
#include "rei/ml/vk/kernels/convolve_tiles.hpp"
#include "rei/ml/vk/kernels/copy.hpp"
#include "rei/ml/vk/kernels/correlate.hpp"

namespace rei::ml::vk::detail {
    namespace {
        namespace plain = kernels::convolve;
        namespace tiled = kernels::convolve_tiles;
        namespace summed = kernels::correlate;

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
        constexpr auto longest_axis = std::uint64_t{std::numeric_limits<std::int32_t>::max()};
        constexpr auto longest_tile = std::uint64_t{std::numeric_limits<std::uint32_t>::max()};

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
            std::uint32_t side;
            std::uint32_t lines;
            std::uint32_t lanes;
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
                .side = 16,
                .lines = 4,
                .lanes = 64,
            },
            tiling{
                .variant = tiled::variant::bfloat16_16_tall,
                .dtype = ml::dtype::bfloat16,
                .side = 16,
                .lines = 4,
                .lanes = 64,
            },
            tiling{
                .variant = tiled::variant::float16_16,
                .dtype = ml::dtype::float16,
                .side = 16,
                .lines = 1,
                .lanes = 32,
            },
            tiling{
                .variant = tiled::variant::bfloat16_16,
                .dtype = ml::dtype::bfloat16,
                .side = 16,
                .lines = 1,
                .lanes = 32,
            },
            tiling{
                .variant = tiled::variant::float16_8,
                .dtype = ml::dtype::float16,
                .side = 8,
                .lines = 1,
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
            const auto shared = std::uint64_t{limits.maxComputeSharedMemorySize};
            const auto of_a_subgroup =
                tiling.side * ((tiling.lines * tiling.side * width) + (work.tiles * sizeof(float)));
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

        auto convolve_tiles(detail::recorder& recorder, const nodes::convolve& node,
                            const detail::tiling& tiling, std::uint32_t lanes,
                            std::span<const detail::tensor> operands, const detail::tensor& result)
            -> detail::recorded {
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
                .burst = largest_part(portions.across.band,
                                      std::max(tiled_taps_of_a_burst / portions.down.band, 1U)),
            };
            const auto pipeline = detail::pipeline_of<tiled::set_0, tiled::constants>(
                recorder, "convolve_tiles", tiling.variant, constants.values(), lanes);
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto blocks =
                result.extents[0] * parts(down.pixels, tiling.lines) * parts(across.pixels, tiling.side);
            const auto turns = portions.gathered ? parts(work.phases * work.units, portions.subgroups)
                                                 : work.phases * parts(work.units, portions.subgroups);
            const auto grid = grid_over(recorder.device(), turns, blocks);
            const auto value = recorder.bind(operands[0]);
            const auto bias = recorder.bind(operands.back());

            auto& pass = recorder.pass(operands, result);
            pass.bind(*pipeline);
            pass.push_descriptors(tiled::set_0{
                .value = value.range,
                .weight = recorder.bind(operands[1]).range,
                .bias = bias.range,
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
                .value =
                    {
                        .offset = value.offset,
                        .picture = static_cast<std::uint32_t>(operands[0].storage.strides[0]),
                        .channel = static_cast<std::uint32_t>(operands[0].storage.strides[1]),
                        .row = static_cast<std::uint32_t>(operands[0].storage.strides[2]),
                        .column = static_cast<std::uint32_t>(operands[0].storage.strides[3]),
                    },
                .bias = bias.offset,
                .bias_stride = static_cast<std::uint32_t>(operands.back().storage.strides[0]),
            });
            pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

            return {};
        }

        auto choose_tiling(const detail::facts& facts, const nodes::convolve& node, const ml::array& array)
            -> std::optional<detail::choice> {
            const auto& options = node.options;
            if (options.groups != 1 ||
                !std::ranges::contains(facts.features, gpu::vk::feature::vulkan_memory_model_device_scope)) {
                return std::nullopt;
            }

            const auto dtype = array.dtype();
            const auto weight = ml::detail::operation::of(array).inputs()[1].shape().extents();
            const auto extents = array.shape().extents();
            const auto pixels = extents[0] * axis_of(node, 0, weight[2], extents[2]).pixels *
                                axis_of(node, 1, weight[3], extents[3]).pixels;
            const auto is_transposed = node.target == nodes::role::first;
            const auto stride = std::uint64_t{std::ranges::max(options.stride)};
            const auto is_tall = pixels >= fewest_pixels_of_a_tall && (is_transposed || stride == 1);
            const auto fits = [&](const detail::tiling& tiling) -> bool {
                const auto tile = detail::block{
                    .rows = tiling.side,
                    .columns = tiling.side,
                    .inner = tiling.side,
                };
                const auto elements = ml::shape{tiles_of(node, weight, tiling.side)}.elements();

                return tiling.dtype == dtype && (is_tall || tiling.lines == 1) &&
                       (!is_transposed || stride * tiling.side <= longest_tile) &&
                       detail::multiplies(facts, tile, dtype, ml::dtype::float32, dtype) && elements &&
                       *elements <= facts.largest_buffer * 8 / ml::bits(dtype);
            };
            auto fitting = tilings | std::views::filter(fits);
            if (fitting.empty()) {
                return std::nullopt;
            }

            const auto& chosen = fitting.front();
            const auto lanes = std::clamp(chosen.lanes, facts.subgroups.min, facts.subgroups.max);
            return detail::choice{
                .path = ml::path::hardware,
                .variant = std::to_underlying(chosen.variant),
                .constants = {{lanes_id, lanes}},
            };
        }

        template <typename VariantType> auto plain_variant(ml::dtype dtype, ml::path path) -> VariantType {
            switch (dtype) {
            case ml::dtype::float16:
                return VariantType::float16;
            case ml::dtype::bfloat16:
                return VariantType::bfloat16;
            case ml::dtype::float64:
                return path == ml::path::converted ? VariantType::float64_narrowed : VariantType::float64;
            default:
                return VariantType::float32;
            }
        }

        auto convolve(detail::recorder& recorder, const nodes::convolve& node, const detail::choice& choice,
                      std::span<const detail::tensor> inputs, const detail::tensor& result)
            -> detail::recorded {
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
            };
            const auto pipeline = detail::pipeline_of<plain::set_0, plain::constants>(
                recorder, "convolve", static_cast<plain::variant>(choice.variant), constants.values());
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto runs = parts(result.extents[0] * down.pixels * across.pixels, plain::local_size.width);
            const auto units = std::uint64_t{down.phases} * across.phases * groups * (made / outputs);
            const auto grid = grid_over(recorder.device(), units, runs);
            const auto value = recorder.bind(operands[0]);
            const auto factors = recorder.bind(operands[1]);
            const auto bias = recorder.bind(operands.back());

            auto& pass = recorder.pass(operands, result);
            pass.bind(*pipeline);
            pass.push_descriptors(plain::set_0{
                .value = value.range,
                .weight = factors.range,
                .bias = bias.range,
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
                .value =
                    {
                        .offset = value.offset,
                        .picture = static_cast<std::uint32_t>(operands[0].storage.strides[0]),
                        .channel = static_cast<std::uint32_t>(operands[0].storage.strides[1]),
                        .row = static_cast<std::uint32_t>(operands[0].storage.strides[2]),
                        .column = static_cast<std::uint32_t>(operands[0].storage.strides[3]),
                    },
                .weight = factors.offset,
                .bias = bias.offset,
                .bias_stride = static_cast<std::uint32_t>(operands.back().storage.strides[0]),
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
                .small =
                    {
                        .offset = from_small.offset,
                        .picture = static_cast<std::uint32_t>(small.storage.strides[0]),
                        .channel = static_cast<std::uint32_t>(small.storage.strides[1]),
                        .row = static_cast<std::uint32_t>(small.storage.strides[2]),
                        .column = static_cast<std::uint32_t>(small.storage.strides[3]),
                    },
                .large =
                    {
                        .offset = from_large.offset,
                        .picture = static_cast<std::uint32_t>(large.storage.strides[0]),
                        .channel = static_cast<std::uint32_t>(large.storage.strides[1]),
                        .row = static_cast<std::uint32_t>(large.storage.strides[2]),
                        .column = static_cast<std::uint32_t>(large.storage.strides[3]),
                    },
            });
            pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

            return is_whole ? detail::recorded{} : detail::add_up(recorder, sums, result);
        }
    } // namespace

    auto choose(const detail::facts& facts, const nodes::convolve& node, const ml::array& array)
        -> detail::chosen {
        const auto dtype = array.dtype();
        if (node.options.multiply_in) {
            return std::unexpected(rei::error{
                ml::error_code::no_kernel,
                std::format("no kernel multiplies {} in {}", dtype, *node.options.multiply_in),
            });
        }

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
        } else if (auto tiled = choose_tiling(facts, node, array)) {
            return std::move(*tiled);
        }
        if (const auto words = detail::word_variant_of<kernels::copy::variant>(facts, dtype); !words) {
            return std::unexpected(words.error());
        }

        return detail::arithmetic(facts, dtype).transform([&](ml::path path) -> detail::choice {
            const auto taken = path == ml::path::converted ? path : ml::path::generic;
            return {
                .path = taken,
                .variant = is_slope ? std::to_underlying(plain_variant<summed::variant>(dtype, taken))
                                    : std::to_underlying(plain_variant<plain::variant>(dtype, taken)),
            };
        });
    }

    auto record(detail::recorder& recorder, const nodes::convolve& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded {
        if (node.target == nodes::role::second) {
            return correlate(recorder, node, choice, inputs, result);
        }
        if (choice.path != ml::path::hardware) {
            return convolve(recorder, node, choice, inputs, result);
        }

        const auto variant = static_cast<tiled::variant>(choice.variant);
        const auto& tiling = *std::ranges::find(tilings, variant, &tiling::variant);
        auto weight = cut(recorder, node, inputs[1], tiling.side);
        if (!weight) {
            return std::unexpected(std::move(weight).error());
        }

        auto operands = std::ranges::to<std::vector>(inputs);
        operands[1] = std::move(*weight);

        return convolve_tiles(recorder, node, tiling, choice.constants[lanes_id].bits, operands, result);
    }
} // namespace rei::ml::vk::detail
