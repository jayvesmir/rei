#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <expected>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/convolution.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/kernels/convolve.hpp"
#include "rei/ml/backend/gpu/kernels/correlate.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/tails.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend {
    namespace {
        namespace plain = kernels::convolve;
        namespace summed = kernels::correlate;

        constexpr auto inputs_of_a_step = 4U;
        constexpr auto outputs_of_a_lane = 8U;
        constexpr auto taps_of_a_burst = std::uint64_t{16};
        constexpr auto most_channels_of_a_lane = std::uint64_t{8};
        constexpr auto bytes_of_a_sum = std::uint64_t{4};
        constexpr auto fewest_groups = std::uint64_t{1024};
        constexpr auto most_chunks = std::uint64_t{128};

        auto burst_of(std::uint64_t taps, std::uint64_t row) noexcept -> std::uint32_t {
            for (const auto count : {taps, row}) {
                if (count <= taps_of_a_burst) {
                    return static_cast<std::uint32_t>(count);
                }
            }

            return 1;
        }
    } // namespace

    auto convolve_plainly(backend::recorder& recorder, const nodes::convolve& node,
                          const backend::choice& choice, std::span<const backend::tensor> inputs,
                          const backend::tail& tail, const backend::tensor& result) -> backend::recorded {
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
        const auto row_of_taps = backend::parts(across.taps, across.apart);
        const auto taps = backend::parts(down.taps, down.apart) * row_of_taps;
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
            .function = std::to_underlying(backend::function_of(tail)),
            .adds_in_parts = choice.adds_in_parts,
        };
        const auto leak = backend::leak_of(tail, result.dtype);
        if (!leak) {
            return std::unexpected(leak.error());
        }

        const auto runs =
            backend::parts(result.extents[0] * down.pixels * across.pixels, plain::local_size.width);
        const auto units = std::uint64_t{down.phases} * across.phases * groups * (made / outputs);
        const auto grid = backend::grid_over(recorder.facts(), units, runs);
        const auto value = recorder.bind(operands[0]);
        const auto weights = recorder.bind(operands[1]);
        const auto bias = recorder.bind(operands.back());
        const auto factor = tail.factor.value_or(operands[0]);
        const auto addend = tail.addend.value_or(operands[0]);
        const auto bound_factor = recorder.bind(factor);
        const auto bound_addend = recorder.bind(addend);

        auto read = operands;
        read.append_range(std::array{factor, addend});

        return recorder.run(
            {.kernel = "convolve", .variant = choice.variant, .constants = constants.values()},
            plain::arrays{
                .value = value.range,
                .weight = weights.range,
                .bias = bias.range,
                .factor = bound_factor.range,
                .addend = bound_addend.range,
                .result = recorder.bind(result).range,
            },
            plain::constants{
                .row = grid.row,
                .pictures = static_cast<std::uint32_t>(result.extents[0]),
                .groups = groups,
                .from = extents_of<plain::extents>(taken, operands[0]),
                .to = extents_of<plain::extents>(made, result),
                .padding_down = down.padding,
                .padding_across = across.padding,
                .value = backend::operand_of<plain::operand>(operands[0], value),
                .weight = weights.offset,
                .bias = bias.offset,
                .bias_stride = static_cast<std::uint32_t>(operands.back().storage.strides[0]),
                .factor = bound_factor.offset,
                .factor_stride = backend::strides_of(factor)[1],
                .addend = backend::operand_of<plain::operand>(addend, bound_addend),
                .leak = std::bit_cast<std::array<std::uint32_t, 2>>(*leak),
            },
            grid.groups, read, result);
    }

    auto correlate_plainly(backend::recorder& recorder, const nodes::convolve& node,
                           const backend::choice& choice, std::span<const backend::tensor> pictures,
                           const backend::tensor& result) -> backend::recorded {
        const auto& options = node.options;
        const auto& small = pictures[0];
        const auto& large = pictures[1];
        const auto total = result.dtype == ml::dtype::float64 && choice.path != ml::path::converted
                               ? ml::dtype::float64
                               : ml::dtype::float32;

        const auto made = result.extents[0] / options.groups;
        const auto taken = result.extents[1];
        const auto outputs = std::min(made, most_channels_of_a_lane);
        const auto inputs = std::min(taken, most_channels_of_a_lane * bytes_of_a_sum * 8 / ml::bits(total));
        const auto shares = result.extents[2] * result.extents[3] * options.groups *
                            backend::parts(made, outputs) * backend::parts(taken, inputs);
        const auto runs =
            backend::parts(small.extents[0] * small.extents[2] * small.extents[3], summed::local_size.width);
        const auto runs_of_a_chunk =
            backend::parts(runs, std::min(backend::parts(fewest_groups, shares), most_chunks));
        const auto chunks = backend::parts(runs, runs_of_a_chunk);

        const auto sums = backend::pieces_of(recorder, total, chunks, result);
        if (!sums) {
            return std::unexpected(sums.error());
        }

        const auto constants = summed::specializations{
            .outputs = static_cast<std::uint32_t>(outputs),
            .inputs = static_cast<std::uint32_t>(inputs),
            .adds_in_parts = choice.adds_in_parts,
        };

        const auto grid = backend::grid_over(recorder.facts(), shares, chunks);
        const auto from_small = recorder.bind(small);
        const auto from_large = recorder.bind(large);

        const auto recorded = recorder.run(
            {.kernel = "correlate", .variant = choice.variant, .constants = constants.values()},
            summed::arrays{
                .small = from_small.range,
                .large = from_large.range,
                .result = recorder.bind(*sums).range,
            },
            summed::constants{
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
                .small = backend::operand_of<summed::operand>(small, from_small),
                .large = backend::operand_of<summed::operand>(large, from_large),
            },
            grid.groups, pictures, *sums);

        return recorded.and_then(
            [&] -> backend::recorded { return backend::add_up(recorder, *sums, result); });
    }
} // namespace rei::ml::backend
