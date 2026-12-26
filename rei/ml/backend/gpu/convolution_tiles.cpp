#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/convolution.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/kernels/convolve_tiles.hpp"
#include "rei/ml/backend/gpu/matrices.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/rules.hpp"
#include "rei/ml/backend/gpu/scaling.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/tails.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml::backend {
    namespace {
        namespace tiled = kernels::convolve_tiles;

        constexpr auto most_subgroups = std::uint64_t{32};
        constexpr auto most_tiles = std::uint64_t{2};
        constexpr auto pixels_of_a_store = 8U;
        constexpr auto fewest_pixels_of_a_tall = std::uint64_t{2048};
        constexpr auto tiled_taps_of_a_burst = 32U;
        constexpr auto longest_tile = std::uint64_t{std::numeric_limits<std::uint32_t>::max()};

        struct reach {
            std::uint64_t taps;
            std::uint64_t gap;
            std::uint64_t step;
            std::uint64_t spread;
            std::int64_t low;
        };

        struct work {
            backend::reach down;
            backend::reach across;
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
            backend::cover down;
            backend::cover across;
            bool gathered;
            std::uint32_t subgroups;
            std::uint32_t steps;
        };

        auto reach_of(const backend::convolved_axis& axis, bool is_transposed) -> backend::reach {
            if (!is_transposed) {
                return {
                    .taps = axis.taps,
                    .gap = axis.dilation,
                    .step = axis.stride,
                    .spread = 0,
                    .low = -std::int64_t{axis.padding},
                };
            }

            const auto taps = backend::parts(axis.taps, axis.apart);
            const auto gap = std::uint64_t{axis.dilation} * axis.apart / axis.stride;
            const auto back = std::uint64_t{std::min(axis.apart, axis.taps) - 1} * axis.dilation;
            const auto high = backend::parts(axis.padding, axis.stride);
            const auto behind = back > axis.padding ? (back - axis.padding) / axis.stride : 0;
            const auto ahead = back > axis.padding ? 0 : backend::parts(axis.padding - back, axis.stride);

            return {
                .taps = taps,
                .gap = gap,
                .step = 1,
                .spread = high + behind - ahead,
                .low =
                    static_cast<std::int64_t>(ahead) - static_cast<std::int64_t>(behind + ((taps - 1) * gap)),
            };
        }

        auto cells_of(const backend::reach& reach, std::uint64_t pixels, std::uint64_t band, bool gathered)
            -> std::pair<std::uint64_t, bool> {
            const auto spread = gathered ? reach.spread : 0;
            const auto joined = ((pixels - 1) * reach.step) + ((band - 1) * reach.gap) + 1 + spread;
            const auto separate = band * (pixels + spread);

            return {std::min(joined, separate), joined <= separate};
        }

        auto portions_of(const backend::facts& facts, const backend::convolution_tiling& tiling,
                         std::uint32_t lanes, const backend::work& work) -> backend::portions {
            const auto width = std::uint64_t{ml::bits(tiling.dtype)} / 8;
            const auto width_of_a_result = std::uint64_t{ml::bits(tiling.result)} / 8;
            const auto shared = facts.shared_memory;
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
                band = backend::parts(band, 2);
            }

            const auto box = box_of(rows, columns, gathered);
            const auto most_boxed = std::max(tiling.largest_box.value_or(shared), box);
            const auto subgroups = backend::evenly(gathered ? work.units * work.phases : work.units,
                                                   std::min({
                                                       most_subgroups,
                                                       backend::subgroups_within(facts, lanes),
                                                       (shared - box) / of_a_subgroup,
                                                   }));
            const auto cover_of = [&](const backend::reach& reach, std::uint64_t pixels,
                                      std::uint64_t band) -> backend::cover {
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
                .steps = static_cast<std::uint32_t>(backend::evenly(
                    work.steps, std::min(shared - (subgroups * of_a_subgroup), most_boxed) / box)),
            };
        }

        auto tiles_of(const nodes::convolve& node, std::span<const std::uint64_t> weight, std::uint64_t side)
            -> std::vector<std::uint64_t> {
            const auto is_transposed = node.target == nodes::role::first;
            const auto outputs = backend::parts(weight[is_transposed ? 1 : 0], side);
            const auto inputs = backend::parts(weight[is_transposed ? 0 : 1], side);
            const auto of_a_unit = std::min(outputs, most_tiles);

            return {backend::parts(outputs, of_a_unit) * of_a_unit, inputs, weight[2], weight[3], side, side};
        }

        auto laid_in_tiles(backend::recorder& recorder, const nodes::convolve& node, backend::tensor weight,
                           std::uint64_t side) -> std::expected<backend::tensor, rei::error> {
            const auto output_axis = node.target == nodes::role::first ? 1uz : 0uz;
            const auto input_axis = 1 - output_axis;
            const auto extents = std::ranges::to<backend::extents>(tiles_of(node, weight.extents, side));

            auto whole = weight.extents;
            whole[output_axis] = extents[0] * side;
            whole[input_axis] = extents[1] * side;
            if (whole != weight.extents) {
                auto filled = backend::copied(recorder, weight, std::move(whole));
                if (!filled) {
                    return filled;
                }
                weight = std::move(*filled);
                recorder.ready({&weight, 1});
            }

            const auto& strides = weight.storage.strides;
            const auto outputs = strides[output_axis];
            const auto inputs = strides[input_axis];
            weight.extents = extents;
            weight.storage.strides = {outputs * side, inputs * side, strides[2], strides[3], outputs, inputs};

            return backend::copied(recorder, weight, extents);
        }

        auto work_of(const nodes::convolve& node, const backend::convolved_axis& down,
                     const backend::convolved_axis& across, std::span<const std::uint64_t> tiles)
            -> backend::work {
            const auto is_transposed = node.target == nodes::role::first;
            const auto tiles_of_a_unit = std::min(tiles[0], most_tiles);

            return {
                .down = reach_of(down, is_transposed),
                .across = reach_of(across, is_transposed),
                .phases = std::uint64_t{down.phases} * across.phases,
                .units = tiles[0] / tiles_of_a_unit,
                .tiles = tiles_of_a_unit,
                .steps = tiles[1],
            };
        }
    } // namespace

    auto convolve_in_tiles(backend::recorder& recorder, const nodes::convolve& node,
                           const backend::choice& choice, std::vector<backend::tensor> operands,
                           const backend::scaling& scaling, const backend::tail& tail,
                           const backend::tensor& result) -> backend::recorded {
        const auto& tiling = backend::convolution_tiling_of(recorder.facts(), choice);
        auto weight = laid_in_tiles(recorder, node, operands[1], tiling.side);
        if (!weight) {
            return std::unexpected(std::move(weight).error());
        }
        operands[1] = std::move(*weight);

        const auto lanes = *choice.lanes;
        const auto is_transposed = node.target == nodes::role::first;
        const auto& tiles = operands[1].extents;
        const auto down = backend::axis_of(node, 0, tiles[2], result.extents[2]);
        const auto across = backend::axis_of(node, 1, tiles[3], result.extents[3]);
        const auto work = work_of(node, down, across, tiles);
        const auto portions = portions_of(recorder.facts(), tiling, lanes, work);
        const auto unrolled = tiling.side == 16 ? tiled_taps_of_a_burst : 1U;

        const auto joined = backend::operands_of(tail, operands[0], result.dtype);
        if (!joined) {
            return std::unexpected(joined.error());
        }

        const auto& [factor, addend, function, leak] = *joined;
        const auto constants = tiled::specializations{
            .lanes = lanes,
            .subgroups = portions.subgroups,
            .tiles = static_cast<std::uint32_t>(work.tiles),
            .transposed = is_transposed,
            .biased = operands.size() == 3,
            .filled_up = operands[0].extents[1] % tiling.side == 0,
            .straight = !is_transposed && result.extents[3] % pixels_of_a_store == 0,
            .steps = portions.steps,
            .rounds = static_cast<std::uint32_t>(backend::parts(work.steps, portions.steps)),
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
            .burst = backend::largest_part(portions.across.band, std::max(unrolled / portions.down.band, 1U)),
            .scaled = !scaling.exponents.empty(),
            .top = scaling.top,
            .hides_nan = scaling.hides_nan,
            .has_factor = tail.factor.has_value(),
            .has_addend = tail.addend.has_value(),
            .function = std::to_underlying(function),
        };
        const auto blocks = result.extents[0] * backend::parts(down.pixels, tiling.lines) *
                            backend::parts(across.pixels, tiling.side);
        const auto turns = portions.gathered ? backend::parts(work.phases * work.units, portions.subgroups)
                                             : work.phases * backend::parts(work.units, portions.subgroups);
        const auto grid = backend::grid_over(recorder.facts(), turns, blocks);
        const auto value = recorder.bind(operands[0]);
        const auto bias = recorder.bind(operands.back());
        const auto exponents = scaling.exponents.empty() ? std::span{operands} : std::span{scaling.exponents};
        const auto bound_factor = recorder.bind(factor);
        const auto bound_addend = recorder.bind(addend);
        recorder.ready(exponents);

        auto read = std::ranges::to<std::vector>(operands);
        read.append_range(std::array{factor, addend});

        return recorder.run(
            {
                .kernel = "convolve_tiles",
                .variant = tiling.variant,
                .constants = constants.values(),
                .lanes = lanes,
            },
            tiled::arrays{
                .value = value.range,
                .weight = recorder.bind(operands[1]).range,
                .value_exponent = recorder.bind(exponents.front()).range,
                .weight_exponent = recorder.bind(exponents.back()).range,
                .bias = bias.range,
                .factor = bound_factor.range,
                .addend = bound_addend.range,
                .result = recorder.bind(result).range,
            },
            tiled::constants{
                .row = grid.row,
                .pictures = static_cast<std::uint32_t>(result.extents[0]),
                .from = extents_of<tiled::extents>(operands[0].extents[1], operands[0]),
                .to = extents_of<tiled::extents>(result.extents[1], result),
                .padding_down = down.padding,
                .padding_across = across.padding,
                .low_down = static_cast<std::uint32_t>(work.down.low),
                .low_across = static_cast<std::uint32_t>(work.across.low),
                .value = backend::operand_of<tiled::operand>(operands[0], value),
                .bias = bias.offset,
                .bias_stride = static_cast<std::uint32_t>(operands.back().storage.strides[0]),
                .factor = bound_factor.offset,
                .factor_stride = backend::strides_of(factor)[1],
                .addend = backend::operand_of<tiled::operand>(addend, bound_addend),
                .leak = static_cast<float>(leak),
                .stores_tiles = tail.factor || tail.addend || tail.function ? 0U : 1U,
            },
            grid.groups, read, result);
    }

    auto tiled_candidates(const backend::facts& facts, const nodes::convolve& node, const ml::array& array)
        -> std::vector<backend::candidate> {
        const auto& options = node.options;
        if (options.groups != 1) {
            return {};
        }

        const auto inputs = ml::detail::operation::of(array).inputs();
        const auto dtype = options.multiply_in.value_or(inputs[0].dtype());
        const auto result = options.multiply_in ? ml::dtype::float32 : array.dtype();
        const auto weight = inputs[1].shape().extents();
        const auto extents = array.shape().extents();
        const auto down = backend::axis_of(node, 0, weight[2], extents[2]);
        const auto across = backend::axis_of(node, 1, weight[3], extents[3]);
        const auto pixels = extents[0] * down.pixels * across.pixels;
        const auto is_transposed = node.target == nodes::role::first;
        const auto taps = backend::parts(down.taps, down.apart) * backend::parts(across.taps, across.apart);
        if (options.multiply_in == ml::dtype::int8 &&
            taps * weight[is_transposed ? 0 : 1] > most_products_in_int8) {
            return {};
        }

        const auto stride = std::uint64_t{std::ranges::max(options.stride)};
        const auto is_tall = pixels >= fewest_pixels_of_a_tall && (is_transposed || stride == 1);
        const auto fits = [&](const backend::convolution_tiling& tiling) -> bool {
            if (tiling.dtype != dtype || tiling.result != result) {
                return false;
            }

            const auto elements = ml::shape{tiles_of(node, weight, tiling.side)}.elements();

            return (!is_transposed || stride * tiling.side <= longest_tile) &&
                   backend::multiplies(facts, tiling.side, dtype, tiling.sum, result) && elements &&
                   *elements <= facts.largest_buffer * 8 / ml::bits(dtype);
        };

        auto usable = facts.rules.convolutions | std::views::filter(fits) | std::ranges::to<std::vector>();
        std::ranges::stable_partition(usable, [&](const backend::convolution_tiling& tiling) -> bool {
            return is_tall || tiling.lines == 1;
        });

        auto found = std::vector<backend::candidate>{};
        for (const auto& tiling : usable) {
            for (const auto lanes : backend::lanes_of(facts, tiling.lanes)) {
                found.push_back(backend::tiled_candidate("convolve_tiles", tiling.variant, lanes));
            }
        }

        return found;
    }

    auto convolution_tiling_of(const backend::facts& facts, const backend::choice& choice)
        -> const backend::convolution_tiling& {
        return *std::ranges::find(facts.rules.convolutions, choice.variant, &convolution_tiling::variant);
    }

    auto pays_on_tiles(const backend::convolution_tiling& tiling, const nodes::convolve& node,
                       const ml::array& array) -> bool {
        const auto weight = ml::detail::operation::of(array).inputs()[1].shape().extents();
        const auto extents = array.shape().extents();
        const auto down = backend::axis_of(node, 0, weight[2], extents[2]);
        const auto across = backend::axis_of(node, 1, weight[3], extents[3]);
        const auto tiles = tiles_of(node, weight, tiling.side)[0] * down.phases * across.phases;
        const auto places =
            backend::rounded_up(down.pixels, tiling.lines) * backend::rounded_up(across.pixels, tiling.side);
        const auto& most = tiling.most_places_of_a_pixel;

        return tiles >= tiling.fewest_tiles && (!most || places <= *most * down.pixels * across.pixels);
    }
} // namespace rei::ml::backend
