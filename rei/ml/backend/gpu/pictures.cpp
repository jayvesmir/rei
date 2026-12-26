#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <span>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels/resize.hpp"
#include "rei/ml/backend/gpu/kernels/resize_slope.hpp"
#include "rei/ml/backend/gpu/kernels/sample.hpp"
#include "rei/ml/backend/gpu/kernels/sample_positions.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/scatter.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"

namespace rei::ml::backend {
    namespace {
        constexpr auto longest_side = std::uint64_t{1} << 23U;

        template <typename VariantType>
        auto interpolation(const backend::facts& facts, ml::dtype dtype, std::uint64_t side)
            -> backend::chosen {
            if (side > longest_side) {
                return std::unexpected(rei::error{
                    ml::error_code::too_large,
                    std::format("a picture has at most {} pixels an axis, float32 places no half ones beyond",
                                longest_side),
                });
            }

            return backend::arithmetic_choice<VariantType>(facts, dtype);
        }

        auto gather(backend::recorder& recorder, kernels::resize_slope::variant variant,
                    const backend::tensor& source, std::size_t axis, ml::dtype total,
                    const backend::tensor& result) -> backend::recorded {
            namespace kernel = kernels::resize_slope;

            constexpr auto most_for_one_lane = 1024U;
            const auto down = axis == 2;
            const auto size = result.extents[axis];
            const auto readers = source.extents[axis];
            const auto turns = backend::parts((2 * readers / size) + 8, most_for_one_lane);
            const auto target = backend::pieces_of(recorder, total, turns, result);
            if (!target) {
                return std::unexpected(target.error());
            }

            const auto constants = kernel::specializations{
                .down = down,
                .pack = down ? 8U : 1U,
                .reach = most_for_one_lane,
            };

            const auto strides = backend::strides_of(source);
            const auto from = recorder.bind(source);
            const auto planes = result.extents[0] * result.extents[1];
            const auto pieces = backend::parts(result.extents[3], constants.pack);
            const auto loop =
                backend::loop_over(turns * planes * result.extents[2] * pieces, kernel::local_size.width);

            const auto recorded = recorder.run(
                {
                    .kernel = "resize_slope",
                    .variant = std::to_underlying(variant),
                    .constants = constants.values(),
                },
                kernel::arrays{
                    .source = from.range,
                    .result = recorder.bind(*target).range,
                },
                kernel::constants{
                    .count = loop.count,
                    .row = loop.row,
                    .planes = static_cast<std::uint32_t>(planes),
                    .channels = static_cast<std::uint32_t>(result.extents[1]),
                    .height = static_cast<std::uint32_t>(result.extents[2]),
                    .width = static_cast<std::uint32_t>(result.extents[3]),
                    .pieces = static_cast<std::uint32_t>(pieces),
                    .offset = from.offset,
                    .batch = strides[0],
                    .channel = strides[1],
                    .rows = down ? 0U : strides[2],
                    .columns = down ? strides[3] : 0U,
                    .stride = strides[axis],
                    .readers = static_cast<std::uint32_t>(readers),
                    .size = static_cast<std::uint32_t>(size),
                    .ratio = static_cast<float>(static_cast<double>(size) / static_cast<double>(readers)),
                    .inverse = static_cast<float>(static_cast<double>(readers) / static_cast<double>(size)),
                },
                loop.groups, {&source, 1}, *target);

            return recorded.and_then(
                [&] -> backend::recorded { return backend::add_up(recorder, *target, result); });
        }

        auto resize(backend::recorder& recorder, const backend::choice& choice, const backend::tensor& source,
                    const backend::tensor& result) -> backend::recorded {
            namespace kernel = kernels::resize;

            const auto strides = backend::strides_of(source);
            const auto columns = source.extents[3];
            const auto width = result.extents[3];

            constexpr auto most_pixels = 8U;
            const auto reach = backend::parts((most_pixels - 1) * columns, width) + 2;
            const auto shares = ml::bits(result.dtype) == 16 && 2 * columns <= width && reach <= columns;
            const auto pack = shares ? most_pixels : 4U;
            const auto constants = kernel::specializations{
                .pack = pack,
                .reach = shares ? static_cast<std::uint32_t>(reach) : 0U,
                .whole = width % pack == 0,
                .adjacent = strides[3] == 1,
            };

            const auto axis_of = [&](std::size_t axis) -> kernel::axis {
                const auto size = source.extents[axis];
                return {
                    .size = static_cast<std::uint32_t>(size),
                    .stride = strides[axis],
                    .ratio = static_cast<float>(static_cast<double>(size) /
                                                static_cast<double>(result.extents[axis])),
                };
            };
            const auto from = recorder.bind(source);
            const auto planes = result.extents[0] * result.extents[1];
            const auto lines = planes * result.extents[2];
            const auto row = std::min<std::uint64_t>(lines, recorder.facts().most_groups[1]);

            return recorder.run(
                {.kernel = "resize", .variant = choice.variant, .constants = constants.values()},
                kernel::arrays{
                    .source = from.range,
                    .result = recorder.bind(result).range,
                },
                kernel::constants{
                    .planes = static_cast<std::uint32_t>(planes),
                    .channels = static_cast<std::uint32_t>(result.extents[1]),
                    .height = static_cast<std::uint32_t>(result.extents[2]),
                    .width = static_cast<std::uint32_t>(width),
                    .row = static_cast<std::uint32_t>(row),
                    .offset = from.offset,
                    .batch = strides[0],
                    .channel = strides[1],
                    .rows = axis_of(2),
                    .columns = axis_of(3),
                },
                {
                    static_cast<std::uint32_t>(backend::parts(width, kernel::local_size.width * pack)),
                    static_cast<std::uint32_t>(row),
                    static_cast<std::uint32_t>(backend::parts(lines, row)),
                },
                {&source, 1}, result);
        }

        auto resize_back(backend::recorder& recorder, const backend::choice& choice,
                         const backend::tensor& slope, const backend::tensor& result) -> backend::recorded {
            using kernels::resize_slope::variant;

            const auto kind = static_cast<variant>(choice.variant);
            const auto total = kind == variant::float64 ? ml::dtype::float64 : ml::dtype::float32;
            const auto axis = result.extents[2] <= slope.extents[2] ? 2uz : 3uz;
            auto extents = slope.extents;
            extents[axis] = result.extents[axis];
            const auto between = recorder.scratch(total, std::move(extents));
            if (!between) {
                return std::unexpected(between.error());
            }

            return gather(recorder, kind, slope, axis, total, *between).and_then([&] -> backend::recorded {
                return gather(recorder, backend::variant_of<variant>(total, ml::path::hardware), *between,
                              5 - axis, total, result);
            });
        }

        auto sample(backend::recorder& recorder, kernels::sample::variant variant,
                    const backend::tensor& source, const backend::tensor& positions,
                    const backend::tensor& picture, const backend::tensor& result, float unit = 1)
            -> backend::recorded {
            namespace kernel = kernels::sample;

            constexpr auto most_channels = std::uint64_t{4};
            const auto [batches, channels, height, width] =
                std::array{result.extents[0], result.extents[1], positions.extents[2], positions.extents[3]};
            const auto pixels = backend::words(picture.extents);
            const auto constants = kernel::specializations{
                .depth = static_cast<std::uint32_t>(std::min(channels, most_channels)),
            };

            const auto from_source = recorder.bind(source);
            const auto from_positions = recorder.bind(positions);
            const auto across = backend::parts(width, kernel::local_size.width);
            const auto down = backend::parts(height, kernel::local_size.height);
            const auto layers = batches * backend::parts(channels, constants.depth);
            const auto grid = backend::grid_over(recorder.facts(), layers * down, across);

            return recorder.run(
                {
                    .kernel = "sample",
                    .variant = std::to_underlying(variant),
                    .constants = constants.values(),
                },
                kernel::arrays{
                    .source = from_source.range,
                    .positions = from_positions.range,
                    .result = recorder.bind(result).range,
                },
                kernel::constants{
                    .batches = static_cast<std::uint32_t>(batches),
                    .channels = static_cast<std::uint32_t>(channels),
                    .height = static_cast<std::uint32_t>(height),
                    .width = static_cast<std::uint32_t>(width),
                    .row = grid.row,
                    .across = static_cast<std::uint32_t>(across),
                    .down = static_cast<std::uint32_t>(down),
                    .source_height = pixels[2],
                    .source_width = pixels[3],
                    .source = backend::operand_of<kernel::operand>(source, from_source),
                    .positions = backend::operand_of<kernel::operand>(positions, from_positions),
                    .unit = unit,
                },
                grid.groups, std::array{source, positions}, result);
        }

        auto sample_back(backend::recorder& recorder, const backend::choice& choice,
                         const backend::tensor& slope, const backend::tensor& positions,
                         const backend::tensor& result) -> backend::recorded {
            const auto variant = static_cast<kernels::sample::variant>(choice.variant);
            const auto summing = variant == kernels::sample::variant::scatter_whole
                                     ? backend::summing::whole
                                     : backend::summing::floating;
            const auto sums = backend::begin_sums(recorder, summing, slope,
                                                  positions.extents[2] * positions.extents[3], result);
            if (!sums) {
                return std::unexpected(sums.error());
            }

            return sample(recorder, variant, sums->shares, positions, result, sums->totals, sums->unit)
                .and_then(
                    [&] -> backend::recorded { return backend::end_sums(recorder, summing, *sums, result); });
        }

        auto slope_of_positions(backend::recorder& recorder, const backend::choice& choice,
                                std::span<const backend::tensor> inputs, const backend::tensor& result)
            -> backend::recorded {
            namespace kernel = kernels::sample_positions;

            constexpr auto most_for_one_lane = 1024U;
            const auto& slopes = inputs[0];
            const auto& source = inputs[1];
            const auto& positions = inputs[2];
            const auto batches = result.extents[0];
            const auto channels = source.extents[1];
            const auto turns = backend::parts(channels, most_for_one_lane);
            const auto target = backend::pieces_of(recorder, result.dtype, turns, result);
            if (!target) {
                return std::unexpected(target.error());
            }

            const auto places = backend::words(result.extents);
            const auto pixels = backend::words(source.extents);
            const auto from_slopes = recorder.bind(slopes);
            const auto from_source = recorder.bind(source);
            const auto from_positions = recorder.bind(positions);
            const auto across = backend::parts(result.extents[3], kernel::local_size.width);
            const auto down = backend::parts(result.extents[2], kernel::local_size.height);
            const auto grid = backend::grid_over(recorder.facts(), turns * batches * down, across);

            const auto recorded = recorder.run(
                {
                    .kernel = "sample_positions",
                    .variant = choice.variant,
                    .constants = kernel::specializations{.reach = most_for_one_lane}.values(),
                },
                kernel::arrays{
                    .slopes = from_slopes.range,
                    .source = from_source.range,
                    .positions = from_positions.range,
                    .result = recorder.bind(*target).range,
                },
                kernel::constants{
                    .batches = static_cast<std::uint32_t>(batches),
                    .channels = static_cast<std::uint32_t>(channels),
                    .height = places[2],
                    .width = places[3],
                    .row = grid.row,
                    .across = static_cast<std::uint32_t>(across),
                    .down = static_cast<std::uint32_t>(down),
                    .source_height = pixels[2],
                    .source_width = pixels[3],
                    .slopes = backend::operand_of<kernel::operand>(slopes, from_slopes),
                    .source = backend::operand_of<kernel::operand>(source, from_source),
                    .positions = backend::operand_of<kernel::operand>(positions, from_positions),
                },
                grid.groups, inputs, *target);

            return recorded.and_then(
                [&] -> backend::recorded { return backend::add_up(recorder, *target, result); });
        }
    } // namespace

    auto choose(const backend::facts& facts, const nodes::resize& node, const ml::array& array)
        -> backend::chosen {
        const auto source = ml::detail::operation::of(array).inputs().front().shape().extents();
        const auto result = array.shape().extents();

        const auto side = std::max({source[2], source[3], result[2], result[3]});

        if (node.target == nodes::role::result) {
            return interpolation<kernels::resize::variant>(facts, array.dtype(), side);
        }

        return backend::check_words(facts, array.dtype()).and_then([&] -> backend::chosen {
            return interpolation<kernels::resize_slope::variant>(facts, array.dtype(), side);
        });
    }

    auto record(backend::recorder& recorder, const nodes::resize& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded {
        return node.target == nodes::role::result ? resize(recorder, choice, inputs[0], result)
                                                  : resize_back(recorder, choice, inputs[0], result);
    }

    auto choose(const backend::facts& facts, const nodes::sample& node, const ml::array& array)
        -> backend::chosen {
        const auto inputs = ml::detail::operation::of(array).inputs();
        const auto dtype = inputs[0].dtype();
        const auto longest_of = [](const ml::array& picture) -> std::uint64_t {
            return std::ranges::max(picture.shape().extents().last<2>());
        };

        switch (node.target) {
        case nodes::role::result:
            return interpolation<kernels::sample::variant>(facts, dtype, longest_of(inputs[0]));
        case nodes::role::second:
            return interpolation<kernels::sample_positions::variant>(facts, dtype, longest_of(inputs[1]));
        case nodes::role::first:
            break;
        }

        const auto summing = backend::choose_summing(facts, "the slope for a sampled picture", dtype,
                                                     backend::elements(array.shape().extents()),
                                                     backend::elements(inputs[0].shape().extents()));
        if (!summing) {
            return std::unexpected(summing.error());
        }

        using kernels::sample::variant;

        return interpolation<variant>(facts, dtype, longest_of(array))
            .transform([&](backend::choice choice) -> backend::choice {
                choice.path = backend::path_of(*summing, dtype);
                choice.variant = std::to_underlying(
                    *summing == backend::summing::whole ? variant::scatter_whole : variant::scatter);
                return choice;
            });
    }

    auto record(backend::recorder& recorder, const nodes::sample& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded {
        switch (node.target) {
        case nodes::role::result:
            return sample(recorder, static_cast<kernels::sample::variant>(choice.variant), inputs[0],
                          inputs[1], inputs[0], result);
        case nodes::role::first:
            return sample_back(recorder, choice, inputs[0], inputs[1], result);
        case nodes::role::second:
            return slope_of_positions(recorder, choice, inputs, result);
        }

        std::unreachable();
    }
} // namespace rei::ml::backend
