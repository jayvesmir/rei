#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/pipeline.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/vk/detail/chain.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/matrices.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/detail/scaling.hpp"
#include "rei/ml/vk/kernels/chain.hpp"
#include "rei/ml/vk/kernels/convert.hpp"
#include "rei/ml/vk/kernels/largest_exponent.hpp"
#include "rei/ml/vk/kernels/reduce.hpp"

namespace rei::ml::vk::detail {
    namespace {
        namespace kernel = kernels::reduce;
        namespace exponent = kernels::largest_exponent;

        constexpr auto operation_id = 0U;
        constexpr auto rank_id = 1U;
        constexpr auto most_id = 2U;
        constexpr auto most_for_one_lane = 128U;
        static_assert(kernels::chain::specializations{}.most_joined == most_for_one_lane);
        constexpr auto exponents_of_a_burst = std::uint64_t{8};
        constexpr auto most_turns = std::uint64_t{16};
        constexpr auto most_elements = std::uint64_t{std::numeric_limits<std::uint32_t>::max()};

        using first_fold = std::function<
            auto(std::size_t axis, std::uint64_t pieces, const detail::tensor& target)->detail::recorded>;

        auto total_of(ml::dtype dtype, const detail::choice& choice) -> ml::dtype {
            if (choice.path != ml::path::hardware) {
                return ml::dtype::float32;
            }

            switch (dtype) {
            case ml::dtype::int8:
            case ml::dtype::int16:
                return ml::dtype::int32;
            case ml::dtype::uint8:
            case ml::dtype::uint16:
                return ml::dtype::uint32;
            default:
                return dtype;
            }
        }

        auto choice_of(nodes::reduction kind, ml::dtype dtype, ml::path path) -> detail::choice {
            return {
                .path = path,
                .variant = std::to_underlying(detail::variant_of<kernel::variant>(dtype, path)),
                .constants =
                    {
                        {operation_id, std::uint32_t{std::to_underlying(kind)}},
                        {most_id, most_for_one_lane},
                    },
            };
        }

        auto fold(detail::recorder& recorder, const detail::choice& choice, const detail::tensor& source,
                  std::size_t axis, std::uint64_t pieces, const detail::tensor& target) -> detail::recorded {
            auto starts = source;
            starts.extents[axis] = pieces;
            auto numbers = starts;
            std::ranges::fill(numbers.storage.strides, std::uint64_t{0});
            numbers.storage.strides[axis] = 1;

            const auto layout = detail::merged(std::array{starts, numbers});
            auto constants = choice.constants;
            constants.emplace_back(rank_id, static_cast<std::uint32_t>(layout.extents.size()));
            const auto pipeline = detail::pipeline_of<kernel::set_0, kernel::constants>(
                recorder, "reduce", static_cast<kernel::variant>(choice.variant), constants);
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto from = recorder.bind(source);
            const auto count = detail::elements(starts.extents);
            const auto grid = detail::grid_of(count, kernel::local_size.width);

            auto& pass = recorder.pass({&source, 1}, target);
            pass.bind(*pipeline);
            pass.push_descriptors(kernel::set_0{
                .source = from.range,
                .result = recorder.bind(target).range,
            });
            pass.push_constants(kernel::constants{
                .count = static_cast<std::uint32_t>(count),
                .row = grid.row,
                .extents = detail::words(layout.extents),
                .source = {.offset = from.offset, .strides = detail::words(layout.strides[0])},
                .piece = {.offset = 0, .strides = detail::words(layout.strides[1])},
                .folded = static_cast<std::uint32_t>(source.extents[axis]),
                .pieces = static_cast<std::uint32_t>(pieces),
                .stride = static_cast<std::uint32_t>(source.storage.strides[axis]),
            });
            pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

            return {};
        }

        auto search(detail::recorder& recorder, const detail::tensor& source, bool holds_exponents)
            -> std::expected<detail::tensor, rei::error> {
            const auto count = detail::elements(source.extents);
            const auto of_a_turn = std::uint64_t{exponent::local_size.width} * exponents_of_a_burst;
            const auto most_of_a_group = of_a_turn * most_turns;
            const auto left = count <= most_of_a_group ? 1 : most_of_a_group;
            const auto turns = detail::parts(count, left * of_a_turn);
            const auto groups = detail::parts(count, turns * of_a_turn);
            auto target = recorder.scratch(ml::dtype::uint32, {groups});
            if (!target) {
                return target;
            }

            const auto layout = detail::merged({&source, 1});
            const auto constants = exponent::specializations{
                .rank = static_cast<std::uint32_t>(layout.extents.size()),
                .holds_exponents = holds_exponents,
            };
            const auto pipeline = detail::pipeline_of<exponent::set_0, exponent::constants>(
                recorder, "largest_exponent", exponent::variant::float32, constants.values());
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto from = recorder.bind(source);
            auto& pass = recorder.pass({&source, 1}, *target);
            pass.bind(*pipeline);
            pass.push_descriptors(exponent::set_0{
                .source = from.range,
                .result = recorder.bind(*target).range,
            });
            pass.push_constants(exponent::constants{
                .count = static_cast<std::uint32_t>(count),
                .turns = static_cast<std::uint32_t>(turns),
                .extents = detail::words(layout.extents),
                .source = {.offset = from.offset, .strides = detail::words(layout.strides.front())},
            });
            pass.dispatch(static_cast<std::uint32_t>(groups), 1, 1);

            return target;
        }

        auto spread_over(const nodes::reduce& node, const std::vector<std::uint64_t>& extents,
                         detail::tensor result) -> detail::tensor {
            result.extents = extents;
            for (const auto axis : node.axes) {
                result.storage.strides[axis] = 0;
            }

            return result;
        }

        auto fold_all(detail::recorder& recorder, const nodes::reduce& node, const detail::choice& choice,
                      detail::tensor source, first_fold first, const detail::tensor& result)
            -> detail::recorded {
            auto layout = detail::merged(std::array{source, spread_over(node, source.extents, result)});
            source.extents = std::move(layout.extents);
            source.storage.strides = std::move(layout.strides[0]);
            const auto axes =
                std::views::iota(0uz, source.extents.size()) |
                std::views::filter([&](std::size_t axis) -> bool { return layout.strides[1][axis] == 0; }) |
                std::ranges::to<std::vector>();

            const auto most = std::uint64_t{
                std::ranges::find(choice.constants, most_id, &gpu::vk::specialization::id)->bits,
            };
            const auto total = total_of(result.dtype, choice);
            const auto count = detail::elements(result.extents);
            auto stage = choice;
            while (detail::elements(source.extents) > count) {
                const auto axis = *std::ranges::max_element(
                    axes, {}, [&](std::size_t each) -> std::uint64_t { return source.extents[each]; });
                const auto pieces = (source.extents[axis] + most - 1) / most;

                auto extents = source.extents;
                extents[axis] = pieces;
                const auto target = total == result.dtype && detail::elements(extents) == count
                                        ? std::expected<detail::tensor, rei::error>{result}
                                        : recorder.scratch(total, std::move(extents));
                if (!target) {
                    return std::unexpected(target.error());
                }
                const auto folded = first ? std::exchange(first, {})(axis, pieces, *target)
                                          : fold(recorder, stage, source, axis, pieces, *target);
                if (!folded) {
                    return folded;
                }

                source = *target;
                stage.variant =
                    std::to_underlying(detail::variant_of<kernel::variant>(total, ml::path::hardware));
            }

            return total == result.dtype ? detail::recorded{} : detail::convert(recorder, source, result);
        }
    } // namespace

    auto choose(const detail::facts& facts, const nodes::reduce& node, const ml::array& array)
        -> detail::chosen {
        const auto dtype = array.dtype();
        const auto& source = ml::detail::operation::of(array).inputs().front();
        if (detail::elements(source.shape().extents()) > most_elements) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("a kernel counts {} elements at most", most_elements),
            });
        }

        auto path = detail::arithmetic(facts, dtype);
        if (dtype == ml::dtype::float16 && node.kind == nodes::reduction::sum) {
            path = detail::word_variant_of<kernels::convert::variant>(facts, dtype)
                       .transform([](auto) -> ml::path { return ml::path::generic; });
        }

        return path.transform(
            [&](ml::path chosen) -> detail::choice { return choice_of(node.kind, dtype, chosen); });
    }

    auto record(detail::recorder& recorder, const nodes::reduce& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded {
        return fold_all(recorder, node, choice, inputs.front(), {}, result);
    }

    auto record(detail::recorder& recorder, const detail::chain& chain, const nodes::reduce& node,
                const detail::choice& choice, std::span<const detail::tensor> inputs,
                const detail::tensor& result) -> detail::recorded {
        const auto& extents = inputs.front().extents;
        const auto made = detail::tensor{
            .dtype = result.dtype,
            .extents = extents,
            .storage = {.strides = *ml::shape{extents}.strides()},
        };
        auto operands = std::vector{made, spread_over(node, extents, result)};
        const auto alone = detail::merged(operands);
        operands.append_range(inputs);
        auto layout = detail::merged(operands);
        if (layout.extents != alone.extents) {
            const auto between = recorder.scratch(result.dtype, extents);
            if (!between) {
                return std::unexpected(between.error());
            }

            return detail::record(recorder, chain, inputs, *between).and_then([&] -> detail::recorded {
                return detail::record(recorder, node, choice, {&*between, 1}, result);
            });
        }

        layout.strides.erase(layout.strides.begin(), layout.strides.begin() + 2);
        const auto first = [&](std::size_t axis, std::uint64_t pieces,
                               const detail::tensor& target) -> detail::recorded {
            return detail::fold(recorder, chain, inputs, layout,
                                {.kind = node.kind, .axis = axis, .pieces = pieces}, target);
        };

        return fold_all(recorder, node, choice, made, first, result);
    }

    auto largest_exponents(detail::recorder& recorder, std::span<const detail::tensor> sources)
        -> std::expected<std::vector<detail::tensor>, rei::error> {
        auto found = std::ranges::to<std::vector>(sources);
        for (const auto holds_exponents : {false, true}) {
            for (auto& source : found) {
                if (holds_exponents && detail::elements(source.extents) == 1) {
                    continue;
                }

                auto target = search(recorder, source, holds_exponents);
                if (!target) {
                    return std::unexpected(std::move(target).error());
                }
                source = std::move(*target);
            }
        }

        return found;
    }

    auto add_up(detail::recorder& recorder, const detail::tensor& parts, detail::tensor result)
        -> detail::recorded {
        auto choice = choice_of(nodes::reduction::sum, parts.dtype, ml::path::hardware);
        if (parts.dtype != result.dtype) {
            choice.path = ml::path::converted;
        }
        result.extents.insert(result.extents.begin(), 1);
        result.storage.strides.insert(result.storage.strides.begin(), 0);

        return detail::record(recorder, nodes::reduce{.kind = nodes::reduction::sum, .axes = {0}}, choice,
                              {&parts, 1}, result);
    }
} // namespace rei::ml::vk::detail
