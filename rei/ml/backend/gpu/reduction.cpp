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
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/chain.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels/chain.hpp"
#include "rei/ml/backend/gpu/kernels/largest_exponent.hpp"
#include "rei/ml/backend/gpu/kernels/reduce.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"

namespace rei::ml::backend {
    namespace {
        namespace kernel = kernels::reduce;
        namespace exponent = kernels::largest_exponent;

        constexpr auto most_for_one_lane = std::uint64_t{kernel::specializations{}.most};
        static_assert(kernels::chain::specializations{}.most_joined == most_for_one_lane);
        constexpr auto exponents_of_a_burst = std::uint64_t{exponent::specializations{}.burst};
        constexpr auto most_turns = std::uint64_t{16};
        constexpr auto most_elements = std::uint64_t{std::numeric_limits<std::uint32_t>::max()};

        using first_fold = std::function<
            auto(std::size_t axis, std::uint64_t pieces, const backend::tensor& target)->backend::recorded>;

        auto total_of(ml::dtype dtype, const backend::choice& choice) -> ml::dtype {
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

        auto choice_of(ml::dtype dtype, ml::path path) -> backend::choice {
            return {
                .path = path,
                .variant = std::to_underlying(backend::variant_of<kernel::variant>(dtype, path)),
            };
        }

        auto fold(backend::recorder& recorder, nodes::reduction kind, kernel::variant variant,
                  const backend::tensor& source, std::size_t axis, std::uint64_t pieces,
                  const backend::tensor& target) -> backend::recorded {
            auto starts = source;
            starts.extents[axis] = pieces;
            auto numbers = starts;
            std::ranges::fill(numbers.storage.strides, std::uint64_t{0});
            numbers.storage.strides[axis] = 1;

            const auto layout = backend::merged(std::array{starts, numbers});
            const auto constants = kernel::specializations{
                .chosen = std::to_underlying(kind),
                .rank = static_cast<std::uint32_t>(layout.extents.size()),
            };

            const auto from = recorder.bind(source);
            const auto count = backend::elements(starts.extents);
            const auto grid = backend::grid_of(count, kernel::local_size.width);

            return recorder.run(
                {
                    .kernel = "reduce",
                    .variant = std::to_underlying(variant),
                    .constants = constants.values(),
                },
                kernel::arrays{
                    .source = from.range,
                    .result = recorder.bind(target).range,
                },
                kernel::constants{
                    .count = static_cast<std::uint32_t>(count),
                    .row = grid.row,
                    .extents = backend::words(layout.extents),
                    .source = {.offset = from.offset, .strides = backend::words(layout.strides[0])},
                    .piece = {.offset = 0, .strides = backend::words(layout.strides[1])},
                    .folded = static_cast<std::uint32_t>(source.extents[axis]),
                    .pieces = static_cast<std::uint32_t>(pieces),
                    .stride = static_cast<std::uint32_t>(source.storage.strides[axis]),
                },
                grid.groups, {&source, 1}, target);
        }

        auto search(backend::recorder& recorder, const backend::tensor& source, bool holds_exponents)
            -> std::expected<backend::tensor, rei::error> {
            const auto count = backend::elements(source.extents);
            const auto of_a_turn = std::uint64_t{exponent::local_size.width} * exponents_of_a_burst;
            const auto most_of_a_group = of_a_turn * most_turns;
            const auto left = count <= most_of_a_group ? 1 : most_of_a_group;
            const auto turns = backend::parts(count, left * of_a_turn);
            const auto groups = backend::parts(count, turns * of_a_turn);
            auto target = recorder.scratch(ml::dtype::uint32, {groups});
            if (!target) {
                return target;
            }

            const auto layout = backend::merged({&source, 1});
            const auto constants = exponent::specializations{
                .rank = static_cast<std::uint32_t>(layout.extents.size()),
                .holds_exponents = holds_exponents,
            };
            const auto from = recorder.bind(source);
            const auto recorded = recorder.run(
                {
                    .kernel = "largest_exponent",
                    .variant = std::to_underlying(exponent::variant::float32),
                    .constants = constants.values(),
                },
                exponent::arrays{
                    .source = from.range,
                    .result = recorder.bind(*target).range,
                },
                exponent::constants{
                    .count = static_cast<std::uint32_t>(count),
                    .turns = static_cast<std::uint32_t>(turns),
                    .extents = backend::words(layout.extents),
                    .source = {.offset = from.offset, .strides = backend::words(layout.strides.front())},
                },
                {static_cast<std::uint32_t>(groups), 1, 1}, {&source, 1}, *target);

            return recorded.transform([&] -> backend::tensor { return std::move(*target); });
        }

        auto spread_over(const nodes::reduce& node, const backend::extents& extents, backend::tensor result)
            -> backend::tensor {
            result.extents = extents;
            for (const auto axis : node.axes) {
                result.storage.strides[axis] = 0;
            }

            return result;
        }

        auto fold_all(backend::recorder& recorder, const nodes::reduce& node, const backend::choice& choice,
                      backend::tensor source, first_fold first, const backend::tensor& result)
            -> backend::recorded {
            auto layout = backend::merged(std::array{source, spread_over(node, source.extents, result)});
            source.extents = std::move(layout.extents);
            source.storage.strides = std::move(layout.strides[0]);
            const auto axes =
                std::views::iota(0uz, source.extents.size()) |
                std::views::filter([&](std::size_t axis) -> bool { return layout.strides[1][axis] == 0; }) |
                std::ranges::to<std::vector>();

            const auto total = total_of(result.dtype, choice);
            const auto count = backend::elements(result.extents);
            auto variant = static_cast<kernel::variant>(choice.variant);
            while (backend::elements(source.extents) > count) {
                const auto axis = *std::ranges::max_element(
                    axes, {}, [&](std::size_t each) -> std::uint64_t { return source.extents[each]; });
                const auto pieces = backend::parts(source.extents[axis], most_for_one_lane);

                auto extents = source.extents;
                extents[axis] = pieces;
                const auto target = total == result.dtype && backend::elements(extents) == count
                                        ? std::expected<backend::tensor, rei::error>{result}
                                        : recorder.scratch(total, std::move(extents));
                if (!target) {
                    return std::unexpected(target.error());
                }
                const auto folded = first ? std::exchange(first, {})(axis, pieces, *target)
                                          : fold(recorder, node.kind, variant, source, axis, pieces, *target);
                if (!folded) {
                    return folded;
                }

                source = *target;
                variant = backend::variant_of<kernel::variant>(total, ml::path::hardware);
            }

            return total == result.dtype ? backend::recorded{} : backend::convert(recorder, source, result);
        }
    } // namespace

    auto choose(const backend::facts& facts, const nodes::reduce& node, const ml::array& array)
        -> backend::chosen {
        const auto dtype = array.dtype();
        const auto& source = ml::detail::operation::of(array).inputs().front();
        if (backend::elements(source.shape().extents()) > most_elements) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("a kernel counts {} elements at most", most_elements),
            });
        }

        auto path = backend::arithmetic(facts, dtype);
        if (dtype == ml::dtype::float16 && node.kind == nodes::reduction::sum) {
            path = backend::check_words(facts, dtype).transform([] -> ml::path { return ml::path::generic; });
        }

        return path.transform([&](ml::path chosen) -> backend::choice { return choice_of(dtype, chosen); });
    }

    auto record(backend::recorder& recorder, const nodes::reduce& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded {
        return fold_all(recorder, node, choice, inputs.front(), {}, result);
    }

    auto record(backend::recorder& recorder, std::span<const backend::link> chain, const nodes::reduce& node,
                const backend::choice& choice, std::span<const backend::tensor> inputs,
                const backend::tensor& result) -> backend::recorded {
        const auto& extents = inputs.front().extents;
        const auto made = backend::tensor{
            .dtype = result.dtype,
            .extents = extents,
            .storage = {.strides = backend::dense_strides(extents)},
        };
        auto operands = std::vector{made, spread_over(node, extents, result)};
        const auto alone = backend::merged(operands);
        operands.append_range(inputs);
        auto layout = backend::merged(operands);
        if (layout.extents != alone.extents) {
            const auto between = recorder.scratch(result.dtype, extents);
            if (!between) {
                return std::unexpected(between.error());
            }

            return backend::record(recorder, chain, inputs, *between).and_then([&] -> backend::recorded {
                return backend::record(recorder, node, choice, {&*between, 1}, result);
            });
        }

        layout.strides.erase(layout.strides.begin(), layout.strides.begin() + 2);
        const auto first = [&](std::size_t axis, std::uint64_t pieces,
                               const backend::tensor& target) -> backend::recorded {
            return backend::fold(recorder, chain, inputs, layout,
                                 {.kind = node.kind, .axis = axis, .pieces = pieces}, target);
        };

        return fold_all(recorder, node, choice, made, first, result);
    }

    auto largest_exponents(backend::recorder& recorder, std::span<const backend::tensor> sources)
        -> std::expected<std::vector<backend::tensor>, rei::error> {
        auto found = std::ranges::to<std::vector>(sources);
        for (const auto holds_exponents : {false, true}) {
            for (auto& source : found) {
                if (holds_exponents && backend::elements(source.extents) == 1) {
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

    auto pieces_of(backend::recorder& recorder, ml::dtype total, std::uint64_t count,
                   const backend::tensor& result) -> std::expected<backend::tensor, rei::error> {
        if (count == 1 && total == result.dtype) {
            return result;
        }

        auto extents = result.extents;
        extents.insert(extents.begin(), count);
        return recorder.scratch(total, std::move(extents));
    }

    auto add_up(backend::recorder& recorder, const backend::tensor& pieces, backend::tensor result)
        -> backend::recorded {
        if (backend::is_in_place(pieces, result)) {
            return {};
        }

        auto choice = choice_of(pieces.dtype, ml::path::hardware);
        if (pieces.dtype != result.dtype) {
            choice.path = ml::path::converted;
        }
        result.extents.insert(result.extents.begin(), 1);
        result.storage.strides.insert(result.storage.strides.begin(), 0);

        return backend::record(recorder, nodes::reduce{.kind = nodes::reduction::sum, .axes = {0}}, choice,
                               {&pieces, 1}, result);
    }
} // namespace rei::ml::backend
