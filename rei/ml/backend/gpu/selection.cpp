#include <cstdint>
#include <expected>
#include <span>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels/comparison.hpp"
#include "rei/ml/backend/gpu/kernels/select.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend {
    auto choose(const backend::facts& facts, [[maybe_unused]] const nodes::comparison& node,
                const ml::array& array) -> backend::chosen {
        const auto dtype = ml::detail::operation::of(array).inputs().front().dtype();

        return backend::check_words(facts, array.dtype()).and_then([&] -> backend::chosen {
            return backend::arithmetic_choice<kernels::comparison::variant>(facts, dtype);
        });
    }

    auto record(backend::recorder& recorder, const nodes::comparison& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded {
        namespace kernel = kernels::comparison;

        const auto layout = backend::merged(inputs);
        const auto constants = kernel::specializations{
            .chosen = std::to_underlying(node),
            .rank = static_cast<std::uint32_t>(layout.extents.size()),
        };

        const auto left = recorder.bind(inputs[0]);
        const auto right = recorder.bind(inputs[1]);
        const auto count = backend::elements(result.extents);
        const auto grid = backend::grid_of(count, kernel::local_size.width);

        return recorder.run(
            {.kernel = "comparison", .variant = choice.variant, .constants = constants.values()},
            kernel::arrays{
                .left = left.range,
                .right = right.range,
                .result = recorder.bind(result).range,
            },
            kernel::constants{
                .count = static_cast<std::uint32_t>(count),
                .row = grid.row,
                .extents = backend::words(layout.extents),
                .left = {.offset = left.offset, .strides = backend::words(layout.strides[0])},
                .right = {.offset = right.offset, .strides = backend::words(layout.strides[1])},
            },
            grid.groups, inputs, result);
    }

    auto choose(const backend::facts& facts, [[maybe_unused]] const nodes::select& node,
                const ml::array& array) -> backend::chosen {
        using kernels::select::variant;

        return backend::check_words(facts, ml::dtype::boolean)
            .and_then([&] -> std::expected<variant, rei::error> {
                return backend::word_variant_of<variant>(facts, array.dtype());
            })
            .transform(
                [](variant width) -> backend::choice { return {.variant = std::to_underlying(width)}; });
    }

    auto record(backend::recorder& recorder, [[maybe_unused]] const nodes::select& node,
                const backend::choice& choice, std::span<const backend::tensor> inputs,
                const backend::tensor& result) -> backend::recorded {
        namespace kernel = kernels::select;

        const auto layout = backend::merged(inputs);
        const auto constants = kernel::specializations{
            .rank = static_cast<std::uint32_t>(layout.extents.size()),
            .true_in_place = backend::is_in_place(inputs[1], result),
            .false_in_place = backend::is_in_place(inputs[2], result),
        };

        const auto condition = recorder.bind(inputs[0]);
        const auto if_true = recorder.bind(inputs[1]);
        const auto if_false = recorder.bind(inputs[2]);
        const auto count = backend::elements(result.extents);
        const auto grid = backend::grid_of(count, kernel::local_size.width);

        return recorder.run(
            {.kernel = "select", .variant = choice.variant, .constants = constants.values()},
            kernel::arrays{
                .condition = condition.range,
                .if_true = if_true.range,
                .if_false = if_false.range,
                .result = recorder.bind(result).range,
            },
            kernel::constants{
                .count = static_cast<std::uint32_t>(count),
                .row = grid.row,
                .extents = backend::words(layout.extents),
                .condition = {.offset = condition.offset, .strides = backend::words(layout.strides[0])},
                .if_true = {.offset = if_true.offset, .strides = backend::words(layout.strides[1])},
                .if_false = {.offset = if_false.offset, .strides = backend::words(layout.strides[2])},
            },
            grid.groups, inputs, result);
    }
} // namespace rei::ml::backend
