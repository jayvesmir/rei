#include <cstdint>
#include <expected>
#include <span>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/kernels/comparison.hpp"
#include "rei/ml/vk/kernels/select.hpp"

namespace rei::ml::vk::detail {
    namespace {
        constexpr auto operation_id = 0U;
        constexpr auto rank_id = 1U;
    } // namespace

    auto choose(const detail::facts& facts, const nodes::comparison& node, const ml::array& array)
        -> detail::chosen {
        const auto dtype = ml::detail::operation::of(array).inputs().front().dtype();

        return detail::word_variant_of<kernels::select::variant>(facts, array.dtype())
            .and_then(
                [&](auto) -> std::expected<ml::path, rei::error> { return detail::arithmetic(facts, dtype); })
            .transform([&](ml::path path) -> detail::choice {
                return {
                    .path = path,
                    .variant =
                        std::to_underlying(detail::variant_of<kernels::comparison::variant>(dtype, path)),
                    .constants = {{operation_id, std::uint32_t{std::to_underlying(node)}}},
                };
            });
    }

    auto record(detail::recorder& recorder, [[maybe_unused]] const nodes::comparison& node,
                const detail::choice& choice, std::span<const detail::tensor> inputs,
                const detail::tensor& result) -> detail::recorded {
        namespace kernel = kernels::comparison;

        const auto layout = detail::merged(inputs);
        auto constants = choice.constants;
        constants.emplace_back(rank_id, static_cast<std::uint32_t>(layout.extents.size()));
        const auto pipeline = detail::pipeline_of<kernel::set_0, kernel::constants>(
            recorder, "comparison", static_cast<kernel::variant>(choice.variant), constants);
        if (!pipeline) {
            return std::unexpected(pipeline.error());
        }

        const auto left = recorder.bind(inputs[0]);
        const auto right = recorder.bind(inputs[1]);
        const auto count = detail::elements(result.extents);
        const auto grid = detail::grid_of(count, kernel::local_size.width);

        auto& pass = recorder.pass(inputs, result);
        pass.bind(*pipeline);
        pass.push_descriptors(kernel::set_0{
            .left = left.range,
            .right = right.range,
            .result = recorder.bind(result).range,
        });
        pass.push_constants(kernel::constants{
            .count = static_cast<std::uint32_t>(count),
            .row = grid.row,
            .extents = detail::words(layout.extents),
            .left = {.offset = left.offset, .strides = detail::words(layout.strides[0])},
            .right = {.offset = right.offset, .strides = detail::words(layout.strides[1])},
        });
        pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

        return {};
    }

    auto choose(const detail::facts& facts, [[maybe_unused]] const nodes::select& node,
                const ml::array& array) -> detail::chosen {
        using kernels::select::variant;

        return detail::word_variant_of<variant>(facts, ml::dtype::boolean)
            .and_then([&](variant) -> std::expected<variant, rei::error> {
                return detail::word_variant_of<variant>(facts, array.dtype());
            })
            .transform(
                [](variant width) -> detail::choice { return {.variant = std::to_underlying(width)}; });
    }

    auto record(detail::recorder& recorder, [[maybe_unused]] const nodes::select& node,
                const detail::choice& choice, std::span<const detail::tensor> inputs,
                const detail::tensor& result) -> detail::recorded {
        namespace kernel = kernels::select;

        const auto layout = detail::merged(inputs);
        const auto constants = kernel::specializations{
            .rank = static_cast<std::uint32_t>(layout.extents.size()),
            .true_in_place = detail::is_in_place(inputs[1], result),
            .false_in_place = detail::is_in_place(inputs[2], result),
        };
        const auto pipeline = detail::pipeline_of<kernel::set_0, kernel::constants>(
            recorder, "select", static_cast<kernel::variant>(choice.variant), constants.values());
        if (!pipeline) {
            return std::unexpected(pipeline.error());
        }

        const auto condition = recorder.bind(inputs[0]);
        const auto if_true = recorder.bind(inputs[1]);
        const auto if_false = recorder.bind(inputs[2]);
        const auto count = detail::elements(result.extents);
        const auto grid = detail::grid_of(count, kernel::local_size.width);

        auto& pass = recorder.pass(inputs, result);
        pass.bind(*pipeline);
        pass.push_descriptors(kernel::set_0{
            .condition = condition.range,
            .if_true = if_true.range,
            .if_false = if_false.range,
            .result = recorder.bind(result).range,
        });
        pass.push_constants(kernel::constants{
            .count = static_cast<std::uint32_t>(count),
            .row = grid.row,
            .extents = detail::words(layout.extents),
            .condition = {.offset = condition.offset, .strides = detail::words(layout.strides[0])},
            .if_true = {.offset = if_true.offset, .strides = detail::words(layout.strides[1])},
            .if_false = {.offset = if_false.offset, .strides = detail::words(layout.strides[2])},
        });
        pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

        return {};
    }
} // namespace rei::ml::vk::detail
