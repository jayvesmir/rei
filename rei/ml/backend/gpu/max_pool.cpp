#include <array>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>

#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels/max_pool.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend {
    namespace {
        namespace kernel = kernels::max_pool;

        enum class sweep : std::uint32_t { largest, shares, slopes, means };

        auto record_sweep(backend::recorder& recorder, const nodes::max_pool& node,
                          const backend::choice& choice, backend::sweep wanted, const backend::tensor& value,
                          const backend::tensor& other, const backend::tensor& target) -> backend::recorded {
            const auto constants = kernel::specializations{
                .chosen = std::to_underlying(wanted),
                .window_down = node.window[0],
                .window_across = node.window[1],
                .stride_down = node.stride[0],
                .stride_across = node.stride[1],
            };

            const auto over_pixels = wanted != sweep::slopes;
            const auto picture_of = [](const backend::tensor& tensor) -> kernel::extents {
                return {
                    .height = static_cast<std::uint32_t>(tensor.extents[2]),
                    .width = static_cast<std::uint32_t>(tensor.extents[3]),
                };
            };
            const auto from_value = recorder.bind(value);
            const auto from_other = recorder.bind(other);
            const auto onto = recorder.bind(target);
            const auto loop = backend::loop_over(backend::elements(std::span{target.extents}.first<4>()),
                                                 kernel::local_size.width);

            return recorder.run(
                {.kernel = "max_pool", .variant = choice.variant, .constants = constants.values()},
                kernel::arrays{
                    .value = from_value.range,
                    .slope = from_other.range,
                    .shares = over_pixels ? onto.range : from_other.range,
                    .result = onto.range,
                },
                kernel::constants{
                    .count = loop.count,
                    .row = loop.row,
                    .channels = static_cast<std::uint32_t>(value.extents[1]),
                    .from = picture_of(over_pixels ? value : other),
                    .to = picture_of(target),
                    .padding_down = node.padding[0],
                    .padding_across = node.padding[1],
                    .value = backend::operand_of<kernel::operand>(value, from_value),
                    .slope = backend::operand_of<kernel::operand>(other, from_other),
                },
                loop.groups, std::array{value, other}, target);
        }
    } // namespace

    auto choose(const backend::facts& facts, [[maybe_unused]] const nodes::max_pool& node,
                const ml::array& array) -> backend::chosen {
        return backend::arithmetic_choice<kernel::variant>(facts, array.dtype());
    }

    auto record(backend::recorder& recorder, const nodes::max_pool& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded {
        const auto& slope = inputs.front();
        const auto& value = inputs.back();
        if (node.target != nodes::role::first) {
            const auto wanted = node.target == nodes::role::result ? sweep::largest : sweep::means;
            return record_sweep(recorder, node, choice, wanted, value, slope, result);
        }

        const auto is_wide = static_cast<kernel::variant>(choice.variant) == kernel::variant::float64;
        auto extents = slope.extents;
        extents.push_back(2);
        return backend::in_scratch(
                   recorder, is_wide ? ml::dtype::float64 : ml::dtype::float32, std::move(extents),
                   [&](const backend::tensor& shares) -> backend::recorded {
                       return record_sweep(recorder, node, choice, sweep::shares, value, slope, shares);
                   })
            .and_then([&](const backend::tensor& shares) -> backend::recorded {
                return record_sweep(recorder, node, choice, sweep::slopes, value, shares, result);
            });
    }
} // namespace rei::ml::backend
