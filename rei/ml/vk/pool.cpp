#include <array>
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
#include "rei/ml/vk/kernels/max_pool.hpp"

namespace rei::ml::vk::detail {
    namespace {
        namespace kernel = kernels::max_pool;

        enum class sweep : std::uint32_t { largest, shares, slopes, means };

        auto record_sweep(detail::recorder& recorder, const nodes::pool& node, const detail::choice& choice,
                          detail::sweep wanted, const detail::tensor& value, const detail::tensor& other,
                          const detail::tensor& target) -> detail::recorded {
            const auto constants = kernel::specializations{
                .chosen = std::to_underlying(wanted),
                .window_down = node.window[0],
                .window_across = node.window[1],
                .stride_down = node.stride[0],
                .stride_across = node.stride[1],
            };
            const auto pipeline = detail::pipeline_of<kernel::set_0, kernel::constants>(
                recorder, "max_pool", static_cast<kernel::variant>(choice.variant), constants.values());
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto over_pixels = wanted != sweep::slopes;
            const auto picture_of = [](const detail::tensor& tensor) -> kernel::extents {
                return {
                    .height = static_cast<std::uint32_t>(tensor.extents[2]),
                    .width = static_cast<std::uint32_t>(tensor.extents[3]),
                };
            };
            const auto from_value = recorder.bind(value);
            const auto from_other = recorder.bind(other);
            const auto onto = recorder.bind(target);
            const auto count = detail::elements(std::span{target.extents}.first<4>());
            const auto grid = detail::grid_of(count, kernel::local_size.width);

            auto& pass = recorder.pass(std::array{value, other}, target);
            pass.bind(*pipeline);
            pass.push_descriptors(kernel::set_0{
                .value = from_value.range,
                .slope = from_other.range,
                .shares = over_pixels ? onto.range : from_other.range,
                .result = onto.range,
            });
            pass.push_constants(kernel::constants{
                .count = static_cast<std::uint32_t>(count),
                .row = grid.row,
                .channels = static_cast<std::uint32_t>(value.extents[1]),
                .from = picture_of(over_pixels ? value : other),
                .to = picture_of(target),
                .padding_down = node.padding[0],
                .padding_across = node.padding[1],
                .value = detail::operand_of<kernel::operand>(value, from_value),
                .slope = detail::operand_of<kernel::operand>(other, from_other),
            });
            pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

            return {};
        }
    } // namespace

    auto choose(const detail::facts& facts, [[maybe_unused]] const nodes::pool& node, const ml::array& array)
        -> detail::chosen {
        const auto dtype = array.dtype();

        return detail::arithmetic(facts, dtype).transform([&](ml::path path) -> detail::choice {
            return {
                .path = path,
                .variant = std::to_underlying(detail::variant_of<kernel::variant>(dtype, path)),
            };
        });
    }

    auto record(detail::recorder& recorder, const nodes::pool& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded {
        const auto& slope = inputs.front();
        const auto& value = inputs.back();
        if (node.target != nodes::role::first) {
            const auto wanted = node.target == nodes::role::result ? sweep::largest : sweep::means;
            return record_sweep(recorder, node, choice, wanted, value, slope, result);
        }

        const auto is_wide = static_cast<kernel::variant>(choice.variant) == kernel::variant::float64;
        auto extents = slope.extents;
        extents.push_back(2);
        const auto shares =
            recorder.scratch(is_wide ? ml::dtype::float64 : ml::dtype::float32, std::move(extents));
        if (!shares) {
            return std::unexpected(shares.error());
        }

        return record_sweep(recorder, node, choice, sweep::shares, value, slope, *shares)
            .and_then([&] -> detail::recorded {
                return record_sweep(recorder, node, choice, sweep::slopes, value, *shares, result);
            });
    }
} // namespace rei::ml::vk::detail
