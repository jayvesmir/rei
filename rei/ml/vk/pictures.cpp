#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <span>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/pipeline.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/matrices.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/kernels/resize.hpp"
#include "rei/ml/vk/kernels/sample.hpp"

namespace rei::ml::vk::detail {
    namespace {
        constexpr auto longest_side = std::uint64_t{1} << 23U;

        template <typename VariantType>
        auto interpolation(const detail::facts& facts, nodes::role target, ml::dtype dtype,
                           std::uint64_t side) -> detail::chosen {
            if (target != nodes::role::result) {
                return std::unexpected(rei::error{
                    ml::error_code::no_kernel,
                    std::format("no kernel computes this slope in {}", dtype),
                });
            }
            if (side > longest_side) {
                return std::unexpected(rei::error{
                    ml::error_code::too_large,
                    std::format("a picture has at most {} pixels an axis, float32 places no half ones beyond",
                                longest_side),
                });
            }

            return detail::arithmetic(facts, dtype).transform([&](ml::path path) -> detail::choice {
                return {
                    .path = path,
                    .variant = std::to_underlying(detail::variant_of<VariantType>(dtype, path)),
                };
            });
        }

        auto steps_of(const detail::tensor& tensor) -> std::array<std::uint32_t, detail::max_axes> {
            auto strides = tensor.storage.strides;
            for (auto i = 0uz; i < strides.size(); i++) {
                strides[i] = tensor.extents[i] == 1 ? 0 : strides[i];
            }

            return detail::words(strides);
        }
    } // namespace

    auto choose(const detail::facts& facts, const nodes::resize& node, const ml::array& array)
        -> detail::chosen {
        const auto source = ml::detail::operation::of(array).inputs().front().shape().extents();
        const auto result = array.shape().extents();

        return interpolation<kernels::resize::variant>(
            facts, node.target, array.dtype(), std::max({source[2], source[3], result[2], result[3]}));
    }

    auto record(detail::recorder& recorder, [[maybe_unused]] const nodes::resize& node,
                const detail::choice& choice, std::span<const detail::tensor> inputs,
                const detail::tensor& result) -> detail::recorded {
        namespace kernel = kernels::resize;

        const auto& source = inputs[0];
        const auto steps = steps_of(source);
        const auto columns = source.extents[3];
        const auto width = result.extents[3];

        constexpr auto most_pixels = 8U;
        const auto reach = detail::parts((most_pixels - 1) * columns, width) + 2;
        const auto shares = ml::bits(result.dtype) == 16 && 2 * columns <= width && reach <= columns;
        const auto pack = shares ? most_pixels : 4U;
        const auto constants = kernel::specializations{
            .pack = pack,
            .reach = shares ? static_cast<std::uint32_t>(reach) : 0U,
            .whole = width % pack == 0,
            .adjacent = steps[3] == 1,
        };
        const auto pipeline = detail::pipeline_of<kernel::set_0, kernel::constants>(
            recorder, "resize", static_cast<kernel::variant>(choice.variant), constants.values());
        if (!pipeline) {
            return std::unexpected(pipeline.error());
        }

        const auto axis_of = [&](std::size_t axis) -> kernel::axis {
            const auto size = source.extents[axis];
            return {
                .size = static_cast<std::uint32_t>(size),
                .stride = steps[axis],
                .ratio =
                    static_cast<float>(static_cast<double>(size) / static_cast<double>(result.extents[axis])),
            };
        };
        const auto from = recorder.bind(source);
        const auto planes = result.extents[0] * result.extents[1];
        const auto lines = planes * result.extents[2];
        const auto row =
            std::min<std::uint64_t>(lines, recorder.device().limits().maxComputeWorkGroupCount[1]);

        auto& pass = recorder.pass(inputs, result);
        pass.bind(*pipeline);
        pass.push_descriptors(kernel::set_0{
            .source = from.range,
            .result = recorder.bind(result).range,
        });
        pass.push_constants(kernel::constants{
            .planes = static_cast<std::uint32_t>(planes),
            .channels = static_cast<std::uint32_t>(result.extents[1]),
            .height = static_cast<std::uint32_t>(result.extents[2]),
            .width = static_cast<std::uint32_t>(width),
            .row = static_cast<std::uint32_t>(row),
            .offset = from.offset,
            .batch = steps[0],
            .channel = steps[1],
            .rows = axis_of(2),
            .columns = axis_of(3),
        });
        pass.dispatch(static_cast<std::uint32_t>(detail::parts(width, kernel::local_size.width * pack)),
                      static_cast<std::uint32_t>(row), static_cast<std::uint32_t>(detail::parts(lines, row)));

        return {};
    }

    auto choose(const detail::facts& facts, const nodes::sample& node, const ml::array& array)
        -> detail::chosen {
        const auto source = ml::detail::operation::of(array).inputs().front().shape().extents();

        return interpolation<kernels::sample::variant>(facts, node.target, array.dtype(),
                                                       std::max(source[2], source[3]));
    }

    auto record(detail::recorder& recorder, [[maybe_unused]] const nodes::sample& node,
                const detail::choice& choice, std::span<const detail::tensor> inputs,
                const detail::tensor& result) -> detail::recorded {
        namespace kernel = kernels::sample;

        constexpr auto most_channels = std::uint64_t{4};
        const auto batches = result.extents[0];
        const auto channels = result.extents[1];
        const auto constants = kernel::specializations{
            .depth = static_cast<std::uint32_t>(std::min(channels, most_channels)),
        };
        const auto pipeline = detail::pipeline_of<kernel::set_0, kernel::constants>(
            recorder, "sample", static_cast<kernel::variant>(choice.variant), constants.values());
        if (!pipeline) {
            return std::unexpected(pipeline.error());
        }

        const auto operand_of = [](const detail::tensor& tensor, std::uint32_t offset) -> kernel::operand {
            const auto steps = steps_of(tensor);
            return {
                .offset = offset,
                .batch = steps[0],
                .channel = steps[1],
                .row = steps[2],
                .column = steps[3],
            };
        };
        const auto source = recorder.bind(inputs[0]);
        const auto positions = recorder.bind(inputs[1]);
        const auto across = detail::parts(result.extents[3], kernel::local_size.width);
        const auto down = detail::parts(result.extents[2], kernel::local_size.height);
        const auto layers = batches * detail::parts(channels, constants.depth);
        const auto grid = detail::grid_over(recorder.device(), layers * down, across);

        auto& pass = recorder.pass(inputs, result);
        pass.bind(*pipeline);
        pass.push_descriptors(kernel::set_0{
            .source = source.range,
            .positions = positions.range,
            .result = recorder.bind(result).range,
        });
        pass.push_constants(kernel::constants{
            .batches = static_cast<std::uint32_t>(batches),
            .channels = static_cast<std::uint32_t>(channels),
            .height = static_cast<std::uint32_t>(result.extents[2]),
            .width = static_cast<std::uint32_t>(result.extents[3]),
            .row = grid.row,
            .across = static_cast<std::uint32_t>(across),
            .down = static_cast<std::uint32_t>(down),
            .source_height = static_cast<std::uint32_t>(inputs[0].extents[2]),
            .source_width = static_cast<std::uint32_t>(inputs[0].extents[3]),
            .source = operand_of(inputs[0], source.offset),
            .positions = operand_of(inputs[1], positions.offset),
        });
        pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

        return {};
    }
} // namespace rei::ml::vk::detail
