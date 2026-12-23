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
#include "rei/ml/vk/detail/scaling.hpp"
#include "rei/ml/vk/kernels/resize.hpp"
#include "rei/ml/vk/kernels/resize_slope.hpp"
#include "rei/ml/vk/kernels/sample.hpp"
#include "rei/ml/vk/kernels/sample_positions.hpp"

namespace rei::ml::vk::detail {
    namespace {
        constexpr auto longest_side = std::uint64_t{1} << 23U;

        template <typename VariantType>
        auto interpolation(const detail::facts& facts, ml::dtype dtype, std::uint64_t side)
            -> detail::chosen {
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

        auto gather(detail::recorder& recorder, kernels::resize_slope::variant variant,
                    const detail::tensor& source, std::size_t axis, ml::dtype total,
                    const detail::tensor& result) -> detail::recorded {
            namespace kernel = kernels::resize_slope;

            constexpr auto most_for_one_lane = 1024U;
            const auto down = axis == 2;
            const auto size = result.extents[axis];
            const auto readers = source.extents[axis];
            const auto turns = detail::parts((2 * readers / size) + 8, most_for_one_lane);
            const auto is_done = turns == 1 && result.dtype == total;

            auto extents = result.extents;
            extents.insert(extents.begin(), turns);
            const auto target = is_done ? std::expected<detail::tensor, rei::error>{result}
                                        : recorder.scratch(total, std::move(extents));
            if (!target) {
                return std::unexpected(target.error());
            }

            const auto constants = kernel::specializations{
                .down = down,
                .pack = down ? 8U : 1U,
                .reach = most_for_one_lane,
            };
            const auto pipeline = detail::pipeline_of<kernel::set_0, kernel::constants>(
                recorder, "resize_slope", variant, constants.values());
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto steps = steps_of(source);
            const auto from = recorder.bind(source);
            const auto planes = result.extents[0] * result.extents[1];
            const auto pieces = detail::parts(result.extents[3], constants.pack);
            const auto count = turns * planes * result.extents[2] * pieces;
            const auto grid = detail::grid_of(count, kernel::local_size.width);

            auto& pass = recorder.pass({&source, 1}, *target);
            pass.bind(*pipeline);
            pass.push_descriptors(kernel::set_0{
                .source = from.range,
                .result = recorder.bind(*target).range,
            });
            pass.push_constants(kernel::constants{
                .count = static_cast<std::uint32_t>(count),
                .row = grid.row,
                .planes = static_cast<std::uint32_t>(planes),
                .channels = static_cast<std::uint32_t>(result.extents[1]),
                .height = static_cast<std::uint32_t>(result.extents[2]),
                .width = static_cast<std::uint32_t>(result.extents[3]),
                .pieces = static_cast<std::uint32_t>(pieces),
                .offset = from.offset,
                .batch = steps[0],
                .channel = steps[1],
                .rows = down ? 0U : steps[2],
                .columns = down ? steps[3] : 0U,
                .stride = steps[axis],
                .readers = static_cast<std::uint32_t>(readers),
                .size = static_cast<std::uint32_t>(size),
                .ratio = static_cast<float>(static_cast<double>(size) / static_cast<double>(readers)),
                .inverse = static_cast<float>(static_cast<double>(readers) / static_cast<double>(size)),
            });
            pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

            return is_done ? detail::recorded{} : detail::add_up(recorder, *target, result);
        }

        template <typename OperandType>
        auto operand_of(const detail::tensor& tensor, const detail::binding& bound) -> OperandType {
            const auto steps = steps_of(tensor);

            return {
                .offset = bound.offset,
                .batch = steps[0],
                .channel = steps[1],
                .row = steps[2],
                .column = steps[3],
            };
        }

        auto sample(detail::recorder& recorder, kernels::sample::variant variant,
                    const detail::tensor& source, const detail::tensor& positions,
                    const detail::tensor& picture, const detail::tensor& result) -> detail::recorded {
            namespace kernel = kernels::sample;

            constexpr auto most_channels = std::uint64_t{4};
            const auto batches = result.extents[0];
            const auto channels = result.extents[1];
            const auto height = positions.extents[2];
            const auto width = positions.extents[3];
            const auto constants = kernel::specializations{
                .depth = static_cast<std::uint32_t>(std::min(channels, most_channels)),
            };
            const auto pipeline = detail::pipeline_of<kernel::set_0, kernel::constants>(
                recorder, "sample", variant, constants.values());
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto from_source = recorder.bind(source);
            const auto from_positions = recorder.bind(positions);
            const auto across = detail::parts(width, kernel::local_size.width);
            const auto down = detail::parts(height, kernel::local_size.height);
            const auto layers = batches * detail::parts(channels, constants.depth);
            const auto grid = detail::grid_over(recorder.device(), layers * down, across);

            auto& pass = recorder.pass(std::array{source, positions}, result);
            pass.bind(*pipeline);
            pass.push_descriptors(kernel::set_0{
                .source = from_source.range,
                .positions = from_positions.range,
                .result = recorder.bind(result).range,
            });
            pass.push_constants(kernel::constants{
                .batches = static_cast<std::uint32_t>(batches),
                .channels = static_cast<std::uint32_t>(channels),
                .height = static_cast<std::uint32_t>(height),
                .width = static_cast<std::uint32_t>(width),
                .row = grid.row,
                .across = static_cast<std::uint32_t>(across),
                .down = static_cast<std::uint32_t>(down),
                .source_height = static_cast<std::uint32_t>(picture.extents[2]),
                .source_width = static_cast<std::uint32_t>(picture.extents[3]),
                .source = operand_of<kernel::operand>(source, from_source),
                .positions = operand_of<kernel::operand>(positions, from_positions),
            });
            pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

            return {};
        }
    } // namespace

    auto choose(const detail::facts& facts, const nodes::resize& node, const ml::array& array)
        -> detail::chosen {
        const auto source = ml::detail::operation::of(array).inputs().front().shape().extents();
        const auto result = array.shape().extents();

        const auto side = std::max({source[2], source[3], result[2], result[3]});

        return node.target == nodes::role::result
                   ? interpolation<kernels::resize::variant>(facts, array.dtype(), side)
                   : interpolation<kernels::resize_slope::variant>(facts, array.dtype(), side);
    }

    auto record(detail::recorder& recorder, const nodes::resize& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded {
        namespace kernel = kernels::resize;

        const auto& source = inputs[0];
        if (node.target == nodes::role::first) {
            using kernels::resize_slope::variant;

            const auto kind = static_cast<variant>(choice.variant);
            const auto total = kind == variant::float64 ? ml::dtype::float64 : ml::dtype::float32;
            const auto axis = result.extents[2] <= source.extents[2] ? 2uz : 3uz;
            auto extents = source.extents;
            extents[axis] = result.extents[axis];
            const auto between = recorder.scratch(total, std::move(extents));
            if (!between) {
                return std::unexpected(between.error());
            }

            return gather(recorder, kind, source, axis, total, *between).and_then([&] -> detail::recorded {
                return gather(recorder, detail::variant_of<variant>(total, ml::path::hardware), *between,
                              5 - axis, total, result);
            });
        }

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

        const auto has = [&](gpu::vk::feature feature) -> bool {
            return std::ranges::contains(facts.features, feature);
        };
        if (!has(gpu::vk::feature::shader_buffer_float32_atomic_add_ext) ||
            (has(gpu::vk::feature::vulkan_memory_model) &&
             !has(gpu::vk::feature::vulkan_memory_model_device_scope))) {
            return std::unexpected(rei::error{
                ml::error_code::no_kernel,
                "the slope for a sampled picture is a sum of atomic additions to float32 in the scope of the "
                "device, which the device does not have",
            });
        }
        if (dtype == ml::dtype::float64 && !facts.narrow_float64) {
            return std::unexpected(rei::error{
                ml::error_code::no_kernel,
                "the slope for a sampled picture is a sum in float32, and engine_options::narrow_float64 is "
                "off",
            });
        }

        return interpolation<kernels::sample::variant>(facts, dtype, longest_of(array))
            .transform([&](detail::choice choice) -> detail::choice {
                choice.path = dtype == ml::dtype::float64 ? ml::path::converted : *choice.path;
                choice.variant = std::to_underlying(kernels::sample::variant::scatter);
                return choice;
            });
    }

    auto record(detail::recorder& recorder, const nodes::sample& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded {
        namespace kernel = kernels::sample_positions;

        const auto variant = static_cast<kernels::sample::variant>(choice.variant);
        if (node.target == nodes::role::result) {
            return sample(recorder, variant, inputs[0], inputs[1], inputs[0], result);
        }
        if (node.target == nodes::role::first) {
            const auto is_direct = result.dtype == ml::dtype::float32;
            const auto in_float32 =
                [&](const detail::tensor& tensor) -> std::expected<detail::tensor, rei::error> {
                return is_direct ? tensor : recorder.scratch(ml::dtype::float32, tensor.extents);
            };
            const auto slopes = in_float32(inputs[0]);
            const auto totals = in_float32(result);
            if (!slopes || !totals) {
                return std::unexpected(!slopes ? slopes.error() : totals.error());
            }

            auto nothing = inputs[1];
            nothing.extents.assign(4, 0);
            nothing.storage.strides.assign(4, 0);
            nothing.storage.offset = 0;
            if (auto cleared = detail::copy(recorder, nothing, *totals); !cleared) {
                return cleared;
            }
            if (!is_direct) {
                if (auto converted = detail::convert(recorder, inputs[0], *slopes); !converted) {
                    return converted;
                }
            }
            if (auto added = sample(recorder, variant, *slopes, inputs[1], result, *totals); !added) {
                return added;
            }

            return is_direct ? detail::recorded{} : detail::convert(recorder, *totals, result);
        }

        constexpr auto most_for_one_lane = 1024U;
        const auto& slopes = inputs[0];
        const auto& source = inputs[1];
        const auto& positions = inputs[2];
        const auto batches = result.extents[0];
        const auto channels = source.extents[1];
        const auto turns = detail::parts(channels, most_for_one_lane);
        auto extents = result.extents;
        extents.insert(extents.begin(), turns);
        const auto target = turns == 1 ? std::expected<detail::tensor, rei::error>{result}
                                       : recorder.scratch(result.dtype, std::move(extents));
        if (!target) {
            return std::unexpected(target.error());
        }

        const auto pipeline = detail::pipeline_of<kernel::set_0, kernel::constants>(
            recorder, "sample_positions", static_cast<kernel::variant>(choice.variant),
            kernel::specializations{.reach = most_for_one_lane}.values());
        if (!pipeline) {
            return std::unexpected(pipeline.error());
        }

        const auto from_slopes = recorder.bind(slopes);
        const auto from_source = recorder.bind(source);
        const auto from_positions = recorder.bind(positions);
        const auto across = detail::parts(result.extents[3], kernel::local_size.width);
        const auto down = detail::parts(result.extents[2], kernel::local_size.height);
        const auto grid = detail::grid_over(recorder.device(), turns * batches * down, across);

        auto& pass = recorder.pass(inputs, *target);
        pass.bind(*pipeline);
        pass.push_descriptors(kernel::set_0{
            .slopes = from_slopes.range,
            .source = from_source.range,
            .positions = from_positions.range,
            .result = recorder.bind(*target).range,
        });
        pass.push_constants(kernel::constants{
            .batches = static_cast<std::uint32_t>(batches),
            .channels = static_cast<std::uint32_t>(channels),
            .height = static_cast<std::uint32_t>(result.extents[2]),
            .width = static_cast<std::uint32_t>(result.extents[3]),
            .row = grid.row,
            .across = static_cast<std::uint32_t>(across),
            .down = static_cast<std::uint32_t>(down),
            .source_height = static_cast<std::uint32_t>(source.extents[2]),
            .source_width = static_cast<std::uint32_t>(source.extents[3]),
            .slopes = operand_of<kernel::operand>(slopes, from_slopes),
            .source = operand_of<kernel::operand>(source, from_source),
            .positions = operand_of<kernel::operand>(positions, from_positions),
        });
        pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

        return turns == 1 ? detail::recorded{} : detail::add_up(recorder, *target, result);
    }
} // namespace rei::ml::vk::detail
