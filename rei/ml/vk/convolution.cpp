#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <numeric>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/matrices.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/kernels/convolve.hpp"
#include "rei/ml/vk/kernels/copy.hpp"

namespace rei::ml::vk::detail {
    namespace {
        namespace plain = kernels::convolve;

        constexpr auto inputs_of_a_step = 4U;
        constexpr auto outputs_of_a_lane = 8U;
        constexpr auto taps_of_a_burst = std::uint64_t{16};
        constexpr auto longest_axis = std::uint64_t{std::numeric_limits<std::int32_t>::max()};

        struct axis {
            std::uint32_t stride;
            std::uint32_t padding;
            std::uint32_t dilation;
            std::uint32_t taps;
            std::uint32_t apart;
            std::uint32_t phases;
            std::uint64_t pixels;
        };

        auto axis_of(const nodes::convolve& node, std::size_t place, std::uint64_t taps, std::uint64_t extent)
            -> detail::axis {
            const auto stride = node.options.stride[place];
            const auto dilation = node.options.dilation[place];
            const auto is_transposed = node.target == nodes::role::first;

            return {
                .stride = stride,
                .padding = node.options.padding[place],
                .dilation = dilation,
                .taps = static_cast<std::uint32_t>(taps),
                .apart = is_transposed ? stride / std::gcd(stride, dilation) : 1,
                .phases =
                    is_transposed ? static_cast<std::uint32_t>(std::min<std::uint64_t>(stride, extent)) : 1,
                .pixels = is_transposed ? parts(extent, stride) : extent,
            };
        }

        auto largest_part(std::uint64_t whole, std::uint32_t most) noexcept -> std::uint32_t {
            auto part = most;
            while (whole % part != 0) {
                part--;
            }

            return part;
        }

        auto burst_of(std::uint64_t taps, std::uint64_t row) noexcept -> std::uint32_t {
            for (const auto count : {taps, row}) {
                if (count <= taps_of_a_burst) {
                    return static_cast<std::uint32_t>(count);
                }
            }

            return 1;
        }

        auto packed(detail::recorder& recorder, const detail::tensor& source)
            -> std::expected<detail::tensor, rei::error> {
            if (detail::merged({&source, 1}).strides.front() == std::vector{std::uint64_t{1}}) {
                return source;
            }

            auto result = recorder.scratch(source.dtype, source.extents);
            if (result) {
                if (auto copied = detail::copy(recorder, source, *result); !copied) {
                    return std::unexpected(std::move(copied).error());
                }
            }

            return result;
        }

        auto plain_variant(ml::dtype dtype, ml::path path) -> plain::variant {
            switch (dtype) {
            case ml::dtype::float16:
                return plain::variant::float16;
            case ml::dtype::bfloat16:
                return plain::variant::bfloat16;
            case ml::dtype::float64:
                return path == ml::path::converted ? plain::variant::float64_narrowed
                                                   : plain::variant::float64;
            default:
                return plain::variant::float32;
            }
        }

        auto convolve(detail::recorder& recorder, const nodes::convolve& node, const detail::choice& choice,
                      std::span<const detail::tensor> inputs, const detail::tensor& result)
            -> detail::recorded {
            auto weight = packed(recorder, inputs[1]);
            if (!weight) {
                return std::unexpected(std::move(weight).error());
            }

            auto operands = std::vector{inputs[0], std::move(*weight)};
            operands.append_range(inputs | std::views::drop(2));

            const auto groups = node.options.groups;
            const auto taken = operands[0].extents[1] / groups;
            const auto made = result.extents[1] / groups;
            const auto down = axis_of(node, 0, operands[1].extents[2], result.extents[2]);
            const auto across = axis_of(node, 1, operands[1].extents[3], result.extents[3]);
            const auto row_of_taps = parts(across.taps, across.apart);
            const auto taps = parts(down.taps, down.apart) * row_of_taps;
            const auto outputs = largest_part(made, outputs_of_a_lane);

            const auto constants = plain::specializations{
                .transposed = node.target == nodes::role::first,
                .biased = operands.size() == 3,
                .inputs = largest_part(taken, inputs_of_a_step),
                .outputs = outputs,
                .burst = burst_of(taps, row_of_taps),
                .rows = down.taps,
                .columns = across.taps,
                .stride_down = down.stride,
                .stride_across = across.stride,
                .dilation_down = down.dilation,
                .dilation_across = across.dilation,
                .apart_down = down.apart,
                .apart_across = across.apart,
            };
            const auto pipeline = detail::pipeline_of<plain::set_0, plain::constants>(
                recorder, "convolve", static_cast<plain::variant>(choice.variant), constants.values());
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto runs = parts(result.extents[0] * down.pixels * across.pixels, plain::local_size.width);
            const auto units = std::uint64_t{down.phases} * across.phases * groups * (made / outputs);
            const auto grid = grid_over(recorder.device(), units, runs);
            const auto value = recorder.bind(operands[0]);
            const auto factors = recorder.bind(operands[1]);
            const auto bias = recorder.bind(operands.back());

            auto& pass = recorder.pass(operands, result);
            pass.bind(*pipeline);
            pass.push_descriptors(plain::set_0{
                .value = value.range,
                .weight = factors.range,
                .bias = bias.range,
                .result = recorder.bind(result).range,
            });
            pass.push_constants(plain::constants{
                .row = grid.row,
                .pictures = static_cast<std::uint32_t>(result.extents[0]),
                .groups = groups,
                .from =
                    {
                        .channels = static_cast<std::uint32_t>(taken),
                        .height = static_cast<std::uint32_t>(operands[0].extents[2]),
                        .width = static_cast<std::uint32_t>(operands[0].extents[3]),
                    },
                .to =
                    {
                        .channels = static_cast<std::uint32_t>(made),
                        .height = static_cast<std::uint32_t>(result.extents[2]),
                        .width = static_cast<std::uint32_t>(result.extents[3]),
                    },
                .padding_down = down.padding,
                .padding_across = across.padding,
                .value =
                    {
                        .offset = value.offset,
                        .picture = static_cast<std::uint32_t>(operands[0].storage.strides[0]),
                        .channel = static_cast<std::uint32_t>(operands[0].storage.strides[1]),
                        .row = static_cast<std::uint32_t>(operands[0].storage.strides[2]),
                        .column = static_cast<std::uint32_t>(operands[0].storage.strides[3]),
                    },
                .weight = factors.offset,
                .bias = bias.offset,
                .bias_stride = static_cast<std::uint32_t>(operands.back().storage.strides[0]),
            });
            pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

            return {};
        }
    } // namespace

    auto choose(const detail::facts& facts, const nodes::convolve& node, const ml::array& array)
        -> detail::chosen {
        const auto dtype = array.dtype();
        if (node.target == nodes::role::second) {
            return std::unexpected(rei::error{
                ml::error_code::no_kernel,
                std::format("no kernel computes the slope for a weight in {}", dtype),
            });
        }
        if (node.options.multiply_in) {
            return std::unexpected(rei::error{
                ml::error_code::no_kernel,
                std::format("no kernel multiplies {} in {}", dtype, *node.options.multiply_in),
            });
        }

        const auto& picture = node.target == nodes::role::first
                                  ? array.shape()
                                  : ml::detail::operation::of(array).inputs()[0].shape();
        for (const auto [extent, padding] :
             std::views::zip(picture.extents() | std::views::drop(2), node.options.padding)) {
            if (extent + (2 * std::uint64_t{padding}) > longest_axis) {
                return std::unexpected(rei::error{
                    ml::error_code::too_large,
                    std::format("a picture has at most {} pixels an axis with its padding", longest_axis),
                });
            }
        }

        if (const auto words = detail::word_variant_of<kernels::copy::variant>(facts, dtype); !words) {
            return std::unexpected(words.error());
        }

        return detail::arithmetic(facts, dtype).transform([&](ml::path path) -> detail::choice {
            const auto taken = path == ml::path::converted ? path : ml::path::generic;
            return {
                .path = taken,
                .variant = std::to_underlying(plain_variant(dtype, taken)),
            };
        });
    }

    auto record(detail::recorder& recorder, const nodes::convolve& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded {
        return convolve(recorder, node, choice, inputs, result);
    }
} // namespace rei::ml::vk::detail
