#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <expected>
#include <functional>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/pipeline.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/kernels/binary.hpp"
#include "rei/ml/vk/kernels/copy.hpp"
#include "rei/ml/vk/kernels/unary.hpp"
#include "rei/ml/vk/support.hpp"

namespace rei::ml::vk::detail {
    namespace {
        constexpr auto operation_id = 0U;
        constexpr auto rank_id = 1U;
        constexpr auto first_in_place_id = 2U;
        constexpr auto second_in_place_id = 3U;

        auto with_rank(std::vector<gpu::vk::specialization> constants, const detail::layout& layout)
            -> std::vector<gpu::vk::specialization> {
            constants.emplace_back(rank_id, static_cast<std::uint32_t>(layout.extents.size()));
            return constants;
        }
    } // namespace

    auto choose(const detail::facts& facts, const nodes::binary& node, const ml::array& array)
        -> detail::chosen {
        using kernels::binary::variant;

        return detail::arithmetic(facts, array.dtype()).transform([&](ml::path path) -> detail::choice {
            return {
                .path = path,
                .variant = std::to_underlying(detail::variant_of<variant>(array.dtype(), path)),
                .constants = {{operation_id, std::uint32_t{std::to_underlying(node)}}},
            };
        });
    }

    auto record(detail::recorder& recorder, [[maybe_unused]] const nodes::binary& node,
                const detail::choice& choice, std::span<const detail::tensor> inputs,
                const detail::tensor& result) -> detail::recorded {
        namespace kernel = kernels::binary;

        const auto layout = detail::merged(inputs);
        auto constants = with_rank(choice.constants, layout);
        constants.emplace_back(first_in_place_id, detail::is_in_place(inputs[0], result));
        constants.emplace_back(second_in_place_id, detail::is_in_place(inputs[1], result));
        const auto pipeline = detail::pipeline_of<kernel::set_0, kernel::constants>(
            recorder, "binary", static_cast<kernel::variant>(choice.variant), constants);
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

    auto choose(const detail::facts& facts, const nodes::unary& node, const ml::array& array)
        -> detail::chosen {
        using kernels::unary::variant;

        const auto dtype = array.dtype();
        const auto function = node.function;
        const auto approximated = function == nodes::function::exp || function == nodes::function::log ||
                                  function == nodes::function::tanh || function == nodes::function::sigmoid;

        auto path = detail::arithmetic(facts, dtype);
        if (approximated && dtype == ml::dtype::float64 && path == ml::path::hardware) {
            if (!facts.narrow_float64) {
                return std::unexpected(rei::error{
                    ml::error_code::no_kernel,
                    "Vulkan has no such function in float64, and engine_options::narrow_float64 is off",
                });
            }

            path = ml::path::converted;
        }
        if (approximated && dtype == ml::dtype::float16 && node.precision == ml::precision::full &&
            path == ml::path::hardware) {
            if (!detail::supports(facts, ml::dtype::uint16, vk::level::storage)) {
                return std::unexpected(rei::error{
                    ml::error_code::no_kernel,
                    "ml::precision::full needs 16-bit integers here, which the device lacks",
                });
            }

            path = ml::path::generic;
        }

        return path.transform([&](ml::path chosen) -> detail::choice {
            return {
                .path = chosen,
                .variant = std::to_underlying(detail::variant_of<variant>(dtype, chosen)),
                .constants = {{operation_id, std::uint32_t{std::to_underlying(function)}}},
            };
        });
    }

    auto record(detail::recorder& recorder, const nodes::unary& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded {
        namespace kernel = kernels::unary;

        const auto layout = detail::merged(inputs);
        auto constants = with_rank(choice.constants, layout);
        constants.emplace_back(first_in_place_id, detail::is_in_place(inputs[0], result));
        const auto pipeline = detail::pipeline_of<kernel::set_0, kernel::constants>(
            recorder, "unary", static_cast<kernel::variant>(choice.variant), constants);
        if (!pipeline) {
            return std::unexpected(pipeline.error());
        }

        const auto parameter =
            ml::tensor_view::make(ml::dtype::float64, {}, std::as_bytes(std::span{&node.parameter, 1}));
        const auto slope =
            ml::convert(*parameter, result.dtype)
                .and_then([](const ml::tensor& rounded) -> std::expected<ml::tensor, rei::error> {
                    return ml::convert(rounded.view(), ml::dtype::float64);
                });
        if (!slope) {
            return std::unexpected(slope.error());
        }

        const auto source = recorder.bind(inputs[0]);
        const auto count = detail::elements(result.extents);
        const auto grid = detail::grid_of(count, kernel::local_size.width);

        auto& pass = recorder.pass(inputs, result);
        pass.bind(*pipeline);
        pass.push_descriptors(kernel::set_0{
            .source = source.range,
            .result = recorder.bind(result).range,
        });
        pass.push_constants(kernel::constants{
            .count = static_cast<std::uint32_t>(count),
            .row = grid.row,
            .extents = detail::words(layout.extents),
            .source = {.offset = source.offset, .strides = detail::words(layout.strides[0])},
            .slope = std::bit_cast<std::array<std::uint32_t, 2>>(slope->values<double>()->front()),
        });
        pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

        return {};
    }

    auto clear(detail::recorder& recorder, const detail::tensor& result) -> detail::recorded {
        auto cleared = result;
        cleared.extents = {detail::elements(result.extents)};
        cleared.storage.strides = {1};
        auto nothing = cleared;
        nothing.extents = {0};
        nothing.storage.strides = {0};

        return detail::copy(recorder, nothing, cleared);
    }

    auto copy(detail::recorder& recorder, const detail::tensor& source, const detail::tensor& result)
        -> detail::recorded {
        namespace kernel = kernels::copy;

        auto variant = detail::word_variant_of<kernel::variant>(recorder.facts(), source.dtype);
        if (!variant) {
            return std::unexpected(variant.error());
        }

        const auto padded = !std::ranges::equal(result.extents, source.extents, std::ranges::less_equal{});
        if (padded && result.storage.strides != *ml::shape{result.extents}.strides()) {
            return std::unexpected(rei::error{
                ml::error_code::invalid_argument,
                "a copy adds zeros around its source only in a result without gaps",
            });
        }

        auto layout = detail::layout{
            .extents = source.extents,
            .strides = {result.storage.strides, source.storage.strides},
        };
        if (!padded) {
            layout = detail::merged(std::array{result, source});
        }
        auto& extents = layout.extents;
        auto& onto = layout.strides[0];
        auto& from = layout.strides[1];
        const auto last = extents.size() - 1;
        const auto run = static_cast<std::size_t>(std::ranges::find(from, 1) - from.begin());
        const auto bits = std::uint64_t{ml::bits(source.dtype)};
        const auto divisor = [&](std::uint64_t most, std::size_t axes) -> std::uint64_t {
            most = std::gcd(most, std::gcd(source.storage.offset, result.storage.offset));
            for (auto axis = 0uz; axis < axes; axis++) {
                most = std::gcd(most, std::gcd(onto[axis], from[axis]));
            }

            return most;
        };

        auto constants = kernel::specializations{
            .rank = static_cast<std::uint32_t>(extents.size()),
            .padded = padded,
        };
        auto source_step = std::uint64_t{};
        auto result_step = std::uint64_t{};
        auto word = std::uint64_t{1};

        if (!padded && onto[last] == 1 && run < last) {
            constexpr auto max_side = std::uint64_t{8};
            const auto wide = std::gcd(max_side, extents[run]);
            const auto tall = std::gcd(max_side, extents[last]);
            source_step = from[last];
            result_step = onto[run];

            for (const auto& [axis, side] : {std::pair{run, wide}, std::pair{last, tall}}) {
                extents[axis] /= side;
                onto[axis] *= side;
                from[axis] *= side;
            }
            const auto together = std::max(std::uint64_t{32} / bits, std::uint64_t{1});
            constants.wide = static_cast<std::uint32_t>(wide);
            constants.tall = static_cast<std::uint32_t>(tall);
            constants.unit = static_cast<std::uint32_t>(
                std::gcd(divisor(together, extents.size()), std::gcd(source_step, result_step)));
        } else if (!padded && onto[last] == 1 && run == last && bits < 32) {
            const auto widest = divisor(std::gcd(64 / bits, extents[last]), last);
            if (widest * bits >= 32) {
                word = widest;
                variant = word * bits == 64 ? kernel::variant::bits64 : kernel::variant::bits32;
                extents[last] /= word;
                for (auto axis = 0uz; axis < last; axis++) {
                    onto[axis] /= word;
                    from[axis] /= word;
                }
            }
        }

        const auto pipeline = detail::pipeline_of<kernel::set_0, kernel::constants>(
            recorder, "copy", *variant, constants.values());
        if (!pipeline) {
            return std::unexpected(pipeline.error());
        }

        const auto bound_source = recorder.bind(source);
        const auto bound_result = recorder.bind(result);
        const auto count = detail::elements(padded ? result.extents : extents);
        const auto grid = detail::grid_of(count, kernel::local_size.width);

        auto& pass = recorder.pass({&source, 1}, result);
        pass.bind(*pipeline);
        pass.push_descriptors(kernel::set_0{
            .source = bound_source.range,
            .result = bound_result.range,
        });
        pass.push_constants(kernel::constants{
            .count = static_cast<std::uint32_t>(count),
            .row = grid.row,
            .extents = detail::words(extents),
            .source =
                {
                    .offset = static_cast<std::uint32_t>(bound_source.offset / word),
                    .strides = detail::words(from),
                },
            .result =
                {
                    .offset = static_cast<std::uint32_t>(bound_result.offset / word),
                    .strides = detail::words(onto),
                },
            .source_step = static_cast<std::uint32_t>(source_step),
            .result_step = static_cast<std::uint32_t>(result_step),
        });
        pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

        return {};
    }

    auto choose(const detail::facts& facts, [[maybe_unused]] const nodes::concatenate& node,
                const ml::array& array) -> detail::chosen {
        return detail::word_variant_of<kernels::copy::variant>(facts, array.dtype())
            .transform([](auto) -> detail::choice { return {}; });
    }

    auto record(detail::recorder& recorder, const nodes::concatenate& node,
                [[maybe_unused]] const detail::choice& choice, std::span<const detail::tensor> inputs,
                const detail::tensor& result) -> detail::recorded {
        auto part = result;
        for (const auto& input : inputs) {
            part.extents = input.extents;
            if (auto copied = detail::copy(recorder, input, part); !copied) {
                return copied;
            }
            part.storage.offset += input.extents[node.axis] * result.storage.strides[node.axis];
        }

        return {};
    }
} // namespace rei::ml::vk::detail
