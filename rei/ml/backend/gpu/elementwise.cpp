#include <array>
#include <bit>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/dispatch.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels/binary.hpp"
#include "rei/ml/backend/gpu/kernels/comparison.hpp"
#include "rei/ml/backend/gpu/kernels/select.hpp"
#include "rei/ml/backend/gpu/kernels/unary.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"

namespace rei::ml::backend {
    namespace {
        template <typename ArraysType, typename ConstantsType>
        auto record_pairs(backend::recorder& recorder, const backend::program& program,
                          const backend::layout& layout, std::uint32_t local_size,
                          std::span<const backend::tensor> pair, const backend::tensor& result)
            -> backend::recorded {
            const auto left = recorder.bind(pair[0]);
            const auto right = recorder.bind(pair[1]);
            const auto loop = backend::loop_over(backend::elements(result.extents), local_size);

            return recorder.run(
                program,
                ArraysType{
                    .left = left.range,
                    .right = right.range,
                    .result = recorder.bind(result).range,
                },
                ConstantsType{
                    .count = loop.count,
                    .row = loop.row,
                    .extents = backend::words(layout.extents),
                    .left = {.offset = left.offset, .strides = backend::words(layout.strides[0])},
                    .right = {.offset = right.offset, .strides = backend::words(layout.strides[1])},
                },
                loop.groups, pair, result);
        }

        auto path_of_functions(const backend::facts& facts, ml::dtype dtype, ml::precision precision)
            -> std::expected<ml::path, rei::error> {
            const auto path = backend::arithmetic(facts, dtype);
            if (dtype == ml::dtype::float64 && path == ml::path::hardware) {
                if (!facts.narrow_float64) {
                    return std::unexpected(rei::error{
                        ml::error_code::no_kernel,
                        "the device has no such function in float64, and engine_options::narrow_float64 is "
                        "off",
                    });
                }

                return ml::path::converted;
            }
            if (dtype == ml::dtype::float16 && precision == ml::precision::full &&
                path == ml::path::hardware) {
                if (!facts.stored.contains(ml::dtype::uint16)) {
                    return std::unexpected(rei::error{
                        ml::error_code::no_kernel,
                        "ml::precision::full needs 16-bit integers here, which the device lacks",
                    });
                }

                return ml::path::generic;
            }

            return path;
        }

        template <typename VariantType>
        auto choose_rare(const backend::facts& facts, ml::dtype dtype) -> backend::chosen {
            const auto variant = [&] -> VariantType {
                switch (dtype) {
                case ml::dtype::float16:
                    return VariantType::float16_rare;
                case ml::dtype::bfloat16:
                    return VariantType::bfloat16_rare;
                case ml::dtype::float64:
                    return VariantType::float64_rare;
                default:
                    return VariantType::float32_rare;
                }
            }();

            return path_of_functions(facts, dtype, ml::precision::full)
                .transform([&](ml::path path) -> backend::choice {
                    return {.path = path, .variant = std::to_underlying(variant)};
                });
        }
    } // namespace

    auto choose(const backend::facts& facts, const nodes::binary& node, const ml::array& array)
        -> backend::chosen {
        using kernels::binary::variant;

        return node == nodes::binary::power ? choose_rare<variant>(facts, array.dtype())
                                            : backend::arithmetic_choice<variant>(facts, array.dtype());
    }

    auto record(backend::recorder& recorder, const nodes::binary& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded {
        namespace kernel = kernels::binary;

        const auto layout = backend::merged(inputs);
        const auto constants = kernel::specializations{
            .chosen = std::to_underlying(node),
            .rank = layout.rank(),
            .left_in_place = backend::is_in_place(inputs[0], result),
            .right_in_place = backend::is_in_place(inputs[1], result),
        };

        return record_pairs<kernel::arrays, kernel::constants>(
            recorder, {.kernel = "binary", .variant = choice.variant, .constants = constants.values()},
            layout, kernel::local_size.width, inputs, result);
    }

    auto choose(const backend::facts& facts, const nodes::unary& node, const ml::array& array)
        -> backend::chosen {
        using kernels::unary::variant;

        const auto dtype = array.dtype();
        switch (node.function) {
        case nodes::function::sin:
        case nodes::function::cos:
        case nodes::function::floor:
        case nodes::function::round:
        case nodes::function::erf:
            return choose_rare<variant>(facts, dtype);
        case nodes::function::exp:
        case nodes::function::log:
        case nodes::function::tanh:
        case nodes::function::sigmoid:
            return path_of_functions(facts, dtype, node.precision)
                .transform([&](ml::path path) -> backend::choice {
                    return {
                        .path = path,
                        .variant = std::to_underlying(backend::variant_of<variant>(dtype, path)),
                    };
                });
        default:
            return backend::arithmetic_choice<variant>(facts, dtype);
        }
    }

    auto record(backend::recorder& recorder, const nodes::unary& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded {
        namespace kernel = kernels::unary;

        const auto layout = backend::merged(inputs);
        const auto constants = kernel::specializations{
            .chosen = std::to_underlying(node.function),
            .rank = layout.rank(),
            .in_place = backend::is_in_place(inputs[0], result),
        };

        const auto slope = backend::rounded_to(result.dtype, node.parameter);
        if (!slope) {
            return std::unexpected(slope.error());
        }

        const auto source = recorder.bind(inputs[0]);
        const auto loop = backend::loop_over(backend::elements(result.extents), kernel::local_size.width);

        return recorder.run(
            {.kernel = "unary", .variant = choice.variant, .constants = constants.values()},
            kernel::arrays{
                .source = source.range,
                .result = recorder.bind(result).range,
            },
            kernel::constants{
                .count = loop.count,
                .row = loop.row,
                .extents = backend::words(layout.extents),
                .source = {.offset = source.offset, .strides = backend::words(layout.strides[0])},
                .slope = std::bit_cast<std::array<std::uint32_t, 2>>(*slope),
            },
            loop.groups, inputs, result);
    }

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
            .rank = layout.rank(),
        };

        return record_pairs<kernel::arrays, kernel::constants>(
            recorder, {.kernel = "comparison", .variant = choice.variant, .constants = constants.values()},
            layout, kernel::local_size.width, inputs, result);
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
            .rank = layout.rank(),
            .true_in_place = backend::is_in_place(inputs[1], result),
            .false_in_place = backend::is_in_place(inputs[2], result),
        };

        const auto condition = recorder.bind(inputs[0]);
        const auto if_true = recorder.bind(inputs[1]);
        const auto if_false = recorder.bind(inputs[2]);
        const auto loop = backend::loop_over(backend::elements(result.extents), kernel::local_size.width);

        return recorder.run(
            {.kernel = "select", .variant = choice.variant, .constants = constants.values()},
            kernel::arrays{
                .condition = condition.range,
                .if_true = if_true.range,
                .if_false = if_false.range,
                .result = recorder.bind(result).range,
            },
            kernel::constants{
                .count = loop.count,
                .row = loop.row,
                .extents = backend::words(layout.extents),
                .condition = {.offset = condition.offset, .strides = backend::words(layout.strides[0])},
                .if_true = {.offset = if_true.offset, .strides = backend::words(layout.strides[1])},
                .if_false = {.offset = if_false.offset, .strides = backend::words(layout.strides[2])},
            },
            loop.groups, inputs, result);
    }
} // namespace rei::ml::backend
