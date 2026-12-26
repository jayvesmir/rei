#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <numeric>
#include <span>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels/binary.hpp"
#include "rei/ml/backend/gpu/kernels/copy.hpp"
#include "rei/ml/backend/gpu/kernels/unary.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"

namespace rei::ml::backend {
    auto choose(const backend::facts& facts, [[maybe_unused]] const nodes::binary& node,
                const ml::array& array) -> backend::chosen {
        return backend::arithmetic_choice<kernels::binary::variant>(facts, array.dtype());
    }

    auto record(backend::recorder& recorder, const nodes::binary& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded {
        namespace kernel = kernels::binary;

        const auto layout = backend::merged(inputs);
        const auto constants = kernel::specializations{
            .chosen = std::to_underlying(node),
            .rank = static_cast<std::uint32_t>(layout.extents.size()),
            .left_in_place = backend::is_in_place(inputs[0], result),
            .right_in_place = backend::is_in_place(inputs[1], result),
        };

        const auto left = recorder.bind(inputs[0]);
        const auto right = recorder.bind(inputs[1]);
        const auto count = backend::elements(result.extents);
        const auto grid = backend::grid_of(count, kernel::local_size.width);

        return recorder.run(
            {.kernel = "binary", .variant = choice.variant, .constants = constants.values()},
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

    auto choose(const backend::facts& facts, const nodes::unary& node, const ml::array& array)
        -> backend::chosen {
        using kernels::unary::variant;

        const auto dtype = array.dtype();
        const auto function = node.function;
        const auto approximated = function == nodes::function::exp || function == nodes::function::log ||
                                  function == nodes::function::tanh || function == nodes::function::sigmoid;

        auto path = backend::arithmetic(facts, dtype);
        if (approximated && dtype == ml::dtype::float64 && path == ml::path::hardware) {
            if (!facts.narrow_float64) {
                return std::unexpected(rei::error{
                    ml::error_code::no_kernel,
                    "the device has no such function in float64, and engine_options::narrow_float64 is off",
                });
            }

            path = ml::path::converted;
        }
        if (approximated && dtype == ml::dtype::float16 && node.precision == ml::precision::full &&
            path == ml::path::hardware) {
            if (!facts.stored.contains(ml::dtype::uint16)) {
                return std::unexpected(rei::error{
                    ml::error_code::no_kernel,
                    "ml::precision::full needs 16-bit integers here, which the device lacks",
                });
            }

            path = ml::path::generic;
        }

        return path.transform([&](ml::path chosen) -> backend::choice {
            return {
                .path = chosen,
                .variant = std::to_underlying(backend::variant_of<variant>(dtype, chosen)),
            };
        });
    }

    auto record(backend::recorder& recorder, const nodes::unary& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded {
        namespace kernel = kernels::unary;

        const auto layout = backend::merged(inputs);
        const auto constants = kernel::specializations{
            .chosen = std::to_underlying(node.function),
            .rank = static_cast<std::uint32_t>(layout.extents.size()),
            .in_place = backend::is_in_place(inputs[0], result),
        };

        const auto slope = backend::rounded_to(result.dtype, node.parameter);
        if (!slope) {
            return std::unexpected(slope.error());
        }

        const auto source = recorder.bind(inputs[0]);
        const auto count = backend::elements(result.extents);
        const auto grid = backend::grid_of(count, kernel::local_size.width);

        return recorder.run(
            {.kernel = "unary", .variant = choice.variant, .constants = constants.values()},
            kernel::arrays{
                .source = source.range,
                .result = recorder.bind(result).range,
            },
            kernel::constants{
                .count = static_cast<std::uint32_t>(count),
                .row = grid.row,
                .extents = backend::words(layout.extents),
                .source = {.offset = source.offset, .strides = backend::words(layout.strides[0])},
                .slope = std::bit_cast<std::array<std::uint32_t, 2>>(*slope),
            },
            grid.groups, inputs, result);
    }

    auto clear(backend::recorder& recorder, const backend::tensor& result) -> backend::recorded {
        auto cleared = result;
        cleared.extents = {backend::elements(result.extents)};
        cleared.storage.strides = {1};
        auto nothing = cleared;
        nothing.extents = {0};
        nothing.storage.strides = {0};

        return backend::copy(recorder, nothing, cleared);
    }

    auto copy(backend::recorder& recorder, const backend::tensor& source, const backend::tensor& result)
        -> backend::recorded {
        namespace kernel = kernels::copy;

        auto variant = backend::word_variant_of<kernel::variant>(recorder.facts(), source.dtype);
        if (!variant) {
            return std::unexpected(variant.error());
        }

        const auto padded = !std::ranges::equal(result.extents, source.extents, std::ranges::less_equal{});
        if (padded && result.storage.strides != backend::dense_strides(result.extents)) {
            return std::unexpected(rei::error{
                ml::error_code::invalid_argument,
                "a copy adds zeros around its source only in a result without gaps",
            });
        }

        auto layout = backend::layout{
            .extents = source.extents,
            .strides = {result.storage.strides, source.storage.strides},
        };
        if (!padded) {
            layout = backend::merged(std::array{result, source});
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

        const auto bound_source = recorder.bind(source);
        const auto bound_result = recorder.bind(result);
        const auto count = backend::elements(padded ? result.extents : extents);
        const auto grid = backend::grid_of(count, kernel::local_size.width);

        return recorder.run(
            {.kernel = "copy", .variant = std::to_underlying(*variant), .constants = constants.values()},
            kernel::arrays{
                .source = bound_source.range,
                .result = bound_result.range,
            },
            kernel::constants{
                .count = static_cast<std::uint32_t>(count),
                .row = grid.row,
                .extents = backend::words(extents),
                .source =
                    {
                        .offset = static_cast<std::uint32_t>(bound_source.offset / word),
                        .strides = backend::words(from),
                    },
                .result =
                    {
                        .offset = static_cast<std::uint32_t>(bound_result.offset / word),
                        .strides = backend::words(onto),
                    },
                .source_step = static_cast<std::uint32_t>(source_step),
                .result_step = static_cast<std::uint32_t>(result_step),
            },
            grid.groups, {&source, 1}, result);
    }

    auto copied(backend::recorder& recorder, const backend::tensor& source, backend::extents extents)
        -> std::expected<backend::tensor, rei::error> {
        auto result = recorder.scratch(source.dtype, std::move(extents));
        if (result) {
            if (auto recorded = backend::copy(recorder, source, *result); !recorded) {
                return std::unexpected(std::move(recorded).error());
            }
        }

        return result;
    }

    auto choose(const backend::facts& facts, [[maybe_unused]] const nodes::concatenate& node,
                const ml::array& array) -> backend::chosen {
        return backend::check_words(facts, array.dtype()).transform([] -> backend::choice { return {}; });
    }

    auto record(backend::recorder& recorder, const nodes::concatenate& node,
                [[maybe_unused]] const backend::choice& choice, std::span<const backend::tensor> inputs,
                const backend::tensor& result) -> backend::recorded {
        auto part = result;
        for (const auto& input : inputs) {
            part.extents = input.extents;
            if (auto copied = backend::copy(recorder, input, part); !copied) {
                return copied;
            }
            part.storage.offset += input.extents[node.axis] * result.storage.strides[node.axis];
        }

        return {};
    }
} // namespace rei::ml::backend
