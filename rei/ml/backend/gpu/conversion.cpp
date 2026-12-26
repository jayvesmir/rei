#include <cstdint>
#include <expected>
#include <span>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels/convert.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/scaling.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend {
    namespace {
        enum class encoding : std::uint32_t {
            boolean,
            unsigned_integer,
            signed_integer,
            ieee,
            finite,
            finite_unsigned_zero,
        };

        struct format {
            backend::encoding encoding;
            std::uint32_t exponent_bits{};
        };

        auto format_of(ml::dtype dtype) noexcept -> format {
            switch (dtype) {
            case ml::dtype::boolean:
                return {.encoding = encoding::boolean};
            case ml::dtype::uint8:
            case ml::dtype::uint16:
            case ml::dtype::uint32:
            case ml::dtype::uint64:
                return {.encoding = encoding::unsigned_integer};
            case ml::dtype::int8:
            case ml::dtype::int16:
            case ml::dtype::int32:
            case ml::dtype::int64:
                return {.encoding = encoding::signed_integer};
            case ml::dtype::float8_e4m3:
                return {.encoding = encoding::finite, .exponent_bits = 4};
            case ml::dtype::float8_e4m3fnuz:
                return {.encoding = encoding::finite_unsigned_zero, .exponent_bits = 4};
            case ml::dtype::float8_e5m2fnuz:
                return {.encoding = encoding::finite_unsigned_zero, .exponent_bits = 5};
            case ml::dtype::float8_e5m2:
            case ml::dtype::float16:
                return {.encoding = encoding::ieee, .exponent_bits = 5};
            case ml::dtype::float64:
                return {.encoding = encoding::ieee, .exponent_bits = 11};
            default:
                return {.encoding = encoding::ieee, .exponent_bits = 8};
            }
        }
    } // namespace

    auto choose(const backend::facts& facts, [[maybe_unused]] const nodes::convert& node,
                const ml::array& array) -> backend::chosen {
        return backend::check_words(facts, array.dtype()).transform([] -> backend::choice {
            return {.path = ml::path::generic};
        });
    }

    auto record(backend::recorder& recorder, [[maybe_unused]] const nodes::convert& node,
                [[maybe_unused]] const backend::choice& choice, std::span<const backend::tensor> inputs,
                const backend::tensor& result) -> backend::recorded {
        return backend::convert(recorder, inputs.front(), result);
    }

    auto convert(backend::recorder& recorder, const backend::tensor& source, const backend::tensor& result)
        -> backend::recorded {
        return backend::convert(recorder, source, result, backend::scaling{});
    }

    auto convert(backend::recorder& recorder, const backend::tensor& source, const backend::tensor& result,
                 const backend::scaling& scaling) -> backend::recorded {
        namespace kernel = kernels::convert;

        const auto from = recorder.bind(source);
        if (from.range.size % 4 != 0) {
            return backend::copied(recorder, source, source.extents)
                .and_then([&](const backend::tensor& padded) -> backend::recorded {
                    return backend::convert(recorder, padded, result, scaling);
                });
        }

        const auto variant = backend::word_variant_of<kernel::variant>(recorder.facts(), result.dtype);
        if (!variant) {
            return std::unexpected(variant.error());
        }

        const auto layout = backend::merged({&source, 1});
        const auto source_format = format_of(source.dtype);
        const auto result_format = format_of(result.dtype);
        const auto constants = kernel::specializations{
            .from_encoding = std::to_underlying(source_format.encoding),
            .rank = static_cast<std::uint32_t>(layout.extents.size()),
            .from_bits = ml::bits(source.dtype),
            .from_exponent_bits = source_format.exponent_bits,
            .to_encoding = std::to_underlying(result_format.encoding),
            .to_bits = ml::bits(result.dtype),
            .to_exponent_bits = result_format.exponent_bits,
            .scales = static_cast<std::uint32_t>(scaling.exponents.size()),
            .top = scaling.top,
            .way = std::to_underlying(scaling.way),
            .hides_nan = scaling.hides_nan,
        };

        const auto count = backend::elements(result.extents);
        const auto grid = backend::grid_of(count, kernel::local_size.width);

        const auto exponents =
            scaling.exponents.empty() ? std::span{&source, 1} : std::span{scaling.exponents};
        recorder.ready(exponents);

        return recorder.run(
            {.kernel = "convert", .variant = std::to_underlying(*variant), .constants = constants.values()},
            kernel::arrays{
                .source = from.range,
                .first_exponent = recorder.bind(exponents.front()).range,
                .second_exponent = recorder.bind(exponents.back()).range,
                .result = recorder.bind(result).range,
            },
            kernel::constants{
                .count = static_cast<std::uint32_t>(count),
                .row = grid.row,
                .extents = backend::words(layout.extents),
                .source = {.offset = from.offset, .strides = backend::words(layout.strides[0])},
            },
            grid.groups, {&source, 1}, result);
    }

    auto converted(backend::recorder& recorder, const backend::tensor& source, ml::dtype dtype,
                   const backend::scaling& scaling) -> std::expected<backend::tensor, rei::error> {
        if (source.dtype == dtype && scaling.exponents.empty()) {
            return source;
        }

        auto result = recorder.scratch(dtype, source.extents);
        if (result) {
            if (auto recorded = backend::convert(recorder, source, *result, scaling); !recorded) {
                return std::unexpected(std::move(recorded).error());
            }
        }

        return result;
    }
} // namespace rei::ml::backend
