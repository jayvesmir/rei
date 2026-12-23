#include <cstdint>
#include <expected>
#include <span>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/detail/scaling.hpp"
#include "rei/ml/vk/kernels/convert.hpp"

namespace rei::ml::vk::detail {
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
            detail::encoding encoding;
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

    auto choose(const detail::facts& facts, [[maybe_unused]] const nodes::convert& node,
                const ml::array& array) -> detail::chosen {
        using kernels::convert::variant;

        return detail::word_variant_of<variant>(facts, array.dtype())
            .transform([](variant) -> detail::choice { return {.path = ml::path::generic}; });
    }

    auto record(detail::recorder& recorder, [[maybe_unused]] const nodes::convert& node,
                [[maybe_unused]] const detail::choice& choice, std::span<const detail::tensor> inputs,
                const detail::tensor& result) -> detail::recorded {
        return detail::convert(recorder, inputs.front(), result);
    }

    auto convert(detail::recorder& recorder, const detail::tensor& source, const detail::tensor& result)
        -> detail::recorded {
        return detail::convert(recorder, source, result, detail::scaling{});
    }

    auto convert(detail::recorder& recorder, const detail::tensor& source, const detail::tensor& result,
                 const detail::scaling& scaling) -> detail::recorded {
        namespace kernel = kernels::convert;

        const auto from = recorder.bind(source);
        if (*from.range.size % 4 != 0) {
            const auto padded = recorder.scratch(source.dtype, source.extents);
            if (!padded) {
                return std::unexpected(padded.error());
            }

            return detail::copy(recorder, source, *padded).and_then([&] -> detail::recorded {
                return detail::convert(recorder, *padded, result, scaling);
            });
        }

        const auto variant = detail::word_variant_of<kernel::variant>(recorder.facts(), result.dtype);
        if (!variant) {
            return std::unexpected(variant.error());
        }

        const auto layout = detail::merged({&source, 1});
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
        const auto pipeline = detail::pipeline_of<kernel::set_0, kernel::constants>(
            recorder, "convert", *variant, constants.values());
        if (!pipeline) {
            return std::unexpected(pipeline.error());
        }

        const auto count = detail::elements(result.extents);
        const auto grid = detail::grid_of(count, kernel::local_size.width);

        const auto exponents =
            scaling.exponents.empty() ? std::span{&source, 1} : std::span{scaling.exponents};
        recorder.ready(exponents);

        auto& pass = recorder.pass({&source, 1}, result);
        pass.bind(*pipeline);
        pass.push_descriptors(kernel::set_0{
            .source = from.range,
            .first_exponent = recorder.bind(exponents.front()).range,
            .second_exponent = recorder.bind(exponents.back()).range,
            .result = recorder.bind(result).range,
        });
        pass.push_constants(kernel::constants{
            .count = static_cast<std::uint32_t>(count),
            .row = grid.row,
            .extents = detail::words(layout.extents),
            .source = {.offset = from.offset, .strides = detail::words(layout.strides[0])},
        });
        pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

        return {};
    }

    auto converted(detail::recorder& recorder, const detail::tensor& source, ml::dtype dtype,
                   const detail::scaling& scaling) -> std::expected<detail::tensor, rei::error> {
        auto result = recorder.scratch(dtype, source.extents);
        if (result) {
            if (auto recorded = detail::convert(recorder, source, *result, scaling); !recorded) {
                return std::unexpected(std::move(recorded).error());
            }
        }

        return result;
    }
} // namespace rei::ml::vk::detail
