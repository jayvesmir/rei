#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <limits>
#include <optional>

#include "rei/core/error.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml {
    namespace {
        enum class float_encoding : std::uint8_t { ieee, finite, finite_unsigned_zero };

        struct float_format {
            std::int32_t exponent_bits;
            std::int32_t mantissa_bits;
            std::int32_t bias;
            float_encoding encoding;
        };

        constexpr auto double_format = float_format{
            .exponent_bits = 11,
            .mantissa_bits = 52,
            .bias = 1023,
            .encoding = float_encoding::ieee,
        };

        constexpr auto float_family = std::array{
            ml::dtype::float16,
            ml::dtype::bfloat16,
            ml::dtype::float32,
            ml::dtype::float64,
        };

        auto format_of(ml::dtype dtype) noexcept -> std::optional<float_format> {
            switch (dtype) {
            case ml::dtype::float16:
                return float_format{
                    .exponent_bits = 5,
                    .mantissa_bits = 10,
                    .bias = 15,
                    .encoding = float_encoding::ieee,
                };
            case ml::dtype::bfloat16:
                return float_format{
                    .exponent_bits = 8,
                    .mantissa_bits = 7,
                    .bias = 127,
                    .encoding = float_encoding::ieee,
                };
            case ml::dtype::float32:
                return float_format{
                    .exponent_bits = 8,
                    .mantissa_bits = 23,
                    .bias = 127,
                    .encoding = float_encoding::ieee,
                };
            case ml::dtype::float64:
                return double_format;
            case ml::dtype::float8_e5m2:
                return float_format{
                    .exponent_bits = 5,
                    .mantissa_bits = 2,
                    .bias = 15,
                    .encoding = float_encoding::ieee,
                };
            case ml::dtype::float8_e4m3:
                return float_format{
                    .exponent_bits = 4,
                    .mantissa_bits = 3,
                    .bias = 7,
                    .encoding = float_encoding::finite,
                };
            case ml::dtype::float8_e4m3fnuz:
                return float_format{
                    .exponent_bits = 4,
                    .mantissa_bits = 3,
                    .bias = 8,
                    .encoding = float_encoding::finite_unsigned_zero,
                };
            case ml::dtype::float8_e5m2fnuz:
                return float_format{
                    .exponent_bits = 5,
                    .mantissa_bits = 2,
                    .bias = 16,
                    .encoding = float_encoding::finite_unsigned_zero,
                };
            default:
                return std::nullopt;
            }
        }

        auto decode(const float_format& format, std::uint64_t bits) noexcept -> double {
            const auto top_exponent = (std::uint64_t{1} << format.exponent_bits) - 1;
            const auto mantissa_mask = (std::uint64_t{1} << format.mantissa_bits) - 1;
            const auto negative = (bits >> (format.exponent_bits + format.mantissa_bits)) != 0;
            const auto exponent = (bits >> format.mantissa_bits) & top_exponent;
            const auto mantissa = bits & mantissa_mask;

            if (format.encoding == float_encoding::ieee && exponent == top_exponent) {
                const auto double_top = (std::uint64_t{1} << double_format.exponent_bits) - 1;
                const auto sign = std::uint64_t{negative}
                                  << (double_format.exponent_bits + double_format.mantissa_bits);
                const auto payload = mantissa << (double_format.mantissa_bits - format.mantissa_bits);
                return std::bit_cast<double>(sign | (double_top << double_format.mantissa_bits) | payload);
            }
            if ((format.encoding == float_encoding::finite && exponent == top_exponent &&
                 mantissa == mantissa_mask) ||
                (format.encoding == float_encoding::finite_unsigned_zero && negative && exponent == 0 &&
                 mantissa == 0)) {
                return std::numeric_limits<double>::quiet_NaN();
            }

            const auto magnitude =
                exponent == 0
                    ? std::ldexp(static_cast<double>(mantissa), 1 - format.bias - format.mantissa_bits)
                    : std::ldexp(static_cast<double>(mantissa | (mantissa_mask + 1)),
                                 static_cast<std::int32_t>(exponent) - format.bias - format.mantissa_bits);

            return negative ? -magnitude : magnitude;
        }

        auto encode(const float_format& format, double value) noexcept -> std::uint64_t {
            const auto top_exponent = (std::uint64_t{1} << format.exponent_bits) - 1;
            const auto sign = std::uint64_t{std::signbit(value)}
                              << (format.exponent_bits + format.mantissa_bits);
            const auto infinity = sign | (top_exponent << format.mantissa_bits);
            const auto bits = std::bit_cast<std::uint64_t>(value);
            const auto fraction = bits & ((std::uint64_t{1} << double_format.mantissa_bits) - 1);

            if (std::isnan(value)) {
                const auto payload = fraction >> (double_format.mantissa_bits - format.mantissa_bits);
                if (payload == 0) {
                    return infinity | (std::uint64_t{1} << (format.mantissa_bits - 1));
                }

                return infinity | payload;
            }
            if (std::isinf(value)) {
                return infinity;
            }
            if (value == 0.0) {
                return sign;
            }

            const auto double_top = (std::uint64_t{1} << double_format.exponent_bits) - 1;
            const auto biased = static_cast<std::int32_t>((bits >> double_format.mantissa_bits) & double_top);
            const auto significand =
                biased == 0 ? fraction : (fraction | (std::uint64_t{1} << double_format.mantissa_bits));
            const auto scale = std::max(biased, 1) - double_format.bias - double_format.mantissa_bits;
            const auto magnitude = static_cast<std::int32_t>(std::bit_width(significand)) - 1 + scale;
            if (magnitude + format.bias >= static_cast<std::int32_t>(top_exponent)) {
                return infinity;
            }

            const auto quantum = std::max(magnitude, 1 - format.bias) - format.mantissa_bits;
            const auto dropped_bits = quantum - scale;
            auto kept = std::uint64_t{};
            if (dropped_bits == 0) {
                kept = significand;
            } else if (dropped_bits < std::numeric_limits<std::uint64_t>::digits) {
                kept = significand >> dropped_bits;
                const auto rest = significand & ((std::uint64_t{1} << dropped_bits) - 1);
                const auto half = std::uint64_t{1} << (dropped_bits - 1);
                if (rest > half || (rest == half && (kept & 1) != 0)) {
                    kept++;
                }
            }

            const auto exponent =
                static_cast<std::uint64_t>(quantum + format.mantissa_bits + format.bias - 1);
            return sign | ((exponent << format.mantissa_bits) + kept);
        }
    } // namespace

    auto convert(const ml::tensor_view& source, ml::dtype target) -> std::expected<ml::tensor, rei::error> {
        const auto within_family = std::ranges::contains(float_family, source.dtype()) &&
                                   std::ranges::contains(float_family, target);
        const auto decodes_to_float32 = target == ml::dtype::float32 && format_of(source.dtype()).has_value();
        if (!within_family && !decodes_to_float32) {
            return std::unexpected(rei::error{
                ml::error_code::unsupported_conversion,
                std::format("{} does not convert to {}", source.dtype(), target),
            });
        }

        auto converted = ml::tensor::make(target, source.shape());
        if (!converted) {
            return std::unexpected(converted.error());
        }

        const auto source_format = *format_of(source.dtype());
        const auto target_format = *format_of(target);
        const auto source_width = ml::bits(source.dtype()) / 8;
        const auto target_width = ml::bits(target) / 8;
        const auto input = source.bytes();
        const auto output = converted->bytes();
        for (auto i = 0uz; i < input.size() / source_width; i++) {
            auto bits = std::uint64_t{};
            std::memcpy(&bits, &input[i * source_width], source_width);
            const auto encoded = encode(target_format, decode(source_format, bits));
            std::memcpy(&output[i * target_width], &encoded, target_width);
        }

        return converted;
    }
} // namespace rei::ml
