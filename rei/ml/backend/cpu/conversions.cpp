#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <utility>

#include "rei/ml/backend/cpu/blocks.hpp"
#include "rei/ml/backend/cpu/conversions.hpp"
#include "rei/ml/backend/cpu/types.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::backend::cpu {
    namespace {
        struct short_float {
            std::uint32_t mantissa_bits;
            std::uint32_t top;
        };

        constexpr auto top_of_float = std::uint32_t{0x7F800000};
        constexpr auto mantissa_of_float = std::uint32_t{0x007FFFFF};
        constexpr auto quiet_float = std::uint32_t{0x00400000};
        constexpr auto top_of_double = std::uint64_t{0x7FF0000000000000};
        constexpr auto mantissa_of_double = std::uint64_t{0x000FFFFFFFFFFFFF};
        constexpr auto more_bits_of_double = 29U;

        auto short_float_of(ml::dtype dtype) noexcept -> short_float {
            return dtype == ml::dtype::float16 ? short_float{.mantissa_bits = 10, .top = 0x7C00}
                                               : short_float{.mantissa_bits = 7, .top = 0x7F80};
        }

        auto widened_nan(std::uint32_t bits, const short_float& format) noexcept -> float {
            const auto sign = (bits & 0x8000U) << 16U;
            const auto payload = (bits << (23 - format.mantissa_bits)) & mantissa_of_float;
            return std::bit_cast<float>(sign | top_of_float | payload);
        }

        auto narrowed_nan(float value, const short_float& format) noexcept -> std::uint16_t {
            const auto bits = std::bit_cast<std::uint32_t>(value);
            const auto sign = (bits >> 16U) & 0x8000U;
            const auto payload = (bits & mantissa_of_float) >> (23 - format.mantissa_bits);
            const auto quiet = 1U << (format.mantissa_bits - 1);
            return static_cast<std::uint16_t>(sign | format.top | (payload == 0 ? quiet : payload));
        }

        auto kept_nan(float value) noexcept -> double {
            const auto bits = std::bit_cast<std::uint32_t>(value);
            const auto sign = std::uint64_t{bits >> 31U} << 63U;
            const auto payload = std::uint64_t{bits & mantissa_of_float} << more_bits_of_double;
            return std::bit_cast<double>(sign | top_of_double | payload);
        }

        auto kept_nan(double value) noexcept -> float {
            const auto bits = std::bit_cast<std::uint64_t>(value);
            const auto sign = static_cast<std::uint32_t>(bits >> 63U) << 31U;
            const auto payload =
                static_cast<std::uint32_t>((bits & mantissa_of_double) >> more_bits_of_double);
            return std::bit_cast<float>(sign | top_of_float | (payload == 0 ? quiet_float : payload));
        }

        template <typename TargetType, typename SourceType>
        auto converted(SourceType value) noexcept -> TargetType {
            if constexpr (std::same_as<TargetType, SourceType>) {
                return value;
            } else if constexpr (std::floating_point<SourceType> && std::floating_point<TargetType>) {
                return std::isnan(value) ? kept_nan(value) : static_cast<TargetType>(value);
            } else if constexpr (std::floating_point<SourceType>) {
                using limits = std::numeric_limits<TargetType>;
                constexpr auto lowest = static_cast<SourceType>(limits::min());
                constexpr auto end = 2 * static_cast<SourceType>((limits::max() / 2) + 1);

                if (std::isnan(value)) {
                    return 0;
                }
                if (value >= end) {
                    return limits::max();
                }

                return value <= lowest ? limits::min() : static_cast<TargetType>(value);
            } else {
                return static_cast<TargetType>(value);
            }
        }

        auto rounded_to_odd(double value) noexcept -> float {
            const auto nearest = converted<float>(value);
            if (std::isnan(value) || static_cast<double>(nearest) == value) {
                return nearest;
            }

            const auto is_beyond = std::abs(static_cast<double>(nearest)) > std::abs(value);
            const auto below = is_beyond ? std::nextafter(nearest, 0.0F) : nearest;
            return std::bit_cast<float>(std::bit_cast<std::uint32_t>(below) | 1U);
        }

        template <std::integral ValueType> auto rounded_to_odd(ValueType value) noexcept -> float {
            const auto is_negative = std::cmp_less(value, 0);
            const auto bits = static_cast<std::uint64_t>(value);
            const auto magnitude = is_negative ? 0 - bits : bits;
            const auto dropped = std::max(std::bit_width(magnitude) - std::numeric_limits<float>::digits, 0);
            const auto kept = magnitude >> dropped;
            const auto odd = kept << dropped == magnitude ? kept : kept | 1U;
            const auto size = std::ldexp(static_cast<float>(odd), dropped);
            return is_negative ? -size : size;
        }

        template <ml::dtype dtype> auto floats_of_bytes() -> const std::array<float, 256>& {
            static const auto table = [] -> std::array<float, 256> {
                auto bytes = std::array<std::uint8_t, 256>{};
                std::ranges::iota(bytes, std::uint8_t{0});
                auto floats = std::array<float, 256>{};
                const auto given =
                    ml::tensor_view::make(dtype, {bytes.size()}, std::as_bytes(std::span{bytes}));
                std::ranges::copy(*ml::convert(*given, ml::dtype::float32)->values<float>(), floats.begin());

                return floats;
            }();

            return table;
        }

        auto table_of(ml::dtype dtype) -> const std::array<float, 256>& {
            switch (dtype) {
            case ml::dtype::float8_e4m3:
                return floats_of_bytes<ml::dtype::float8_e4m3>();
            case ml::dtype::float8_e5m2:
                return floats_of_bytes<ml::dtype::float8_e5m2>();
            case ml::dtype::float8_e4m3fnuz:
                return floats_of_bytes<ml::dtype::float8_e4m3fnuz>();
            default:
                return floats_of_bytes<ml::dtype::float8_e5m2fnuz>();
            }
        }

        auto widen_exactly(ml::dtype from, std::span<const std::uint16_t> values, std::span<float> into)
            -> void {
            const auto format = short_float_of(from);
            cpu::widen(from, values, into);
            for (auto i = 0uz; i < values.size(); i++) {
                into[i] = std::isnan(into[i]) ? widened_nan(values[i], format) : into[i];
            }
        }

        auto narrow_exactly(std::span<const float> values, ml::dtype target, std::span<std::uint16_t> into)
            -> void {
            const auto format = short_float_of(target);
            cpu::narrow(target, values, into);
            for (auto i = 0uz; i < values.size(); i++) {
                into[i] = std::isnan(values[i]) ? narrowed_nan(values[i], format) : into[i];
            }
        }

        template <typename SourceType>
        auto convert_from(std::span<const SourceType> values, ml::dtype target, std::span<std::byte> into)
            -> void {
            if (target == ml::dtype::boolean) {
                std::ranges::transform(
                    values, cpu::elements_in<std::uint8_t>(into).begin(),
                    [](SourceType value) -> std::uint8_t { return value != SourceType{} ? 1 : 0; });
                return;
            }
            if (target != ml::dtype::float16 && target != ml::dtype::bfloat16) {
                cpu::in_type_of(target, [&]<typename TargetType> -> void {
                    std::ranges::transform(
                        values, cpu::elements_in<TargetType>(into).begin(),
                        [](SourceType value) -> TargetType { return converted<TargetType>(value); });
                });
                return;
            }

            const auto words = cpu::elements_in<std::uint16_t>(into);
            if constexpr (std::same_as<SourceType, float>) {
                narrow_exactly(values, target, words);
            } else {
                auto held = std::array<float, cpu::most_at_once>{};
                const auto floats = std::span{held}.first(values.size());
                std::ranges::transform(values, floats.begin(),
                                       [](SourceType value) -> float { return rounded_to_odd(value); });
                narrow_exactly(floats, target, words);
            }
        }
    } // namespace

    auto convert(ml::dtype from, std::span<const std::byte> values, ml::dtype target,
                 std::span<std::byte> into) -> void {
        auto held = std::array<float, cpu::most_at_once>{};
        const auto floats = std::span{held}.first(values.size() * 8 / ml::bits(from));
        switch (from) {
        case ml::dtype::boolean: {
            auto bits = std::array<std::uint8_t, cpu::most_at_once>{};
            const auto held_bits = std::span{bits}.first(values.size());
            std::ranges::transform(values, held_bits.begin(), [](std::byte value) -> std::uint8_t {
                return value != std::byte{} ? 1 : 0;
            });
            convert_from<std::uint8_t>(held_bits, target, into);
            break;
        }
        case ml::dtype::float8_e4m3:
        case ml::dtype::float8_e5m2:
        case ml::dtype::float8_e4m3fnuz:
        case ml::dtype::float8_e5m2fnuz: {
            const auto& table = table_of(from);
            std::ranges::transform(values, floats.begin(), [&](std::byte value) -> float {
                return table[std::to_integer<std::size_t>(value)];
            });
            convert_from<float>(floats, target, into);
            break;
        }
        case ml::dtype::float16:
        case ml::dtype::bfloat16:
            widen_exactly(from, cpu::elements_in<std::uint16_t>(values), floats);
            convert_from<float>(floats, target, into);
            break;
        default:
            cpu::in_type_of(from, [&]<typename SourceType> -> void {
                convert_from(cpu::elements_in<SourceType>(values), target, into);
            });
        }
    }
} // namespace rei::ml::backend::cpu
