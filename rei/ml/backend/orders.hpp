#pragma once

#include <cstdint>

#include "rei/ml/dtype.hpp"

namespace rei::ml::backend {
    enum class ordering : std::uint32_t { of_unsigned, of_signed, of_floats };

    struct order_of_bits {
        backend::ordering ordering{};
        std::uint64_t sign;
        std::uint64_t infinity{};
    };

    [[nodiscard]] constexpr auto order_of(ml::dtype dtype) noexcept -> backend::order_of_bits {
        const auto sign = std::uint64_t{1} << (ml::bits(dtype) - 1U);
        const auto of_floats = [&](std::uint64_t infinity) -> backend::order_of_bits {
            return {.ordering = backend::ordering::of_floats, .sign = sign, .infinity = infinity};
        };

        switch (dtype) {
        case ml::dtype::float16:
            return of_floats(0x7C00);
        case ml::dtype::bfloat16:
            return of_floats(0x7F80);
        case ml::dtype::float32:
            return of_floats(0x7F800000);
        case ml::dtype::float64:
            return of_floats(0x7FF0000000000000);
        case ml::dtype::int8:
        case ml::dtype::int16:
        case ml::dtype::int32:
        case ml::dtype::int64:
            return {.ordering = backend::ordering::of_signed, .sign = sign};
        default:
            return {.sign = sign};
        }
    }
} // namespace rei::ml::backend
