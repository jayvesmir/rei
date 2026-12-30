#pragma once

#include <cstdint>
#include <format>
#include <optional>
#include <string_view>

namespace rei::ml {
    enum class dtype : std::uint8_t {
        boolean,
        float4,
        float6_e2m3,
        float6_e3m2,
        uint8,
        int8,
        float8_e5m2,
        float8_e4m3,
        float8_e8m0,
        float8_e4m3fnuz,
        float8_e5m2fnuz,
        int16,
        uint16,
        float16,
        bfloat16,
        int32,
        uint32,
        float32,
        complex64,
        float64,
        int64,
        uint64,
    };

    [[nodiscard]] auto bits(ml::dtype dtype) noexcept -> std::uint32_t;
    [[nodiscard]] auto to_string(ml::dtype dtype) noexcept -> std::string_view;
    [[nodiscard]] auto to_dtype(std::string_view name) noexcept -> std::optional<ml::dtype>;
} // namespace rei::ml

template <> struct std::formatter<rei::ml::dtype> : std::formatter<std::string_view> {
    template <typename Context>
    auto format(rei::ml::dtype dtype, Context& context) const -> typename Context::iterator {
        return std::formatter<std::string_view>::format(rei::ml::to_string(dtype), context);
    }
};
