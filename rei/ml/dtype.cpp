#include <array>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

#include "rei/ml/dtype.hpp"

namespace rei::ml {
    namespace {
        struct dtype_info {
            std::string_view name;
            std::uint32_t bits;
        };

        constexpr auto dtype_table = std::array{
            dtype_info{.name = "boolean", .bits = 8},
            dtype_info{.name = "float4", .bits = 4},
            dtype_info{.name = "float6_e2m3", .bits = 6},
            dtype_info{.name = "float6_e3m2", .bits = 6},
            dtype_info{.name = "uint8", .bits = 8},
            dtype_info{.name = "int8", .bits = 8},
            dtype_info{.name = "float8_e5m2", .bits = 8},
            dtype_info{.name = "float8_e4m3", .bits = 8},
            dtype_info{.name = "float8_e8m0", .bits = 8},
            dtype_info{.name = "float8_e4m3fnuz", .bits = 8},
            dtype_info{.name = "float8_e5m2fnuz", .bits = 8},
            dtype_info{.name = "int16", .bits = 16},
            dtype_info{.name = "uint16", .bits = 16},
            dtype_info{.name = "float16", .bits = 16},
            dtype_info{.name = "bfloat16", .bits = 16},
            dtype_info{.name = "int32", .bits = 32},
            dtype_info{.name = "uint32", .bits = 32},
            dtype_info{.name = "float32", .bits = 32},
            dtype_info{.name = "complex64", .bits = 64},
            dtype_info{.name = "float64", .bits = 64},
            dtype_info{.name = "int64", .bits = 64},
            dtype_info{.name = "uint64", .bits = 64},
        };

        static_assert(dtype_table.size() == std::to_underlying(ml::dtype::uint64) + 1uz);
    } // namespace

    auto bits(ml::dtype dtype) noexcept -> std::uint32_t {
        return dtype_table[std::to_underlying(dtype)].bits;
    }

    auto to_string(ml::dtype dtype) noexcept -> std::string_view {
        return dtype_table[std::to_underlying(dtype)].name;
    }

    auto to_dtype(std::string_view name) noexcept -> std::optional<ml::dtype> {
        for (auto i = 0uz; i < dtype_table.size(); i++) {
            if (dtype_table[i].name == name) {
                return static_cast<ml::dtype>(i);
            }
        }

        return std::nullopt;
    }
} // namespace rei::ml
