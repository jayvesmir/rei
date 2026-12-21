#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

#include "rei/ml/dtype.hpp"

namespace rei::formats::safetensors::detail {
    inline constexpr auto length_size = sizeof(std::uint64_t);
    inline constexpr std::string_view metadata_key = "__metadata__";

    inline constexpr auto spellings = std::array<std::string_view, 22>{
        "BOOL",    "F4",          "F6_E2M3",     "F6_E3M2", "U8",  "I8",  "F8_E5M2", "F8_E4M3",
        "F8_E8M0", "F8_E4M3FNUZ", "F8_E5M2FNUZ", "I16",     "U16", "F16", "BF16",    "I32",
        "U32",     "F32",         "C64",         "F64",     "I64", "U64",
    };

    static_assert(detail::spellings.size() == std::to_underlying(ml::dtype::uint64) + 1uz);

    [[nodiscard]] inline auto shape_bits(ml::dtype dtype, std::span<const std::uint64_t> extents) noexcept
        -> std::optional<std::uint64_t> {
        auto bits = std::uint64_t{ml::bits(dtype)};
        for (const auto extent : extents) {
            if (extent == 0) {
                continue;
            }
            if (bits > std::numeric_limits<std::uint64_t>::max() / extent) {
                return std::nullopt;
            }

            bits *= extent;
        }

        if (std::ranges::contains(extents, std::uint64_t{})) {
            return std::uint64_t{};
        }

        return bits;
    }
} // namespace rei::formats::safetensors::detail
