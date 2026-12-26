#pragma once

#include <cstdint>
#include <optional>
#include <source_location>

#include "rei/ml/array.hpp"

namespace rei::ml {
    [[nodiscard]] auto causal_mask(std::uint64_t count,
                                   std::source_location location = std::source_location::current())
        -> ml::array;
    [[nodiscard]] auto attention(const ml::array& query, const ml::array& key, const ml::array& value,
                                 const std::optional<ml::array>& mask = {},
                                 std::source_location location = std::source_location::current())
        -> ml::array;
} // namespace rei::ml
