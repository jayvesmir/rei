#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <source_location>

#include "rei/ml/array.hpp"

namespace rei::ml {
    struct pool_options {
        std::array<std::uint32_t, 2> window{2, 2};
        std::optional<std::array<std::uint32_t, 2>> stride{};
        std::array<std::uint32_t, 2> padding{};
    };

    [[nodiscard]] auto max_pool(const ml::array& value, const ml::pool_options& options = {},
                                std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto average_pool(const ml::array& value, const ml::pool_options& options = {},
                                    std::source_location location = std::source_location::current())
        -> ml::array;
} // namespace rei::ml
