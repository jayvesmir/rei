#pragma once

#include <cstdint>
#include <source_location>

#include "rei/ml/array.hpp"

namespace rei::ml {
    [[nodiscard]] auto cross_entropy(const ml::array& scores, const ml::array& targets,
                                     std::source_location location = std::source_location::current())
        -> ml::array;
    [[nodiscard]] auto cross_entropy(const ml::array& scores, const ml::array& targets, std::int64_t ignored,
                                     std::source_location location = std::source_location::current())
        -> ml::array;
    [[nodiscard]] auto binary_cross_entropy(const ml::array& scores, const ml::array& targets,
                                            std::source_location location = std::source_location::current())
        -> ml::array;
    [[nodiscard]] auto mean_squared_error(const ml::array& values, const ml::array& targets,
                                          std::source_location location = std::source_location::current())
        -> ml::array;
} // namespace rei::ml
