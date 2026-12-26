#pragma once

#include <random>
#include <source_location>

#include "rei/ml/array.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml::detail {
    [[nodiscard]] auto drawn_within(std::mt19937& random, ml::shape shape, double bound,
                                    std::source_location location) -> ml::array;
    [[nodiscard]] auto drawn_after(const ml::array& before, std::mt19937& random, ml::shape shape,
                                   double bound, std::source_location location) -> ml::array;
} // namespace rei::ml::detail
