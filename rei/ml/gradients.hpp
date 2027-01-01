#pragma once

#include <initializer_list>
#include <source_location>
#include <span>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/parameters.hpp"

namespace rei::ml {
    [[nodiscard]] auto gradients(const ml::array& loss, std::initializer_list<ml::array> parameters,
                                 std::source_location location = std::source_location::current())
        -> std::vector<ml::array>;
    [[nodiscard]] auto gradients(const ml::array& loss, std::span<const ml::array> parameters,
                                 std::source_location location = std::source_location::current())
        -> std::vector<ml::array>;
    [[nodiscard]] auto gradients(const ml::array& loss, const ml::parameters& parameters,
                                 std::source_location location = std::source_location::current())
        -> std::vector<ml::array>;
    [[nodiscard]] auto clip_by_norm(std::span<const ml::array> slopes, double limit,
                                    std::source_location location = std::source_location::current())
        -> std::vector<ml::array>;
} // namespace rei::ml
