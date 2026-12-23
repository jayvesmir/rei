#pragma once

#include <source_location>
#include <span>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/parameters.hpp"

namespace rei::ml {
    struct sgd_options {
        double rate{1e-2};
        double momentum{0.9};
        double weight_decay{};
    };

    struct sgd_state {
        ml::array velocities;

        [[nodiscard]] static auto make(const ml::parameters& parameters,
                                       std::source_location location = std::source_location::current())
            -> ml::sgd_state;

        [[nodiscard]] auto parameters() -> ml::parameters;
    };

    [[nodiscard]] auto sgd(const ml::parameters& parameters, std::span<const ml::array> slopes,
                           ml::sgd_state& state, const ml::sgd_options& options = {},
                           std::source_location location = std::source_location::current())
        -> std::vector<ml::array>;
} // namespace rei::ml
