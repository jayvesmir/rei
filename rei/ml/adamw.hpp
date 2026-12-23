#pragma once

#include <array>
#include <cstdint>
#include <source_location>
#include <span>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/parameters.hpp"

namespace rei::ml {
    struct adamw_options {
        double rate{1e-3};
        std::array<double, 2> betas{0.9, 0.999};
        double epsilon{1e-8};
        double weight_decay{1e-2};
    };

    struct adamw_state {
        std::uint64_t steps{};
        ml::array means;
        ml::array squares;

        [[nodiscard]] static auto make(const ml::parameters& parameters,
                                       std::source_location location = std::source_location::current())
            -> ml::adamw_state;

        [[nodiscard]] auto parameters() -> ml::parameters;
    };

    [[nodiscard]] auto adamw(const ml::parameters& parameters, std::span<const ml::array> slopes,
                             ml::adamw_state& state, const ml::adamw_options& options = {},
                             std::source_location location = std::source_location::current())
        -> std::vector<ml::array>;
} // namespace rei::ml
