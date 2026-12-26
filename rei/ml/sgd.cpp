#include <source_location>
#include <span>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/arrays.hpp"
#include "rei/ml/detail/optimizer.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/sgd.hpp"

namespace rei::ml {
    using detail::located;

    auto sgd_state::make(const ml::parameters& parameters, std::source_location location) -> ml::sgd_state {
        return {.velocities = detail::flat_zeros(parameters, location)};
    }

    auto sgd_state::parameters() -> ml::parameters {
        return {{"velocities", velocities}};
    }

    auto sgd(const ml::parameters& parameters, std::span<const ml::array> slopes, ml::sgd_state& state,
             const ml::sgd_options& options, std::source_location location) -> std::vector<ml::array> {
        const auto flat = detail::flattened("sgd", parameters, slopes, {state.velocities}, location);
        if (!flat) {
            return {flat.error()};
        }

        const auto weight = located{flat->weights, location};
        const auto pull = located{flat->slopes, location} + (weight * options.weight_decay);
        const auto velocities = (located{state.velocities, location} * options.momentum) + pull;
        const auto weights = ml::array{weight - (velocities * options.rate)};
        if (weights.error()) {
            return {weights};
        }

        state.velocities = velocities;
        return detail::write_back(parameters, weights, {velocities}, location);
    }
} // namespace rei::ml
