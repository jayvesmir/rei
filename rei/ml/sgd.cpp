#include <source_location>
#include <span>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/optimizer.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/sgd.hpp"

namespace rei::ml {
    auto sgd_state::make(const ml::parameters& parameters, std::source_location location) -> ml::sgd_state {
        return {.velocities = detail::flat_zeros(parameters, location)};
    }

    auto sgd_state::parameters() -> ml::parameters {
        return {{"velocities", velocities}};
    }

    auto sgd(const ml::parameters& parameters, std::span<const ml::array> slopes, ml::sgd_state& state,
             const ml::sgd_options& options, std::source_location location) -> std::vector<ml::array> {
        const auto step = detail::flat_step_of("sgd", parameters, slopes, {state.velocities}, location);
        if (!step) {
            return {step.error()};
        }

        const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
        const auto weights = here(step->weights);
        const auto pull = here(here(step->slopes) + here(weights * options.weight_decay));
        const auto velocities = here(here(state.velocities) * options.momentum) + pull;
        const auto changed = weights - here(here(velocities) * options.rate);
        if (changed.error()) {
            return {changed};
        }

        state.velocities = velocities;
        return detail::hand_out(parameters, changed, {velocities}, location);
    }
} // namespace rei::ml
