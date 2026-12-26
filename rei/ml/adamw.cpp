#include <cmath>
#include <source_location>
#include <span>
#include <vector>

#include "rei/ml/adamw.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/optimizer.hpp"
#include "rei/ml/parameters.hpp"

namespace rei::ml {
    auto adamw_state::make(const ml::parameters& parameters, std::source_location location)
        -> ml::adamw_state {
        const auto zeros = detail::flat_zeros(parameters, location);

        return {.means = zeros, .squares = zeros};
    }

    auto adamw_state::parameters() -> ml::parameters {
        return {{"means", means}, {"squares", squares}};
    }

    auto adamw(const ml::parameters& parameters, std::span<const ml::array> slopes, ml::adamw_state& state,
               const ml::adamw_options& options, std::source_location location) -> std::vector<ml::array> {
        const auto step =
            detail::flat_step_of("adamw", parameters, slopes, {state.means, state.squares}, location);
        if (!step) {
            return {step.error()};
        }

        const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
        const auto weight = here(step->weights);
        const auto slope = here(step->slopes);

        const auto steps = state.steps + 1;
        const auto [first, second] = options.betas;
        const auto rate = options.rate / (1 - std::pow(first, static_cast<double>(steps)));
        const auto root = std::sqrt(1 - std::pow(second, static_cast<double>(steps)));

        const auto means = here(here(state.means) * first) + (slope * (1 - first));
        const auto squares = here(here(state.squares) * second) + (here(slope * slope) * (1 - second));
        const auto spread = here(here(ml::sqrt(squares, location)) / root) + options.epsilon;
        const auto change = here(here(means) * rate) / spread;
        const auto changed = here(weight * (1 - (options.rate * options.weight_decay))) - change;
        if (changed.error()) {
            return {changed};
        }

        state = {.steps = steps, .means = means, .squares = squares};

        return detail::hand_out(parameters, changed, {means, squares}, location);
    }
} // namespace rei::ml
