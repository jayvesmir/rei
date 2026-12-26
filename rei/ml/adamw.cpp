#include <cmath>
#include <source_location>
#include <span>
#include <vector>

#include "rei/ml/adamw.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/arrays.hpp"
#include "rei/ml/detail/optimizer.hpp"
#include "rei/ml/parameters.hpp"

namespace rei::ml {
    using detail::located;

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
        const auto flat =
            detail::flattened("adamw", parameters, slopes, {state.means, state.squares}, location);
        if (!flat) {
            return {flat.error()};
        }

        const auto steps = state.steps + 1;
        const auto [first, second] = options.betas;
        const auto rate = options.rate / (1 - std::pow(first, static_cast<double>(steps)));
        const auto root = std::sqrt(1 - std::pow(second, static_cast<double>(steps)));

        const auto weight = located{flat->weights, location};
        const auto slope = located{flat->slopes, location};
        const auto means = (located{state.means, location} * first) + (slope * (1 - first));
        const auto squares = (located{state.squares, location} * second) + (slope * slope * (1 - second));
        const auto spread = (located{ml::sqrt(squares, location), location} / root) + options.epsilon;
        const auto change = means * rate / spread;
        const auto weights = ml::array{(weight * (1 - (options.rate * options.weight_decay))) - change};
        if (weights.error()) {
            return {weights};
        }

        state = {.steps = steps, .means = means, .squares = squares};

        return detail::write_back(parameters, weights, {means, squares}, location);
    }
} // namespace rei::ml
