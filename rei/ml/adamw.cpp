#include <cmath>
#include <cstdint>
#include <format>
#include <ranges>
#include <source_location>
#include <span>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/adamw.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml {
    auto adamw_state::make(const ml::parameters& parameters, std::source_location location)
        -> ml::adamw_state {
        auto count = std::uint64_t{};
        auto dtype = ml::dtype::float32;
        for (const auto& [name, entry] : parameters.entries()) {
            const auto& array = entry.get();
            if (array.error()) {
                return {.means = array, .squares = array};
            }

            count += *array.shape().elements();
            dtype = array.dtype();
        }

        const auto zeros = ml::full({count}, 0, dtype, location);
        return {.means = zeros, .squares = zeros};
    }

    auto adamw_state::parameters() -> ml::parameters {
        return {{"means", means}, {"squares", squares}};
    }

    auto adamw(const ml::parameters& parameters, std::span<const ml::array> slopes, ml::adamw_state& state,
               const ml::adamw_options& options, std::source_location location) -> std::vector<ml::array> {
        const auto entries = parameters.entries();
        if (slopes.size() != entries.size()) {
            return {
                detail::operation::failed(rei::error{
                    ml::error_code::invalid_argument,
                    std::format("adamw of {} arrays got {} slopes", entries.size(), slopes.size()),
                    location,
                }),
            };
        }

        auto old_weights = std::vector<ml::array>{};
        auto new_slopes = std::vector<ml::array>{};
        auto total = std::uint64_t{};
        for (const auto& [entry, slope] : std::views::zip(entries, slopes)) {
            const auto& weight = entry.array.get();
            if (weight.error() || slope.error()) {
                return {weight.error() ? weight : slope};
            }
            if (slope.shape() != weight.shape()) {
                return {
                    detail::operation::failed(rei::error{
                        ml::error_code::shape_mismatch,
                        std::format("adamw: {} is {} and its slope {}", entry.name, weight.shape(),
                                    slope.shape()),
                        location,
                    }),
                };
            }

            const auto count = *weight.shape().elements();
            old_weights.push_back(ml::reshape(weight, {count}, location));
            new_slopes.push_back(ml::reshape(slope, {count}, location));
            total += count;
        }

        for (const auto& average : {state.means, state.squares}) {
            if (average.error()) {
                return {average};
            }
            if (average.shape() != ml::shape{total}) {
                return {
                    detail::operation::failed(rei::error{
                        ml::error_code::shape_mismatch,
                        std::format("adamw: an average is {} and the arrays have {} elements",
                                    average.shape(), total),
                        location,
                    }),
                };
            }
        }

        const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
        const auto weight = here(ml::concatenate(old_weights, 0, location));
        const auto slope = here(ml::concatenate(new_slopes, 0, location));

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

        auto result = std::vector{means, squares};
        auto begin = std::uint64_t{};
        for (const auto& [name, entry] : entries) {
            auto& array = entry.get();
            const auto shape = array.shape();
            const auto end = begin + *shape.elements();
            array =
                ml::reshape(ml::slice(changed, 0, {.begin = begin, .end = end}, location), shape, location);
            result.push_back(array);
            begin = end;
        }

        return result;
    }
} // namespace rei::ml
