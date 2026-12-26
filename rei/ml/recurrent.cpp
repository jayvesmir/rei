#include <cmath>
#include <cstdint>
#include <random>
#include <ranges>
#include <source_location>
#include <utility>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/first_values.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/recurrent.hpp"

namespace rei::ml {
    namespace {
        template <typename CellType>
        auto drawn_cell(std::mt19937& random, const ml::recurrent_shape& shape, std::uint64_t gates,
                        std::source_location location) -> CellType {
            const auto bound = 1 / std::sqrt(static_cast<double>(shape.outputs));
            const auto rows = gates * shape.outputs;

            auto input_weight = detail::drawn_within(random, {rows, shape.inputs}, bound, location);
            auto state_weight =
                detail::drawn_after(input_weight, random, {rows, shape.outputs}, bound, location);
            auto input_bias = detail::drawn_after(state_weight, random, {rows}, bound, location);
            auto state_bias = detail::drawn_after(input_bias, random, {rows}, bound, location);
            return {
                .input_weight = std::move(input_weight),
                .state_weight = std::move(state_weight),
                .input_bias = std::move(input_bias),
                .state_bias = std::move(state_bias),
            };
        }

        auto gates_of(const ml::array& value, const ml::array& weight, const ml::array& bias,
                      std::uint64_t count, std::source_location location) -> std::vector<ml::array> {
            const auto product = ml::matmul(value, ml::transpose(weight, {1, 0}, location), location);
            const auto joined = ml::operand{product, location} + ml::operand{bias, location};
            if (joined.error()) {
                return std::vector(count, joined);
            }

            const auto width = joined.shape().extents().back() / count;
            return std::views::iota(std::uint64_t{0}, count) |
                   std::views::transform([&](std::uint64_t gate) -> ml::array {
                       return ml::slice(joined, -1, {.begin = gate * width, .end = (gate + 1) * width},
                                        location);
                   }) |
                   std::ranges::to<std::vector>();
        }
    } // namespace

    auto lstm::make(std::mt19937& random, const ml::recurrent_shape& shape, std::source_location location)
        -> ml::lstm {
        return drawn_cell<ml::lstm>(random, shape, 4, location);
    }

    auto lstm::operator()(const ml::array& input, const ml::lstm_state& state,
                          std::source_location location) const -> ml::lstm_state {
        const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
        const auto of_input = gates_of(input, input_weight, input_bias, 4, location);
        const auto of_state = gates_of(state.output, state_weight, state_bias, 4, location);
        const auto gate = [&](std::size_t index) -> ml::array {
            return here(of_input[index]) + here(of_state[index]);
        };
        const auto opened = [&](std::size_t index) -> ml::operand {
            return here(ml::sigmoid(gate(index), ml::precision::full, location));
        };

        const auto fresh = here(ml::tanh(gate(2), ml::precision::full, location));
        const auto cell = here(opened(1) * here(state.cell)) + here(opened(0) * fresh);
        return {
            .output = opened(3) * here(ml::tanh(cell, ml::precision::full, location)),
            .cell = cell,
        };
    }

    auto lstm::parameters() -> ml::parameters {
        return {
            {"weight_ih", input_weight},
            {"weight_hh", state_weight},
            {"bias_ih", input_bias},
            {"bias_hh", state_bias},
        };
    }

    auto gru::make(std::mt19937& random, const ml::recurrent_shape& shape, std::source_location location)
        -> ml::gru {
        return drawn_cell<ml::gru>(random, shape, 3, location);
    }

    auto gru::operator()(const ml::array& input, const ml::array& state, std::source_location location) const
        -> ml::array {
        const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
        const auto of_input = gates_of(input, input_weight, input_bias, 3, location);
        const auto of_state = gates_of(state, state_weight, state_bias, 3, location);
        const auto opened = [&](std::size_t index) -> ml::operand {
            return here(
                ml::sigmoid(here(of_input[index]) + here(of_state[index]), ml::precision::full, location));
        };

        const auto recalled = here(opened(0) * here(of_state[2]));
        const auto fresh = here(ml::tanh(here(of_input[2]) + recalled, ml::precision::full, location));
        return fresh + here(opened(1) * here(here(state) - fresh));
    }

    auto gru::parameters() -> ml::parameters {
        return {
            {"weight_ih", input_weight},
            {"weight_hh", state_weight},
            {"bias_ih", input_bias},
            {"bias_hh", state_bias},
        };
    }
} // namespace rei::ml
