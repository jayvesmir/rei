#include <cmath>
#include <cstdint>
#include <random>
#include <source_location>
#include <utility>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/arrays.hpp"
#include "rei/ml/detail/first_values.hpp"
#include "rei/ml/linear.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/recurrent.hpp"

namespace rei::ml {
    namespace {
        using detail::located;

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

        auto gate_of(const ml::array& gates, std::uint64_t index, std::uint64_t count,
                     std::source_location location) -> ml::array {
            if (gates.error()) {
                return gates;
            }

            const auto width = gates.shape().extents().back() / count;
            return ml::slice(gates, -1, {.begin = index * width, .end = (index + 1) * width}, location);
        }

        template <typename CellType> auto parameters_of(CellType& cell) -> ml::parameters {
            return {
                {"weight_ih", cell.input_weight},
                {"weight_hh", cell.state_weight},
                {"bias_ih", cell.input_bias},
                {"bias_hh", cell.state_bias},
            };
        }
    } // namespace

    auto lstm::make(std::mt19937& random, const ml::recurrent_shape& shape, std::source_location location)
        -> ml::lstm {
        return drawn_cell<ml::lstm>(random, shape, 4, location);
    }

    auto lstm::operator()(const ml::array& input, const ml::lstm_state& state,
                          std::source_location location) const -> ml::lstm_state {
        const auto of_input = ml::linear{.weight = input_weight, .bias = input_bias};
        const auto of_state = ml::linear{.weight = state_weight, .bias = state_bias};
        const auto gates = located{of_input(input, location), location} + of_state(state.output, location);
        const auto opened = ml::sigmoid(gates, ml::precision::full, location);
        const auto open = [&](std::uint64_t index) -> located {
            return {gate_of(opened, index, 4, location), location};
        };

        const auto fresh = ml::tanh(gate_of(gates, 2, 4, location), ml::precision::full, location);
        const auto cell = (open(1) * state.cell) + (open(0) * fresh);
        return {
            .output = open(3) * ml::tanh(cell, ml::precision::full, location),
            .cell = cell,
        };
    }

    auto lstm::parameters() -> ml::parameters {
        return parameters_of(*this);
    }

    auto gru::make(std::mt19937& random, const ml::recurrent_shape& shape, std::source_location location)
        -> ml::gru {
        return drawn_cell<ml::gru>(random, shape, 3, location);
    }

    auto gru::operator()(const ml::array& input, const ml::array& state, std::source_location location) const
        -> ml::array {
        const auto of_input = ml::linear{.weight = input_weight, .bias = input_bias}(input, location);
        const auto of_state = ml::linear{.weight = state_weight, .bias = state_bias}(state, location);
        const auto opened = [&](std::uint64_t index) -> located {
            const auto gate = located{gate_of(of_input, index, 3, location), location} +
                              gate_of(of_state, index, 3, location);
            return {ml::sigmoid(gate, ml::precision::full, location), location};
        };

        const auto recalled = opened(0) * gate_of(of_state, 2, 3, location);
        const auto sum = located{gate_of(of_input, 2, 3, location), location} + recalled;
        const auto fresh = located{ml::tanh(sum, ml::precision::full, location), location};
        return fresh + (opened(1) * (located{state, location} - fresh));
    }

    auto gru::parameters() -> ml::parameters {
        return parameters_of(*this);
    }
} // namespace rei::ml
