#pragma once

#include <cstdint>
#include <random>
#include <source_location>

#include "rei/ml/array.hpp"
#include "rei/ml/parameters.hpp"

namespace rei::ml {
    struct recurrent_shape {
        std::uint64_t inputs;
        std::uint64_t outputs;
    };

    struct lstm_state {
        ml::array output;
        ml::array cell;
    };

    struct lstm {
        ml::array input_weight;
        ml::array state_weight;
        ml::array input_bias;
        ml::array state_bias;

        [[nodiscard]] static auto make(std::mt19937& random, const ml::recurrent_shape& shape,
                                       std::source_location location = std::source_location::current())
            -> ml::lstm;

        [[nodiscard]] auto operator()(const ml::array& input, const ml::lstm_state& state,
                                      std::source_location location = std::source_location::current()) const
            -> ml::lstm_state;
        [[nodiscard]] auto parameters() -> ml::parameters;
    };

    struct gru {
        ml::array input_weight;
        ml::array state_weight;
        ml::array input_bias;
        ml::array state_bias;

        [[nodiscard]] static auto make(std::mt19937& random, const ml::recurrent_shape& shape,
                                       std::source_location location = std::source_location::current())
            -> ml::gru;

        [[nodiscard]] auto operator()(const ml::array& input, const ml::array& state,
                                      std::source_location location = std::source_location::current()) const
            -> ml::array;
        [[nodiscard]] auto parameters() -> ml::parameters;
    };
} // namespace rei::ml
