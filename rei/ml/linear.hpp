#pragma once

#include <cstdint>
#include <optional>
#include <random>
#include <source_location>

#include "rei/ml/array.hpp"
#include "rei/ml/parameters.hpp"

namespace rei::ml {
    struct linear_shape {
        std::uint64_t inputs;
        std::uint64_t outputs;
        bool bias{true};
    };

    struct linear {
        ml::array weight;
        std::optional<ml::array> bias;

        [[nodiscard]] static auto make(std::mt19937& random, const ml::linear_shape& shape,
                                       std::source_location location = std::source_location::current())
            -> ml::linear;

        [[nodiscard]] auto operator()(const ml::array& value,
                                      std::source_location location = std::source_location::current()) const
            -> ml::array;
        [[nodiscard]] auto parameters() -> ml::parameters;
    };

    struct embedding_shape {
        std::uint64_t rows;
        std::uint64_t width;
    };

    struct embedding {
        ml::array weight;

        [[nodiscard]] static auto make(std::mt19937& random, const ml::embedding_shape& shape,
                                       std::source_location location = std::source_location::current())
            -> ml::embedding;

        [[nodiscard]] auto operator()(const ml::array& indices,
                                      std::source_location location = std::source_location::current()) const
            -> ml::array;
        [[nodiscard]] auto parameters() -> ml::parameters;
    };
} // namespace rei::ml
