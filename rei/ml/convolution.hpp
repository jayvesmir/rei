#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <random>
#include <source_location>

#include "rei/ml/array.hpp"
#include "rei/ml/parameters.hpp"

namespace rei::ml {
    struct convolution_shape {
        std::uint64_t inputs;
        std::uint64_t outputs;
        std::array<std::uint64_t, 2> kernel;
        bool bias{true};
    };

    struct convolution {
        ml::array weight;
        std::optional<ml::array> bias;
        ml::convolution_options options{};

        [[nodiscard]] static auto make(std::mt19937& random, const ml::convolution_shape& shape,
                                       const ml::convolution_options& options = {},
                                       std::source_location location = std::source_location::current())
            -> ml::convolution;

        [[nodiscard]] auto operator()(const ml::array& value,
                                      std::source_location location = std::source_location::current()) const
            -> ml::array;
        [[nodiscard]] auto parameters() -> ml::parameters;
    };

    struct transposed_convolution {
        ml::array weight;
        std::optional<ml::array> bias;
        ml::convolution_options options{};

        [[nodiscard]] static auto make(std::mt19937& random, const ml::convolution_shape& shape,
                                       const ml::convolution_options& options = {},
                                       std::source_location location = std::source_location::current())
            -> ml::transposed_convolution;

        [[nodiscard]] auto operator()(const ml::array& value,
                                      std::source_location location = std::source_location::current()) const
            -> ml::array;
        [[nodiscard]] auto parameters() -> ml::parameters;
    };
} // namespace rei::ml
