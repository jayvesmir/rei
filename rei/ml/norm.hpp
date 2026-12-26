#pragma once

#include <cstdint>
#include <source_location>

#include "rei/ml/array.hpp"
#include "rei/ml/parameters.hpp"

namespace rei::ml {
    struct batch_statistics {
        ml::array mean;
        ml::array variance;
    };

    struct batch_options {
        double epsilon{1e-5};
        double momentum{0.1};
    };

    struct normalized_batch {
        ml::array value;
        ml::batch_statistics statistics;
    };

    [[nodiscard]] auto normalize(const ml::array& value, const ml::axes& axes, double epsilon = 1e-5,
                                 std::source_location location = std::source_location::current())
        -> ml::array;
    [[nodiscard]] auto normalize_batch(const ml::array& value, const ml::batch_statistics& statistics,
                                       const ml::batch_options& options = {},
                                       std::source_location location = std::source_location::current())
        -> ml::normalized_batch;

    struct batch_norm {
        ml::array weight;
        ml::array bias;
        ml::batch_statistics statistics;
        ml::batch_options options{};

        [[nodiscard]] static auto make(std::uint64_t channels, const ml::batch_options& options = {},
                                       std::source_location location = std::source_location::current())
            -> ml::batch_norm;

        [[nodiscard]] auto operator()(const ml::array& value,
                                      std::source_location location = std::source_location::current()) const
            -> ml::array;
        [[nodiscard]] auto train(const ml::array& value,
                                 std::source_location location = std::source_location::current())
            -> ml::array;
        [[nodiscard]] auto parameters() -> ml::parameters;
    };

    struct group_norm {
        ml::array weight;
        ml::array bias;
        std::uint64_t groups;
        double epsilon{1e-5};

        [[nodiscard]] static auto make(std::uint64_t channels, std::uint64_t groups,
                                       std::source_location location = std::source_location::current())
            -> ml::group_norm;

        [[nodiscard]] auto operator()(const ml::array& value,
                                      std::source_location location = std::source_location::current()) const
            -> ml::array;
        [[nodiscard]] auto parameters() -> ml::parameters;
    };

    struct layer_norm {
        ml::array weight;
        ml::array bias;
        double epsilon{1e-5};

        [[nodiscard]] static auto make(std::uint64_t width,
                                       std::source_location location = std::source_location::current())
            -> ml::layer_norm;

        [[nodiscard]] auto operator()(const ml::array& value,
                                      std::source_location location = std::source_location::current()) const
            -> ml::array;
        [[nodiscard]] auto parameters() -> ml::parameters;
    };

    struct rms_norm {
        ml::array weight;
        double epsilon{1e-5};

        [[nodiscard]] static auto make(std::uint64_t width,
                                       std::source_location location = std::source_location::current())
            -> ml::rms_norm;

        [[nodiscard]] auto operator()(const ml::array& value,
                                      std::source_location location = std::source_location::current()) const
            -> ml::array;
        [[nodiscard]] auto parameters() -> ml::parameters;
    };
} // namespace rei::ml
