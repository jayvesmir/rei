#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <source_location>

#include "rei/ml/array.hpp"
#include "rei/ml/convolution.hpp"
#include "rei/ml/detail/first_values.hpp"
#include "rei/ml/parameters.hpp"

namespace rei::ml {
    namespace {
        auto channels_of_a_group(std::uint64_t channels, std::uint32_t groups) -> std::uint64_t {
            return groups == 0 ? 0 : channels / groups;
        }

        template <typename LayerType>
        auto drawn_layer(std::mt19937& random, std::uint64_t kernels, std::uint64_t channels,
                         const ml::convolution_shape& shape, const ml::convolution_options& options,
                         std::source_location location) -> LayerType {
            const auto [height, width] = shape.kernel;
            const auto bound = 1 / std::sqrt(static_cast<double>(channels * height * width));
            const auto weight =
                detail::drawn_within(random, {kernels, channels, height, width}, bound, location);

            return {
                .weight = weight,
                .bias = shape.bias ? std::optional{detail::drawn_after(weight, random, {shape.outputs}, bound,
                                                                       location)}
                                   : std::nullopt,
                .options = options,
            };
        }
    } // namespace

    auto convolution::make(std::mt19937& random, const ml::convolution_shape& shape,
                           const ml::convolution_options& options, std::source_location location)
        -> ml::convolution {
        return drawn_layer<ml::convolution>(random, shape.outputs,
                                            channels_of_a_group(shape.inputs, options.groups), shape, options,
                                            location);
    }

    auto convolution::operator()(const ml::array& value, std::source_location location) const -> ml::array {
        return ml::convolve(value, weight, bias, options, location);
    }

    auto convolution::parameters() -> ml::parameters {
        return {{"weight", weight}, {"bias", bias}};
    }

    auto transposed_convolution::make(std::mt19937& random, const ml::convolution_shape& shape,
                                      const ml::convolution_options& options, std::source_location location)
        -> ml::transposed_convolution {
        return drawn_layer<ml::transposed_convolution>(random, shape.inputs,
                                                       channels_of_a_group(shape.outputs, options.groups),
                                                       shape, options, location);
    }

    auto transposed_convolution::operator()(const ml::array& value, std::source_location location) const
        -> ml::array {
        return ml::convolve_transposed(value, weight, bias, options, location);
    }

    auto transposed_convolution::parameters() -> ml::parameters {
        return {{"weight", weight}, {"bias", bias}};
    }
} // namespace rei::ml
