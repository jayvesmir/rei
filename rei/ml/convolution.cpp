#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <source_location>
#include <utility>

#include "rei/ml/array.hpp"
#include "rei/ml/convolution.hpp"
#include "rei/ml/detail/first_values.hpp"
#include "rei/ml/parameters.hpp"

namespace rei::ml {
    namespace {
        auto bias_for(const ml::array& weight, std::mt19937& random, const ml::convolution_shape& shape,
                      double bound, std::source_location location) -> std::optional<ml::array> {
            if (!shape.bias) {
                return std::nullopt;
            }

            return weight.error() ? weight : detail::drawn_within(random, {shape.outputs}, bound, location);
        }

        auto channels_of_a_group(std::uint64_t channels, std::uint32_t groups) -> std::uint64_t {
            return groups == 0 ? 0 : channels / groups;
        }
    } // namespace

    auto convolution::make(std::mt19937& random, const ml::convolution_shape& shape,
                           const ml::convolution_options& options, std::source_location location)
        -> ml::convolution {
        const auto inputs = channels_of_a_group(shape.inputs, options.groups);
        const auto bound = 1 / std::sqrt(static_cast<double>(inputs * shape.kernel[0] * shape.kernel[1]));

        auto weight = detail::drawn_within(random, {shape.outputs, inputs, shape.kernel[0], shape.kernel[1]},
                                           bound, location);
        auto bias = bias_for(weight, random, shape, bound, location);
        return {
            .weight = std::move(weight),
            .bias = std::move(bias),
            .options = options,
        };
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
        const auto outputs = channels_of_a_group(shape.outputs, options.groups);
        const auto bound = 1 / std::sqrt(static_cast<double>(outputs * shape.kernel[0] * shape.kernel[1]));

        auto weight = detail::drawn_within(random, {shape.inputs, outputs, shape.kernel[0], shape.kernel[1]},
                                           bound, location);
        auto bias = bias_for(weight, random, shape, bound, location);
        return {
            .weight = std::move(weight),
            .bias = std::move(bias),
            .options = options,
        };
    }

    auto transposed_convolution::operator()(const ml::array& value, std::source_location location) const
        -> ml::array {
        return ml::convolve_transposed(value, weight, bias, options, location);
    }

    auto transposed_convolution::parameters() -> ml::parameters {
        return {{"weight", weight}, {"bias", bias}};
    }
} // namespace rei::ml
