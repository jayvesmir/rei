#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <source_location>
#include <utility>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/convolution.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml {
    namespace {
        auto drawn(std::mt19937& random, ml::shape shape, double bound, std::source_location location)
            -> ml::array {
            constexpr auto half = 0x1p31;

            auto tensor = ml::tensor::make(ml::dtype::float32, std::move(shape));
            for (auto& value : *tensor->values<float>()) {
                value = static_cast<float>(((static_cast<double>(random()) / half) - 1) * bound);
            }

            return ml::array{std::move(*tensor), location};
        }
    } // namespace

    auto convolution::make(std::mt19937& random, const ml::convolution_shape& shape,
                           const ml::convolution_options& options, std::source_location location)
        -> ml::convolution {
        const auto inputs = shape.inputs / options.groups;
        const auto bound = 1 / std::sqrt(static_cast<double>(inputs * shape.kernel[0] * shape.kernel[1]));

        auto weight =
            drawn(random, {shape.outputs, inputs, shape.kernel[0], shape.kernel[1]}, bound, location);
        return {
            .weight = std::move(weight),
            .bias =
                shape.bias ? std::optional{drawn(random, {shape.outputs}, bound, location)} : std::nullopt,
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
        const auto outputs = shape.outputs / options.groups;
        const auto bound = 1 / std::sqrt(static_cast<double>(outputs * shape.kernel[0] * shape.kernel[1]));

        auto weight =
            drawn(random, {shape.inputs, outputs, shape.kernel[0], shape.kernel[1]}, bound, location);
        return {
            .weight = std::move(weight),
            .bias =
                shape.bias ? std::optional{drawn(random, {shape.outputs}, bound, location)} : std::nullopt,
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
