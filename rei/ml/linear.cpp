#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <source_location>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/first_values.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/linear.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/random.hpp"

namespace rei::ml {
    auto linear::make(std::mt19937& random, const ml::linear_shape& shape, std::source_location location)
        -> ml::linear {
        const auto bound = 1 / std::sqrt(static_cast<double>(shape.inputs));
        const auto weight = detail::drawn_within(random, {shape.outputs, shape.inputs}, bound, location);

        return {
            .weight = weight,
            .bias = shape.bias
                        ? std::optional{detail::drawn_after(weight, random, {shape.outputs}, bound, location)}
                        : std::nullopt,
        };
    }

    auto linear::operator()(const ml::array& value, std::source_location location) const -> ml::array {
        const auto product = ml::matmul(value, ml::transpose(weight, {1, 0}, location), location);

        return bias ? ml::operand{product, location} + ml::operand{*bias, location} : product;
    }

    auto linear::parameters() -> ml::parameters {
        return {{"weight", weight}, {"bias", bias}};
    }

    auto embedding::make(std::mt19937& random, const ml::embedding_shape& shape,
                         std::source_location location) -> ml::embedding {
        const auto first = static_cast<std::uint32_t>(random());
        const auto second = static_cast<std::uint32_t>(random());

        return {
            .weight = ml::normal({first, second}, {shape.rows, shape.width}, ml::dtype::float32, location),
        };
    }

    auto embedding::operator()(const ml::array& indices, std::source_location location) const -> ml::array {
        return ml::take(weight, indices, location);
    }

    auto embedding::parameters() -> ml::parameters {
        return {{"weight", weight}};
    }
} // namespace rei::ml
