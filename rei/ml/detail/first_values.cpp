#include <random>
#include <source_location>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/first_values.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::detail {
    auto drawn_within(std::mt19937& random, ml::shape shape, double bound, std::source_location location)
        -> ml::array {
        constexpr auto half = 0x1p31;

        auto tensor = ml::tensor::make(ml::dtype::float32, std::move(shape));
        if (!tensor) {
            return operation::failed(rei::error{
                tensor.error().code(),
                tensor.error().detail(),
                location,
            });
        }
        for (auto& value : *tensor->values<float>()) {
            value = static_cast<float>(((static_cast<double>(random()) / half) - 1) * bound);
        }

        return ml::array{std::move(*tensor), location};
    }

    auto drawn_after(const ml::array& before, std::mt19937& random, ml::shape shape, double bound,
                     std::source_location location) -> ml::array {
        return before.error() ? before : detail::drawn_within(random, std::move(shape), bound, location);
    }
} // namespace rei::ml::detail
