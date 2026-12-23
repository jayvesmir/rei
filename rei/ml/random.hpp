#pragma once

#include <array>
#include <cstdint>
#include <source_location>

#include "rei/ml/array.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml {
    using random_key = std::array<std::uint32_t, 2>;

    [[nodiscard]] auto child_key(const ml::random_key& key, std::uint32_t index) noexcept -> ml::random_key;

    [[nodiscard]] auto uniform(const ml::random_key& key, const ml::shape& shape,
                               ml::dtype dtype = ml::dtype::float32,
                               std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto normal(const ml::random_key& key, const ml::shape& shape,
                              ml::dtype dtype = ml::dtype::float32,
                              std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto dropout(const ml::array& value, const ml::random_key& key, double rate,
                               std::source_location location = std::source_location::current()) -> ml::array;
} // namespace rei::ml
