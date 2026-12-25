#pragma once

#include <cstdint>
#include <span>
#include <string_view>

#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::cpu {
    namespace nodes = ml::detail::nodes;

    [[nodiscard]] auto vector_unit() -> std::string_view;

    auto widen(ml::dtype dtype, std::span<const std::uint16_t> from, std::span<float> into) -> void;
    auto narrow(ml::dtype dtype, std::span<const float> from, std::span<std::uint16_t> into) -> void;

    auto apply(nodes::function function, float slope, std::span<const float> from, std::span<float> into)
        -> void;
    auto apply(nodes::binary operation, std::span<const float> left, std::span<const float> right,
               std::span<float> into) -> void;
    auto apply(nodes::comparison comparison, std::span<const float> left, std::span<const float> right,
               std::span<float> into) -> void;
    auto choose(std::span<const float> condition, std::span<const float> if_true,
                std::span<const float> if_false, std::span<float> into) -> void;

    [[nodiscard]] auto total_of(std::span<const float> values) -> double;
    auto add_rows(std::span<const std::span<const float>> rows, std::span<double> totals) -> void;
} // namespace rei::ml::backend::cpu
