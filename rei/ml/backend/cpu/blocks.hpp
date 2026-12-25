#pragma once

#include <cstdint>
#include <span>
#include <string_view>

#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::cpu {
    [[nodiscard]] auto vector_unit() -> std::string_view;

    auto widen(ml::dtype dtype, std::span<const std::uint16_t> from, std::span<float> into) -> void;
    auto narrow(ml::dtype dtype, std::span<const float> from, std::span<std::uint16_t> into) -> void;
} // namespace rei::ml::backend::cpu
