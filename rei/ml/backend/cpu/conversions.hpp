#pragma once

#include <cstddef>
#include <span>

#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::cpu {
    inline constexpr auto most_at_once = 1024uz;

    auto convert(ml::dtype from, std::span<const std::byte> values, ml::dtype target,
                 std::span<std::byte> into) -> void;
} // namespace rei::ml::backend::cpu
