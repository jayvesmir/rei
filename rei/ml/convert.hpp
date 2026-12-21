#pragma once

#include <expected>

#include "rei/core/error.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml {
    [[nodiscard]] auto convert(const ml::tensor_view& source, ml::dtype target)
        -> std::expected<ml::tensor, rei::error>;
} // namespace rei::ml
