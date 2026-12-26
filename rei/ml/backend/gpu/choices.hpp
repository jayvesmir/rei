#pragma once

#include <span>
#include <string>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml::backend {
    [[nodiscard]] auto operands_of(const ml::array& array) -> std::vector<ml::shape>;
    [[nodiscard]] auto operation_of(const ml::array& array) -> std::string;
    [[nodiscard]] auto candidates(const backend::facts& facts, const ml::array& array)
        -> std::vector<backend::candidate>;
    [[nodiscard]] auto pick(const backend::facts& facts, const ml::array& array,
                            std::span<const backend::candidate> candidates) -> backend::choice;
} // namespace rei::ml::backend
