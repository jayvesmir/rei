#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::backend::neural {
    [[nodiscard]] auto is_weight(const ml::array& array) -> bool;
    [[nodiscard]] auto is_constant(const ml::array& operand) -> bool;
    [[nodiscard]] auto weight_of(const ml::array& product) -> std::optional<ml::array>;

    auto write(const backend::plan& plan, backend::group& group) -> void;
    [[nodiscard]] auto rebuilt(const ml::array& constant) -> ml::array;
    [[nodiscard]] auto weights_of(std::span<const ml::tensor> constants) -> std::vector<std::byte>;
} // namespace rei::ml::backend::neural
