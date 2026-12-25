#pragma once

#include <span>
#include <string>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/vk/detail/facts.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/plan.hpp"

namespace rei::ml::vk::detail {
    [[nodiscard]] auto operands_of(const ml::array& array) -> std::vector<ml::shape>;
    [[nodiscard]] auto operation_of(const ml::array& array) -> std::string;
    [[nodiscard]] auto candidates(const detail::facts& facts, const ml::array& array)
        -> std::vector<detail::candidate>;
    [[nodiscard]] auto pick(const detail::facts& facts, const ml::array& array,
                            std::span<const detail::candidate> candidates) -> detail::choice;
} // namespace rei::ml::vk::detail
