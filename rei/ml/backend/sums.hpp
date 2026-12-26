#pragma once

#include <functional>

#include "rei/ml/array.hpp"
#include "rei/ml/backend/plan.hpp"

namespace rei::ml::backend {
    using sum_rule = std::function<auto(const ml::array& product)->bool>;

    auto join_sums(backend::plan& plan, const backend::sum_rule& takes) -> void;
} // namespace rei::ml::backend
