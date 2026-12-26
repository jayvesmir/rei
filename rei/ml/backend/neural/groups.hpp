#pragma once

#include <cstddef>

#include "rei/ml/backend/plan.hpp"

namespace rei::ml::backend::neural {
    auto find_groups(backend::plan& plan) -> void;
    auto join(backend::plan& plan, std::size_t group) -> void;
} // namespace rei::ml::backend::neural
