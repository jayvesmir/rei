#pragma once

#include <cstddef>

#include "rei/ml/backend/plan.hpp"

namespace rei::ml::backend {
    struct chain_limits {
        std::size_t axes;
        std::size_t inputs;
        std::size_t steps;
    };

    auto join_chains(backend::plan& plan, const backend::chain_limits& limits) -> void;
} // namespace rei::ml::backend
