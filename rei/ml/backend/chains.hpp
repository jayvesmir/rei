#pragma once

#include <cstddef>
#include <cstdint>

#include "rei/ml/backend/plan.hpp"

namespace rei::ml::backend {
    enum class step_kind : std::uint32_t { unary, binary, comparison, select };

    struct chain_limits {
        std::size_t axes;
        std::size_t inputs;
        std::size_t steps;
    };

    auto join_chains(backend::plan& plan, const backend::chain_limits& limits) -> void;
} // namespace rei::ml::backend
