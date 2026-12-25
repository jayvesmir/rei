#pragma once

#include <cstddef>

#include "rei/ml/vk/detail/plan.hpp"

namespace rei::ml::vk::detail {
    struct chain_limits {
        std::size_t axes;
        std::size_t inputs;
        std::size_t steps;
    };

    auto join_chains(detail::plan& plan, const detail::chain_limits& limits) -> void;
} // namespace rei::ml::vk::detail
