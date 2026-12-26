#pragma once

#include <span>

#include "rei/ml/backend/cpu/chains.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::backend::cpu {
    auto compute(const nodes::reduce& node, std::span<const cpu::link> chain,
                 std::span<const cpu::view> inputs, const cpu::writable_view& result, cpu::thread_pool& pool)
        -> void;

    auto compute(const nodes::reduce& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void;
} // namespace rei::ml::backend::cpu
