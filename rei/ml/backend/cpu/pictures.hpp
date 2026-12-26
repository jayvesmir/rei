#pragma once

#include <span>

#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::backend::cpu {
    namespace nodes = ml::detail::nodes;

    auto compute(const nodes::max_pool& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void;
    auto compute(const nodes::resize& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void;
    auto compute(const nodes::sample& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void;
} // namespace rei::ml::backend::cpu
