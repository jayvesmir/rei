#pragma once

#include <span>

#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::backend::cpu {
    namespace nodes = ml::detail::nodes;

    auto copy(const cpu::view& source, const cpu::writable_view& result, cpu::thread_pool& pool) -> void;

    auto compute(const nodes::convert& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void;
    auto compute(const nodes::concatenate& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void;
    auto compute(const nodes::take& node, std::span<const cpu::view> inputs, const cpu::writable_view& result,
                 cpu::thread_pool& pool) -> void;
    auto compute(const nodes::argsort& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void;
    auto compute(const nodes::arrange& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void;
    auto compute(const nodes::random& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void;
} // namespace rei::ml::backend::cpu
