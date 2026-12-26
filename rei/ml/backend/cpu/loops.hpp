#pragma once

#include <array>
#include <concepts>
#include <span>

#include "rei/ml/backend/cpu/chains.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::backend::cpu {
    auto compute(std::span<const cpu::link> chain, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void;

    template <typename NodeType>
    concept link_node = std::same_as<NodeType, nodes::unary> || std::same_as<NodeType, nodes::binary> ||
                        std::same_as<NodeType, nodes::comparison> || std::same_as<NodeType, nodes::select>;

    template <cpu::link_node NodeType>
    auto compute(const NodeType& node, std::span<const cpu::view> inputs, const cpu::writable_view& result,
                 cpu::thread_pool& pool) -> void {
        cpu::compute(std::array{cpu::link{.node = node}}, inputs, result, pool);
    }
} // namespace rei::ml::backend::cpu
