#pragma once

#include <span>

#include "rei/ml/backend/cpu/sides.hpp"
#include "rei/ml/backend/cpu/threads.hpp"

namespace rei::ml::backend::cpu {
    [[nodiscard]] auto has_sme2() noexcept -> bool;

    template <typename ValueType, typename TotalType>
    auto multiply_in_sme2(std::span<const cpu::sides<ValueType>> pairs, const cpu::totals<TotalType>& totals)
        -> void;

    template <typename ValueType>
    auto multiply_in_accelerate(std::span<const cpu::sides<ValueType>> pairs,
                                const cpu::totals<ValueType>& totals, cpu::thread_pool& pool) -> void;
} // namespace rei::ml::backend::cpu
