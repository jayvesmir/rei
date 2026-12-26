#pragma once

#include <cstdint>
#include <span>

#include "rei/ml/backend/cpu/sides.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::cpu {
    auto multiply_in_vectors(std::span<const cpu::sides<float>> pairs, const cpu::totals<float>& totals,
                             cpu::thread_pool& pool) -> void;
    auto multiply_in_vectors(std::span<const cpu::sides<double>> pairs, const cpu::totals<double>& totals,
                             cpu::thread_pool& pool) -> void;
    auto multiply_in_vectors(std::span<const cpu::sides<std::uint32_t>> pairs,
                             const cpu::totals<std::uint32_t>& totals, cpu::thread_pool& pool) -> void;
    auto multiply_bytes_in_vectors(ml::dtype bytes, std::span<const cpu::sides<std::uint32_t>> pairs,
                                   const cpu::totals<std::uint32_t>& totals, cpu::thread_pool& pool) -> void;
} // namespace rei::ml::backend::cpu
