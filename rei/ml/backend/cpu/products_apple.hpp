#pragma once

#include <cstdint>
#include <span>

#include "rei/ml/backend/cpu/sides.hpp"
#include "rei/ml/backend/cpu/threads.hpp"

namespace rei::ml::backend::cpu {
    [[nodiscard]] auto has_sme2() noexcept -> bool;

    auto multiply_in_sme2(std::span<const cpu::sides<float>> pairs, const cpu::totals<float>& totals) -> void;
    auto multiply_in_sme2(std::span<const cpu::sides<std::int8_t>> pairs,
                          const cpu::totals<std::uint32_t>& totals) -> void;
    auto multiply_in_sme2(std::span<const cpu::sides<std::uint8_t>> pairs,
                          const cpu::totals<std::uint32_t>& totals) -> void;
    auto multiply_in_sme2(std::span<const cpu::sides<std::int16_t>> pairs,
                          const cpu::totals<std::uint32_t>& totals) -> void;
    auto multiply_in_sme2(std::span<const cpu::sides<std::uint16_t>> pairs,
                          const cpu::totals<std::uint32_t>& totals) -> void;

    auto multiply_in_accelerate(std::span<const cpu::sides<float>> pairs, const cpu::totals<float>& totals,
                                cpu::thread_pool& pool) -> void;
    auto multiply_in_accelerate(std::span<const cpu::sides<double>> pairs, const cpu::totals<double>& totals,
                                cpu::thread_pool& pool) -> void;
} // namespace rei::ml::backend::cpu
