#pragma once

#include <cstdint>
#include <span>

#include "rei/ml/backend/cpu/sides.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::cpu {
    [[nodiscard]] auto has_amx() noexcept -> bool;

    auto multiply_bytes_in_amx(ml::dtype bytes, std::span<const cpu::sides<std::uint32_t>> pairs,
                               const cpu::totals<std::uint32_t>& totals, cpu::thread_pool& pool) -> void;
} // namespace rei::ml::backend::cpu
