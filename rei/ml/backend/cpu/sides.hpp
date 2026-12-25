#pragma once

#include <cstdint>
#include <span>

#include "hwy/aligned_allocator.h"

namespace rei::ml::backend::cpu {
    template <typename ValueType> using scratch = decltype(hwy::AllocateAligned<ValueType>(0));

    template <typename ValueType> struct side {
        std::span<const ValueType> values;
        std::uint64_t line_step;
        std::uint64_t inner_step;

        [[nodiscard]] constexpr auto from(std::uint64_t line, std::uint64_t turn) const noexcept -> side {
            return {
                .values = values.subspan((line * line_step) + (turn * inner_step)),
                .line_step = line_step,
                .inner_step = inner_step,
            };
        }
    };

    template <typename ValueType> struct sides {
        cpu::side<ValueType> left;
        cpu::side<ValueType> right;
        std::uint64_t inner;
    };

    template <typename ValueType> struct totals {
        std::span<ValueType> values;
        std::uint64_t rows;
        std::uint64_t columns;
        std::uint64_t row_step;
    };
} // namespace rei::ml::backend::cpu
