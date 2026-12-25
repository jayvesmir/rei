#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>

#include "hwy/aligned_allocator.h"

#include "rei/ml/backend/cpu/blocks.hpp"
#include "rei/ml/backend/cpu/conversions.hpp"
#include "rei/ml/backend/cpu/layouts.hpp"
#include "rei/ml/backend/cpu/types.hpp"
#include "rei/ml/backend/cpu/views.hpp"

namespace rei::ml::backend::cpu {
    template <typename ValueType> using scratch = decltype(hwy::AllocateAligned<ValueType>(0));

    template <typename WorkType> auto in_blocks(std::size_t count, const WorkType& work) -> void {
        for (auto done = 0uz; done < count; done += cpu::most_at_once) {
            work(done, std::min(cpu::most_at_once, count - done));
        }
    }

    template <typename WorkType>
    auto for_each_block(const cpu::layout& layout, std::uint64_t first, std::uint64_t count,
                        const WorkType& work) -> void {
        constexpr auto fewest_of_a_row = cpu::most_at_once / 2;
        const auto row = layout.extents[layout.rank - 1];
        for (auto done = std::uint64_t{}; done < count;) {
            const auto element = first + done;
            const auto left =
                row < fewest_of_a_row ? count - done : std::min(count - done, row - (element % row));
            const auto size = std::min<std::uint64_t>(left, cpu::most_at_once);
            work(element, size);
            done += size;
        }
    }

    template <typename ValueType>
    auto read(const cpu::view& view, const cpu::layout& layout, std::size_t operand, std::uint64_t first,
              std::span<ValueType> into) -> void {
        if (view.dtype == cpu::dtype_of<ValueType>) {
            cpu::gather(cpu::elements_in<ValueType>(view.bytes), layout, operand, first, into);
            return;
        }

        cpu::in_words_of(view.dtype, [&]<typename WordType> -> void {
            const auto from = cpu::elements_in<WordType>(view.bytes);
            auto held = std::array<WordType, cpu::most_at_once>{};
            cpu::in_blocks(into.size(), [&](std::size_t done, std::size_t count) -> void {
                const auto words = std::span{held}.first(count);
                cpu::gather(from, layout, operand, first + done, words);
                cpu::convert(view.dtype, std::as_bytes(words), cpu::dtype_of<ValueType>,
                             std::as_writable_bytes(into.subspan(done, count)));
            });
        });
    }

    template <typename ValueType>
    auto store(std::span<const ValueType> values, const cpu::writable_view& result, const cpu::layout& layout,
               std::size_t operand, std::uint64_t first) -> void {
        if (result.dtype == cpu::dtype_of<ValueType>) {
            cpu::scatter(values, layout, operand, first, cpu::elements_in<ValueType>(result.bytes));
            return;
        }

        cpu::in_words_of(result.dtype, [&]<typename WordType> -> void {
            const auto into = cpu::elements_in<WordType>(result.bytes);
            auto held = std::array<WordType, cpu::most_at_once>{};
            cpu::in_blocks(values.size(), [&](std::size_t done, std::size_t count) -> void {
                const auto words = std::span{held}.first(count);
                const auto block = values.subspan(done, count);
                if constexpr (std::same_as<ValueType, float> && std::same_as<WordType, std::uint16_t>) {
                    cpu::narrow(result.dtype, block, words);
                } else {
                    cpu::convert(cpu::dtype_of<ValueType>, std::as_bytes(block), result.dtype,
                                 std::as_writable_bytes(words));
                }
                cpu::scatter(std::span<const WordType>{words}, layout, operand, first + done, into);
            });
        });
    }
} // namespace rei::ml::backend::cpu
