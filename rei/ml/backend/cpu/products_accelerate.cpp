#include <algorithm>
#include <concepts>
#include <cstdint>
#include <optional>
#include <span>

#include <Accelerate/Accelerate.h>

#include "hwy/aligned_allocator.h"

#include "rei/ml/backend/cpu/products_apple.hpp"
#include "rei/ml/backend/cpu/sides.hpp"
#include "rei/ml/backend/cpu/values.hpp"

namespace rei::ml::backend::cpu {
    namespace {
        constexpr auto most_products_of_a_small_one = std::uint64_t{65536};

        enum class lie : std::uint8_t { by_lines, by_turns };

        template <typename ValueType> class operand {
          private:
            cpu::scratch<ValueType> m_held{};
            const ValueType* m_first;
            std::uint64_t m_step;
            cpu::lie m_lie;

          public:
            operand(const cpu::side<ValueType>& side, std::uint64_t lines, std::uint64_t inner,
                    std::optional<cpu::lie> wanted)
                : m_first(side.values.data()) {
                const auto line_step = lines == 1 ? inner : side.line_step;
                const auto inner_step = inner == 1 ? lines : side.inner_step;
                if (wanted != cpu::lie::by_turns && inner_step == 1 && line_step >= inner) {
                    m_step = line_step;
                    m_lie = cpu::lie::by_lines;
                    return;
                }
                if (wanted != cpu::lie::by_lines && line_step == 1 && inner_step >= lines) {
                    m_step = inner_step;
                    m_lie = cpu::lie::by_turns;
                    return;
                }

                m_lie = wanted.value_or(cpu::lie::by_turns);
                m_step = m_lie == cpu::lie::by_lines ? inner : lines;
                m_held = hwy::AllocateAligned<ValueType>(lines * inner);
                m_first = m_held.get();
                for (auto turn = std::uint64_t{}; turn < inner; turn++) {
                    for (auto line = std::uint64_t{}; line < lines; line++) {
                        const auto place =
                            m_lie == cpu::lie::by_lines ? (line * m_step) + turn : (turn * m_step) + line;
                        m_held[place] = side.values[(line * side.line_step) + (turn * side.inner_step)];
                    }
                }
            }

            [[nodiscard]] auto first() const noexcept -> const ValueType* { return m_first; }
            [[nodiscard]] auto step() const noexcept -> __LAPACK_int {
                return static_cast<__LAPACK_int>(m_step);
            }
            [[nodiscard]] auto turned_from(cpu::lie straight) const noexcept -> CBLAS_TRANSPOSE {
                return m_lie == straight ? CblasNoTrans : CblasTrans;
            }
        };

        template <typename ValueType>
        auto multiply(std::span<const cpu::sides<ValueType>> pairs, const cpu::totals<ValueType>& totals)
            -> void {
            const auto rows = static_cast<__LAPACK_int>(totals.rows);
            const auto columns = static_cast<__LAPACK_int>(totals.columns);
            const auto row_step =
                static_cast<__LAPACK_int>(totals.rows == 1 ? totals.columns : totals.row_step);
            auto kept = ValueType{0};
            for (const auto& pair : pairs) {
                const auto is_small =
                    std::min(totals.rows, totals.columns) == 1 ||
                    totals.rows * totals.columns * pair.inner <= most_products_of_a_small_one;
                const auto straight = [&](cpu::lie lie) -> std::optional<cpu::lie> {
                    return is_small ? std::optional{lie} : std::nullopt;
                };
                const auto left = operand{pair.left, totals.rows, pair.inner, straight(cpu::lie::by_lines)};
                const auto right =
                    operand{pair.right, totals.columns, pair.inner, straight(cpu::lie::by_turns)};
                const auto inner = static_cast<__LAPACK_int>(pair.inner);
                const auto turns_left = left.turned_from(cpu::lie::by_lines);
                const auto turns_right = right.turned_from(cpu::lie::by_turns);
                if constexpr (std::same_as<ValueType, float>) {
                    cblas_sgemm(CblasRowMajor, turns_left, turns_right, rows, columns, inner, 1, left.first(),
                                left.step(), right.first(), right.step(), kept, totals.values.data(),
                                row_step);
                } else {
                    cblas_dgemm(CblasRowMajor, turns_left, turns_right, rows, columns, inner, 1, left.first(),
                                left.step(), right.first(), right.step(), kept, totals.values.data(),
                                row_step);
                }
                kept = 1;
            }
        }
    } // namespace

    auto multiply_in_accelerate(std::span<const cpu::sides<float>> pairs, const cpu::totals<float>& totals)
        -> void {
        multiply(pairs, totals);
    }

    auto multiply_in_accelerate(std::span<const cpu::sides<double>> pairs, const cpu::totals<double>& totals)
        -> void {
        multiply(pairs, totals);
    }
} // namespace rei::ml::backend::cpu
