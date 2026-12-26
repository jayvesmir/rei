#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/cpu/values.hpp"
#include "rei/ml/backend/memory.hpp"

namespace rei::ml::backend::cpu {
    struct tap {
        std::uint64_t index;
        std::int64_t offset;
    };

    struct axis {
        std::uint64_t first;
        std::uint64_t apart;
        std::uint64_t count;
        std::uint64_t step;
        std::vector<cpu::tap> taps;
    };

    using phase = std::array<cpu::axis, 2>;

    struct range {
        std::uint64_t begin;
        std::uint64_t end;
    };

    [[nodiscard]] inline auto positions_inside(const cpu::axis& axis, const cpu::tap& tap,
                                               std::uint64_t pixels) -> cpu::range {
        const auto first_from = [&](std::int64_t pixel) -> std::uint64_t {
            return pixel <= 0 ? 0 : backend::parts(static_cast<std::uint64_t>(pixel), axis.step);
        };
        const auto begin = std::min(first_from(-tap.offset), axis.count);
        const auto end = std::min(first_from(static_cast<std::int64_t>(pixels) - tap.offset), axis.count);

        return {.begin = begin, .end = std::max(begin, end)};
    }

    template <typename ValueType> class patches {
      private:
        const cpu::operand<ValueType>& m_source;
        std::array<std::uint64_t, 4> m_extents;
        const cpu::phase& m_phase;
        ValueType m_margin;
        std::int64_t m_lowest{};
        std::int64_t m_highest{};

        auto _read_row(std::uint64_t picture, std::uint64_t channel, std::int64_t row, ValueType centre,
                       std::span<ValueType> into) const -> void {
            const auto [pictures, channels, height, width] = m_extents;
            const auto& strides = m_source.strides;
            const auto begin = std::max<std::int64_t>(m_lowest, 0);
            const auto end = std::min(m_highest + 1, static_cast<std::int64_t>(width));
            if (begin >= end) {
                return;
            }

            const auto inside = into.subspan(static_cast<std::size_t>(begin - m_lowest),
                                             static_cast<std::size_t>(end - begin));
            if (row < 0 || std::cmp_greater_equal(row, height)) {
                std::ranges::fill(inside, m_margin);
                return;
            }
            const auto from = m_source.values.subspan((picture * strides[0]) + (channel * strides[1]) +
                                                      (static_cast<std::uint64_t>(row) * strides[2]) +
                                                      (static_cast<std::uint64_t>(begin) * strides[3]));
            if (strides[3] == 1) {
                for (auto i = 0uz; i < inside.size(); i++) {
                    inside[i] = static_cast<ValueType>(from[i] - centre);
                }
                return;
            }
            for (auto i = 0uz; i < inside.size(); i++) {
                inside[i] = static_cast<ValueType>(from[i * strides[3]] - centre);
            }
        }

        auto _spread_row(std::span<const ValueType> row, std::uint64_t column, std::span<ValueType> into,
                         std::uint64_t line, std::uint64_t length) const -> void {
            constexpr auto of_a_piece = std::uint64_t{16} / sizeof(ValueType);
            const auto& columns = m_phase[1];
            const auto from = [&](const cpu::tap& tap) -> std::span<const ValueType> {
                return row.subspan(static_cast<std::size_t>(tap.offset - m_lowest) + (column * columns.step));
            };
            if (columns.step != 1 || length < of_a_piece) {
                for (auto tap = 0uz; tap < columns.taps.size(); tap++) {
                    const auto values = from(columns.taps[tap]);
                    const auto onto = into.subspan(tap * line, length);
                    for (auto i = 0uz; i < length; i++) {
                        onto[i] = values[i * columns.step];
                    }
                }
                return;
            }

            for (auto done = std::uint64_t{}; done < length; done += of_a_piece) {
                const auto begin = std::min(done, length - of_a_piece);
                for (auto tap = 0uz; tap < columns.taps.size(); tap++) {
                    std::ranges::copy(from(columns.taps[tap]).subspan(begin).template first<of_a_piece>(),
                                      into.subspan((tap * line) + begin).begin());
                }
            }
        }

        auto _lay_out_row_of_taps(std::uint64_t channel, const cpu::tap& down, ValueType centre,
                                  std::uint64_t first, std::uint64_t count, std::span<ValueType> into) const
            -> void {
            const auto& [rows, columns] = m_phase;
            auto held = std::vector<ValueType>(static_cast<std::size_t>(m_highest - m_lowest) + 1, m_margin);
            auto picture = first / columns.count / rows.count;
            auto line = first / columns.count % rows.count;
            auto column = first % columns.count;
            for (auto done = std::uint64_t{}; done < count;) {
                const auto length = std::min(columns.count - column, count - done);
                _read_row(picture, channel, static_cast<std::int64_t>(line * rows.step) + down.offset, centre,
                          held);
                _spread_row(held, column, into.subspan(done), count, length);
                done += length;
                column = 0;
                line++;
                if (line == rows.count) {
                    line = 0;
                    picture++;
                }
            }
        }

      public:
        patches(const cpu::operand<ValueType>& source, const std::array<std::uint64_t, 4>& extents,
                const cpu::phase& phase, ValueType margin = {})
            : m_source(source), m_extents(extents), m_phase(phase), m_margin(margin) {
            const auto& columns = phase[1];
            if (!columns.taps.empty() && columns.count > 0) {
                const auto [lowest, highest] = std::ranges::minmax(columns.taps, {}, &cpu::tap::offset);
                m_lowest = lowest.offset;
                m_highest = highest.offset + static_cast<std::int64_t>((columns.count - 1) * columns.step);
            }
        }

        [[nodiscard]] auto positions() const noexcept -> std::uint64_t {
            return m_extents[0] * m_phase[0].count * m_phase[1].count;
        }
        [[nodiscard]] auto taps() const noexcept -> std::uint64_t {
            return m_phase[0].taps.size() * m_phase[1].taps.size();
        }

        auto lay_out(std::uint64_t first_channel, std::uint64_t channels, std::span<const ValueType> centres,
                     std::uint64_t first, std::uint64_t count, std::span<ValueType> into,
                     cpu::thread_pool& pool) const -> void {
            const auto& [rows, columns] = m_phase;
            const auto size = count * columns.taps.size();
            if (size == 0) {
                return;
            }

            cpu::in_parts(pool, channels * rows.taps.size(),
                          std::max<std::uint64_t>(cpu::elements_of_a_part / size, 1),
                          [&](std::uint64_t begin, std::uint64_t many) -> void {
                              for (auto each = begin; each < begin + many; each++) {
                                  const auto channel = first_channel + (each / rows.taps.size());
                                  _lay_out_row_of_taps(channel, rows.taps[each % rows.taps.size()],
                                                       centres.empty() ? ValueType{} : centres[channel],
                                                       first, count, into.subspan(each * size, size));
                              }
                          });
        }
    };
} // namespace rei::ml::backend::cpu
