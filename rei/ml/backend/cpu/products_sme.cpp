#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include <arm_sme.h>
#include <sys/sysctl.h>

#include "hwy/aligned_allocator.h"

#include "rei/ml/backend/cpu/products_apple.hpp"
#include "rei/ml/backend/cpu/sides.hpp"

namespace rei::ml::backend::cpu {
    namespace {
        constexpr auto words_of_a_vector = std::uint64_t{16};
        constexpr auto lines_of_a_panel = 2 * words_of_a_vector;
        constexpr auto words_of_a_chunk = std::uint64_t{1024};
        constexpr auto columns_of_a_block = std::uint64_t{1024};
        constexpr auto words_of_a_wide_row = std::uint64_t{2048};
        constexpr auto uses_that_pay_a_copy = std::uint64_t{12};
        constexpr auto uses_that_pay_a_copy_of_wide_rows = std::uint64_t{3};

        struct panels {
            const float* first;
            std::uint64_t turn_step;
            std::uint64_t panel_step;
        };

        struct run {
            panels left;
            panels right;
            std::uint64_t turns;
        };

        constexpr auto parts(std::uint64_t whole, std::uint64_t part) noexcept -> std::uint64_t {
            return (whole + part - 1) / part;
        }

        template <typename ValueType> constexpr auto values_of_a_word = sizeof(float) / sizeof(ValueType);

        template <typename ValueType, std::uint64_t tile>
        [[gnu::target("sme2"), gnu::always_inline]] inline auto
        add_product(svfloat32_t left, svfloat32_t right) __arm_streaming __arm_inout("za") -> void {
            const auto all = svptrue_b8();
            if constexpr (std::same_as<ValueType, float>) {
                svmopa_za32_f32_m(tile, all, all, left, right);
            } else if constexpr (std::same_as<ValueType, std::int8_t>) {
                svmopa_za32_s8_m(tile, all, all, svreinterpret_s8(left), svreinterpret_s8(right));
            } else if constexpr (std::same_as<ValueType, std::uint8_t>) {
                svmopa_za32_u8_m(tile, all, all, svreinterpret_u8(left), svreinterpret_u8(right));
            } else if constexpr (std::same_as<ValueType, std::int16_t>) {
                svmopa_za32_s16_m(tile, all, all, svreinterpret_s16(left), svreinterpret_s16(right));
            } else {
                svmopa_za32_u16_m(tile, all, all, svreinterpret_u16(left), svreinterpret_u16(right));
            }
        }

        template <typename ValueType>
        [[gnu::target("sme2"), gnu::always_inline]] inline auto
        add_turn(svfloat32_t top, svfloat32_t bottom, svfloat32_t first,
                 svfloat32_t second) __arm_streaming __arm_inout("za") -> void {
            add_product<ValueType, 0>(top, first);
            add_product<ValueType, 1>(top, second);
            add_product<ValueType, 2>(bottom, first);
            add_product<ValueType, 3>(bottom, second);
        }

        template <typename ValueType>
        [[gnu::target("sme2"), gnu::always_inline]] inline auto
        add_run(const run& run, std::uint64_t row, std::uint64_t column, svcount_t down,
                svcount_t across) __arm_streaming __arm_inout("za") -> void {
            const auto& [left, right, turns] = run;
            const auto all = svptrue_c32();
            const auto* lefts = left.first + (row / lines_of_a_panel * left.panel_step);
            const auto* rights = right.first + (column / lines_of_a_panel * right.panel_step);
            const auto are_laid_out =
                left.panel_step != lines_of_a_panel && right.panel_step != lines_of_a_panel;
            const auto by_two = are_laid_out ? turns / 2 * 2 : 0;
            for (auto turn = std::uint64_t{}; turn < by_two; turn += 2) {
                const auto from_left = svld1_f32_x4(all, lefts);
                const auto from_right = svld1_f32_x4(all, rights);
                add_turn<ValueType>(svget4(from_left, 0), svget4(from_left, 1), svget4(from_right, 0),
                                    svget4(from_right, 1));
                add_turn<ValueType>(svget4(from_left, 2), svget4(from_left, 3), svget4(from_right, 2),
                                    svget4(from_right, 3));
                lefts += 2 * lines_of_a_panel;
                rights += 2 * lines_of_a_panel;
            }
            for (auto turn = by_two; turn < turns; turn++) {
                const auto from_left = svld1_f32_x2(down, lefts);
                const auto from_right = svld1_f32_x2(across, rights);
                add_turn<ValueType>(svget2(from_left, 0), svget2(from_left, 1), svget2(from_right, 0),
                                    svget2(from_right, 1));
                lefts += left.turn_step;
                rights += right.turn_step;
            }
        }

        template <typename ValueType, typename TotalType>
        [[gnu::target("sme2")]] __arm_new("za") __arm_locally_streaming auto fill_tiles(
            const run* runs, std::uint64_t many, std::uint64_t rows, std::uint64_t columns, TotalType* totals,
            std::uint64_t row_step, bool is_begun) -> void {
            for (auto begin = std::uint64_t{}; begin < columns; begin += columns_of_a_block) {
                const auto end = columns - begin < columns_of_a_block ? columns : begin + columns_of_a_block;
                for (auto row = std::uint64_t{}; row < rows; row += lines_of_a_panel) {
                    const auto down = svwhilelt_c32_u64(row, rows, 2);
                    const auto upper = rows - row < words_of_a_vector ? rows - row : words_of_a_vector;
                    const auto lower = rows - row < lines_of_a_panel ? rows - row - upper : words_of_a_vector;
                    for (auto column = begin; column < end; column += lines_of_a_panel) {
                        const auto first = svwhilelt_b32_u64(column, columns);
                        const auto second = svwhilelt_b32_u64(column + words_of_a_vector, columns);
                        auto* const top = totals + (row * row_step) + column;
                        auto* const bottom = top + (words_of_a_vector * row_step);
                        svzero_za();
                        if (is_begun) {
                            for (auto line = std::uint32_t{}; line < upper; line++) {
                                svld1_hor_za32(0, line, first, top + (line * row_step));
                                svld1_hor_za32(1, line, second, top + (line * row_step) + words_of_a_vector);
                            }
                            for (auto line = std::uint32_t{}; line < lower; line++) {
                                svld1_hor_za32(2, line, first, bottom + (line * row_step));
                                svld1_hor_za32(3, line, second,
                                               bottom + (line * row_step) + words_of_a_vector);
                            }
                        }

                        const auto across = svwhilelt_c32_u64(column, columns, 2);
                        for (auto each = std::uint64_t{}; each < many; each++) {
                            add_run<ValueType>(runs[each], row, column, down, across);
                        }

                        for (auto line = std::uint32_t{}; line < upper; line++) {
                            svst1_hor_za32(0, line, first, top + (line * row_step));
                            svst1_hor_za32(1, line, second, top + (line * row_step) + words_of_a_vector);
                        }
                        for (auto line = std::uint32_t{}; line < lower; line++) {
                            svst1_hor_za32(2, line, first, bottom + (line * row_step));
                            svst1_hor_za32(3, line, second, bottom + (line * row_step) + words_of_a_vector);
                        }
                    }
                }
            }
        }

        [[gnu::target("sme2")]] __arm_new("za") __arm_locally_streaming auto turn_lines(
            const std::byte* from, std::uint64_t line_step, std::uint64_t lines, std::uint64_t words,
            float* into) -> void {
            const auto all = svptrue_c32();
            const auto each = svptrue_b32();
            const auto upper = lines < words_of_a_vector ? lines : words_of_a_vector;
            svzero_za();
            for (auto done = std::uint64_t{}; done < words; done += words_of_a_vector) {
                const auto across = svwhilelt_b32_u64(done, words);
                const auto* const top = from + (done * sizeof(float));
                const auto* const bottom = top + (words_of_a_vector * line_step);
                for (auto line = std::uint32_t{}; line < upper; line++) {
                    svld1_hor_za32(0, line, across, top + (line * line_step));
                }
                for (auto line = std::uint32_t{}; line < lines - upper; line++) {
                    svld1_hor_za32(1, line, across, bottom + (line * line_step));
                }

                const auto rest = words - done < words_of_a_vector ? words - done : words_of_a_vector;
                auto word = std::uint32_t{};
                for (; word + 4 <= rest; word += 4) {
                    const auto uppers = svread_ver_za32_f32_vg4(0, word);
                    const auto lowers = svread_ver_za32_f32_vg4(1, word);
                    svst1_f32_x4(all, into,
                                 svcreate4(svget4(uppers, 0), svget4(lowers, 0), svget4(uppers, 1),
                                           svget4(lowers, 1)));
                    svst1_f32_x4(all, into + (2 * lines_of_a_panel),
                                 svcreate4(svget4(uppers, 2), svget4(lowers, 2), svget4(uppers, 3),
                                           svget4(lowers, 3)));
                    into += 4 * lines_of_a_panel;
                }
                for (; word < rest; word++) {
                    svst1_ver_za32(0, word, each, into);
                    svst1_ver_za32(1, word, each, into + words_of_a_vector);
                    into += lines_of_a_panel;
                }
            }
        }

        template <typename ValueType>
        [[gnu::target("sme2")]] __arm_locally_streaming auto
        join_turns(const ValueType* from, std::uint64_t inner_step, std::uint64_t lines, std::uint64_t inner,
                   float* into) -> void {
            const auto all = svptrue_c32();
            const auto none = svpfalse_b();
            for (auto turn = std::uint64_t{}; turn < inner; turn += values_of_a_word<ValueType>) {
                const auto left = inner - turn;
                if constexpr (std::same_as<ValueType, float>) {
                    svst1_f32_x2(all, into, svld1_f32_x2(svwhilelt_c32_u64(0, lines, 2), from));
                } else if constexpr (sizeof(ValueType) == 2) {
                    const auto taken = svwhilelt_b16_u64(0, lines);
                    const auto one = svld1(taken, from);
                    const auto other = svld1(left > 1 ? taken : none, from + (left > 1 ? inner_step : 0));
                    svst1_f32_x2(all, into, svreinterpret_f32(svzip(svcreate2(one, other))));
                } else {
                    const auto taken = svwhilelt_b8_u64(0, lines);
                    const auto first = svld1(taken, from);
                    const auto second = svld1(left > 1 ? taken : none, from + (left > 1 ? inner_step : 0));
                    const auto third = svld1(left > 2 ? taken : none, from + (left > 2 ? 2 * inner_step : 0));
                    const auto fourth =
                        svld1(left > 3 ? taken : none, from + (left > 3 ? 3 * inner_step : 0));
                    const auto joined = svreinterpret_f32(svzip(svcreate4(first, second, third, fourth)));
                    svst1_f32_x2(all, into, svcreate2(svget4(joined, 0), svget4(joined, 1)));
                }
                from += values_of_a_word<ValueType> * inner_step;
                into += lines_of_a_panel;
            }
        }

        template <typename ValueType>
        auto gather(const cpu::side<ValueType>& side, std::uint64_t lines, std::uint64_t first_word,
                    std::uint64_t inner, float* panel) -> void {
            constexpr auto of_a_word = values_of_a_word<ValueType>;
            const auto words = parts(inner, of_a_word);
            std::fill(panel + (first_word * lines_of_a_panel), panel + (words * lines_of_a_panel), 0.0F);
            for (auto turn = first_word * of_a_word; turn < inner; turn++) {
                for (auto line = std::uint64_t{}; line < lines; line++) {
                    auto* const word = panel + (turn / of_a_word * lines_of_a_panel) + line;
                    std::memcpy(reinterpret_cast<std::byte*>(word) + (turn % of_a_word * sizeof(ValueType)),
                                side.from(line, turn).values.data(), sizeof(ValueType));
                }
            }
        }

        template <typename ValueType>
        auto lay_out(const cpu::side<ValueType>& side, std::uint64_t lines, std::uint64_t inner, float* into)
            -> void {
            const auto words = parts(inner, values_of_a_word<ValueType>);
            for (auto first = std::uint64_t{}; first < lines; first += lines_of_a_panel) {
                const auto many = std::min(lines - first, lines_of_a_panel);
                const auto from = side.from(first, 0);
                if (side.line_step == 1) {
                    join_turns(from.values.data(), side.inner_step, many, inner, into);
                } else {
                    const auto whole = side.inner_step == 1 ? inner / values_of_a_word<ValueType> : 0;
                    turn_lines(std::as_bytes(from.values).data(), side.line_step * sizeof(ValueType), many,
                               whole, into);
                    gather(from, many, whole, inner, into);
                }
                into += words * lines_of_a_panel;
            }
        }

        template <typename ValueType>
        auto panels_of(const cpu::side<ValueType>& side, std::uint64_t lines, std::uint64_t other_lines,
                       std::uint64_t inner, float* held) -> panels {
            if constexpr (std::same_as<ValueType, float>) {
                const auto paying = side.inner_step < words_of_a_wide_row ? uses_that_pay_a_copy
                                                                          : uses_that_pay_a_copy_of_wide_rows;
                if (side.line_step == 1 && parts(other_lines, lines_of_a_panel) < paying) {
                    return {
                        .first = side.values.data(),
                        .turn_step = side.inner_step,
                        .panel_step = lines_of_a_panel,
                    };
                }
            }

            lay_out(side, lines, inner, held);
            return {
                .first = held,
                .turn_step = lines_of_a_panel,
                .panel_step = parts(inner, values_of_a_word<ValueType>) * lines_of_a_panel,
            };
        }

        template <typename ValueType, typename TotalType>
        auto multiply(std::span<const cpu::sides<ValueType>> pairs, const cpu::totals<TotalType>& totals)
            -> void {
            constexpr auto of_a_word = values_of_a_word<ValueType>;
            const auto rows = parts(totals.rows, lines_of_a_panel) * lines_of_a_panel;
            const auto columns = parts(totals.columns, lines_of_a_panel) * lines_of_a_panel;
            const auto held = hwy::AllocateAligned<float>(words_of_a_chunk * (rows + columns));
            auto runs = std::vector<run>{};
            auto words = std::uint64_t{};
            auto is_begun = false;
            const auto fill = [&] -> void {
                fill_tiles<ValueType>(runs.data(), runs.size(), totals.rows, totals.columns,
                                      totals.values.data(), totals.row_step, is_begun);
                runs.clear();
                words = 0;
                is_begun = true;
            };

            for (const auto& [left, right, inner] : pairs) {
                for (auto turn = std::uint64_t{}; turn < inner;) {
                    const auto turns = std::min(inner - turn, (words_of_a_chunk - words) * of_a_word);
                    auto* const held_left = held.get() + (words * rows);
                    auto* const held_right = held.get() + (words_of_a_chunk * rows) + (words * columns);
                    runs.push_back({
                        .left = panels_of(left.from(0, turn), totals.rows, totals.columns, turns, held_left),
                        .right =
                            panels_of(right.from(0, turn), totals.columns, totals.rows, turns, held_right),
                        .turns = parts(turns, of_a_word),
                    });
                    turn += turns;
                    words += runs.back().turns;
                    if (words == words_of_a_chunk) {
                        fill();
                    }
                }
            }
            if (!runs.empty()) {
                fill();
            }
        }
    } // namespace

    auto has_sme2() noexcept -> bool {
        static const auto found = [] -> bool {
            const auto number_of = [](const char* name) -> std::int32_t {
                auto number = std::int32_t{};
                auto size = sizeof(number);
                return sysctlbyname(name, &number, &size, nullptr, 0) == 0 ? number : 0;
            };
            return number_of("hw.optional.arm.FEAT_SME2") == 1 &&
                   number_of("hw.optional.arm.sme_max_svl_b") == words_of_a_vector * sizeof(float);
        }();

        return found;
    }

    auto multiply_in_sme2(std::span<const cpu::sides<float>> pairs, const cpu::totals<float>& totals)
        -> void {
        multiply(pairs, totals);
    }

    auto multiply_in_sme2(std::span<const cpu::sides<std::int8_t>> pairs,
                          const cpu::totals<std::uint32_t>& totals) -> void {
        multiply(pairs, totals);
    }

    auto multiply_in_sme2(std::span<const cpu::sides<std::uint8_t>> pairs,
                          const cpu::totals<std::uint32_t>& totals) -> void {
        multiply(pairs, totals);
    }

    auto multiply_in_sme2(std::span<const cpu::sides<std::int16_t>> pairs,
                          const cpu::totals<std::uint32_t>& totals) -> void {
        multiply(pairs, totals);
    }

    auto multiply_in_sme2(std::span<const cpu::sides<std::uint16_t>> pairs,
                          const cpu::totals<std::uint32_t>& totals) -> void {
        multiply(pairs, totals);
    }
} // namespace rei::ml::backend::cpu
