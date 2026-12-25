#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

#include "rei/ml/backend/cpu/products_vectors.hpp"
#include "rei/ml/backend/cpu/sides.hpp"
#include "rei/ml/backend/cpu/targets.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/dtype.hpp"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "rei/ml/backend/cpu/products_vectors.cpp"
#include "hwy/foreach_target.h"

#include "hwy/aligned_allocator.h"
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();

namespace rei::ml::backend::cpu::HWY_NAMESPACE {
    namespace {
        namespace portable = hwy::HWY_NAMESPACE;

        constexpr auto has_32_registers = HWY_ARCH_ARM_A64 || HWY_TARGET <= HWY_AVX3;
        constexpr auto rows_of_a_tile = std::uint64_t{6};
        constexpr auto vectors_of_a_row = has_32_registers ? 4uz : 2uz;
        constexpr auto turns_of_a_chunk = std::uint64_t{512};
        constexpr auto rows_of_a_block = 16 * rows_of_a_tile;
        constexpr auto products_of_a_block = std::uint64_t{512} * 1024;
        constexpr auto rows_that_pay_a_copy = 3 * rows_of_a_tile;

        template <typename ValueType>
        constexpr auto lanes = portable::MaxLanes(portable::ScalableTag<ValueType>{});
        template <typename ValueType> constexpr auto columns_of_a_tile = vectors_of_a_row * lanes<ValueType>;

        template <typename FactorType>
        using word_of = std::conditional_t<sizeof(FactorType) == 1, std::uint32_t, FactorType>;

        template <typename CallType, std::size_t... place>
        HWY_INLINE auto for_each_place(std::index_sequence<place...> /*places*/, CallType call) -> void {
            (call.template operator()<place>(), ...);
        }

        template <typename FactorType, typename TagType, typename VectorType>
        HWY_INLINE auto added(TagType tag, VectorType sum, VectorType one, VectorType other) -> VectorType {
            if constexpr (std::floating_point<FactorType>) {
                return portable::MulAdd(one, other, sum);
            } else if constexpr (sizeof(FactorType) == sizeof(std::uint32_t)) {
                return portable::Add(sum, portable::Mul(one, other));
            } else {
                using total =
                    std::conditional_t<std::signed_integral<FactorType>, std::int32_t, std::uint32_t>;
                const portable::Repartition<FactorType, TagType> bytes;
                const portable::Rebind<total, TagType> totals;
                return portable::BitCast(
                    tag, portable::SumOfMulQuadAccumulate(totals, portable::BitCast(bytes, one),
                                                          portable::BitCast(bytes, other),
                                                          portable::BitCast(totals, sum)));
            }
        }

        template <typename FactorType, typename ValueType>
        HWY_INLINE auto add_to_tile(const cpu::side<ValueType>& left, std::uint64_t rows,
                                    const cpu::side<ValueType>& right, std::uint64_t turns, ValueType* tile)
            -> void {
            using every_row = std::make_index_sequence<rows_of_a_tile>;
            using every_vector = std::make_index_sequence<vectors_of_a_row>;
            using vector = portable::Vec<portable::ScalableTag<ValueType>>;

            const portable::ScalableTag<ValueType> tag;
            constexpr auto wide = columns_of_a_tile<ValueType>;

            auto lefts = std::array<const ValueType*, rows_of_a_tile>{};
            for (auto row = std::uint64_t{}; row < rows_of_a_tile; row++) {
                lefts[row] = left.values.data() + (std::min(row, rows - 1) * left.line_step);
            }
            auto sums = std::array<std::array<vector, vectors_of_a_row>, rows_of_a_tile>{};
            for_each_place(every_row{}, [&]<std::size_t row> HWY_ATTR -> void {
                for_each_place(every_vector{}, [&]<std::size_t across> HWY_ATTR -> void {
                    sums[row][across] =
                        portable::LoadU(tag, tile + (row * wide) + (across * lanes<ValueType>));
                });
            });

            const auto* rights = right.values.data();
            for (auto turn = std::uint64_t{}; turn < turns; turn++) {
                auto factors = std::array<vector, vectors_of_a_row>{};
                for_each_place(every_vector{}, [&]<std::size_t across> HWY_ATTR -> void {
                    factors[across] = portable::LoadU(tag, rights + (across * lanes<ValueType>));
                });
                for_each_place(every_row{}, [&]<std::size_t row> HWY_ATTR -> void {
                    const auto factor = portable::Set(tag, lefts[row][turn * left.inner_step]);
                    for_each_place(every_vector{}, [&]<std::size_t across> HWY_ATTR -> void {
                        sums[row][across] =
                            added<FactorType>(tag, sums[row][across], factor, factors[across]);
                    });
                });
                rights += right.inner_step;
            }

            for_each_place(every_row{}, [&]<std::size_t row> HWY_ATTR -> void {
                for_each_place(every_vector{}, [&]<std::size_t across> HWY_ATTR -> void {
                    portable::StoreU(sums[row][across], tag,
                                     tile + (row * wide) + (across * lanes<ValueType>));
                });
            });
        }

        template <std::size_t block = 0, typename VectorType, typename ValueType>
        HWY_INLINE auto store_blocks(VectorType vector, ValueType* into, std::uint64_t step) -> void {
            constexpr auto values_of_a_block = 16 / sizeof(ValueType);
            if constexpr (block * values_of_a_block < lanes<ValueType>) {
                portable::StoreU(portable::ExtractBlock<static_cast<int>(block)>(vector),
                                 portable::Full128<ValueType>{}, into + (block * step));
                store_blocks<block + 1>(vector, into, step);
            }
        }

        template <typename ValueType>
        HWY_INLINE auto turn_lines(const cpu::side<ValueType>& side, std::uint64_t lines, std::uint64_t turns,
                                   ValueType* into) -> void {
            constexpr auto wide = columns_of_a_tile<ValueType>;
            constexpr auto together = 16 / sizeof(ValueType);
            const portable::ScalableTag<ValueType> tag;
            for (auto turn = std::uint64_t{}; turn < turns; turn += lanes<ValueType>) {
                for (auto line = std::uint64_t{}; line < lines; line += together) {
                    const auto* const from = side.values.data() + (line * side.line_step) + turn;
                    auto* const onto = into + (turn * wide) + line;
                    const auto first = portable::LoadU(tag, from);
                    const auto second = portable::LoadU(tag, from + side.line_step);
                    const auto low = portable::InterleaveLower(tag, first, second);
                    const auto high = portable::InterleaveUpper(tag, first, second);
                    if constexpr (together == 2) {
                        store_blocks(low, onto, 2 * wide);
                        store_blocks(high, onto + wide, 2 * wide);
                    } else {
                        const portable::RepartitionToWide<decltype(tag)> pairs;
                        const auto third = portable::LoadU(tag, from + (2 * side.line_step));
                        const auto fourth = portable::LoadU(tag, from + (3 * side.line_step));
                        const auto one = portable::BitCast(pairs, low);
                        const auto two = portable::BitCast(pairs, high);
                        const auto three =
                            portable::BitCast(pairs, portable::InterleaveLower(tag, third, fourth));
                        const auto four =
                            portable::BitCast(pairs, portable::InterleaveUpper(tag, third, fourth));
                        store_blocks(portable::BitCast(tag, portable::InterleaveLower(pairs, one, three)),
                                     onto, 4 * wide);
                        store_blocks(portable::BitCast(tag, portable::InterleaveUpper(pairs, one, three)),
                                     onto + wide, 4 * wide);
                        store_blocks(portable::BitCast(tag, portable::InterleaveLower(pairs, two, four)),
                                     onto + (2 * wide), 4 * wide);
                        store_blocks(portable::BitCast(tag, portable::InterleaveUpper(pairs, two, four)),
                                     onto + (3 * wide), 4 * wide);
                    }
                }
            }
        }

        template <typename ValueType>
        auto lay_out(const cpu::side<ValueType>& side, std::uint64_t lines, std::uint64_t turns,
                     std::span<ValueType> into) -> void {
            constexpr auto wide = columns_of_a_tile<ValueType>;
            constexpr auto together = 16 / sizeof(ValueType);
            if (lines < wide) {
                std::ranges::fill(into.first(turns * wide), ValueType{});
            }
            if (side.line_step == 1) {
                for (auto turn = std::uint64_t{}; turn < turns; turn++) {
                    std::ranges::copy(side.values.subspan(turn * side.inner_step, lines),
                                      into.subspan(turn * wide).begin());
                }
                return;
            }

            const auto is_turned = side.inner_step == 1;
            const auto turned_lines = is_turned ? lines / together * together : 0;
            const auto turned_turns = is_turned ? turns / lanes<ValueType> * lanes<ValueType> : 0;
            turn_lines(side, turned_lines, turned_turns, into.data());
            for (auto turn = std::uint64_t{}; turn < turns; turn++) {
                for (auto line = turn < turned_turns ? turned_lines : 0; line < lines; line++) {
                    into[(turn * wide) + line] =
                        side.values[(line * side.line_step) + (turn * side.inner_step)];
                }
            }
        }

        struct block {
            std::uint64_t first_row;
            std::uint64_t rows;
            std::uint64_t first_column;
            std::uint64_t columns;
        };

        template <typename FactorType>
        auto multiply_block(std::span<const cpu::sides<word_of<FactorType>>> pairs,
                            const cpu::totals<word_of<FactorType>>& totals, const block& block) -> void {
            using ValueType = word_of<FactorType>;

            constexpr auto wide = columns_of_a_tile<ValueType>;
            const auto held = hwy::AllocateAligned<ValueType>(turns_of_a_chunk * wide);
            const auto laid = std::span{held.get(), turns_of_a_chunk * wide};
            const auto end_of_rows = block.first_row + block.rows;
            const auto end_of_columns = block.first_column + block.columns;
            auto is_begun = false;
            for (const auto& [left, right, inner] : pairs) {
                for (auto turn = std::uint64_t{}; turn < inner; turn += turns_of_a_chunk) {
                    const auto turns = std::min(inner - turn, turns_of_a_chunk);
                    for (auto column = block.first_column; column < end_of_columns; column += wide) {
                        const auto columns = std::min<std::uint64_t>(end_of_columns - column, wide);
                        auto factors = right.from(column, turn);
                        if (right.line_step != 1 || columns < wide || block.rows > rows_that_pay_a_copy) {
                            lay_out(factors, columns, turns, laid);
                            factors = {.values = laid, .line_step = 1, .inner_step = wide};
                        }

                        for (auto row = block.first_row; row < end_of_rows; row += rows_of_a_tile) {
                            const auto rows = std::min(end_of_rows - row, rows_of_a_tile);
                            const auto place = totals.values.subspan((row * totals.row_step) + column);
                            auto tile = std::array<ValueType, rows_of_a_tile * wide>{};
                            if (is_begun) {
                                for (auto each = std::uint64_t{}; each < rows; each++) {
                                    std::copy_n(&place[each * totals.row_step], columns, &tile[each * wide]);
                                }
                            }
                            add_to_tile<FactorType>(left.from(row, turn), rows, factors, turns, tile.data());
                            for (auto each = std::uint64_t{}; each < rows; each++) {
                                std::copy_n(&tile[each * wide], columns, &place[each * totals.row_step]);
                            }
                        }
                    }
                    is_begun = true;
                }
            }
        }

        template <typename FactorType>
        auto multiply(std::span<const cpu::sides<word_of<FactorType>>> pairs,
                      const cpu::totals<word_of<FactorType>>& totals, cpu::thread_pool& pool) -> void {
            constexpr auto wide = std::uint64_t{columns_of_a_tile<word_of<FactorType>>};
            const auto parts = [](std::uint64_t whole, std::uint64_t part) -> std::uint64_t {
                return (whole + part - 1) / part;
            };
            auto inner = std::uint64_t{};
            for (const auto& pair : pairs) {
                inner += pair.inner;
            }

            const auto products_of_a_panel = std::min(totals.rows, rows_of_a_block) * inner * wide;
            const auto columns_of_a_block = parts(products_of_a_block, products_of_a_panel) * wide;
            const auto blocks_of_a_row = parts(totals.columns, columns_of_a_block);
            pool.run(parts(totals.rows, rows_of_a_block) * blocks_of_a_row, [&](std::uint64_t part) -> void {
                const auto row = part / blocks_of_a_row * rows_of_a_block;
                const auto column = part % blocks_of_a_row * columns_of_a_block;
                multiply_block<FactorType>(
                    pairs, totals,
                    {
                        .first_row = row,
                        .rows = std::min(totals.rows - row, rows_of_a_block),
                        .first_column = column,
                        .columns = std::min(totals.columns - column, columns_of_a_block),
                    });
            });
        }
    } // namespace
} // namespace rei::ml::backend::cpu::HWY_NAMESPACE

HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace rei::ml::backend::cpu {
    namespace {
        HWY_EXPORT_T(multiply_floats, multiply<float>);
        HWY_EXPORT_T(multiply_doubles, multiply<double>);
        HWY_EXPORT_T(multiply_words, multiply<std::uint32_t>);
        HWY_EXPORT_T(multiply_signed_bytes, multiply<std::int8_t>);
        HWY_EXPORT_T(multiply_unsigned_bytes, multiply<std::uint8_t>);
    } // namespace

    auto multiply_in_vectors(std::span<const cpu::sides<float>> pairs, const cpu::totals<float>& totals,
                             cpu::thread_pool& pool) -> void {
        HWY_DYNAMIC_DISPATCH_T(multiply_floats)(pairs, totals, pool);
    }

    auto multiply_in_vectors(std::span<const cpu::sides<double>> pairs, const cpu::totals<double>& totals,
                             cpu::thread_pool& pool) -> void {
        HWY_DYNAMIC_DISPATCH_T(multiply_doubles)(pairs, totals, pool);
    }

    auto multiply_in_vectors(std::span<const cpu::sides<std::uint32_t>> pairs,
                             const cpu::totals<std::uint32_t>& totals, cpu::thread_pool& pool) -> void {
        HWY_DYNAMIC_DISPATCH_T(multiply_words)(pairs, totals, pool);
    }

    auto multiply_bytes_in_vectors(ml::dtype bytes, std::span<const cpu::sides<std::uint32_t>> pairs,
                                   const cpu::totals<std::uint32_t>& totals, cpu::thread_pool& pool) -> void {
        if (bytes == ml::dtype::int8) {
            HWY_DYNAMIC_DISPATCH_T(multiply_signed_bytes)(pairs, totals, pool);
        } else {
            HWY_DYNAMIC_DISPATCH_T(multiply_unsigned_bytes)(pairs, totals, pool);
        }
    }
} // namespace rei::ml::backend::cpu
#endif
