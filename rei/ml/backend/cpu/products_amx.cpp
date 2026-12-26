#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "hwy/aligned_allocator.h"
#include "hwy/x86_cpuid.h"

#include "rei/ml/backend/cpu/products_amx.hpp"
#include "rei/ml/backend/cpu/sides.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::cpu {
    namespace {
        constexpr auto side_of_a_tile = std::uint64_t{16};
        constexpr auto side_of_a_block = 2 * side_of_a_tile;
        constexpr auto row_of_a_block = side_of_a_block * sizeof(std::uint32_t);

        struct alignas(64) tile_shapes {
            std::uint8_t palette{1};
            std::uint8_t start_row{};
            std::array<std::uint8_t, 14> reserved{};
            std::array<std::uint16_t, 16> bytes_of_a_row{64, 64, 64, 64, 64, 64, 64, 64};
            std::array<std::uint8_t, 16> rows{16, 16, 16, 16, 16, 16, 16, 16};
        };
        static_assert(sizeof(tile_shapes) == 64);

        template <bool are_signed>
        [[gnu::target("amx-tile,amx-int8")]] auto fill_block(std::span<const cpu::sides<std::uint32_t>> pairs,
                                                             std::uint64_t row, const std::uint32_t* panel,
                                                             std::uint32_t* block) -> void {
            _tile_zero(0);
            _tile_zero(1);
            _tile_zero(2);
            _tile_zero(3);
            for (const auto& [left, right, inner] : pairs) {
                const auto line = left.line_step * sizeof(std::uint32_t);
                const auto* upper = left.values.data() + (row * left.line_step);
                const auto* lower = upper + (side_of_a_tile * left.line_step);
                for (auto word = std::uint64_t{}; word < inner; word += side_of_a_tile) {
                    _tile_loadd(4, upper + word, line);
                    _tile_loadd(5, lower + word, line);
                    _tile_loadd(6, panel, row_of_a_block);
                    _tile_loadd(7, panel + side_of_a_tile, row_of_a_block);
                    if constexpr (are_signed) {
                        _tile_dpbssd(0, 4, 6);
                        _tile_dpbssd(1, 4, 7);
                        _tile_dpbssd(2, 5, 6);
                        _tile_dpbssd(3, 5, 7);
                    } else {
                        _tile_dpbuud(0, 4, 6);
                        _tile_dpbuud(1, 4, 7);
                        _tile_dpbuud(2, 5, 6);
                        _tile_dpbuud(3, 5, 7);
                    }
                    panel += side_of_a_tile * side_of_a_block;
                }
            }
            auto* const under = block + (side_of_a_tile * side_of_a_block);
            _tile_stored(0, block, row_of_a_block);
            _tile_stored(1, block + side_of_a_tile, row_of_a_block);
            _tile_stored(2, under, row_of_a_block);
            _tile_stored(3, under + side_of_a_tile, row_of_a_block);
        }

        template <bool are_signed>
        [[gnu::target("amx-tile,amx-int8")]] auto
        fill_panel(std::span<const cpu::sides<std::uint32_t>> pairs, const cpu::totals<std::uint32_t>& totals,
                   std::uint64_t column, std::span<std::uint32_t> panel) -> void {
            constexpr auto shapes = tile_shapes{};
            auto place = std::uint64_t{};
            for (const auto& [left, right, inner] : pairs) {
                for (auto word = std::uint64_t{}; word < inner; word++) {
                    for (auto line = std::uint64_t{}; line < side_of_a_block; line++) {
                        panel[place] = right.values[((column + line) * right.line_step) + word];
                        place++;
                    }
                }
            }

            const auto columns = std::min(totals.columns - column, side_of_a_block);
            alignas(64) auto block = std::array<std::uint32_t, side_of_a_block * side_of_a_block>{};
            _tile_loadconfig(&shapes);
            for (auto row = std::uint64_t{}; row < totals.rows; row += side_of_a_block) {
                fill_block<are_signed>(pairs, row, panel.data(), block.data());
                for (auto line = row; line < std::min(row + side_of_a_block, totals.rows); line++) {
                    std::copy_n(&block[(line - row) * side_of_a_block], columns,
                                &totals.values[(line * totals.row_step) + column]);
                }
            }
            _tile_release();
        }
    } // namespace

    auto has_amx() noexcept -> bool {
        static const auto found = [] -> bool {
            constexpr auto tiles_and_int8 = std::uint32_t{3} << 24U;
            constexpr auto ask_for_a_feature = 0x1023;
            constexpr auto tile_data = 18;

            auto registers = std::array<std::uint32_t, 4>{};
            hwy::x86::Cpuid(7, 0, registers.data());
            return (registers[3] & tiles_and_int8) == tiles_and_int8 &&
                   syscall(SYS_arch_prctl, ask_for_a_feature, tile_data) == 0;
        }();

        return found;
    }

    auto multiply_bytes_in_amx(ml::dtype bytes, std::span<const cpu::sides<std::uint32_t>> pairs,
                               const cpu::totals<std::uint32_t>& totals, cpu::thread_pool& pool) -> void {
        auto inner = std::uint64_t{};
        for (const auto& pair : pairs) {
            inner += pair.inner;
        }

        const auto words = inner * side_of_a_block;
        pool.run(backend::parts(totals.columns, side_of_a_block), [&](std::uint64_t part) -> void {
            const auto held = hwy::AllocateAligned<std::uint32_t>(words);
            const auto panel = std::span{held.get(), words};
            if (bytes == ml::dtype::int8) {
                fill_panel<true>(pairs, totals, part * side_of_a_block, panel);
            } else {
                fill_panel<false>(pairs, totals, part * side_of_a_block, panel);
            }
        });
    }
} // namespace rei::ml::backend::cpu
