#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "hwy/aligned_allocator.h"

#include "rei/ml/backend/cpu/conversions.hpp"
#include "rei/ml/backend/cpu/layouts.hpp"
#include "rei/ml/backend/cpu/products.hpp"
#include "rei/ml/backend/cpu/products_vectors.hpp"
#include "rei/ml/backend/cpu/sides.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/cpu/types.hpp"
#include "rei/ml/backend/cpu/values.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/detail/refusals.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/tensor.hpp"

#if defined(__APPLE__) && defined(__aarch64__)
#include "rei/ml/backend/cpu/products_apple.hpp"
#elif defined(__linux__) && defined(__x86_64__)
#include "rei/ml/backend/cpu/products_amx.hpp"
#endif

namespace rei::ml::backend::cpu {
    namespace {
        constexpr auto fewest_products_of_a_matrix_unit = std::uint64_t{4096};
        constexpr auto fewest_products_of_a_large_one = std::uint64_t{1} << 26U;
        constexpr auto products_of_a_part = std::uint64_t{128} * 1024;

        auto is_floating(ml::dtype dtype) noexcept -> bool {
            return std::ranges::contains(ml::detail::floating_dtypes, dtype) ||
                   dtype == ml::dtype::float8_e4m3 || dtype == ml::dtype::float8_e5m2;
        }

        constexpr auto bytes_of_a_word = std::uint64_t{4};

        template <typename ByteType>
        auto weave_rows(const cpu::side<ByteType>& side, std::uint64_t inner, std::uint64_t word,
                        std::span<std::uint32_t> into) -> void {
            const auto nothing = std::vector<ByteType>(into.size());
            const auto row = [&](std::uint64_t place) -> std::span<const ByteType> {
                const auto turn = (word * bytes_of_a_word) + place;
                return turn < inner ? side.from(0, turn).values.first(into.size()) : nothing;
            };
            const auto rows = std::array{row(0), row(1), row(2), row(3)};
            const auto part = [](ByteType value, std::uint32_t shift) -> std::uint32_t {
                return std::uint32_t{static_cast<std::uint8_t>(value)} << shift;
            };
            for (auto line = 0uz; line < into.size(); line++) {
                into[line] = part(rows[0][line], 0) | part(rows[1][line], 8) | part(rows[2][line], 16) |
                             part(rows[3][line], 24);
            }
        }

        template <typename ByteType>
        auto lay_out_line(const cpu::side<ByteType>& side, std::uint64_t inner, std::uint64_t line,
                          std::span<std::uint32_t> into) -> void {
            const auto bytes = std::as_writable_bytes(into);
            const auto from = side.from(line, 0).values;
            if (side.inner_step == 1) {
                std::ranges::copy(std::as_bytes(from.first(inner)), bytes.begin());
                return;
            }
            for (auto turn = std::uint64_t{}; turn < inner; turn++) {
                bytes[turn] = static_cast<std::byte>(from[turn * side.inner_step]);
            }
        }

        template <typename ByteType>
        auto multiply_bytes(cpu::unit unit, std::span<const cpu::sides<ByteType>> pairs,
                            const cpu::totals<std::uint32_t>& totals, cpu::thread_pool& pool) -> void {
            const auto in_tiles = unit == cpu::unit::amx;
            const auto rounded_up = [&](std::uint64_t count) -> std::uint64_t {
                constexpr auto side_of_a_block = std::uint64_t{32};
                return in_tiles ? (count + side_of_a_block - 1) / side_of_a_block * side_of_a_block : count;
            };
            const auto words_of = [&](std::uint64_t inner) -> std::uint64_t {
                return rounded_up((inner + bytes_of_a_word - 1) / bytes_of_a_word);
            };

            auto held = std::vector<cpu::scratch<std::uint32_t>>{};
            const auto in_words = [&](const cpu::side<ByteType>& side, std::uint64_t lines,
                                      std::uint64_t inner) -> cpu::side<std::uint32_t> {
                const auto words = words_of(inner);
                const auto all_lines = rounded_up(lines);
                held.push_back(hwy::AllocateAligned<std::uint32_t>(all_lines * words));
                const auto laid_out = std::span{held.back().get(), all_lines * words};
                const auto weaves = !in_tiles && side.line_step == 1;
                const auto length = weaves ? lines : words;
                cpu::in_parts(pool, laid_out.size() / length,
                              std::max<std::uint64_t>(cpu::elements_of_a_part / length, 1),
                              [&](std::uint64_t first, std::uint64_t count) -> void {
                                  for (auto place = first; place < first + count; place++) {
                                      const auto into = laid_out.subspan(place * length, length);
                                      if (weaves) {
                                          weave_rows(side, inner, place, into);
                                          continue;
                                      }
                                      std::ranges::fill(into, 0U);
                                      if (place < lines) {
                                          lay_out_line(side, inner, place, into);
                                      }
                                  }
                              });
                return {
                    .values = laid_out,
                    .line_step = weaves ? 1 : words,
                    .inner_step = weaves ? lines : 1,
                };
            };
            auto words = std::vector<cpu::sides<std::uint32_t>>{};
            for (const auto& [left, right, inner] : pairs) {
                const auto one = in_words(left, totals.rows, inner);
                const auto other = in_words(right, totals.columns, inner);
                words.push_back({.left = one, .right = other, .inner = words_of(inner)});
            }

#if defined(__linux__) && defined(__x86_64__)
            if (in_tiles) {
                cpu::multiply_bytes_in_amx(cpu::dtype_of<ByteType>, words, totals, pool);
                return;
            }
#endif
            cpu::multiply_bytes_in_vectors(cpu::dtype_of<ByteType>, words, totals, pool);
        }

        template <typename FactorType, typename TotalType>
        auto multiply_sides([[maybe_unused]] cpu::unit unit, std::span<const cpu::sides<FactorType>> pairs,
                            const cpu::totals<TotalType>& totals, cpu::thread_pool& pool) -> void {
#if defined(__APPLE__) && defined(__aarch64__)
            if constexpr (!std::same_as<FactorType, double> && !std::same_as<FactorType, std::uint32_t>) {
                if (unit == cpu::unit::sme2) {
                    cpu::multiply_in_sme2(pairs, totals);
                    return;
                }
            }
            if constexpr (std::floating_point<FactorType>) {
                if (unit == cpu::unit::accelerate) {
                    cpu::multiply_in_accelerate(pairs, totals);
                    return;
                }
            }
#endif
            if constexpr (std::same_as<FactorType, TotalType>) {
                cpu::multiply_in_vectors(pairs, totals, pool);
            } else if constexpr (sizeof(FactorType) == 1) {
                multiply_bytes(unit, pairs, totals, pool);
            }
        }

        template <typename FactorType, typename TotalType>
        auto multiply_stacks(cpu::unit unit, std::span<const cpu::factors> pairs,
                             const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
            const auto front = result.extents.size() - 2;
            const auto is_a_vector = std::ranges::contains(result.extents.last(2), 1U);
            const auto lies_turned =
                !is_a_vector && result.strides[front] == 1 && result.strides[front + 1] != 1;
            const auto of_rows = lies_turned ? front + 1 : front;
            const auto of_columns = lies_turned ? front : front + 1;
            const auto rows = result.extents[of_rows];
            const auto columns = result.extents[of_columns];

            auto held = std::vector<std::array<cpu::operand<FactorType>, 2>>{};
            auto strides = std::vector{result.strides.first(front)};
            auto products = std::uint64_t{};
            for (const auto& [left, right] : pairs) {
                held.push_back(
                    {cpu::operand_of<FactorType>(left, pool), cpu::operand_of<FactorType>(right, pool)});
                products += rows * columns * left.extents[front + 1];
            }
            for (const auto& sides : held) {
                for (const auto& side : sides) {
                    strides.push_back(std::span{side.strides}.first(front));
                }
            }
            const auto stack = cpu::merged(result.extents.first(front), strides);
            const auto layers = cpu::elements(result.extents.first(front));

            const auto width = ml::bits(result.dtype) / 8;
            const auto steps = std::array{result.strides[of_rows], result.strides[of_columns]};
            const auto matrix =
                cpu::merged(std::array{rows, columns}, std::array{std::span<const std::uint64_t>{steps}});
            const auto is_direct = ml::holds<TotalType>(result.dtype) && (columns == 1 || steps.back() == 1);
            const auto multiply_layer = [&](std::uint64_t layer) -> void {
                const auto index = cpu::index_of(stack, layer);
                auto sides = std::vector<cpu::sides<FactorType>>{};
                for (auto pair = 0uz; pair < pairs.size(); pair++) {
                    const auto& [left, right] = held[pair];
                    sides.push_back({
                        .left =
                            {
                                .values = left.values.subspan(cpu::place_of(stack, (2 * pair) + 1, index)),
                                .line_step = left.strides[front],
                                .inner_step = left.strides[front + 1],
                            },
                        .right =
                            {
                                .values = right.values.subspan(cpu::place_of(stack, (2 * pair) + 2, index)),
                                .line_step = right.strides[front + 1],
                                .inner_step = right.strides[front],
                            },
                        .inner = pairs[pair].left.extents[front + 1],
                    });
                    if (lies_turned) {
                        std::swap(sides.back().left, sides.back().right);
                    }
                }

                auto target = result;
                target.bytes = result.bytes.subspan(cpu::place_of(stack, 0, index) * width);
                if (is_direct) {
                    multiply_sides<FactorType, TotalType>(
                        unit, sides,
                        {
                            .values = cpu::elements_in<TotalType>(target.bytes),
                            .rows = rows,
                            .columns = columns,
                            .row_step = steps.front(),
                        },
                        pool);
                    return;
                }

                const auto made = hwy::AllocateAligned<TotalType>(rows * columns);
                const auto values = std::span{made.get(), rows * columns};
                multiply_sides<FactorType, TotalType>(
                    unit, sides, {.values = values, .rows = rows, .columns = columns, .row_step = columns},
                    pool);
                cpu::in_parts(pool, rows * columns, cpu::elements_of_a_part,
                              [&](std::uint64_t first, std::uint64_t many) -> void {
                                  cpu::store<TotalType>(values.subspan(first, many), target, matrix, 0,
                                                        first);
                              });
            };

            const auto are_small = unit == cpu::unit::vectors && products < products_of_a_part;
            if (are_small && products * layers >= products_of_a_part) {
                pool.run(layers, multiply_layer);
                return;
            }
            for (auto layer = std::uint64_t{}; layer < layers; layer++) {
                multiply_layer(layer);
            }
        }
    } // namespace

    auto matrix_units_here() noexcept -> cpu::matrix_units {
#if defined(__APPLE__) && defined(__aarch64__)
        return {.sme2 = cpu::has_sme2(), .accelerate = true};
#elif defined(__linux__) && defined(__x86_64__)
        return {.amx = cpu::has_amx()};
#else
        return {};
#endif
    }

    auto to_string(cpu::unit unit) noexcept -> std::string_view {
        switch (unit) {
        case cpu::unit::vectors:
            return "vectors";
        case cpu::unit::accelerate:
            return "Accelerate";
        case cpu::unit::sme2:
            return "SME2";
        case cpu::unit::amx:
            return "AMX";
        }

        std::unreachable();
    }

    auto unit_for(ml::dtype factors, std::uint64_t products, std::size_t pairs,
                  const cpu::product_options& options) noexcept -> cpu::unit {
        if (products < fewest_products_of_a_matrix_unit) {
            return cpu::unit::vectors;
        }

        const auto floats = is_floating(factors);
        const auto doubles =
            factors == ml::dtype::float64 || (floats && options.sums == cpu::sums::in_float64);
        const auto suits_accelerate = options.units.accelerate && floats;
        const auto suits_sme2 = options.units.sme2 && !doubles && (floats || ml::bits(factors) < 32);
        const auto is_one_large = pairs == 1 && products >= fewest_products_of_a_large_one;
        if (suits_sme2 && !(suits_accelerate && is_one_large)) {
            return cpu::unit::sme2;
        }
        if (options.units.amx && ml::bits(factors) == 8 && !floats) {
            return cpu::unit::amx;
        }

        return suits_accelerate ? cpu::unit::accelerate : cpu::unit::vectors;
    }

    auto multiply(std::span<const cpu::factors> pairs, const cpu::writable_view& result,
                  const cpu::product_options& options, cpu::thread_pool& pool) -> void {
        const auto dtype = pairs.front().left.dtype;
        auto products = std::uint64_t{};
        for (const auto& [left, right] : pairs) {
            products += cpu::elements(left.extents.last(2)) * right.extents.back();
        }

        const auto unit = cpu::unit_for(dtype, products, pairs.size(), options);
        if (dtype == ml::dtype::float64 || (is_floating(dtype) && options.sums == cpu::sums::in_float64)) {
            multiply_stacks<double, double>(unit, pairs, result, pool);
        } else if (is_floating(dtype)) {
            multiply_stacks<float, float>(unit, pairs, result, pool);
        } else if (unit == cpu::unit::sme2 || ml::bits(dtype) == 8) {
            cpu::in_type_of(dtype, [&]<typename FactorType> -> void {
                if constexpr (std::integral<FactorType> && sizeof(FactorType) < sizeof(std::uint32_t)) {
                    multiply_stacks<FactorType, std::uint32_t>(unit, pairs, result, pool);
                }
            });
        } else {
            multiply_stacks<std::uint32_t, std::uint32_t>(unit, pairs, result, pool);
        }
    }

    auto compute([[maybe_unused]] const nodes::matmul& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
        cpu::multiply(std::array{cpu::factors{.left = inputs[0], .right = inputs[1]}}, result, {}, pool);
    }
} // namespace rei::ml::backend::cpu
