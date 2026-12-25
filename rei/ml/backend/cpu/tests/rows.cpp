#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <limits>
#include <numbers>
#include <numeric>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/backend/cpu/rows.hpp"
#include "rei/ml/backend/cpu/tests/support.hpp"
#include "rei/ml/backend/cpu/values.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/detail/threefry.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace ml = rei::ml;
namespace cpu = rei::ml::backend::cpu;

namespace {
    namespace nodes = ml::detail::nodes;
    using cpu::tests::every_order;
    using cpu::tests::numbers;
    using cpu::tests::placed;
    using cpu::tests::tensor_of;

    using enum ml::dtype;

    using conversion = std::tuple<ml::dtype, std::uint64_t, ml::dtype, std::uint64_t>;

    constexpr auto lowest_int64 = std::uint64_t{1} << 63U;
    constexpr auto every_bit = std::numeric_limits<std::uint64_t>::max();

    constexpr auto float_bits(float value) -> std::uint64_t {
        return std::bit_cast<std::uint32_t>(value);
    }

    constexpr auto double_bits(double value) -> std::uint64_t {
        return std::bit_cast<std::uint64_t>(value);
    }

    constexpr auto between_two_numbers = std::to_array<conversion>({
        {float32, float_bits(65519.99F), float16, 0x7BFF},
        {float32, float_bits(65520.0F), float16, 0x7C00},
        {float64, double_bits(1 + 0x1p-11), float16, 0x3C00},
        {float64, double_bits(1 + 0x1p-11 + 0x1p-40), float16, 0x3C01},
        {float64, double_bits(-1 - 0x1p-8 - 0x1p-40), bfloat16, 0xBF81},
        {float64, double_bits(1e300), float32, 0x7F800000},
        {float32, 0x00000001, float64, 0x36A0000000000000},
        {int64, (1ULL << 40U) + (1ULL << 32U), bfloat16, 0x5380},
        {int64, (1ULL << 40U) + (1ULL << 32U) + 1, bfloat16, 0x5381},
        {int32, 0 - ((1ULL << 25U) + (1ULL << 17U) + 1), bfloat16, 0xCC01},
        {int32, 0x01000001, float32, 0x4B800000},
        {uint64, every_bit, float32, 0x5F800000},
        {uint64, every_bit, float16, 0x7C00},
        {int64, lowest_int64, float32, 0xDF000000},
        {uint16, 65535, float16, 0x7C00},
        {uint8, 255, float16, 0x5BF8},
    });
    constexpr auto outside_the_range = std::to_array<conversion>({
        {float32, float_bits(-1.75F), int32, 0xFFFFFFFF},
        {float32, float_bits(-0.75F), uint8, 0},
        {float32, float_bits(300.0F), uint8, 255},
        {float32, float_bits(-300.0F), int8, 0x80},
        {float32, 0x7FC00000, int64, 0},
        {float64, double_bits(0x1p63), int64, lowest_int64 - 1},
        {float64, double_bits(-0x1p63), int64, lowest_int64},
        {float16, 0x7C00, uint64, every_bit},
        {bfloat16, 0xFF80, int16, 0x8000},
        {int32, 300, int8, 44},
        {uint8, 200, int64, 200},
        {int8, 0xFF, uint64, every_bit},
        {boolean, 2, int32, 1},
        {boolean, 2, float32, float_bits(1)},
    });
    constexpr auto no_numbers = std::to_array<conversion>({
        {float16, 0x7C01, float32, 0x7F802000},
        {float16, 0xFE00, bfloat16, 0xFFC0},
        {float32, 0xFF812345, float64, 0xFFF02468A0000000},
        {float32, 0x7F800001, float16, 0x7E00},
        {float32, 0x7F812345, bfloat16, 0x7F81},
        {float64, 0x7FF0000000000001, float32, 0x7FC00000},
        {float64, 0xFFF0040000000000, float16, 0xFC01},
        {float8_e4m3, 0x7F, float32, 0x7FC00000},
        {float8_e4m3, 0xF8, float16, 0xDC00},
        {float8_e5m2, 0x7C, float32, 0x7F800000},
        {float8_e4m3fnuz, 0x80, float64, 0x7FF8000000000000},
        {float8_e5m2fnuz, 0x04, float32, float_bits(0x1p-15F)},
    });

    auto filled(ml::dtype dtype, const ml::shape& shape, std::uint64_t word) -> ml::tensor {
        auto tensor = *ml::tensor::make(dtype, shape);
        const auto width = ml::bits(dtype) / 8;
        for (auto i = 0uz; i < tensor.elements(); i++) {
            std::memcpy(&tensor.bytes()[i * width], &word, width);
        }

        return tensor;
    }

    auto patterned(ml::dtype dtype, const ml::shape& shape, std::uint64_t first = 1) -> ml::tensor {
        auto tensor = *ml::tensor::make(dtype, shape);
        const auto width = ml::bits(dtype) / 8;
        for (auto i = 0uz; i < tensor.elements(); i++) {
            const auto word = (first + i) * 0x0102040810204081U;
            std::memcpy(&tensor.bytes()[i * width], &word, width);
        }

        return tensor;
    }

    auto element_of(const ml::tensor& tensor, std::uint64_t element) -> std::span<const std::byte> {
        const auto width = ml::bits(tensor.dtype()) / 8;
        return tensor.bytes().subspan(element * width, width);
    }

    class ml_cpu_rows : public cpu::tests::every_unit {
      protected:
        auto expect_each(std::span<const conversion> conversions) -> void {
            const auto shape = ml::shape{3, 2, 257};
            for (const auto& [from, word, target, becomes] : conversions) {
                const auto source = filled(from, shape, word);
                const auto expected = filled(target, shape, becomes);
                for (const auto order : every_order) {
                    SCOPED_TRACE(std::format("{:#x} of {} to {}", word, from, target));
                    expect_equal(computed(nodes::convert{}, {placed{source, order}}, target, shape, order),
                                 expected);
                }
            }
        }
    };

    TEST_F(ml_cpu_rows, conversions_round_once_clamp_and_keep_what_a_nan_carries) {
        expect_each(between_two_numbers);
        expect_each(outside_the_range);
        expect_each(no_numbers);
    }

    TEST_F(ml_cpu_rows, every_element_is_copied_joined_and_looked_up_from_its_place) {
        const auto indices = tensor_of<std::int32_t>(
            int32, {2, 3}, {4, -1, 0, 5, 4, std::numeric_limits<std::int32_t>::min()});
        const auto shape = ml::shape{5, 2, 700};
        const auto row = 2uz * 700;
        for (const auto dtype : {boolean, bfloat16, float32, complex64}) {
            const auto table = patterned(dtype, shape);
            for (const auto from : every_order) {
                for (const auto into : every_order) {
                    SCOPED_TRACE(std::format("{} from {} into {}", dtype, std::to_underlying(from),
                                             std::to_underlying(into)));

                    auto copied = placed{dtype, shape, into};
                    cpu::copy(placed{table, from}.view(), copied.writable(), pool());
                    expect_equal(copied.values(), table);

                    const auto one = patterned(dtype, {5, 1, 700}, 77);
                    const auto joined = computed(nodes::concatenate{1},
                                                 {
                                                     placed{table, from},
                                                     placed{one, from},
                                                     placed{one, from}.spread(1, 2),
                                                 },
                                                 dtype, {5, 5, 700}, into);
                    const auto rows =
                        computed(nodes::take{.target = nodes::role::result},
                                 {placed{table, from}, placed{indices, from}}, dtype, {2, 3, 2, 700}, into);
                    for (auto i = 0uz; i < 5uz * 5 * 700; i++) {
                        const auto [picture, line, column] = std::array{i / 3500, i / 700 % 5, i % 700};
                        const auto expected = line < 2
                                                  ? element_of(table, (picture * row) + (line * 700) + column)
                                                  : element_of(one, (picture * 700) + column);
                        ASSERT_TRUE(std::ranges::equal(element_of(joined, i), expected)) << i;
                    }
                    for (auto i = 0uz; i < 6 * row; i++) {
                        const auto index = (*indices.values<std::int32_t>())[i / row];
                        const auto is_inside = index >= 0 && index < 5;
                        const auto found = element_of(rows, i);
                        const auto is_right =
                            is_inside
                                ? std::ranges::equal(
                                      found,
                                      element_of(table, (static_cast<std::size_t>(index) * row) + (i % row)))
                                : std::ranges::all_of(
                                      found, [](std::byte byte) -> bool { return byte == std::byte{0}; });
                        ASSERT_TRUE(is_right) << i;
                    }
                }
            }
        }

        const auto in_several_parts = patterned(float32, {3, 4, 5000});
        ASSERT_GT(in_several_parts.elements(), 3 * cpu::elements_of_a_part);
        for (const auto from : every_order) {
            for (const auto into : every_order) {
                auto copied = placed{float32, in_several_parts.shape(), into};
                cpu::copy(placed{in_several_parts, from}.view(), copied.writable(), pool());
                expect_equal(copied.values(), in_several_parts);
            }
        }

        constexpr auto large = 0x1p24;
        const auto places = tensor_of<std::uint32_t>(uint32, {4, 2}, {1, 3, 1, 1, 0, 9, 1, 0});
        const auto slopes = numbers(float32, {4, 2, 2}, {large, 1, 9, 9, 1, 2, 1, 3, 5, 6, 7, 8, 1, 4, 7, 7});
        const auto totals = std::vector<double>{12, 13, large + 3, 10, 0, 0};
        for (const auto order : every_order) {
            for (const auto dtype : {float32, float64, bfloat16}) {
                const auto given = *ml::convert(slopes.view(), dtype);
                expect_equal(computed(nodes::take{.target = nodes::role::first},
                                      {placed{given, order}, placed{places, order}}, dtype, {3, 2}, order),
                             numbers(dtype, {3, 2}, totals));
            }
        }
    }

    TEST_F(ml_cpu_rows, random_numbers_follow_the_counter_and_the_normal_distribution) {
        constexpr auto key = std::array{0x13198A2EU, 0x03707344U};
        constexpr auto of_the_polynomials = 1e-5;
        const auto shape = ml::shape{3, 5, 701};
        for (const auto& [dtype, digits] : {
                 std::pair{float32, 24U},
                 std::pair{float16, 11U},
                 std::pair{bfloat16, 8U},
                 std::pair{float64, 24U},
             }) {
            for (const auto order : every_order) {
                const auto draw = [&](nodes::distribution distribution) -> ml::tensor {
                    const auto drawn = computed(nodes::random{.distribution = distribution, .key = key}, {},
                                                dtype, shape, order);
                    return *ml::convert(drawn.view(), float64);
                };
                const auto even = draw(nodes::distribution::uniform);
                const auto normal = draw(nodes::distribution::normal);
                const auto rounding =
                    std::ldexp(1.0, dtype == float64 ? -24 : -static_cast<std::int32_t>(digits));
                for (auto i = 0U; i < even.elements(); i++) {
                    const auto word = ml::detail::threefry({i / 2, 0}, key)[i % 2];
                    ASSERT_EQ((*even.values<double>())[i],
                              std::ldexp(word >> (32 - digits), -static_cast<std::int32_t>(digits)));

                    const auto value = std::abs((*normal.values<double>())[i]);
                    const auto beyond = std::erfc(value / std::numbers::sqrt2);
                    const auto wanted = ((word & 0x7FFFFFFFU) + 0.5) * 0x1p-31;
                    ASSERT_NEAR(beyond / wanted, 1, (rounding + of_the_polynomials) * (1 + (value * value)))
                        << i;
                }
            }
        }
    }
} // namespace
