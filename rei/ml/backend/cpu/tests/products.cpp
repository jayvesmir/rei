#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <iostream>
#include <limits>
#include <random>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

#if defined(__APPLE__) && defined(__clang__)
#include <Accelerate/Accelerate.h>
#endif

#include "gtest/gtest.h"

#include "rei/ml/backend/cpu/blocks.hpp"
#include "rei/ml/backend/cpu/products.hpp"
#include "rei/ml/backend/cpu/tests/support.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

#include "hwy/targets.h"

namespace ml = rei::ml;
namespace cpu = rei::ml::backend::cpu;

namespace {
    using cpu::tests::every_order;
    using cpu::tests::numbers;
    using cpu::tests::order;
    using cpu::tests::placed;
    using cpu::tests::tensor_of;

    using enum ml::dtype;

    struct size {
        std::uint64_t rows;
        std::uint64_t inner;
        std::uint64_t columns;
    };

    struct lying {
        std::span<const std::byte> bytes;
        std::array<std::uint64_t, 2> steps;
    };

    struct machine {
        std::string name;
        std::int64_t target;
        cpu::matrix_units units{};
        bool fuses{true};
    };

    constexpr auto sizes = std::array{
        size{.rows = 1, .inner = 1, .columns = 1},    size{.rows = 1, .inner = 60, .columns = 1},
        size{.rows = 5, .inner = 7, .columns = 3},    size{.rows = 1, .inner = 70, .columns = 90},
        size{.rows = 90, .inner = 70, .columns = 1},  size{.rows = 7, .inner = 1, .columns = 65},
        size{.rows = 33, .inner = 17, .columns = 70}, size{.rows = 40, .inner = 66, .columns = 35},
        size{.rows = 7, .inner = 1030, .columns = 5}, size{.rows = 100, .inner = 3, .columns = 2},
    };

    constexpr auto every_dtype = std::array{
        float32, float64, float16, bfloat16, int8,        uint8,
        int16,   uint16,  int32,   uint32,   float8_e4m3, float8_e5m2,
    };

    auto total_of(ml::dtype dtype) -> ml::dtype {
        switch (dtype) {
        case int8:
        case int16:
            return int32;
        case uint8:
        case uint16:
            return uint32;
        case float8_e4m3:
        case float8_e5m2:
            return float32;
        default:
            return dtype;
        }
    }

    auto is_whole(ml::dtype dtype) -> bool {
        return total_of(dtype) == int32 || total_of(dtype) == uint32;
    }

    auto machines() -> std::vector<machine> {
        auto found = std::vector<machine>{};
        for (const auto target : hwy::SupportedAndGeneratedTargets()) {
            const auto* const name = hwy::TargetName(target);
            found.push_back({.name = name, .target = target, .fuses = target != HWY_SSE2});
        }

        const auto here = cpu::matrix_units_here();
        const auto best = found.front().target;
        if (here.accelerate) {
            found.push_back(
                {.name = "Accelerate", .target = best, .units = {.accelerate = true}, .fuses = here.sme2});
        }
        if (here.sme2) {
            found.push_back({.name = "SME2", .target = best, .units = here});
        }
        if (here.amx) {
            found.push_back({.name = "AMX", .target = best, .units = here});
        }

        return found;
    }

    template <typename ValueType>
    auto summed(const ml::tensor& left, const ml::tensor& right, const size& size) -> std::vector<ValueType> {
        const auto from_left = *left.values<ValueType>();
        const auto from_right = *right.values<ValueType>();
        auto totals = std::vector<ValueType>(size.rows * size.columns);
        for (auto i = 0uz; i < totals.size(); i++) {
            for (auto turn = 0uz; turn < size.inner; turn++) {
                const auto one = from_left[(i / size.columns * size.inner) + turn];
                const auto other = from_right[(turn * size.columns) + (i % size.columns)];
                if constexpr (std::floating_point<ValueType>) {
                    totals[i] = std::fma(one, other, totals[i]);
                } else {
                    totals[i] += one * other;
                }
            }
        }

        return totals;
    }

    auto as_words(const ml::tensor& values) -> ml::tensor {
        auto words = std::vector<std::uint32_t>(values.elements());
        const auto widen = [&](const auto& numbers) -> void {
            std::ranges::transform(*numbers, words.begin(), [](auto number) -> std::uint32_t {
                return static_cast<std::uint32_t>(number);
            });
        };
        switch (values.dtype()) {
        case int8:
            widen(values.values<std::int8_t>());
            break;
        case uint8:
            widen(values.values<std::uint8_t>());
            break;
        case int16:
            widen(values.values<std::int16_t>());
            break;
        case uint16:
            widen(values.values<std::uint16_t>());
            break;
        default:
            widen(values.values<std::uint32_t>());
        }

        return tensor_of(uint32, values.shape(), words);
    }

    auto on_the_host(const ml::tensor& left, const ml::tensor& right, const size& size) -> ml::tensor {
        const auto shape = ml::shape{size.rows, size.columns};
        const auto total = total_of(left.dtype());
        if (total == float64) {
            return tensor_of(float64, shape, summed<double>(left, right, size));
        }
        if (total == int32 || total == uint32) {
            return tensor_of(total, shape, summed<std::uint32_t>(as_words(left), as_words(right), size));
        }

        const auto wide_left = *ml::convert(left.view(), float32);
        const auto wide_right = *ml::convert(right.view(), float32);
        return *ml::convert(tensor_of(float32, shape, summed<float>(wide_left, wide_right, size)).view(),
                            total);
    }

    auto drawn(std::mt19937& random, ml::dtype dtype, const ml::shape& shape) -> ml::tensor {
        const auto count = *shape.elements();
        if (std::ranges::contains(std::array{float16, bfloat16, float32, float64}, dtype)) {
            auto normal = std::normal_distribution<double>{};
            auto values = std::vector<double>(count);
            std::ranges::generate(values, [&] -> double { return normal(random); });
            return numbers(dtype, shape, values);
        }

        auto tensor = *ml::tensor::make(dtype, shape);
        std::ranges::generate(tensor.bytes(),
                              [&] -> std::byte { return static_cast<std::byte>(random() >> 24U); });
        if (dtype == float8_e4m3 || dtype == float8_e5m2) {
            std::ranges::for_each(tensor.bytes(), [](std::byte& byte) -> void { byte &= std::byte{0xBF}; });
        }

        return tensor;
    }

    class ml_cpu_products : public cpu::tests::every_unit {
      protected:
        auto product_on(const machine& machine, const placed& left, const placed& right, order into)
            -> ml::tensor {
            const auto rows = left.view().extents.front();
            auto result = placed{total_of(left.view().dtype), {rows, right.view().extents.back()}, into};
            cpu::multiply(std::array{cpu::factors{.left = left.view(), .right = right.view()}},
                          result.writable(), {.units = machine.units}, pool());
            return result.values();
        }

        auto on_accelerate(ml::dtype dtype, const size& size, const lying& left, const lying& right)
            -> ml::tensor {
            constexpr auto gap = std::uint64_t{3};
            const auto of_left = std::array{size.rows, size.inner};
            const auto of_right = std::array{size.inner, size.columns};
            const auto of_result = std::array{size.rows, size.columns};
            const auto steps = std::array{size.columns + gap, std::uint64_t{1}};
            const auto pair = cpu::factors{
                .left = {.dtype = dtype, .extents = of_left, .strides = left.steps, .bytes = left.bytes},
                .right = {.dtype = dtype, .extents = of_right, .strides = right.steps, .bytes = right.bytes},
            };
            auto result = *ml::tensor::make(dtype, {size.rows, size.columns + gap});
            cpu::multiply({&pair, 1},
                          {.dtype = dtype, .extents = of_result, .strides = steps, .bytes = result.bytes()},
                          {.units = {.accelerate = true}}, pool());
            return result;
        }

        static auto expect_near(const ml::tensor& found, const ml::tensor& expected, std::uint64_t inner)
            -> void {
            const auto one = *ml::convert(found.view(), float64);
            const auto other = *ml::convert(expected.view(), float64);
            const auto digits = found.dtype() == float64 ? 52 : 23;
            const auto rounding = found.dtype() == bfloat16 ? 0x1p-7 : 0x1p-10;
            const auto of_the_type = ml::bits(found.dtype()) == 16 ? rounding : 0.0;
            for (auto i = 0uz; i < one.elements(); i++) {
                const auto wanted = (*other.values<double>())[i];
                const auto distance = (static_cast<double>(inner) * 16 * std::ldexp(1.0, -digits)) +
                                      (std::abs(wanted) * of_the_type);
                ASSERT_NEAR((*one.values<double>())[i], wanted, distance) << i;
            }
        }
    };

    TEST_F(ml_cpu_products, every_unit_gives_the_plain_sums_however_the_sides_lie) {
        for (const auto& machine : machines()) {
            hwy::SetSupportedTargetsForTest(machine.target);
            auto random = std::mt19937{7};
            for (const auto dtype : every_dtype) {
                const auto unit = cpu::unit_for(dtype, 1U << 20U, 1, {.units = machine.units});
                std::cout << std::format("products of {} on {}: {}\n", dtype, machine.name,
                                         unit == cpu::unit::vectors ? cpu::vector_unit()
                                                                    : cpu::to_string(unit));

                for (const auto& size : sizes) {
                    SCOPED_TRACE(std::format("{} {} x {} x {} on {}", dtype, size.rows, size.inner,
                                             size.columns, machine.name));
                    const auto left = drawn(random, dtype, {size.rows, size.inner});
                    const auto right = drawn(random, dtype, {size.inner, size.columns});
                    const auto expected = on_the_host(left, right, size);
                    const auto straight = product_on(machine, placed{left}, placed{right}, order::dense);
                    const auto adds_in_order =
                        unit != cpu::unit::accelerate || std::min(size.rows, size.columns) > 1;
                    if (is_whole(dtype) || (machine.fuses && adds_in_order)) {
                        expect_equal(straight, expected);
                    } else {
                        expect_near(straight, expected, size.inner);
                    }

                    for (const auto one : every_order) {
                        const auto into = one == order::apart ? order::apart : order::dense;
                        for (const auto other : every_order) {
                            SCOPED_TRACE(std::format("orders {} and {}", std::to_underlying(one),
                                                     std::to_underlying(other)));
                            expect_equal(product_on(machine, placed{left, one}, placed{right, other}, into),
                                         straight);
                        }
                    }
                }
            }
        }
    }

    TEST_F(ml_cpu_products, threads_that_share_a_product_by_rows_give_what_its_rows_give) {
        if (!cpu::matrix_units_here().accelerate) {
            GTEST_SKIP() << "only Accelerate's products are shared by rows";
        }

        constexpr auto whole = size{.rows = 1027, .inner = 299, .columns = 900};
        constexpr auto rows_of_a_part = std::uint64_t{514};
        auto random = std::mt19937{13};
        for (const auto dtype : {float32, float64}) {
            const auto whole_numbers = [&](std::uint64_t count) -> ml::tensor {
                auto values = std::vector<double>(count);
                std::ranges::generate(values,
                                      [&] -> double { return static_cast<double>(random() % 17) - 8; });
                return numbers(dtype, {count}, values);
            };
            const auto width = ml::bits(dtype) / 8;
            const auto left = whole_numbers(whole.rows * whole.inner);
            const auto right = whole_numbers(whole.inner * whole.columns);
            for (const auto& steps : {
                     std::array{whole.inner, std::uint64_t{1}},
                     std::array{std::uint64_t{1}, whole.rows},
                 }) {
                const auto product_of = [&](std::uint64_t first, std::uint64_t count) -> ml::tensor {
                    return on_accelerate(
                        dtype, {.rows = count, .inner = whole.inner, .columns = whole.columns},
                        {.bytes = left.bytes().subspan(first * steps.front() * width), .steps = steps},
                        {.bytes = right.bytes(), .steps = {whole.columns, 1}});
                };
                const auto shared = product_of(0, whole.rows);
                for (auto first = std::uint64_t{}; first < whole.rows; first += rows_of_a_part) {
                    const auto part = product_of(first, std::min(whole.rows - first, rows_of_a_part));
                    const auto size = part.bytes().size();
                    const auto same =
                        shared.bytes().subspan(shared.bytes().size() / whole.rows * first, size);
                    EXPECT_EQ(std::memcmp(same.data(), part.bytes().data(), size), 0)
                        << std::format("{}, rows from {}, steps {}", dtype, first, steps.front());
                }
            }
        }
#if defined(__APPLE__) && defined(__clang__)
        EXPECT_EQ(BLASGetThreading(), BLAS_THREADING_MULTI_THREADED);
#endif
    }

    TEST_F(ml_cpu_products, a_large_product_has_the_same_bits_however_its_right_side_lies) {
        if (!cpu::matrix_units_here().accelerate) {
            GTEST_SKIP() << "large products are Accelerate's, and it is not here";
        }

        auto random = std::mt19937{17};
        for (const auto& [rows, side] : {
                 std::pair{std::uint64_t{15}, std::uint64_t{4231}},
                 std::pair{std::uint64_t{57}, std::uint64_t{2171}},
                 std::pair{std::uint64_t{1025}, std::uint64_t{513}},
             }) {
            SCOPED_TRACE(rows);
            auto left = std::vector<float>(rows * side);
            std::ranges::generate(left, [&] -> float { return static_cast<float>(random() % 1000003) / 7; });
            auto symmetric = std::vector<float>(side * side);
            for (auto row = std::uint64_t{}; row < side; row++) {
                std::ranges::copy(std::span{left}.subspan(row, side),
                                  std::span{symmetric}.subspan(row * side).begin());
            }

            const auto product_with = [&](const std::array<std::uint64_t, 2>& steps) -> ml::tensor {
                return on_accelerate(float32, {.rows = rows, .inner = side, .columns = side},
                                     {.bytes = std::as_bytes(std::span{left}), .steps = {side, 1}},
                                     {.bytes = std::as_bytes(std::span{symmetric}), .steps = steps});
            };
            expect_equal(product_with({side, 1}), product_with({1, side}));
        }
    }

    TEST_F(ml_cpu_products, pairs_add_up_as_one_longer_product_and_stacks_share_a_side) {
        for (const auto& machine : machines()) {
            SCOPED_TRACE(machine.name);
            hwy::SetSupportedTargetsForTest(machine.target);
            const auto options = cpu::product_options{.units = machine.units};
            auto random = std::mt19937{3};

            for (const auto dtype : {float32, float64, bfloat16, int8, uint16, int32}) {
                SCOPED_TRACE(ml::to_string(dtype));
                constexpr auto whole = size{.rows = 37, .inner = 50, .columns = 45};
                const auto left = drawn(random, dtype, {whole.rows, whole.inner});
                const auto right = drawn(random, dtype, {whole.inner, whole.columns});
                auto cut = std::vector<std::pair<placed, placed>>{};
                auto begin = 0uz;
                for (const auto& [length, one, other] : {
                         std::tuple{20uz, order::dense, order::turned},
                         std::tuple{1uz, order::turned, order::apart},
                         std::tuple{29uz, order::apart, order::dense},
                     }) {
                    auto columns = *ml::tensor::make(dtype, {whole.rows, length});
                    auto rows = *ml::tensor::make(dtype, {length, whole.columns});
                    const auto width = ml::bits(dtype) / 8;
                    for (auto row = 0uz; row < whole.rows; row++) {
                        std::ranges::copy(std::as_const(left).bytes().subspan(
                                              ((row * whole.inner) + begin) * width, length * width),
                                          columns.bytes().subspan(row * length * width).begin());
                    }
                    std::ranges::copy(std::as_const(right).bytes().subspan(begin * whole.columns * width,
                                                                           rows.bytes().size()),
                                      rows.bytes().begin());
                    cut.emplace_back(placed{columns, one}, placed{rows, other});
                    begin += length;
                }

                const auto pairs = cut | std::views::transform([](const auto& pair) -> cpu::factors {
                                       return {.left = pair.first.view(), .right = pair.second.view()};
                                   }) |
                                   std::ranges::to<std::vector>();
                auto joined = placed{total_of(dtype), {whole.rows, whole.columns}, order::apart};
                cpu::multiply(pairs, joined.writable(), options, pool());
                if (machine.fuses || is_whole(dtype)) {
                    expect_equal(joined.values(),
                                 product_on(machine, placed{left}, placed{right}, order::dense));
                } else {
                    expect_near(joined.values(), on_the_host(left, right, whole), whole.inner);
                }

                const auto stack = drawn(random, dtype, {3, 2, 33, 21});
                const auto shared = drawn(random, dtype, {1, 2, 21, 40});
                auto products = placed{total_of(dtype), {3, 2, 33, 40}, order::dense};
                const auto spread = placed{shared}.spread(0, 3);
                for (const auto lie : every_order) {
                    const auto stacked = placed{stack, lie};
                    cpu::multiply(std::array{cpu::factors{.left = stacked.view(), .right = spread.view()}},
                                  products.writable(), options, pool());
                    const auto found = products.values();
                    const auto layer_of = [](const ml::tensor& from, std::size_t layer,
                                             const ml::shape& shape) -> ml::tensor {
                        auto tensor = *ml::tensor::make(from.dtype(), shape);
                        const auto length = tensor.bytes().size();
                        std::ranges::copy(from.bytes().subspan(layer * length, length),
                                          tensor.bytes().begin());
                        return tensor;
                    };
                    for (auto layer = 0uz; layer < 6; layer++) {
                        SCOPED_TRACE(std::format("layer {}, order {}", layer, std::to_underlying(lie)));
                        expect_equal(layer_of(found, layer, {33, 40}),
                                     product_on(machine, placed{layer_of(stack, layer, {33, 21})},
                                                placed{layer_of(shared, layer % 2, {21, 40})}, order::dense));
                    }
                }
            }

            constexpr auto large = 0x1p24;
            constexpr auto inner = std::uint64_t{300};
            auto ones = std::vector<double>(inner, 1);
            ones.front() = large;
            const auto factors = placed{numbers(float32, {1, inner}, ones)}.spread(0, 20);
            const auto unit = placed{numbers(float32, {1, 1}, {1})}.spread(0, inner).spread(1, 30);
            auto exact = placed{float32, {20, 30}, order::dense};
            cpu::multiply(std::array{cpu::factors{.left = factors.view(), .right = unit.view()}},
                          exact.writable(), {.sums = cpu::sums::in_float64, .units = machine.units}, pool());
            expect_equal(exact.values(),
                         numbers(float32, {20, 30}, std::vector<double>(600, large + inner - 1)));
        }
    }
} // namespace
