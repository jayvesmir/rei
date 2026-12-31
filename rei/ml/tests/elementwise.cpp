#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <source_location>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;

namespace {
    using ml::tests::without;

    template <typename HostType> struct exact_operation {
        std::string_view name;
        std::function<auto(const ml::operand&, const ml::operand&)->ml::array> on_arrays;
        std::function<auto(HostType, HostType)->HostType> on_values;
    };

    template <typename HostType, typename OperationType>
    auto wrapping(HostType left, HostType right, OperationType operation) -> HostType {
        if constexpr (std::integral<HostType>) {
            return static_cast<HostType>(
                operation(static_cast<std::uint64_t>(left), static_cast<std::uint64_t>(right)));
        } else {
            return operation(left, right);
        }
    }

    template <typename HostType> auto exact_operations() -> std::vector<exact_operation<HostType>> {
        using operand = const ml::operand&;

        auto result = std::vector<exact_operation<HostType>>{
            {
                .name = "add",
                .on_arrays = [](operand left, operand right) -> ml::array { return left + right; },
                .on_values = [](HostType left, HostType right) -> HostType {
                    return wrapping(left, right, std::plus{});
                },
            },
            {
                .name = "subtract",
                .on_arrays = [](operand left, operand right) -> ml::array { return left - right; },
                .on_values = [](HostType left, HostType right) -> HostType {
                    return wrapping(left, right, std::minus{});
                },
            },
            {
                .name = "multiply",
                .on_arrays = [](operand left, operand right) -> ml::array { return left * right; },
                .on_values = [](HostType left, HostType right) -> HostType {
                    return wrapping(left, right, std::multiplies{});
                },
            },
            {
                .name = "maximum",
                .on_arrays = [](operand left, operand right) -> ml::array {
                    return ml::maximum(left, right);
                },
                .on_values = [](HostType left, HostType right) -> HostType { return std::max(left, right); },
            },
            {
                .name = "minimum",
                .on_arrays = [](operand left, operand right) -> ml::array {
                    return ml::minimum(left, right);
                },
                .on_values = [](HostType left, HostType right) -> HostType { return std::min(left, right); },
            },
        };
        if constexpr (std::integral<HostType>) {
            result.push_back({
                .name = "divide",
                .on_arrays = [](operand left, operand right) -> ml::array { return left / right; },
                .on_values = [](HostType left, HostType right) -> HostType {
                    return static_cast<HostType>(left / right);
                },
            });
        } else {
            result.push_back({
                .name = "subtract relu",
                .on_arrays = [](operand left, operand right) -> ml::array {
                    return left - ml::relu(std::get<ml::array>(right.value()));
                },
                .on_values = [](HostType left, HostType right) -> HostType {
                    return left - std::max(right, 0.0);
                },
            });
            result.push_back({
                .name = "maximum leaky_relu",
                .on_arrays = [](operand left, operand right) -> ml::array {
                    return ml::maximum(left, ml::leaky_relu(std::get<ml::array>(right.value()), 0.375));
                },
                .on_values = [](HostType left, HostType right) -> HostType {
                    return std::max(left, right > 0.0 ? right : right * 0.375);
                },
            });
            result.push_back({
                .name = "add absolute",
                .on_arrays = [](operand left, operand right) -> ml::array {
                    return left + ml::absolute(std::get<ml::array>(right.value()));
                },
                .on_values = [](HostType left, HostType right) -> HostType { return left + std::abs(right); },
            });
        }

        return result;
    }

    auto unit_of(ml::dtype dtype, double value) -> double {
        auto digits = 7;
        auto lowest = -126;
        if (dtype == ml::dtype::float16) {
            digits = 10;
            lowest = -14;
        } else if (dtype == ml::dtype::float32) {
            digits = 23;
        }

        return std::ldexp(1.0, std::max(std::ilogb(value), lowest) - digits);
    }

    struct approximation {
        std::string_view name;
        std::function<auto(const ml::array&, ml::precision)->ml::array> on_arrays;
        std::function<auto(double)->double> on_values;
        std::function<auto(double, double, double)->double> allowed;
        double highest;
        bool negative{true};
        bool has_precision{true};
        bool always_in_float32{false};
    };

    auto approximations() -> std::vector<approximation> {
        using operand = const ml::array&;

        return {
            {
                .name = "exp",
                .on_arrays = [](operand value, ml::precision precision) -> ml::array {
                    return ml::exp(value, precision);
                },
                .on_values = [](double value) -> double { return std::exp(value); },
                .allowed = [](double value, double, double unit) -> double {
                    return (3.0 + (2.0 * std::abs(value))) * unit;
                },
                .highest = 10.0,
            },
            {
                .name = "log",
                .on_arrays = [](operand value, ml::precision precision) -> ml::array {
                    return ml::log(value, precision);
                },
                .on_values = [](double value) -> double { return std::log(value); },
                .allowed = [](double value, double, double unit) -> double {
                    return value >= 0.5 && value <= 2.0 ? std::ldexp(1.0, -21) : 3.0 * unit;
                },
                .highest = 1000.0,
                .negative = false,
            },
            {
                .name = "tanh",
                .on_arrays = [](operand value, ml::precision precision) -> ml::array {
                    return ml::tanh(value, precision);
                },
                .on_values = [](double value) -> double { return std::tanh(value); },
                .allowed = [](double, double result, double) -> double {
                    return 4e-6 * std::min(std::abs(result), 0.25);
                },
                .highest = 20.0,
            },
            {
                .name = "sigmoid",
                .on_arrays = [](operand value, ml::precision precision) -> ml::array {
                    return ml::sigmoid(value, precision);
                },
                .on_values = [](double value) -> double { return 1.0 / (1.0 + std::exp(-value)); },
                .allowed = [](double value, double, double unit) -> double {
                    return std::min(1e-6, (8.0 + (4.0 * std::abs(value))) * unit);
                },
                .highest = 14.0,
            },
            {
                .name = "sqrt",
                .on_arrays = [](operand value, ml::precision) -> ml::array { return ml::sqrt(value); },
                .on_values = [](double value) -> double { return std::sqrt(value); },
                .allowed = [](double, double, double unit) -> double { return 4.5 * unit; },
                .highest = 1000.0,
                .negative = false,
                .has_precision = false,
            },
            {
                .name = "reciprocal",
                .on_arrays = [](operand value, ml::precision) -> ml::array { return ml::reciprocal(value); },
                .on_values = [](double value) -> double { return 1.0 / value; },
                .allowed = [](double, double, double unit) -> double { return 2.5 * unit; },
                .highest = 1000.0,
                .has_precision = false,
            },
            {
                .name = "divide",
                .on_arrays = [](operand value, ml::precision) -> ml::array { return 3.0F / value; },
                .on_values = [](double value) -> double { return 3.0 / value; },
                .allowed = [](double, double, double unit) -> double { return 2.5 * unit; },
                .highest = 1000.0,
                .has_precision = false,
            },
            {
                .name = "sin",
                .on_arrays = [](operand value, ml::precision precision) -> ml::array {
                    return ml::sin(value, precision);
                },
                .on_values = [](double value) -> double { return std::sin(value); },
                .allowed = [](double, double, double unit) -> double { return 3.0 * unit; },
                .highest = 30000.0,
                .always_in_float32 = true,
            },
            {
                .name = "cos",
                .on_arrays = [](operand value, ml::precision precision) -> ml::array {
                    return ml::cos(value, precision);
                },
                .on_values = [](double value) -> double { return std::cos(value); },
                .allowed = [](double, double, double unit) -> double { return 3.0 * unit; },
                .highest = 30000.0,
                .always_in_float32 = true,
            },
            {
                .name = "a power of the value",
                .on_arrays = [](operand value, ml::precision) -> ml::array { return ml::power(value, 2.75); },
                .on_values = [](double value) -> double { return std::pow(value, 2.75); },
                .allowed = [](double, double, double unit) -> double { return 2.0 * unit; },
                .highest = 50.0,
                .negative = false,
                .always_in_float32 = true,
            },
            {
                .name = "a power by the value",
                .on_arrays = [](operand value, ml::precision) -> ml::array { return ml::power(1.75, value); },
                .on_values = [](double value) -> double { return std::pow(1.75, value); },
                .allowed = [](double, double, double unit) -> double { return 2.0 * unit; },
                .highest = 15.0,
                .always_in_float32 = true,
            },
            {
                .name = "silu",
                .on_arrays = [](operand value, ml::precision) -> ml::array { return ml::silu(value); },
                .on_values = [](double value) -> double { return value / (1.0 + std::exp(-value)); },
                .allowed = [](double value, double, double unit) -> double {
                    return (17.0 + (8.0 * std::abs(value))) * unit;
                },
                .highest = 14.0,
                .always_in_float32 = true,
            },
            {
                .name = "floor",
                .on_arrays = [](operand value, ml::precision) -> ml::array { return ml::floor(value); },
                .on_values = [](double value) -> double { return std::floor(value); },
                .allowed = [](double, double, double unit) -> double { return 0.5 * unit; },
                .highest = 1000.0,
                .has_precision = false,
                .always_in_float32 = true,
            },
            {
                .name = "round",
                .on_arrays = [](operand value, ml::precision) -> ml::array { return ml::round(value); },
                .on_values = [](double value) -> double { return std::nearbyint(value); },
                .allowed = [](double, double, double unit) -> double { return 0.5 * unit; },
                .highest = 1000.0,
                .has_precision = false,
                .always_in_float32 = true,
            },
            {
                .name = "erf",
                .on_arrays = [](operand value, ml::precision) -> ml::array { return ml::erf(value); },
                .on_values = [](double value) -> double { return std::erf(value); },
                .allowed = [](double, double, double unit) -> double { return 4.0 * unit; },
                .highest = 6.0,
                .has_precision = false,
                .always_in_float32 = true,
            },
        };
    }

    class ml_elementwise : public ml::tests::engines {
      protected:
        template <typename HostType> auto check_arithmetic(ml::dtype dtype) -> void {
            const auto path = arithmetic_path(dtype);
            if (!path) {
                return;
            }

            std::cout << std::format("{} arithmetic of {}\n", *path, dtype);

            auto high = std::vector<HostType>(30);
            auto low = std::vector<HostType>(15);
            for (auto i = 0uz; i < high.size(); i++) {
                high[i] = static_cast<HostType>(i * 7 % 16);
            }
            for (auto i = 0uz; i < low.size(); i++) {
                low[i] = static_cast<HostType>((i * 5 % 14) + 1);
            }
            if constexpr (std::integral<HostType>) {
                high[0] = std::numeric_limits<HostType>::max();
                high[1] = std::numeric_limits<HostType>::min();
            } else {
                std::ranges::transform(high, high.begin(),
                                       [](double value) -> double { return (value - 7.3) * 1.7; });
                std::ranges::transform(low, low.begin(),
                                       [](double value) -> double { return (value - 6.6) / 3.0; });
                high = rounded<HostType>(dtype, high);
                low = rounded<HostType>(dtype, low);
            }

            const auto whole = numbers<HostType>(dtype, {2, 3, 5}, high);
            const auto partly = numbers<HostType>(dtype, {2, 1, 5}, {high.begin(), high.begin() + 10});
            auto behind_others = std::vector<HostType>(3, high.back());
            behind_others.append_range(low);
            const auto longer = numbers<HostType>(dtype, {6, 3}, behind_others);
            const auto turned = ml::transpose(ml::slice(longer, 0, {.begin = 1, .end = 6}), {1, 0});

            const auto columns = read<HostType>(turned);
            ASSERT_EQ(columns.size(), low.size());
            for (auto i = 0uz; i < low.size(); i++) {
                EXPECT_EQ(columns[i], low[(i % 5 * 3) + (i / 5)]) << ml::to_string(dtype) << " at " << i;
            }

            for (auto round = 0; round < 2; round++) {
                for (const auto& operation : exact_operations<HostType>()) {
                    SCOPED_TRACE(std::format("{} of {}", operation.name, dtype));

                    const auto dense = operation.on_arrays(whole, turned);
                    const auto spread = operation.on_arrays(partly, turned);
                    const auto plain = operation.on_arrays(HostType{3}, turned);
                    EXPECT_EQ(engine().path(dense), path);

                    const auto done = engine().evaluate({dense, spread, plain});
                    ASSERT_TRUE(done) << done.error();
                    EXPECT_EQ(engine().path(dense), path);

                    auto expected = std::array<std::vector<HostType>, 3>{};
                    for (auto i = 0uz; i < high.size(); i++) {
                        const auto right = low[(i % 5 * 3) + (i / 5 % 3)];
                        expected[0].push_back(operation.on_values(high[i], right));
                        expected[1].push_back(operation.on_values(high[(i / 15 * 5) + (i % 5)], right));
                        if (i < low.size()) {
                            expected[2].push_back(operation.on_values(HostType{3}, right));
                        }
                    }
                    EXPECT_EQ(read<HostType>(dense), rounded<HostType>(dtype, expected[0]));
                    EXPECT_EQ(read<HostType>(spread), rounded<HostType>(dtype, expected[1]));
                    EXPECT_EQ(read<HostType>(plain), rounded<HostType>(dtype, expected[2]));
                }
            }
        }
    };

    TEST_F(ml_elementwise, arithmetic_is_exact_in_every_dtype_over_strided_and_broadcast_operands) {
        make_engine();
        if (!ready()) {
            return;
        }

        in_every_dtype(
            [&]<typename HostType>(ml::dtype dtype) -> void { check_arithmetic<HostType>(dtype); });
    }

    TEST_F(ml_elementwise, the_generic_float16_kernels_give_the_hardwares_bits) {
        constexpr auto count = std::size_t{1} << 16U;

        auto random = std::mt19937{16};
        const auto drawn = [&] -> std::vector<std::uint16_t> {
            auto values = std::vector<std::uint16_t>{};
            while (values.size() < count) {
                const auto bits = static_cast<std::uint16_t>(random() >> 16U);
                const auto exponent = bits >> 10U & 31U;
                if (exponent != 0 && exponent != 31) {
                    values.push_back(bits);
                }
            }

            return values;
        };
        const auto left_bits = drawn();
        const auto right_bits = drawn();

        auto results = std::vector<std::vector<std::uint16_t>>{};
        for (const auto path : {ml::path::hardware, ml::path::generic}) {
            if (path == ml::path::hardware) {
                make_engine();
            } else {
                make_engine({without::float16});
            }
            if (!ready()) {
                return;
            }
            if (path == ml::path::hardware && !computes(ml::dtype::float16)) {
                GTEST_SKIP() << "the device has no float16 arithmetic to compare with";
            }

            const auto left = array_of<std::uint16_t>(ml::dtype::float16, {count}, left_bits);
            const auto right = array_of<std::uint16_t>(ml::dtype::float16, {count}, right_bits);
            for (const auto& made : {
                     left + right,
                     left - right,
                     left * right,
                     ml::maximum(left, right),
                     ml::minimum(left, right),
                     ml::relu(left),
                     ml::leaky_relu(left, 0.2),
                     ml::absolute(left),
                     -left,
                 }) {
                EXPECT_EQ(engine().path(made), path);
                results.push_back(values_of<std::uint16_t>(made));
            }
        }

        for (auto i = 0uz; i < results.size() / 2; i++) {
            EXPECT_TRUE(results[i] == results[i + (results.size() / 2)]) << "operation " << i;
        }

        const auto left = array_of<std::uint16_t>(ml::dtype::float16, {count}, left_bits);
        const auto native = ml::tanh(left, ml::precision::native);
        EXPECT_EQ(engine().path(native), ml::path::generic);
        EXPECT_TRUE(values_of<std::uint16_t>(native) == values_of<std::uint16_t>(ml::tanh(left)));

        make_engine({without::int16});
        if (!ready()) {
            return;
        }

        const auto ones = ml::full({4}, 1, ml::dtype::float16);
        EXPECT_TRUE(has_error(engine().evaluate({ml::exp(ones)}), ml::error_code::no_kernel));
        EXPECT_EQ(engine().path(ml::exp(ones, ml::precision::native)), ml::path::hardware);
    }

    TEST_F(ml_elementwise, generic_float16_kernels_keep_signs_infinities_and_nan_and_round_to_the_ends) {
        make_engine({without::float16});
        if (!ready()) {
            return;
        }

        const auto special = array_of<std::uint16_t>(
            ml::dtype::float16, {4}, std::vector<std::uint16_t>{0x0000, 0x7C00, 0xFC00, 0x7E00});
        EXPECT_EQ(values_of<std::uint16_t>(-special),
                  (std::vector<std::uint16_t>{0x8000, 0xFC00, 0x7C00, 0x7E00}));
        EXPECT_EQ(values_of<std::uint16_t>(ml::absolute(-special)),
                  (std::vector<std::uint16_t>{0x0000, 0x7C00, 0x7C00, 0x7E00}));
        EXPECT_EQ(values_of<std::uint16_t>(ml::leaky_relu(special, 0.2)),
                  (std::vector<std::uint16_t>{0x0000, 0x7C00, 0xFC00, 0x7E00}));

        const auto far = numbers<double>(ml::dtype::float16, {4}, {-30.0, -16.0, 12.0, 100.0});
        EXPECT_EQ(values_of<std::uint16_t>(ml::exp(far)),
                  (std::vector<std::uint16_t>{0x0000, 0x0002, 0x7C00, 0x7C00}));
    }

    TEST_F(ml_elementwise, functions_stay_within_the_bounds_of_their_precision) {
        make_engine();
        if (!ready()) {
            return;
        }

        constexpr auto count = 4096uz;
        const auto has_half = computes(ml::dtype::float16);

        for (const auto& function : approximations()) {
            auto drawn = std::vector<double>(count);
            for (auto i = 0uz; i < count; i++) {
                const auto size =
                    std::exp2(-12.0 + ((std::log2(function.highest) + 12.0) * static_cast<double>(i) /
                                       static_cast<double>(count - 1)));
                drawn[i] = function.negative && i % 2 == 1 ? -size : size;
            }

            for (const auto& [dtype, precision] : {
                     std::pair{ml::dtype::float32, ml::precision::full},
                     std::pair{ml::dtype::float16, ml::precision::full},
                     std::pair{ml::dtype::float16, ml::precision::native},
                     std::pair{ml::dtype::bfloat16, ml::precision::full},
                 }) {
                SCOPED_TRACE(std::format("{} of {}, {}", function.name, dtype,
                                         precision == ml::precision::full ? "full" : "native"));

                const auto native = !function.always_in_float32 &&
                                    (!function.has_precision || precision == ml::precision::native);
                const auto hardware =
                    dtype == ml::dtype::float32 || (dtype == ml::dtype::float16 && has_half && native);

                const auto input = numbers<double>(dtype, {count}, drawn);
                const auto output = function.on_arrays(input, precision);
                const auto values = read<double>(input);
                const auto results = read<double>(output);
                EXPECT_EQ(engine().path(output), hardware ? ml::path::hardware : ml::path::generic);

                auto worst = 0.0;
                auto worst_at = 0.0;
                for (auto i = 0uz; i < count; i++) {
                    const auto exact = function.on_values(values[i]);
                    const auto unit = unit_of(dtype, exact);
                    auto allowed = 0.51 * unit;
                    if (dtype == ml::dtype::float32 || (hardware && !function.has_precision)) {
                        allowed = function.allowed(values[i], exact, unit);
                    } else if (hardware) {
                        allowed = 10.0 * unit;
                    }

                    const auto share = std::abs(results[i] - exact) / allowed;
                    if (share > worst) {
                        worst = share;
                        worst_at = values[i];
                    }
                }
                EXPECT_LE(worst, 1.0) << "at " << worst_at;
            }
        }
    }

    TEST_F(ml_elementwise, powers_and_waves_of_numbers_at_the_ends_are_those_of_c) {
        constexpr auto infinity = std::numeric_limits<float>::infinity();
        constexpr auto no_number = std::numeric_limits<float>::quiet_NaN();
        const auto ends = std::vector{
            0.0F, -0.0F, 1.0F,  -1.0F,  0.5F,   -0.5F,   2.0F,     -2.0F,     3.0F,      -3.0F,
            2.5F, -2.5F, 1e30F, -1e30F, 1e-30F, 0x1p24F, infinity, -infinity, no_number,
        };
        const auto count = ends.size();

        make_engine();
        if (!ready()) {
            return;
        }

        const auto powers = values_of<float>(ml::power(floats({count, 1}, ends), floats({1, count}, ends)));
        ASSERT_EQ(powers.size(), count * count);
        for (auto i = 0uz; i < powers.size(); i++) {
            const auto base = ends[i / count];
            const auto exponent = ends[i % count];
            const auto expected = std::pow(base, exponent);
            if (std::isnan(expected)) {
                EXPECT_TRUE(std::isnan(powers[i])) << base << " by " << exponent << " is " << powers[i];
            } else {
                EXPECT_FLOAT_EQ(powers[i], expected) << base << " by " << exponent;
                EXPECT_EQ(std::signbit(powers[i]), std::signbit(expected)) << base << " by " << exponent;
            }
        }

        const auto far = floats({4}, {-0.0F, 1e6F, infinity, no_number});
        for (const auto& waves : {values_of<float>(ml::sin(far)), values_of<float>(ml::cos(far))}) {
            EXPECT_LE(std::abs(waves[1]), 1.0F);
            EXPECT_TRUE(std::isnan(waves[2]) && std::isnan(waves[3]));
        }
        EXPECT_TRUE(std::signbit(values_of<float>(ml::sin(far)).front()));
    }

    TEST_F(ml_elementwise, halves_and_numbers_at_the_ends_are_rounded_as_c_does) {
        constexpr auto infinity = std::numeric_limits<float>::infinity();
        const auto ends = std::vector{
            0.0F,  -0.0F,  0.5F,        -0.5F,        1.5F,       -1.5F,       2.5F,     -2.5F,
            1e30F, -1e30F, 0.49999997F, -0.49999997F, 8388607.5F, -8388607.5F, infinity, -infinity,
        };

        make_engine();
        if (!ready()) {
            return;
        }

        struct rounding {
            ml::array made;
            std::function<auto(float)->float> on_values;
        };
        const auto input = floats({ends.size()}, ends);
        for (const auto& [made, on_values] : std::vector<rounding>{
                 {.made = ml::floor(input), .on_values = [](float end) -> float { return std::floor(end); }},
                 {.made = ml::ceil(input), .on_values = [](float end) -> float { return std::ceil(end); }},
                 {.made = ml::trunc(input), .on_values = [](float end) -> float { return std::trunc(end); }},
                 {
                     .made = ml::round(input),
                     .on_values = [](float end) -> float { return std::nearbyint(end); },
                 },
             }) {
            const auto expected =
                ends | std::views::transform(on_values) | std::ranges::to<std::vector<float>>();
            EXPECT_EQ(values_of<float>(made), expected);
        }

        const auto shares = values_of<float>(
            ml::erf(floats({4}, {infinity, -infinity, -9.0F, std::numeric_limits<float>::quiet_NaN()})));
        EXPECT_EQ(shares[0], 1.0F);
        EXPECT_EQ(shares[1], -1.0F);
        EXPECT_EQ(shares[2], -1.0F);
        EXPECT_TRUE(std::isnan(shares[3]));
    }

    TEST_F(ml_elementwise, more_elements_than_one_axis_of_groups_takes_are_all_computed) {
        make_engine();
        if (!ready()) {
            return;
        }

        constexpr auto count = std::uint64_t{(65535 * 64) + 1000};
        auto values = std::vector<std::uint32_t>(count);
        std::ranges::iota(values, 1U);

        const auto numbers = ml::array::make({2, count / 2}, values);
        const auto sums = values_of<std::uint32_t>(numbers + numbers);
        const auto turned = values_of<std::uint32_t>(ml::transpose(numbers, {1, 0}) + 1);
        ASSERT_EQ(sums.size(), count);
        ASSERT_EQ(turned.size(), count);

        auto wrong_sums = std::size_t{};
        auto wrong_turned = std::size_t{};
        for (auto i = 0uz; i < count; i++) {
            wrong_sums += sums[i] == 2 * values[i] ? 0 : 1;
            wrong_turned += turned[i] == values[(i % 2 * (count / 2)) + (i / 2)] + 1 ? 0 : 1;
        }
        EXPECT_EQ(wrong_sums, 0U);
        EXPECT_EQ(wrong_turned, 0U);
    }

    TEST_F(ml_elementwise, float64_needs_the_hardware_or_the_option) {
        const auto start = std::vector{1.0 + 0x1p-40, -2.5, 1e300, 0x1p-140};

        make_engine({without::float64});
        if (!ready()) {
            return;
        }

        const auto refused_sum = numbers<double>(ml::dtype::float64, {4}, start) + 1;
        const auto line = std::source_location::current().line() - 1;
        const auto refused = engine().evaluate({refused_sum});
        ASSERT_TRUE(has_error(refused, ml::error_code::no_kernel));
        EXPECT_EQ(refused.error().location().line(), line);
        EXPECT_NE(refused.error().detail().find("add of float64 [4]"), std::string::npos) << refused.error();
        EXPECT_EQ(engine().path(refused_sum), std::nullopt);

        make_engine({without::float64}, {.narrow_float64 = true});
        if (!ready()) {
            return;
        }

        const auto narrowed_sum = numbers<double>(ml::dtype::float64, {4}, start) + 1;
        EXPECT_EQ(engine().path(narrowed_sum), ml::path::converted);
        EXPECT_EQ(narrowed_sum.dtype(), ml::dtype::float64);
        EXPECT_EQ(read<double>(narrowed_sum),
                  (std::vector{2.0, -1.5, std::numeric_limits<double>::infinity(), 1.0}));
    }

    TEST_F(ml_elementwise, float64_on_the_hardware_keeps_its_digits) {
        constexpr auto fine = 1.0 + 0x1p-40;
        const auto start = std::vector{fine, -2.5, 1e300, 0x1p-140};

        make_engine();
        if (!ready() || !computes(ml::dtype::float64)) {
            return;
        }

        const auto doubles = numbers<double>(ml::dtype::float64, {4}, start);
        EXPECT_EQ(engine().path(doubles + 1), ml::path::hardware);
        EXPECT_EQ(read<double>(doubles + 1), (std::vector{fine + 1.0, -1.5, 1e300, 1.0}));
        EXPECT_EQ(read<double>(ml::leaky_relu(doubles, 0.1)),
                  (std::vector{fine, -2.5 * 0.1, 1e300, 0x1p-140}));
        EXPECT_EQ(engine().evaluate({ml::exp(doubles)}).has_value(), has_every_kernel_in_float64);

        make_engine({}, {.narrow_float64 = true});
        const auto zeros = numbers<double>(ml::dtype::float64, {2}, {0.0, 0.0});
        EXPECT_EQ(engine().path(ml::exp(zeros)),
                  has_every_kernel_in_float64 ? ml::path::hardware : ml::path::converted);
        EXPECT_EQ(engine().path(zeros + 1), ml::path::hardware);
        EXPECT_EQ(read<double>(ml::exp(zeros)), (std::vector{1.0, 1.0}));
    }
} // namespace
