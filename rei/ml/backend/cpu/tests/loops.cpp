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
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/backend/cpu/chains.hpp"
#include "rei/ml/backend/cpu/loops.hpp"
#include "rei/ml/backend/cpu/tests/support.hpp"
#include "rei/ml/backend/cpu/types.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

#include "hwy/targets.h"

namespace ml = rei::ml;
namespace cpu = rei::ml::backend::cpu;
namespace nodes = rei::ml::detail::nodes;

namespace {
    using cpu::tests::every_order;
    using cpu::tests::numbers;
    using cpu::tests::order;
    using cpu::tests::placed;
    using cpu::tests::tensor_of;

    using enum ml::dtype;

    constexpr auto infinity = std::numeric_limits<double>::infinity();
    constexpr auto edges = std::array{
        0.0,   -0.0,     1.0,       -1.0,  0.5,
        -3.75, 0.1,      -0.24,     1e-40, -1e-39,
        88.5,  -90.0,    104.5,     -1e3,  1e3,
        3e38,  infinity, -infinity, -7.0,  std::numeric_limits<double>::quiet_NaN(),
    };
    constexpr auto every_binary = std::array{
        nodes::binary::add,    nodes::binary::subtract, nodes::binary::multiply,
        nodes::binary::divide, nodes::binary::maximum,  nodes::binary::minimum,
    };
    constexpr auto every_comparison = std::array{
        nodes::comparison::equal,
        nodes::comparison::not_equal,
        nodes::comparison::less,
        nodes::comparison::less_equal,
    };
    constexpr auto columns = std::uint64_t{211};
    constexpr auto rows = std::uint64_t{5};

    struct bounded_function {
        nodes::function node;
        std::function<auto(double value)->double> on_host;
        std::function<auto(double value, double exact, double unit)->double> allowed;
    };

    constexpr auto leak = 0.1;

    auto functions(double leak_in_the_dtype) -> std::vector<bounded_function> {
        const auto exact = [](double, double, double unit) -> double { return 0.5 * unit; };
        return {
            {
                .node = nodes::function::exp,
                .on_host = [](double value) -> double { return std::exp(value); },
                .allowed = [](double value, double, double unit) -> double {
                    return (3 + (2 * std::abs(value))) * unit;
                },
            },
            {
                .node = nodes::function::log,
                .on_host = [](double value) -> double { return std::log(value); },
                .allowed = [](double value, double, double unit) -> double {
                    return value >= 0.5 && value <= 2 ? 0x1p-21 : 3 * unit;
                },
            },
            {
                .node = nodes::function::tanh,
                .on_host = [](double value) -> double { return std::tanh(value); },
                .allowed = [](double, double result, double unit) -> double {
                    return std::max(4e-6 * std::min(std::abs(result), 0.25), unit);
                },
            },
            {
                .node = nodes::function::sigmoid,
                .on_host = [](double value) -> double { return 1 / (1 + std::exp(-value)); },
                .allowed = [](double value, double, double unit) -> double {
                    return std::min(1e-6, (8 + (4 * std::abs(value))) * unit);
                },
            },
            {
                .node = nodes::function::sqrt,
                .on_host = [](double value) -> double { return std::sqrt(value); },
                .allowed = exact,
            },
            {
                .node = nodes::function::reciprocal,
                .on_host = [](double value) -> double { return 1 / value; },
                .allowed = exact,
            },
            {
                .node = nodes::function::relu,
                .on_host = [](double value) -> double { return value < 0 ? 0 : value; },
                .allowed = exact,
            },
            {
                .node = nodes::function::leaky_relu,
                .on_host = [=](double value) -> double {
                    return value > 0 ? value : value * leak_in_the_dtype;
                },
                .allowed = exact,
            },
            {
                .node = nodes::function::absolute,
                .on_host = [](double value) -> double { return std::abs(value); },
                .allowed = exact,
            },
        };
    }

    auto unit_of(ml::dtype dtype, double value) -> double {
        const auto [digits, lowest] = [&] -> std::pair<std::int32_t, std::int32_t> {
            switch (dtype) {
            case float16:
                return {10, -14};
            case bfloat16:
                return {7, -126};
            case float32:
                return {23, -126};
            default:
                return {52, -1022};
            }
        }();
        return std::ldexp(1.0, std::max(value == 0 ? lowest : std::ilogb(value), lowest) - digits);
    }

    template <typename HostType> auto combined(nodes::binary node, HostType one, HostType other) -> HostType {
        const auto wrapping = [&](auto operation) -> HostType {
            if constexpr (std::integral<HostType>) {
                return static_cast<HostType>(
                    operation(static_cast<std::uint64_t>(one), static_cast<std::uint64_t>(other)));
            } else {
                return operation(one, other);
            }
        };
        switch (node) {
        case nodes::binary::add:
            return wrapping(std::plus{});
        case nodes::binary::subtract:
            return wrapping(std::minus{});
        case nodes::binary::multiply:
            return wrapping(std::multiplies{});
        case nodes::binary::divide:
            if constexpr (std::integral<HostType>) {
                if (other == 0) {
                    return 0;
                }
                if (std::cmp_equal(other, -1)) {
                    return static_cast<HostType>(0 - static_cast<std::uint64_t>(one));
                }
            }
            return static_cast<HostType>(one / other);
        default:
            break;
        }

        const auto wants_larger = node == nodes::binary::maximum;
        if constexpr (std::floating_point<HostType>) {
            return wants_larger ? std::fmax(one, other) : std::fmin(one, other);
        } else {
            return wants_larger ? std::max(one, other) : std::min(one, other);
        }
    }

    template <typename HostType> auto holds(nodes::comparison node, HostType one, HostType other) -> bool {
        switch (node) {
        case nodes::comparison::equal:
            return one == other;
        case nodes::comparison::not_equal:
            return one != other;
        case nodes::comparison::less:
            return one < other;
        default:
            return one <= other;
        }
    }

    auto drawn(std::mt19937& random, ml::dtype dtype, bool steps_through_edges) -> ml::tensor {
        constexpr auto count = rows * columns;
        const auto is_float = std::ranges::contains(std::array{float16, bfloat16, float32, float64}, dtype);
        if (is_float) {
            auto normal = std::normal_distribution<double>{0, 6};
            auto values = std::vector<double>(count);
            for (auto i = 0uz; i < count; i++) {
                const auto edge = steps_through_edges ? i / edges.size() : i;
                values[i] = i < edges.size() * edges.size() ? edges[edge % edges.size()] : normal(random);
            }
            return numbers(dtype, {rows, columns}, values);
        }

        return cpu::in_type_of(dtype, [&]<typename HostType> -> ml::tensor {
            using limits = std::numeric_limits<HostType>;
            auto values = std::vector<HostType>(count);
            for (auto i = 0uz; i < count; i++) {
                const auto small = static_cast<HostType>(random() % 5);
                const auto end = random() % 2 == 0 ? limits::min() : limits::max();
                values[i] = random() % 4 == 0 ? end : static_cast<HostType>(small - 1);
            }
            return tensor_of(dtype, {rows, columns}, values);
        });
    }

    class ml_cpu_loops : public cpu::tests::every_unit {
      protected:
        static auto expect_close(const ml::tensor& found, const std::vector<double>& exact,
                                 const std::function<auto(std::size_t place, double unit)->double>& allowed)
            -> void {
            const auto wide = *ml::convert(found.view(), float64);
            const auto values = *wide.values<double>();
            const auto rounded = numbers(found.dtype(), found.shape(), exact);
            const auto expected = *ml::convert(rounded.view(), float64);
            for (auto i = 0uz; i < exact.size(); i++) {
                const auto wanted = (*expected.values<double>())[i];
                if (std::isnan(wanted) || std::isinf(wanted) || std::isinf(values[i])) {
                    ASSERT_TRUE(std::isnan(wanted) ? std::isnan(values[i]) : values[i] == wanted)
                        << "at " << i << ": " << values[i] << ", not " << wanted;
                    continue;
                }
                const auto distance = std::abs(values[i] - exact[i]);
                ASSERT_LE(distance, allowed(i, unit_of(found.dtype(), exact[i])))
                    << "at " << i << ": " << values[i] << ", not " << exact[i];
            }
        }

        template <typename HostType>
        auto check_pairs(const ml::tensor& left, const ml::tensor& right, order into) -> void {
            const auto dtype = left.dtype();
            const auto widened = [](const ml::tensor& values) -> ml::tensor {
                return std::floating_point<HostType> ? *ml::convert(values.view(), float64) : values;
            };
            const auto wide_left = widened(left);
            const auto wide_right = widened(right);
            const auto from_left = *wide_left.template values<HostType>();
            const auto from_right = *wide_right.template values<HostType>();
            const auto placed_pair = std::vector{placed{left, order::turned}, placed{right, order::apart}};
            for (const auto node : every_binary) {
                SCOPED_TRACE(std::format("{} of {}", ml::detail::name_of(node), dtype));
                auto expected = std::vector<HostType>(from_left.size());
                std::ranges::transform(
                    from_left, from_right, expected.begin(),
                    [&](HostType one, HostType other) -> HostType { return combined(node, one, other); });
                const auto found = computed(node, placed_pair, dtype, left.shape(), into);
                if constexpr (std::integral<HostType>) {
                    expect_equal(found, tensor_of(dtype, left.shape(), expected));
                } else {
                    expect_close(found, expected,
                                 [](std::size_t, double unit) -> double { return 0.5 * unit; });
                }
            }
            for (const auto node : every_comparison) {
                SCOPED_TRACE(std::format("{} of {}", ml::detail::name_of(node), dtype));
                auto expected = std::vector<std::uint8_t>(from_left.size());
                std::ranges::transform(from_left, from_right, expected.begin(),
                                       [&](HostType one, HostType other) -> std::uint8_t {
                                           return holds(node, one, other) ? 1 : 0;
                                       });
                const auto found = computed(node, placed_pair, boolean, left.shape(), into);
                expect_equal(found, tensor_of(boolean, left.shape(), expected));

                auto chosen = left;
                const auto width = ml::bits(dtype) / 8;
                for (auto i = 0uz; i < expected.size(); i++) {
                    if (expected[i] == 0) {
                        std::ranges::copy(right.bytes().subspan(i * width, width),
                                          chosen.bytes().subspan(i * width).begin());
                    }
                }
                const auto asked = std::vector{placed{found, into}, placed_pair[0], placed_pair[1]};
                expect_equal(computed(nodes::select{}, asked, dtype, left.shape(), into), chosen);
            }
        }

        auto check_functions(const ml::tensor& values) -> void {
            const auto wide = *ml::convert(values.view(), float64);
            const auto given = *wide.values<double>();
            const auto is_narrow = ml::bits(values.dtype()) == 16;
            const auto rounded_leak = *ml::convert(numbers(values.dtype(), {1}, {leak}).view(), float64);
            for (const auto& [node, on_host, allowed] : functions(rounded_leak.values<double>()->front())) {
                const auto unary = nodes::unary{.function = node, .parameter = leak};
                SCOPED_TRACE(std::format("{} of {}", ml::detail::name_of(unary), values.dtype()));
                auto exact = std::vector<double>(given.size());
                std::ranges::transform(given, exact.begin(), on_host);
                const auto found = computed(unary, {placed{values, order::apart}}, values.dtype(),
                                            values.shape(), order::turned);
                expect_close(found, exact, [&](std::size_t place, double unit) -> double {
                    return is_narrow ? 0.51 * unit : allowed(given[place], exact[place], unit);
                });
            }
        }

        auto check_chain(const ml::tensor& one, const ml::tensor& other, bool is_float) -> void {
            const auto dtype = one.dtype();
            const auto& shape = one.shape();
            auto first_row = *ml::tensor::make(dtype, {1, columns});
            std::ranges::copy(other.bytes().first(first_row.bytes().size()), first_row.bytes().begin());
            const auto inputs =
                std::vector{placed{one, order::apart}, placed{other}, placed{first_row}.spread(0, rows)};
            auto chain = std::vector<cpu::link>{
                {.node = nodes::binary::add, .reads = {0, 1}},
                {.node = nodes::binary::multiply, .reads = {3, 2}},
                {.node = nodes::comparison::less, .reads = {4, 0}},
                {.node = nodes::select{}, .reads = {5, 3, 1}},
                {.node = nodes::binary::subtract, .reads = {6, 4}},
                {.node = nodes::binary::maximum, .reads = {7, 0}},
            };
            if (is_float) {
                chain.push_back({.node = nodes::unary{.function = nodes::function::tanh}, .reads = {8}});
                const auto leaky = nodes::unary{.function = nodes::function::leaky_relu, .parameter = leak};
                chain.push_back({.node = leaky, .reads = {9}});
                chain.push_back({.node = nodes::binary::divide, .reads = {10, 3}});
            }

            auto apart = inputs;
            for (const auto& [node, reads] : chain) {
                std::visit(
                    [&]<typename NodeType>(const NodeType& step) -> void {
                        constexpr auto compares = std::same_as<NodeType, nodes::comparison>;
                        constexpr auto selects = std::same_as<NodeType, nodes::select>;
                        auto taken = std::vector{apart[reads[0]]};
                        if (!std::same_as<NodeType, nodes::unary>) {
                            taken.push_back(apart[reads[1]]);
                        }
                        if (selects) {
                            taken.push_back(apart[reads[2]]);
                        }
                        apart.emplace_back(computed(step, taken, compares ? boolean : dtype, shape));
                    },
                    node);
            }
            const auto separate = apart.back().values();
            for (const auto into : every_order) {
                expect_equal(computed(std::span<const cpu::link>{chain}, inputs, dtype, shape, into),
                             separate);
            }

            auto onto = placed{one};
            const auto reads = std::array{onto.view(), inputs[1].view(), inputs[2].view()};
            cpu::compute(std::span<const cpu::link>{chain}, reads, onto.writable(), pool());
            expect_equal(onto.values(), separate);
        }
    };

    TEST_F(ml_cpu_loops, rows_are_computed_where_they_lie_and_numbers_beside_them_stay) {
        static constexpr auto chain = std::array{
            cpu::link{.node = nodes::binary::multiply, .reads = {0, 1}},
            cpu::link{.node = nodes::binary::add, .reads = {3, 2}},
        };
        auto random = std::mt19937{12};
        auto spread = std::uniform_real_distribution<float>{-2.0F, 2.0F};
        for (const auto width : {std::uint64_t{200}, std::uint64_t{300}, std::uint64_t{1500}}) {
            SCOPED_TRACE(std::format("rows of {}", width));
            const auto shape = ml::shape{40, width};
            auto left = std::vector<float>(40 * width);
            auto right = left;
            std::ranges::generate(left, [&] -> float { return spread(random); });
            std::ranges::generate(right, [&] -> float { return spread(random); });
            auto expected = left;
            std::ranges::transform(left, right, expected.begin(), std::multiplies{});
            for (auto& value : expected) {
                value += 0.75F;
            }

            const auto number = placed{numbers(float32, {1, 1}, {0.75})}.spread(0, 40).spread(1, width);
            const auto other = placed{tensor_of(float32, shape, right), order::in_rows};
            for (const auto from : {order::dense, order::in_rows, order::turned}) {
                for (const auto into : {order::dense, order::in_rows, order::turned}) {
                    const auto one = placed{tensor_of(float32, shape, left), from};
                    expect_equal(computed(std::span<const cpu::link>{chain}, {one, other, number}, float32,
                                          shape, into),
                                 tensor_of(float32, shape, expected));
                }
            }
        }
    }

    TEST_F(ml_cpu_loops, every_step_follows_the_host_and_a_chain_has_the_bits_of_its_steps) {
        for (const auto target : hwy::SupportedAndGeneratedTargets()) {
            hwy::SetSupportedTargetsForTest(target);
            SCOPED_TRACE(hwy::TargetName(target));
            std::cout << std::format("steps on {}\n", hwy::TargetName(target));

            auto random = std::mt19937{11};
            for (const auto dtype : {float32, float64, float16, bfloat16}) {
                SCOPED_TRACE(ml::to_string(dtype));
                const auto left = drawn(random, dtype, true);
                const auto right = drawn(random, dtype, false);
                check_pairs<double>(left, right, order::dense);
                check_functions(right);
                if (ml::bits(dtype) != 16) {
                    check_chain(left, right, true);
                }
            }
            for (const auto dtype : {int8, uint8, int16, uint16, int32, uint32, int64, uint64}) {
                SCOPED_TRACE(ml::to_string(dtype));
                const auto left = drawn(random, dtype, true);
                const auto right = drawn(random, dtype, false);
                cpu::in_type_of(dtype, [&]<typename HostType> -> void {
                    if constexpr (std::integral<HostType>) {
                        check_pairs<HostType>(left, right, order::apart);
                    }
                });
                check_chain(left, right, false);
            }
        }
    }
} // namespace
