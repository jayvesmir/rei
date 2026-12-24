#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <ranges>
#include <source_location>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/tests/support.hpp"
#include "rei/ml/vk/detail/folding.hpp"
#include "rei/ml/vk/engine.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    using gpu::vk::feature;
    using ml::detail::operation;
    namespace nodes = ml::detail::nodes;

    using extents = std::array<std::uint64_t, 4>;
    using names = std::vector<std::string>;

    struct outline {
        std::string_view name{};
        bool is_transposed{false};
        bool is_biased{true};
        extents value{};
        extents weight{};
        ml::convolution_options options{};
    };

    struct operands {
        outline given;
        ml::array value;
        ml::array weight;
        std::optional<ml::array> bias;
        ml::array factor;
        ml::array addend;

        [[nodiscard]] auto convolved() const -> ml::array {
            return given.is_transposed ? ml::convolve_transposed(value, weight, bias, given.options)
                                       : ml::convolve(value, weight, bias, given.options);
        }
    };

    using graph = std::function<auto(const operands&)->ml::array>;

    struct chain {
        names steps;
        graph made;
    };

    struct view {
        std::string_view name;
        graph made;
    };

    struct number_format {
        ml::dtype dtype;
        std::optional<ml::dtype> multiply_in{};
    };

    constexpr auto infinity = std::numeric_limits<double>::infinity();
    constexpr auto no_number = std::numeric_limits<double>::quiet_NaN();
    constexpr auto edges = std::array{
        0.0, -0.0, no_number, infinity, -infinity, 6e4, -6e4, 1e-6, -1e-7, 1e-39, -3e38,
    };

    constexpr auto residual = outline{
        .name = "rows of 24 pixels, as many channels as before",
        .value = {2, 18, 7, 24},
        .weight = {18, 18, 3, 3},
        .options = {.padding = {1, 1}},
    };

    constexpr auto outlines = std::array{
        outline{
            .name = "rows of 24 pixels",
            .is_biased = false,
            .value = {2, 5, 7, 24},
            .weight = {18, 5, 1, 1},
        },
        outline{
            .name = "2048 pixels and more in rows of 56",
            .value = {1, 3, 45, 56},
            .weight = {18, 3, 3, 3},
            .options = {.padding = {1, 1}},
        },
        outline{
            .name = "2048 pixels and more in rows of 47",
            .value = {1, 3, 45, 47},
            .weight = {18, 3, 3, 3},
            .options = {.padding = {1, 1}},
        },
        outline{
            .name = "transposed",
            .is_transposed = true,
            .value = {2, 17, 6, 9},
            .weight = {17, 18, 4, 4},
            .options = {.stride = {2, 2}, .padding = {1, 1}},
        },
        outline{
            .name = "two groups",
            .value = {2, 6, 7, 9},
            .weight = {18, 3, 3, 3},
            .options = {.stride = {1, 2}, .groups = 2},
        },
    };

    const auto chains = std::vector<chain>{
        {
            .steps = {"convolve", "multiply", "add", "leaky_relu"},
            .made = [](const operands& given) -> ml::array {
                return ml::leaky_relu((given.convolved() * given.factor) + given.addend, 0.2);
            },
        },
        {
            .steps = {"convolve", "multiply", "add", "relu"},
            .made = [](const operands& given) -> ml::array {
                return ml::relu(given.addend + (given.factor * given.convolved()));
            },
        },
        {
            .steps = {"convolve", "multiply", "add"},
            .made = [](const operands& given) -> ml::array {
                return (given.convolved() * given.factor) + given.addend;
            },
        },
        {
            .steps = {"convolve", "multiply", "leaky_relu"},
            .made = [](const operands& given) -> ml::array {
                return ml::leaky_relu(given.convolved() * given.factor, -0.3);
            },
        },
        {
            .steps = {"convolve", "multiply", "relu"},
            .made = [](const operands& given) -> ml::array {
                return ml::relu(given.convolved() * given.factor);
            },
        },
        {
            .steps = {"convolve", "multiply"},
            .made = [](const operands& given) -> ml::array { return given.convolved() * given.factor; },
        },
        {
            .steps = {"convolve", "add", "leaky_relu"},
            .made = [](const operands& given) -> ml::array {
                return ml::leaky_relu(given.convolved() + given.addend, 0.1);
            },
        },
        {
            .steps = {"convolve", "add", "relu"},
            .made = [](const operands& given) -> ml::array {
                return ml::relu(given.convolved() + given.addend);
            },
        },
        {
            .steps = {"convolve", "add"},
            .made = [](const operands& given) -> ml::array { return given.addend + given.convolved(); },
        },
        {
            .steps = {"convolve", "leaky_relu"},
            .made = [](const operands& given) -> ml::array { return ml::leaky_relu(given.convolved(), 0.2); },
        },
        {
            .steps = {"convolve", "relu"},
            .made = [](const operands& given) -> ml::array { return ml::relu(given.convolved()); },
        },
    };

    auto in_one_step(const names& steps) -> std::string {
        return steps | std::views::join_with(std::string_view{" "}) | std::ranges::to<std::string>();
    }

    class ml_folding : public ml::tests::engines {
      private:
        std::optional<ml::vk::engine> m_apart;

        static auto _drawn(std::mt19937& random, ml::dtype dtype, const extents& shape, double scale,
                           std::size_t between_edges) -> ml::array {
            const auto [pictures, channels, rows, columns] = shape;
            auto values = std::vector<double>(pictures * channels * rows * columns);
            for (auto i = 0uz; i < values.size(); i++) {
                const auto drawn = scale * ((static_cast<double>(random()) * 0x1p-31) - 1);
                values[i] = i % between_edges == 1 ? edges[i / between_edges % edges.size()] : drawn;
            }

            return numbers<double>(dtype, {pictures, channels, rows, columns}, values);
        }

        static auto _numbers_in(const ml::vk::engine& engine, const ml::array& array) -> std::vector<double> {
            const auto tensor = engine.read(array);
            EXPECT_TRUE(tensor) << tensor.error();
            if (!tensor) {
                return {};
            }

            const auto wide = ml::convert(tensor->view(), ml::dtype::float64);
            return std::ranges::to<std::vector>(*wide->values<double>());
        }

      protected:
        auto TearDown() -> void override {
            m_apart.reset();
            engines::TearDown();
        }

        auto make_engines(std::initializer_list<feature> withheld = {}, bool narrow_float64 = false) -> void {
            m_apart.reset();
            make_engine(withheld, {.narrow_float64 = narrow_float64});
            if (!ready()) {
                return;
            }

            auto apart = ml::vk::engine::make(device(), {.narrow_float64 = narrow_float64, .fuse = false});
            ASSERT_TRUE(apart) << apart.error();
            m_apart = std::move(*apart);
        }

        static auto operands_of(outline given, const number_format& format) -> operands {
            constexpr auto without_edges = std::numeric_limits<std::size_t>::max();

            auto random = std::mt19937{7};
            given.options.multiply_in = format.multiply_in;
            const auto value = _drawn(random, format.dtype, given.value, 1, without_edges);
            const auto weight = _drawn(random, format.dtype, given.weight, 0.5, without_edges);
            const auto result = given.is_transposed
                                    ? ml::convolve_transposed(value, weight, {}, given.options)
                                    : ml::convolve(value, weight, {}, given.options);
            auto shape = extents{};
            std::ranges::copy(result.shape().extents(), shape.begin());
            const auto one_a_channel = extents{1, shape[1], 1, 1};
            const auto bias = _drawn(random, result.dtype(), one_a_channel, 0.5, without_edges);

            return {
                .given = given,
                .value = value,
                .weight = weight,
                .bias = given.is_biased ? std::optional{ml::reshape(bias, {shape[1]})} : std::nullopt,
                .factor = _drawn(random, result.dtype(), one_a_channel, 2, 2),
                .addend = _drawn(random, result.dtype(), shape, 1, 13),
            };
        }

        [[nodiscard]] auto apart() const -> const ml::vk::engine& { return *m_apart; }

        static auto steps_of(const ml::vk::engine& engine, const ml::array& array) -> names {
            const auto steps = engine.explain({array});
            EXPECT_TRUE(steps) << steps.error();

            auto found = names{};
            for (const auto& step : steps.value_or(std::vector<ml::engine_step>{})) {
                auto& name = found.emplace_back(step.operation);
                for (const auto fused : step.fused) {
                    name += std::format(" {}", fused);
                }
            }

            return found;
        }

        auto expect_as_apart(const ml::array& array, const ml::array& computed_apart) const -> void {
            const auto found = _numbers_in(engine(), array);
            const auto expected = _numbers_in(*m_apart, computed_apart);
            ASSERT_EQ(found.size(), expected.size());

            const auto wrong = std::ranges::mismatch(found, expected, [](double left, double right) -> bool {
                return std::bit_cast<std::uint64_t>(left) == std::bit_cast<std::uint64_t>(right) ||
                       (std::isnan(left) && std::isnan(right));
            });
            EXPECT_TRUE(wrong.in1 == found.end()) << std::format(
                "element {} is {:a} and not {:a}", wrong.in1 - found.begin(), *wrong.in1, *wrong.in2);
        }

        auto check(const outline& outline, const number_format& format, const graph& made,
                   std::string_view last_step) const -> void {
            const auto last = made(operands_of(outline, format));
            EXPECT_EQ(steps_of(engine(), last).back(), last_step);
            expect_as_apart(last, made(operands_of(outline, format)));
        }
    };

    TEST_F(ml_folding, a_folded_convolution_has_the_bits_of_its_separate_steps) {
        using enum ml::dtype;

        const auto check_all = [&](const number_format& format) -> void {
            if (format.dtype == float64 && !device().has(feature::shader_float64)) {
                return;
            }

            const auto name = format.multiply_in ? std::format("{} in {}", format.dtype, *format.multiply_in)
                                                 : std::string{ml::to_string(format.dtype)};
            const auto last_step = [&](const names& steps, const outline& outline) -> std::string {
                const auto path = engine().path(operands_of(outline, format).convolved());
                const auto is_scaled_afterwards = format.multiply_in == int8 && path != ml::path::hardware;
                return is_scaled_afterwards ? steps.back() : in_one_step(steps);
            };
            for (const auto& [steps, made] : chains) {
                SCOPED_TRACE(std::format("{}, {}", name, in_one_step(steps)));
                check(outlines.front(), format, made, last_step(steps, outlines.front()));
            }
            const auto& [steps, made] = chains.front();
            for (const auto& outline : outlines | std::views::drop(1)) {
                SCOPED_TRACE(std::format("{}, {}", name, outline.name));
                check(outline, format, made, last_step(steps, outline));
            }

            const auto path = engine().path(operands_of(outlines.front(), format).convolved());
            ASSERT_TRUE(path);
            std::cout << std::format("folded {} on {}\n", name, *path);
        };

        make_engines();
        if (!ready()) {
            return;
        }
        for (const auto& format : {
                 number_format{.dtype = float32},
                 number_format{.dtype = float64},
                 number_format{.dtype = float16},
                 number_format{.dtype = bfloat16},
                 number_format{.dtype = float32, .multiply_in = float16},
                 number_format{.dtype = float32, .multiply_in = bfloat16},
                 number_format{.dtype = float32, .multiply_in = float8_e4m3},
                 number_format{.dtype = float32, .multiply_in = int8},
             }) {
            check_all(format);
        }

        const auto between_two_numbers = [] -> ml::array {
            const auto value = ml::full({1, 1, 8, 16}, 0x1.08p-11, float16);
            const auto weight = ml::full({16, 1, 1, 1}, 0x1.f08p-1, float16);
            return ml::relu(ml::convolve(value, weight, ml::full({16}, 1, float16)));
        };
        const auto rounded_twice = between_two_numbers();
        EXPECT_EQ(steps_of(engine(), rounded_twice), names{"convolve relu"});
        expect_as_apart(rounded_twice, between_two_numbers());

        make_engines({feature::cooperative_matrix_khr});
        check_all({.dtype = float16});
        check_all({.dtype = bfloat16});
        check_all({.dtype = float32, .multiply_in = float16});

        make_engines({feature::shader_float16});
        check_all({.dtype = float16});

        make_engines({feature::shader_float64}, true);
        check_all({.dtype = float64});
    }

    TEST_F(ml_folding, what_is_read_twice_or_held_is_not_taken_up) {
        make_engines();
        if (!ready()) {
            return;
        }

        const auto fresh = [] -> operands { return operands_of(residual, {.dtype = ml::dtype::float16}); };
        const auto linked = [&] -> std::vector<ml::array> {
            const auto given = fresh();
            const auto convolved = given.convolved();
            const auto product = convolved * given.factor;
            const auto sum = product + given.addend;

            return {convolved, product, sum, ml::leaky_relu(sum, 0.2)};
        };
        const auto stops = std::vector<names>{
            {"convolve", "multiply", "add", "leaky_relu"},
            {"convolve multiply", "add", "leaky_relu"},
            {"convolve multiply add", "leaky_relu"},
        };
        for (auto i = 0uz; i < stops.size(); i++) {
            SCOPED_TRACE(std::format("array {} of the chain", i));
            const auto separate = linked();

            auto links = linked();
            const auto held = links[i];
            const auto last = links.back();
            links.clear();
            EXPECT_EQ(steps_of(engine(), last), stops[i]);
            expect_as_apart(last, separate.back());
            EXPECT_TRUE(held.evaluated());
            expect_as_apart(held, separate[i]);

            links = linked();
            const auto reads_twice = links.back() - links[i];
            links.clear();
            auto steps = stops[i];
            steps.emplace_back("subtract");
            EXPECT_EQ(steps_of(engine(), reads_twice), steps);
            expect_as_apart(reads_twice, separate.back() - separate[i]);
        }

        const auto doubled = [&] -> ml::array {
            const auto convolved = fresh().convolved();
            return convolved + convolved;
        };
        const auto twice = doubled();
        EXPECT_EQ(steps_of(engine(), twice), (names{"convolve", "add"}));
        expect_as_apart(twice, doubled());

        const auto of_two = [&] -> ml::array {
            const auto given = fresh();
            const auto earlier = given.convolved();
            const auto later = ml::convolve(given.addend, given.weight, {}, given.given.options);
            return (earlier * given.factor) + later;
        };
        const auto sum = of_two();
        EXPECT_EQ(steps_of(engine(), sum), (names{"convolve", "convolve multiply add"}));
        expect_as_apart(sum, of_two());

        const auto known = [&](const ml::vk::engine& engine) -> ml::array {
            const auto convolved = fresh().convolved();
            EXPECT_TRUE(engine.evaluate({convolved}));
            return ml::relu(convolved);
        };
        const auto after = known(engine());
        EXPECT_EQ(steps_of(engine(), after), names{"relu"});
        expect_as_apart(after, known(apart()));
    }

    TEST_F(ml_folding, every_part_of_the_chain_may_be_missing) {
        const auto given = operands_of(residual, {.dtype = ml::dtype::float32});
        const auto everything = [](const ml::array&) -> bool { return true; };
        const auto id_of = [](const std::optional<ml::array>& array) -> std::optional<std::uint64_t> {
            return array.transform(&operation::id_of);
        };

        for (const auto& [steps, made] : chains) {
            SCOPED_TRACE(in_one_step(steps));
            const auto last = made(given);
            const auto found = ml::vk::detail::fold(last, everything);
            ASSERT_TRUE(found);

            auto taken_up = found->replaced;
            taken_up.push_back(last);
            EXPECT_EQ(taken_up | std::views::transform([](const ml::array& array) -> std::string {
                          return std::string{ml::detail::name_of(operation::of(array).node())};
                      }) | std::ranges::to<std::vector>(),
                      steps);
            const auto factor = found->factor.transform([](const ml::array& broadcast) -> ml::array {
                return operation::of(broadcast).inputs().front();
            });
            const auto has = [&](std::string_view step) -> bool {
                return std::ranges::contains(steps, step);
            };
            EXPECT_EQ(id_of(factor), has("multiply") ? id_of(given.factor) : std::nullopt);
            EXPECT_EQ(id_of(found->addend), has("add") ? id_of(given.addend) : std::nullopt);
            ASSERT_EQ(found->function.has_value(), has("relu") || has("leaky_relu"));
            if (found->function) {
                const auto& node = std::get<nodes::unary>(operation::of(last).node());
                EXPECT_EQ(found->function->function, node.function);
                EXPECT_EQ(found->function->parameter, node.parameter);
            }

            for (const auto& array : found->replaced) {
                const auto all_but_one = [&](const ml::array& other) -> bool {
                    return operation::id_of(other) != operation::id_of(array);
                };
                EXPECT_FALSE(ml::vk::detail::fold(last, all_but_one));
            }
        }

        const auto convolved = given.convolved();
        const auto slope = ml::gradients(ml::sum(convolved * given.addend), {given.weight}).front();
        for (const auto& [name, last] : {
                 std::pair{"a convolution alone", convolved},
                 std::pair{"no convolution", ml::relu((given.value * given.factor) + given.addend)},
                 std::pair{"the slope of a weight", ml::relu(slope)},
                 std::pair{"an addition before the product", (convolved + given.addend) * given.factor},
                 std::pair{"two products", (convolved * given.factor) * given.factor},
                 std::pair{"two functions", ml::relu(ml::relu(convolved))},
                 std::pair{"another function", ml::tanh(convolved)},
                 std::pair{"a difference", convolved - given.addend},
                 std::pair{"a quotient", convolved / given.factor},
                 std::pair{"a factor for each pixel", convolved * given.addend},
                 std::pair{"a factor for each picture", convolved * ml::full({2, 1, 1, 1}, 1)},
                 std::pair{"a factor for each row", convolved * ml::full({7, 1}, 1)},
                 std::pair{"a factor for each column", convolved * ml::full({24}, 1)},
             }) {
            EXPECT_FALSE(ml::vk::detail::fold(last, everything)) << name;
        }
    }

    TEST_F(ml_folding, factors_and_addends_may_be_views) {
        make_engines();
        if (!ready()) {
            return;
        }

        const auto in_line = [](const ml::array& array) -> ml::array {
            const auto count = *array.shape().elements();
            const auto before = ml::full({3}, no_number, array.dtype());
            const auto longer = ml::concatenate({before, ml::reshape(array, {count})}, 0);
            return ml::reshape(ml::slice(longer, 0, {.begin = 3, .end = 3 + count}), array.shape());
        };
        const auto factors = std::vector<view>{
            {
                .name = "without its batch",
                .made = [](const operands& given) -> ml::array {
                    return ml::reshape(given.factor, {18, 1, 1});
                },
            },
            {
                .name = "one element",
                .made = [](const operands& given) -> ml::array {
                    return ml::slice(given.factor, 1, {.begin = 0, .end = 1}) + 0.7;
                },
            },
            {
                .name = "from an odd element on",
                .made = [&](const operands& given) -> ml::array { return in_line(given.factor); },
            },
            {
                .name = "with gaps",
                .made = [](const operands& given) -> ml::array {
                    return part_of_a_larger_one(given.factor, {1, 0, 3, 2});
                },
            },
        };
        const auto addends = std::vector<view>{
            {
                .name = "the convolution's own input",
                .made = [](const operands& given) -> ml::array { return given.value; },
            },
            {
                .name = "the factor",
                .made = [](const operands& given) -> ml::array { return given.factor; },
            },
            {
                .name = "a number",
                .made = [](const operands& given) -> ml::array {
                    return ml::full({1}, 0.3, given.addend.dtype());
                },
            },
            {
                .name = "one picture for all",
                .made = [](const operands& given) -> ml::array {
                    return ml::slice(given.addend, 0, {.begin = 1, .end = 2});
                },
            },
            {
                .name = "one row for all",
                .made = [](const operands& given) -> ml::array {
                    return ml::slice(given.addend, 2, {.begin = 1, .end = 2});
                },
            },
            {
                .name = "one column for all",
                .made = [](const operands& given) -> ml::array {
                    return ml::slice(given.addend, 3, {.begin = 1, .end = 2});
                },
            },
            {
                .name = "channels last",
                .made = [](const operands& given) -> ml::array {
                    return ml::transpose(ml::reshape(given.addend, {2, 7, 24, 18}), {0, 3, 1, 2});
                },
            },
            {
                .name = "from an odd element on",
                .made = [&](const operands& given) -> ml::array { return in_line(given.addend); },
            },
            {
                .name = "with gaps",
                .made = [](const operands& given) -> ml::array {
                    return part_of_a_larger_one(given.addend, {0, 1, 2, 3});
                },
            },
        };

        const auto& [steps, made] = chains.front();
        for (const auto dtype : {ml::dtype::float16, ml::dtype::float32}) {
            const auto check_with = [&](const view& factor, const view& addend) -> void {
                SCOPED_TRACE(std::format("{}: factor {}, addend {}", dtype, factor.name, addend.name));
                const auto changed = [&](const operands& given) -> ml::array {
                    auto viewed = given;
                    viewed.factor = factor.made(given);
                    viewed.addend = addend.made(given);
                    return made(viewed);
                };
                check(residual, {.dtype = dtype}, changed, in_one_step(steps));
            };
            for (const auto& factor : factors) {
                check_with(factor, addends.front());
            }
            for (const auto& addend : addends) {
                check_with(factors.front(), addend);
            }

            SCOPED_TRACE(std::format("{}: a factor that has its value", dtype));
            const auto given = operands_of(residual, {.dtype = dtype});
            auto spread = given;
            spread.factor = ml::broadcast(given.factor, given.addend.shape());
            ASSERT_TRUE(engine().evaluate({spread.factor}));
            const auto last = made(spread);
            EXPECT_EQ(steps_of(engine(), last), steps);
            expect_as_apart(last, made(operands_of(residual, {.dtype = dtype})));
        }
    }

    TEST_F(ml_folding, what_a_folded_step_reads_is_not_written_over) {
        make_engines();
        if (!ready()) {
            return;
        }

        const auto padded = ml::convolution_options{.padding = {1, 1}};
        const auto large = outline{.value = {1, 16, 256, 256}, .weight = {16, 16, 3, 3}, .options = padded};
        const auto residuals = [&](ml::dtype dtype) -> ml::array {
            const auto given = operands_of(large, {.dtype = dtype});
            auto state = ml::tanh(given.value);
            for (auto i = 0; i < 2; i++) {
                state = ml::leaky_relu((ml::convolve(state, given.weight, given.bias, padded) * 0.5) + state,
                                       0.2);
            }

            return state;
        };
        const auto beside_the_addend = [&](ml::dtype dtype) -> std::vector<ml::array> {
            const auto addend = ml::absolute(ml::full({1, 16, 256, 256}, -1, dtype));
            const auto source = ml::absolute(ml::full({1, 4, 256, 256}, -2, dtype));
            const auto small = ml::absolute(ml::full({1, 1, 1, 256}, -3, dtype)) + 1;
            const auto folded =
                ml::convolve(source, ml::full({16, 4, 3, 3}, 0.25, dtype), {}, padded) + addend;
            const auto takes_its_place = ml::broadcast(small, addend.shape()) * 2;

            return {folded, ml::max(takes_its_place)};
        };
        for (const auto dtype : {ml::dtype::float16, ml::dtype::float32}) {
            SCOPED_TRACE(ml::to_string(dtype));
            const auto last = residuals(dtype);
            EXPECT_EQ(std::ranges::count(steps_of(engine(), last), "convolve multiply add leaky_relu"), 2);
            expect_as_apart(last, residuals(dtype));

            for (auto round = 0; round < 4; round++) {
                const auto together = beside_the_addend(dtype);
                ASSERT_TRUE(engine().evaluate(together));
                const auto apart = beside_the_addend(dtype);
                expect_as_apart(together.front(), apart.front());
                expect_as_apart(together.back(), apart.back());
            }
        }
    }

    TEST_F(ml_folding, explain_names_what_was_taken_up) {
        make_engines();
        if (!ready()) {
            return;
        }

        const auto& [names_apart, made] = chains.front();
        const auto given = operands_of(residual, {.dtype = ml::dtype::float16});
        const auto path = engine().path(given.convolved());
        const auto here = std::source_location::current();
        const auto last = ml::leaky_relu((given.convolved() * given.factor) + given.addend, 0.2, here);

        const auto steps = engine().explain({last});
        ASSERT_TRUE(steps) << steps.error();
        ASSERT_EQ(steps->size(), 1U);
        const auto& step = steps->front();
        EXPECT_EQ(step.operation, "convolve");
        EXPECT_EQ(step.fused, (std::vector<std::string_view>{"multiply", "add", "leaky_relu"}));
        EXPECT_EQ(step.dtype, last.dtype());
        EXPECT_EQ(step.shape, last.shape());
        EXPECT_EQ(step.path, path);
        EXPECT_EQ(step.location.line(), here.line());
        EXPECT_TRUE(step.held);

        const auto named = given.convolved() * given.factor;
        const auto total = ml::sum(named + given.addend);
        const auto built_before = engine().explain({total});
        const auto built_inside = engine().explain({ml::sum(named + given.addend)});
        ASSERT_TRUE(built_before) << built_before.error();
        ASSERT_TRUE(built_inside) << built_inside.error();
        EXPECT_EQ(built_before->front().fused, (std::vector<std::string_view>{"multiply"}));
        const auto held = std::views::transform(&ml::engine_step::held) | std::ranges::to<std::vector>();
        EXPECT_EQ(*built_before | held, (std::vector{true, false, true}));
        EXPECT_EQ(*built_inside | held, (std::vector{true, true, true}));

        ASSERT_TRUE(engine().evaluate({last}));
        EXPECT_EQ(engine().path(last), path);
        EXPECT_TRUE(engine().explain({last})->empty());
        EXPECT_EQ(steps_of(apart(), made(operands_of(residual, {.dtype = ml::dtype::float16}))), names_apart);

        const auto whole = [] -> ml::array {
            const auto value = ml::full({1, 2, 5, 9}, 3, ml::dtype::int8);
            return (ml::convolve(value, ml::full({4, 2, 3, 3}, -2, ml::dtype::int8), {}) * 2) + 1;
        };
        EXPECT_EQ(steps_of(engine(), whole()), (names{"convolve", "multiply", "add"}));
        EXPECT_EQ(values_of<std::int32_t>(whole()), std::vector<std::int32_t>(4uz * 3 * 7, (-108 * 2) + 1));

        const auto expect_apart = [&](const number_format& format) -> void {
            SCOPED_TRACE(std::format("{} in {}", format.dtype, *format.multiply_in));
            const auto scaled = made(operands_of(residual, format));
            EXPECT_EQ(steps_of(engine(), scaled), names_apart);
            expect_as_apart(scaled, made(operands_of(residual, format)));
        };
        expect_apart({.dtype = ml::dtype::float16, .multiply_in = ml::dtype::int8});
        if (device().has(feature::shader_float64)) {
            expect_apart({.dtype = ml::dtype::float64, .multiply_in = ml::dtype::float16});
        }
        make_engines({feature::cooperative_matrix_khr});
        expect_apart({.dtype = ml::dtype::float32, .multiply_in = ml::dtype::int8});
    }
} // namespace
