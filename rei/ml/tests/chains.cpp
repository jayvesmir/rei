#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <limits>
#include <optional>
#include <ranges>
#include <source_location>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "magic_enum/magic_enum.hpp"
#include "gtest/gtest.h"

#include "rei/ml/array.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/support.hpp"
#include "rei/ml/vk/detail/chain.hpp"
#include "rei/ml/vk/detail/memory.hpp"
#include "rei/ml/vk/engine.hpp"

namespace ml = rei::ml;

namespace {
    namespace detail = ml::vk::detail;
    namespace nodes = ml::detail::nodes;
    using ml::detail::operation;

    using names = std::vector<std::string>;

    struct step {
        std::string name;
        std::function<auto(const ml::array& value, const ml::array& other)->ml::array> made;
    };

    struct in_place_case {
        std::string_view name;
        std::function<auto(const ml::array& value)->ml::array> made;
        bool in_place;
    };

    struct ending {
        std::string_view name;
        names steps;
        std::function<auto()->ml::array> made;
    };

    constexpr auto edges = std::array{
        0.0F,
        -0.0F,
        1.0F,
        -1.0F,
        0.5F,
        -3.7F,
        0.1F,
        -0.24F,
        1e-40F,
        -1e-39F,
        88.5F,
        -90.0F,
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
    };

    auto computed(const ml::detail::node& node, const std::vector<ml::array>& inputs) -> ml::array {
        const auto dtype =
            std::holds_alternative<nodes::comparison>(node) ? ml::dtype::boolean : inputs.back().dtype();

        return operation::make(node, inputs, dtype, inputs.back().shape(), std::source_location::current());
    }

    auto every_step() -> std::vector<step> {
        auto steps = std::vector<step>{};
        for (const auto function : magic_enum::enum_values<nodes::function>()) {
            if (function == nodes::function::leaky_relu) {
                continue;
            }
            steps.push_back({
                .name = std::format("{}(x)", ml::detail::name_of(nodes::unary{.function = function})),
                .made = [=](const ml::array& value, const ml::array&) -> ml::array {
                    return computed(nodes::unary{.function = function}, {value});
                },
            });
        }
        for (const auto node : magic_enum::enum_values<nodes::binary>()) {
            const auto name = ml::detail::name_of(node);
            steps.push_back({
                .name = std::format("{}(x, y)", name),
                .made = [=](const ml::array& value, const ml::array& other) -> ml::array {
                    return computed(node, {value, other});
                },
            });
            steps.push_back({
                .name = std::format("{}(y, x)", name),
                .made = [=](const ml::array& value, const ml::array& other) -> ml::array {
                    return computed(node, {other, value});
                },
            });
            steps.push_back({
                .name = std::format("{}(x, x)", name),
                .made = [=](const ml::array& value, const ml::array&) -> ml::array {
                    return computed(node, {value, value});
                },
            });
        }
        for (const auto node : magic_enum::enum_values<nodes::comparison>()) {
            steps.push_back({
                .name = std::format("select({}(x, y), x, y)", ml::detail::name_of(node)),
                .made = [=](const ml::array& value, const ml::array& other) -> ml::array {
                    return ml::select(computed(node, {value, other}), value, other);
                },
            });
        }

        return steps;
    }

    auto drawn(const ml::shape& shape, ml::dtype dtype = ml::dtype::float32) -> ml::array {
        auto wide = *ml::tensor::make(ml::dtype::float64, shape);
        const auto values = *wide.values<double>();
        for (auto i = 0uz; i < values.size(); i++) {
            values[i] = (static_cast<double>(i * 7919 % 1009) / 400) - 1.2;
        }

        return ml::array{*ml::convert(wide.view(), dtype)};
    }

    class ml_chains : public ml::tests::engines_apart {};

    TEST_F(ml_chains, a_chain_has_the_bits_of_its_separate_steps) {
        make_engines();
        if (!ready()) {
            return;
        }

        const auto steps = every_step();
        auto pairs = std::vector<std::pair<step, step>>{};
        for (const auto name : std::to_array<std::string_view>({
                 "add(x, y)",
                 "multiply(x, y)",
                 "exp(x)",
                 "maximum(x, x)",
                 "select(less(x, y), x, y)",
             })) {
            const auto partner = std::ranges::find(steps, name, &step::name);
            ASSERT_NE(partner, steps.end()) << name;
            for (const auto& step : steps) {
                pairs.emplace_back(step, *partner);
                pairs.emplace_back(*partner, step);
            }
        }

        auto lefts = std::vector<float>{};
        auto rights = std::vector<float>{};
        for (const auto left : edges) {
            for (const auto right : edges) {
                lefts.push_back(left);
                rights.push_back(right);
            }
        }
        const auto every_pair = [&] -> std::vector<ml::array> {
            const auto value = numbers<float>(ml::dtype::float32, {lefts.size()}, lefts);
            const auto other = numbers<float>(ml::dtype::float32, {rights.size()}, rights);

            return pairs | std::views::transform([&](const std::pair<step, step>& pair) -> ml::array {
                       return pair.second.made(pair.first.made(value, other), other);
                   }) |
                   std::ranges::to<std::vector>();
        };
        const auto joined = every_pair();
        const auto separate = every_pair();
        for (const auto& [pair, chain] : std::views::zip(pairs, joined)) {
            EXPECT_EQ(steps_of(engine(), chain).size(), 1U) << pair.first.name << ", " << pair.second.name;
        }
        ASSERT_TRUE(engine().evaluate(joined));
        ASSERT_TRUE(apart().evaluate(separate));
        for (const auto& [pair, chain, steps_apart] : std::views::zip(pairs, joined, separate)) {
            SCOPED_TRACE(std::format("{} of the result of {}", pair.second.name, pair.first.name));
            expect_as_apart(chain, steps_apart);
        }

        const auto longest = [] -> ml::array {
            const auto others = std::array{
                drawn({3, 4, 5, 6}),
                drawn({4, 1, 1}),
                drawn({3, 1, 5, 1}),
                drawn({6}),
                part_of_a_larger_one(drawn({3, 4, 5, 6}), {1, 0, 3, 2}),
                drawn({3, 1, 1, 6}),
                drawn({1}),
            };
            auto last = drawn({3, 4, 5, 6});
            for (const auto& other : others) {
                last = ml::tanh(last * other);
            }

            return (last + others[0]) - others[4];
        };
        const auto last = longest();
        EXPECT_EQ(std::ranges::count(steps_of(engine(), last).back(), ' '), 15);
        expect_as_apart(last, longest());
    }

    TEST_F(ml_chains, a_chain_may_write_over_what_it_reads) {
        make_engines({}, {.overwrite_freed = true});
        if (!ready()) {
            return;
        }

        const auto cases = std::vector<in_place_case>{
            {
                .name = "two steps read it",
                .made = [](const ml::array& value) -> ml::array { return (value * 2) + (value - 3); },
                .in_place = true,
            },
            {
                .name = "one step reads it twice",
                .made = [](const ml::array& value) -> ml::array { return (value - value) + 1; },
                .in_place = true,
            },
            {
                .name = "a comparison and what it chooses from",
                .made = [](const ml::array& value) -> ml::array {
                    return ml::select(value < 0.3, value * 2, value) / 3;
                },
                .in_place = true,
            },
            {
                .name = "beside an input that is spread out",
                .made = [](const ml::array& value) -> ml::array { return (value * drawn({64, 1})) + 1; },
                .in_place = true,
            },
            {
                .name = "also spread out",
                .made = [](const ml::array& value) -> ml::array {
                    return (value * 2) + ml::slice(value, 0, {.begin = 0, .end = 1});
                },
                .in_place = false,
            },
            {
                .name = "also turned",
                .made = [](const ml::array& value) -> ml::array {
                    return ml::tanh(value * 2) - ml::transpose(value, {1, 0});
                },
                .in_place = false,
            },
            {
                .name = "read again later",
                .made = [](const ml::array& value) -> ml::array {
                    const auto rows = ml::max((value * 2) + 1, {1});
                    return rows + ml::max(value * value, {0});
                },
                .in_place = false,
            },
        };
        constexpr auto limits = detail::buffer_limits{.bound = 1U << 24U, .allocated = 1U << 24U};
        for (const auto& [name, made, in_place] : cases) {
            SCOPED_TRACE(name);
            const auto result = made(drawn({64, 64}));
            auto plan = detail::plan_of({&result, 1});
            detail::join_chains(plan);
            const auto chain = std::ranges::find_if(
                plan.steps, [](const detail::step& step) -> bool { return step.chain.has_value(); });
            ASSERT_NE(chain, plan.steps.end());
            const auto memory = detail::plan_memory(plan, limits);
            ASSERT_TRUE(memory) << memory.error();
            const auto& place = memory->places[static_cast<std::size_t>(chain - plan.steps.begin())];
            EXPECT_EQ(place->region == memory->places.front()->region, in_place);

            expect_as_apart(result, made(drawn({64, 64})));
        }
    }

    TEST_F(ml_chains, what_ends_a_chain) {
        make_engines();
        if (!ready()) {
            return;
        }

        const auto many = [](std::size_t count) -> std::string {
            return std::vector<std::string>(count, "add") | std::views::join_with(' ') |
                   std::ranges::to<std::string>();
        };
        const auto endings = std::vector<ending>{
            {
                .name = "nothing",
                .steps = {"multiply add tanh"},
                .made = [] -> ml::array { return ml::tanh((drawn({4, 5}) * 2) + 1); },
            },
            {
                .name = "a reader outside",
                .steps = {"multiply", "max", "add tanh add"},
                .made = [] -> ml::array {
                    const auto product = drawn({4, 5}) * 2;
                    const auto largest = ml::max(product);
                    return ml::tanh(product + 1) + largest;
                },
            },
            {
                .name = "another shape",
                .steps = {"multiply add", "add multiply"},
                .made = [] -> ml::array { return (((drawn({4, 1}) * 2) + 1) + drawn({4, 5})) * 3; },
            },
            {
                .name = "another type",
                .steps = {"multiply", "add"},
                .made = [] -> ml::array { return (drawn({4, 5}, ml::dtype::float16) * 2) + 1; },
            },
            {
                .name = "a function with a number of its own",
                .steps = {"multiply", "leaky_relu", "add"},
                .made = [] -> ml::array { return ml::leaky_relu(drawn({4, 5}) * 2, 0.1) + 1; },
            },
            {
                .name = "a comparison that nothing chooses by",
                .steps = {"multiply add", "less", "convert"},
                .made = [] -> ml::array {
                    return ml::convert(((drawn({4, 5}) * 2) + 1) < 0.5, ml::dtype::float32);
                },
            },
            {
                .name = "a comparison that two choose by",
                .steps = {"less", "select", "select", "add multiply"},
                .made = [] -> ml::array {
                    const auto value = drawn({4, 5});
                    const auto is_small = value < 0.5;
                    return (ml::select(is_small, value, 2) + ml::select(is_small, 3, value)) * 4;
                },
            },
            {
                .name = "a comparison of whole numbers",
                .steps = {"less", "select", "add multiply"},
                .made = [] -> ml::array {
                    const auto whole = std::views::iota(-10, 10) | std::ranges::to<std::vector>();
                    const auto is_small = numbers<std::int32_t>(ml::dtype::int32, {4, 5}, whole) < 1;
                    return (ml::select(is_small, drawn({4, 5}), 2) + 1) * 3;
                },
            },
            {
                .name = "a condition that is turned",
                .steps = {"less", "select", "add multiply"},
                .made = [] -> ml::array {
                    const auto is_small = ml::transpose(drawn({5, 4}) < 0.5, {1, 0});
                    return (ml::select(is_small, drawn({4, 5}), 2) + 1) * 3;
                },
            },
            {
                .name = "a step that is folded",
                .steps = {"multiply add", "convolve add relu", "multiply add"},
                .made = [] -> ml::array {
                    const auto value = (drawn({1, 2, 4, 5}) * 2) + 1;
                    const auto convolved = ml::convolve(value, drawn({3, 2, 1, 1}), std::nullopt);
                    return (ml::relu(convolved + drawn({1, 3, 4, 5})) * 3) + 1;
                },
            },
            {
                .name = "the seventeenth step",
                .steps = {"add", many(16)},
                .made = [] -> ml::array {
                    const auto value = drawn({4, 5});
                    return std::ranges::fold_left(std::vector(17, value), value, std::plus{});
                },
            },
            {
                .name = "the ninth input",
                .steps = {"add", many(7)},
                .made = [] -> ml::array {
                    const auto terms = drawn({9, 4, 5});
                    return std::ranges::fold_left(
                        std::views::iota(1U, 9U), ml::slice(terms, 0, {.begin = 0, .end = 1}),
                        [&](const ml::array& sum, std::uint64_t index) -> ml::array {
                            return sum + ml::slice(terms, 0, {.begin = index, .end = index + 1});
                        });
                },
            },
            {
                .name = "no fourth axis",
                .steps = {"multiply add"},
                .made = [] -> ml::array {
                    return (drawn({2, 1, 3, 2, 1, 5}) * drawn({2, 1, 1, 2, 1, 1})) + drawn({5});
                },
            },
            {
                .name = "the fifth axis",
                .steps = {"multiply", "add"},
                .made = [] -> ml::array {
                    return (drawn({2, 3, 2, 3, 5}) * drawn({2, 1, 2, 1, 5})) + drawn({5});
                },
            },
        };
        for (const auto& [name, steps, made] : endings) {
            SCOPED_TRACE(name);
            const auto last = made();
            EXPECT_EQ(steps_of(engine(), last), steps);
            expect_as_apart(last, made());
        }

        const auto here = std::source_location::current();
        const auto middle = (drawn({4, 5}) * 2) + 1;
        const auto last = ml::tanh(middle * 3, ml::precision::full, here);
        const auto found = engine().explain({last});
        ASSERT_TRUE(found) << found.error();
        ASSERT_EQ(found->size(), 2U);
        const auto& step = found->back();
        EXPECT_EQ(step.operation, "multiply");
        EXPECT_EQ(step.fused, std::vector<std::string_view>{"tanh"});
        EXPECT_EQ(step.dtype, last.dtype());
        EXPECT_EQ(step.shape, last.shape());
        EXPECT_EQ(step.path, engine().path(last));
        EXPECT_EQ(step.location.line(), here.line());
        EXPECT_TRUE(found->front().held && step.held);

        const auto largest = [] -> ml::array { return ml::max(ml::tanh(drawn({4, 5}) * 2)); }();
        EXPECT_FALSE(engine().explain({largest})->front().held);

        const auto middle_apart = (drawn({4, 5}) * 2) + 1;
        expect_as_apart(last, ml::tanh(middle_apart * 3));
        EXPECT_TRUE(middle.evaluated());
        expect_as_apart(middle, middle_apart);
    }
} // namespace
