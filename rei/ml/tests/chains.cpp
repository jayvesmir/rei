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
#include "rei/ml/backend/chains.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/places.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;

namespace {
    namespace backend = ml::backend;
    namespace nodes = ml::detail::nodes;
    using ml::detail::operation;

    using names = std::vector<std::string>;

    struct pairs {
        std::vector<float> first{};
        std::vector<float> second{};
    };

    struct step {
        std::string name;
        std::function<auto(const ml::array& value, const ml::array& other)->ml::array> made;
    };

    struct in_place_case {
        std::string_view name;
        std::function<auto(const ml::array& value)->ml::array> made;
        bool in_place;
    };

    struct fold {
        std::string_view name;
        ml::axes axes;
        std::function<auto()->ml::array> made;
    };

    struct ending {
        std::string_view name;
        names steps;
        std::function<auto()->ml::array> made;
    };

    constexpr auto infinity = std::numeric_limits<float>::infinity();
    constexpr auto no_number = std::numeric_limits<float>::quiet_NaN();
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
        infinity,
        no_number,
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

    auto pairs_of_edges() -> pairs {
        auto made = pairs{};
        for (const auto first : edges) {
            for (const auto second : edges) {
                made.first.push_back(first);
                made.second.push_back(second);
            }
        }

        return made;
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

        const auto [first, second] = pairs_of_edges();
        const auto every_pair = [&] -> std::vector<ml::array> {
            const auto value = numbers<float>(ml::dtype::float32, {first.size()}, first);
            const auto other = numbers<float>(ml::dtype::float32, {second.size()}, second);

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

    TEST_F(ml_chains, a_reduction_has_the_bits_of_its_separate_steps) {
        make_engines();
        if (!ready()) {
            return;
        }

        const auto steps = every_step();
        const auto [first, second] = pairs_of_edges();
        const auto one_a_fold = [&] -> std::vector<ml::array> {
            const auto twice = ml::shape{2, first.size()};
            const auto value =
                ml::broadcast(numbers<float>(ml::dtype::float32, {first.size()}, first), twice);
            const auto other =
                ml::broadcast(numbers<float>(ml::dtype::float32, {second.size()}, second), twice);
            const auto counts = ml::broadcast(numbers<float>(ml::dtype::float32, {2, 1}, {1, 0}), twice);

            auto folded = std::vector<ml::array>{};
            for (const auto& step : steps) {
                folded.push_back(ml::sum(ml::select(counts > 0, step.made(value, other), -0.0), {0}));
                folded.push_back(ml::max(ml::select(counts > 0, step.made(value, other), -infinity), {0}));
            }

            return folded;
        };
        const auto joined = one_a_fold();
        const auto separate = one_a_fold();
        for (auto i = 0uz; i < joined.size(); i++) {
            EXPECT_EQ(steps_of(engine(), joined[i]).size(), 1U) << steps[i / 2].name;
        }
        ASSERT_TRUE(engine().evaluate(joined));
        ASSERT_TRUE(apart().evaluate(separate));
        for (auto i = 0uz; i < joined.size(); i++) {
            SCOPED_TRACE(std::format("the {} of {}", i % 2 == 0 ? "sum" : "largest", steps[i / 2].name));
            expect_as_apart(joined[i], separate[i]);
        }

        const auto folds = std::vector<fold>{
            {
                .name = "the last axis, in two passes",
                .axes = {1},
                .made = [] -> ml::array { return drawn({3, 300}) * (drawn({3, 300}) + 0.7); },
            },
            {
                .name = "the first axis",
                .axes = {0},
                .made = [] -> ml::array { return drawn({140, 6}) * (drawn({140, 6}) + 0.7); },
            },
            {
                .name = "an axis in the middle",
                .axes = {1},
                .made = [] -> ml::array { return drawn({4, 150, 3}) * (drawn({4, 150, 3}) + 0.7); },
            },
            {
                .name = "two axes that lie apart",
                .axes = {0, 2},
                .made = [] -> ml::array { return drawn({5, 3, 7}) * (drawn({5, 3, 7}) + 0.7); },
            },
            {
                .name = "all axes",
                .axes = {0, 1, 2},
                .made = [] -> ml::array { return drawn({4, 5, 6}) * (drawn({4, 5, 6}) + 0.7); },
            },
            {
                .name = "an input spread over all that is folded",
                .axes = {1, 2},
                .made = [] -> ml::array { return drawn({4, 5, 6}) * drawn({4, 1, 1}); },
            },
            {
                .name = "an input spread over a part of it",
                .axes = {1, 2},
                .made = [] -> ml::array { return drawn({4, 5, 6}) * drawn({5, 1}); },
            },
            {
                .name = "an input that is turned",
                .axes = {1, 2},
                .made = [] -> ml::array {
                    return drawn({4, 5, 6}) * ml::transpose(drawn({6, 5, 4}), {2, 1, 0});
                },
            },
            {
                .name = "no numbers, and nothing but minus infinity",
                .axes = {1},
                .made = [] -> ml::array {
                    const auto values = std::vector{
                        no_number, no_number, no_number, no_number, 1.0F,      -infinity,
                        no_number, 2.0F,      -infinity, -infinity, -infinity, -infinity,
                    };
                    return numbers<float>(ml::dtype::float32, {3, 4}, values) * drawn({3, 1});
                },
            },
        };
        for (const auto& [name, axes, made] : folds) {
            SCOPED_TRACE(name);
            const auto sum = ml::sum(made(), axes);
            EXPECT_EQ(steps_of(engine(), sum).size(), 1U);
            expect_as_apart(sum, ml::sum(made(), axes));
            expect_as_apart(ml::max(made(), axes), ml::max(made(), axes));
        }

        make_engines();
        const auto given = drawn({1024, 256});
        const auto largest = ml::max((given * 2) + 1);
        ASSERT_TRUE(engine().evaluate({largest}));
        EXPECT_LT(engine().memory().peak, std::uint64_t{3} << 19U);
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
                .name = "a choice, and nothing else is read",
                .made = [](const ml::array& value) -> ml::array {
                    return ml::select(value < value * value, value, value + value);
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
                .name = "folded in half",
                .made = [](const ml::array& value) -> ml::array {
                    return ml::sum(ml::reshape(value, {2, 2048}) * 2, {0});
                },
                .in_place = false,
            },
            {
                .name = "read again later",
                .made = [](const ml::array& value) -> ml::array {
                    const auto rows = ml::max((value * 2) + 1, {1}, ml::reduced_axes::keep);
                    return rows + ml::max(value * value, {0});
                },
                .in_place = false,
            },
        };
        constexpr auto limits = backend::limits{.bound = 1U << 24U, .allocated = 1U << 24U};
        constexpr auto of_a_chain = backend::chain_limits{.axes = 4, .inputs = 8, .steps = 16};
        for (const auto& [name, made, in_place] : cases) {
            SCOPED_TRACE(name);
            const auto result = made(drawn({64, 64}));
            auto plan = backend::plan_of({&result, 1});
            backend::join_chains(plan, of_a_chain);
            const auto chain = std::ranges::find_if(
                plan.steps, [](const backend::step& step) -> bool { return step.chain.has_value(); });
            ASSERT_NE(chain, plan.steps.end());
            const auto memory = backend::plan_memory(plan, limits);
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
                .name = "nothing, up to a sum",
                .steps = {"multiply add sum"},
                .made = [] -> ml::array { return ml::sum((drawn({4, 5}) * 2) + 1, {0}); },
            },
            {
                .name = "a sum",
                .steps = {"multiply sum", "add multiply"},
                .made = [] -> ml::array { return (ml::sum(drawn({4, 5}) * 2, {1}) + 1) * 3; },
            },
            {
                .name = "a sum and another reader",
                .steps = {"multiply", "sum", "max", "add"},
                .made = [] -> ml::array {
                    const auto product = drawn({4, 5}) * 2;
                    const auto sum = ml::sum(product);
                    return sum + ml::max(product);
                },
            },
            {
                .name = "a sum over what is turned",
                .steps = {"multiply", "sum"},
                .made = [] -> ml::array { return ml::sum(ml::transpose(drawn({4, 5}) * 2, {1, 0}), {0}); },
            },
            {
                .name = "a sum in another type",
                .steps = {"multiply", "sum"},
                .made = [] -> ml::array { return ml::sum(drawn({4, 5}, ml::dtype::float16) * 2, {0}); },
            },
            {
                .name = "a sum over a fifth axis",
                .steps = {"multiply", "sum"},
                .made = [] -> ml::array { return ml::sum(drawn({2, 3, 2, 3, 5}) * 2, {1}); },
            },
            {
                .name = "a step that is folded",
                .steps = joins_tails ? names{"multiply add", "convolve add relu", "multiply add"}
                                     : names{"multiply add", "convolve", "add relu multiply add"},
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
        if (computes(ml::dtype::float64)) {
            const auto made = [] -> ml::array { return ml::sum(drawn({4, 5}, ml::dtype::float64) * 2, {0}); };
            const auto last = made();
            EXPECT_EQ(steps_of(engine(), last), (names{"multiply", "sum"}));
            expect_as_apart(last, made());
        }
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

        const auto turned = [] -> ml::array {
            return ml::transpose(ml::tanh(drawn({4, 5}) * 2), {1, 0}) + 1;
        }();
        EXPECT_FALSE(engine().explain({turned})->front().held);

        const auto total = ml::sum(middle);
        const auto behind_what_is_held = engine().explain({total});
        ASSERT_TRUE(behind_what_is_held) << behind_what_is_held.error();
        EXPECT_EQ(behind_what_is_held->back().operation, "sum");
        EXPECT_TRUE(behind_what_is_held->front().held);

        const auto middle_apart = (drawn({4, 5}) * 2) + 1;
        expect_as_apart(last, ml::tanh(middle_apart * 3));
        EXPECT_TRUE(middle.evaluated());
        expect_as_apart(middle, middle_apart);
    }
} // namespace
