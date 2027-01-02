#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <random>
#include <ranges>
#include <set>
#include <string_view>
#include <variant>
#include <vector>

#include "magic_enum/magic_enum.hpp"
#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/norm.hpp"
#include "rei/ml/pool.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;

namespace {
    using ml::detail::operation;
    namespace nodes = ml::detail::nodes;

    using graph = std::function<auto(const ml::array&)->ml::array>;

    constexpr auto nudge = 0x1p-8F;

    struct rule {
        std::string_view name;
        ml::shape shape{3, 5};
        float lowest{-0.9375F};
        bool has_second_order{true};
        bool scatters{false};
        graph output;
    };

    struct network {
        ml::array inputs;
        ml::array targets;
        ml::array first;
        ml::array bias;
        ml::array second;
    };

    auto scattered(const ml::shape& shape, float lowest, std::uint64_t stride) -> std::vector<float> {
        const auto count = *shape.elements();

        return std::views::iota(std::uint64_t{0}, count) |
               std::views::transform([&](std::uint64_t index) -> float {
                   return lowest + (static_cast<float>(index * stride % count) / 8.0F);
               }) |
               std::ranges::to<std::vector>();
    }

    class ml_training : public ml::tests::engines {
      private:
        static auto _weighted(const ml::array& output) -> ml::array {
            return ml::sum(output * constant(output.shape(), -0.6875F));
        }

      protected:
        static auto constant(const ml::shape& shape, float lowest) -> ml::array {
            return floats(shape, scattered(shape, lowest, 11));
        }

        static auto rules() -> std::vector<rule> {
            using operand = const ml::array&;

            const auto squared = [](operand value) -> ml::array { return value * value; };
            const auto other = constant({3, 5}, -1.0F);
            const auto positive = constant({3, 5}, 0.875F);
            const auto matrix = constant({5, 4}, -1.0F);
            const auto weight = constant({4, 1, 2, 2}, -1.0F);
            const auto uneven = ml::convolution_options{
                .stride = {2, 1},
                .padding = {1, 1},
                .dilation = {1, 2},
                .groups = 2,
            };
            const auto picture = constant({2, 2, 4, 3}, -3.0F) * 0.25F;
            const auto features = constant({2, 4, 3, 2}, -3.0F) * 0.25F;
            const auto positions = constant({2, 2, 2, 3}, -0.9375F);
            const auto stack = constant({2, 3, 4}, -1.5F);
            const auto places = ml::array::make({2, 3}, {0, 3, 1, 1, 3, 3}, ml::dtype::int32);

            return {
                {
                    .name = "exp",
                    .output = [](operand input) -> ml::array { return ml::exp(input); },
                },
                {
                    .name = "log",
                    .lowest = 0.8125F,
                    .output = [](operand input) -> ml::array { return ml::log(input); },
                },
                {
                    .name = "sqrt",
                    .lowest = 0.8125F,
                    .output = [](operand input) -> ml::array { return ml::sqrt(input); },
                },
                {
                    .name = "reciprocal",
                    .lowest = 0.8125F,
                    .output = [](operand input) -> ml::array { return ml::reciprocal(input); },
                },
                {
                    .name = "tanh",
                    .output = [](operand input) -> ml::array { return ml::tanh(input); },
                },
                {
                    .name = "sigmoid",
                    .output = [](operand input) -> ml::array { return ml::sigmoid(input); },
                },
                {
                    .name = "sin",
                    .output = [](operand input) -> ml::array { return ml::sin(input); },
                },
                {
                    .name = "cos",
                    .output = [](operand input) -> ml::array { return ml::cos(input); },
                },
                {
                    .name = "silu",
                    .output = [](operand input) -> ml::array { return ml::silu(input); },
                },
                {
                    .name = "erf",
                    .output = [](operand input) -> ml::array { return ml::erf(input); },
                },
                {
                    .name = "floor",
                    .output = [=](operand input) -> ml::array { return ml::floor(input) * squared(input); },
                },
                {
                    .name = "round",
                    .output = [=](operand input) -> ml::array { return ml::round(input) * squared(input); },
                },
                {
                    .name = "relu",
                    .output = [=](operand input) -> ml::array { return squared(ml::relu(input)); },
                },
                {
                    .name = "leaky_relu",
                    .output = [=](operand input) -> ml::array {
                        return squared(ml::leaky_relu(input, 0.25));
                    },
                },
                {
                    .name = "absolute",
                    .output = [](operand input) -> ml::array { return ml::absolute(input) * input; },
                },
                {
                    .name = "add",
                    .output = [=](operand input) -> ml::array { return (input + other) * (other + input); },
                },
                {
                    .name = "subtract",
                    .output = [=](operand input) -> ml::array { return (input - other) * (other - input); },
                },
                {
                    .name = "multiply",
                    .output = [=](operand input) -> ml::array { return input * (other * input); },
                },
                {
                    .name = "divide the input",
                    .output = [=](operand input) -> ml::array { return squared(input / positive); },
                },
                {
                    .name = "divide by the input",
                    .lowest = 0.8125F,
                    .output = [=](operand input) -> ml::array { return positive / input; },
                },
                {
                    .name = "maximum",
                    .output = [=](operand input) -> ml::array {
                        return ml::maximum(input, other) * ml::maximum(other, input);
                    },
                },
                {
                    .name = "minimum",
                    .output = [=](operand input) -> ml::array {
                        return ml::minimum(input, other) * ml::minimum(other, input);
                    },
                },
                {
                    .name = "power of the input",
                    .lowest = 0.8125F,
                    .output = [=](operand input) -> ml::array { return ml::power(input, other); },
                },
                {
                    .name = "power by the input",
                    .output = [=](operand input) -> ml::array { return ml::power(positive, input); },
                },
                {
                    .name = "select",
                    .output = [=](operand input) -> ml::array {
                        return ml::select(input > other, input * input, input * other);
                    },
                },
                {
                    .name = "convert",
                    .shape = {2},
                    .lowest = -0.0625F,
                    .output = [=](operand input) -> ml::array {
                        return ml::convert(squared(ml::convert(input, ml::dtype::float16)),
                                           ml::dtype::float32);
                    },
                },
                {
                    .name = "sum over every axis",
                    .output = [=](operand input) -> ml::array { return squared(ml::sum(input)); },
                },
                {
                    .name = "sum over the outer axes",
                    .shape = {2, 3, 4},
                    .output = [=](operand input) -> ml::array { return squared(ml::sum(input, {0, 2})); },
                },
                {
                    .name = "sum over the outer axes, kept",
                    .shape = {2, 3, 4},
                    .output = [=](operand input) -> ml::array {
                        return squared(ml::sum(input, {0, 2}, ml::reduced_axes::keep)) * input;
                    },
                },
                {
                    .name = "max over every axis",
                    .output = [=](operand input) -> ml::array { return squared(ml::max(input)); },
                },
                {
                    .name = "max over the outer axes",
                    .shape = {2, 3, 4},
                    .output = [=](operand input) -> ml::array { return squared(ml::max(input, {0, 2})); },
                },
                {
                    .name = "max over the outer axes, kept",
                    .shape = {2, 3, 4},
                    .output = [=](operand input) -> ml::array {
                        return squared(ml::max(input, {0, 2}, ml::reduced_axes::keep)) * input;
                    },
                },
                {
                    .name = "min over the outer axes",
                    .shape = {2, 3, 4},
                    .output = [=](operand input) -> ml::array { return squared(ml::min(input, {0, 2})); },
                },
                {
                    .name = "sort",
                    .output = [=](operand input) -> ml::array { return squared(ml::sort(input, 1)) * other; },
                },
                {
                    .name = "matmul from the left",
                    .output = [=](operand input) -> ml::array { return squared(ml::matmul(input, matrix)); },
                },
                {
                    .name = "matmul from the right",
                    .shape = {5, 4},
                    .output = [=](operand input) -> ml::array { return squared(ml::matmul(other, input)); },
                },
                {
                    .name = "matmul of a stack and a matrix",
                    .shape = {4, 2},
                    .output = [=](operand input) -> ml::array { return squared(ml::matmul(stack, input)); },
                },
                {
                    .name = "matmul of two stacks from the left",
                    .shape = {3, 1, 2, 3},
                    .output = [=](operand input) -> ml::array { return squared(ml::matmul(input, stack)); },
                },
                {
                    .name = "matmul of a matrix and a stack from the left",
                    .shape = {2, 3},
                    .output = [=](operand input) -> ml::array { return squared(ml::matmul(input, stack)); },
                },
                {
                    .name = "matmul of two stacks from the right",
                    .shape = {2, 4, 2},
                    .output = [=](operand input) -> ml::array { return squared(ml::matmul(stack, input)); },
                },
                {
                    .name = "broadcast of one number",
                    .shape = {},
                    .output = [=](operand input) -> ml::array {
                        return squared(ml::broadcast(input, {2, 3}));
                    },
                },
                {
                    .name = "broadcast along a new and an inner axis",
                    .shape = {3, 1},
                    .output = [=](operand input) -> ml::array {
                        return squared(ml::broadcast(input, {2, 3, 4}));
                    },
                },
                {
                    .name = "reshape",
                    .output = [=](operand input) -> ml::array { return squared(ml::reshape(input, {5, 3})); },
                },
                {
                    .name = "transpose",
                    .shape = {2, 3, 4},
                    .output = [=](operand input) -> ml::array {
                        return squared(ml::transpose(input, {2, 0, 1}));
                    },
                },
                {
                    .name = "slices that overlap",
                    .output = [=](operand input) -> ml::array {
                        return ml::slice(input, 1, {.begin = 0, .end = 3}) *
                               ml::slice(input, 1, {.begin = 0, .end = 3}) *
                               ml::slice(input, 1, {.begin = 2, .end = 5});
                    },
                },
                {
                    .name = "concatenate",
                    .output = [=](operand input) -> ml::array {
                        const auto column = ml::slice(input, 1, {.begin = 1, .end = 2});
                        return squared(ml::concatenate({input, squared(input), column}, 1));
                    },
                },
                {
                    .name = "convolve the input",
                    .shape = {1, 2, 4, 3},
                    .output = [=](operand input) -> ml::array {
                        return squared(ml::convolve(input, weight, std::nullopt, uneven));
                    },
                },
                {
                    .name = "convolve the input, transposed",
                    .shape = {1, 4, 3, 2},
                    .output = [=](operand input) -> ml::array {
                        return squared(ml::convolve_transposed(input, weight, std::nullopt, uneven));
                    },
                },
                {
                    .name = "convolve the weight",
                    .shape = {4, 1, 2, 2},
                    .output = [=](operand input) -> ml::array {
                        return squared(ml::convolve(picture, input, std::nullopt, uneven));
                    },
                },
                {
                    .name = "convolve the weight, transposed",
                    .shape = {4, 1, 2, 2},
                    .output = [=](operand input) -> ml::array {
                        return squared(ml::convolve_transposed(features, input, std::nullopt, uneven));
                    },
                },
                {
                    .name = "convolve the bias",
                    .shape = {4},
                    .output = [=](operand input) -> ml::array {
                        return squared(ml::convolve(picture, weight, input, uneven));
                    },
                },
                {
                    .name = "resize one axis down and one up",
                    .shape = {1, 2, 4, 3},
                    .output = [=](operand input) -> ml::array { return squared(ml::resize(input, {3, 5})); },
                },
                {
                    .name = "sample the value",
                    .shape = {2, 1, 2, 3},
                    .scatters = true,
                    .output = [=](operand input) -> ml::array {
                        return squared(ml::sample(input, positions));
                    },
                },
                {
                    .name = "sample the positions",
                    .shape = {2, 2, 2, 3},
                    .has_second_order = false,
                    .output = [=](operand input) -> ml::array {
                        return squared(ml::sample(ml::slice(picture, 3, {.begin = 0, .end = 2}), input));
                    },
                },
                {
                    .name = "take",
                    .shape = {4, 3},
                    .scatters = true,
                    .output = [=](operand input) -> ml::array { return squared(ml::take(input, places)); },
                },
                {
                    .name = "take along the last axis",
                    .shape = {2, 4},
                    .scatters = true,
                    .output = [=](operand input) -> ml::array { return squared(ml::take(input, places, 1)); },
                },
                {
                    .name = "cumsum",
                    .output = [=](operand input) -> ml::array { return squared(ml::cumsum(input, 1)); },
                },
                {
                    .name = "max_pool with windows that overlap",
                    .shape = {1, 2, 4, 3},
                    .output = [=](operand input) -> ml::array {
                        return squared(ml::max_pool(input, {
                                                               .window = {3, 3},
                                                               .stride = {{2, 2}},
                                                               .padding = {1, 1},
                                                           }));
                    },
                },
                {
                    .name = "normalize",
                    .output = [](operand input) -> ml::array { return ml::normalize(input, {-1}); },
                },
            };
        }

        static auto slope_of(const graph& output, const ml::array& input) -> ml::array {
            return ml::gradients(_weighted(output(input)), {input}).front();
        }

        auto expect_slopes_match_differences(const rule& rule, const graph& output) const -> void {
            SCOPED_TRACE(rule.name);

            const auto values = scattered(rule.shape, rule.lowest, 7);
            const auto slope = slope_of(output, floats(rule.shape, values));
            ASSERT_FALSE(slope.error()) << *slope.error();
            ASSERT_EQ(slope.shape(), rule.shape);

            auto results = std::vector{slope};
            for (auto i = 0uz; i < values.size(); i++) {
                const auto moved = [&](float distance) -> ml::array {
                    auto changed = values;
                    changed[i] += distance;

                    return output(floats(rule.shape, changed));
                };
                results.push_back(_weighted(moved(nudge) - moved(-nudge)) / (2.0F * nudge));
            }
            const auto done = engine().evaluate(results);
            ASSERT_TRUE(done) << done.error();

            const auto slopes = values_of<float>(slope);
            for (auto i = 0uz; i < values.size(); i++) {
                EXPECT_NEAR(slopes[i], values_of<float>(results[i + 1]).front(), 1e-3F) << "element " << i;
            }
        }

        static auto drawn_network() -> network {
            auto random = std::mt19937{7};
            const auto drawn = [&] -> float { return fraction(random); };

            auto inputs = std::vector<float>(128);
            auto targets = std::vector<float>(64);
            auto first = std::vector<float>(32);
            auto second = std::vector<float>(16);
            for (auto i = 0uz; i < targets.size(); i++) {
                inputs[2 * i] = 2.0F * drawn();
                inputs[(2 * i) + 1] = 2.0F * drawn();
                targets[i] = std::sin(inputs[2 * i]) + (inputs[(2 * i) + 1] / 2.0F);
            }
            std::ranges::generate(first, drawn);
            std::ranges::generate(second, drawn);

            return {
                .inputs = floats({64, 2}, inputs),
                .targets = floats({64, 1}, targets),
                .first = floats({2, 16}, first),
                .bias = ml::full({16}, 0.0F),
                .second = floats({16, 1}, second),
            };
        }

        auto take_a_step(network& network) const -> std::expected<ml::array, rei::error> {
            constexpr auto rate = 0.05F;

            const auto error = ml::matmul(ml::tanh(ml::matmul(network.inputs, network.first) + network.bias),
                                          network.second) -
                               network.targets;
            auto loss = ml::sum(error * error) * (1.0F / 64.0F);
            const auto slopes = ml::gradients(loss, {network.first, network.bias, network.second});

            network.first = network.first - rate * slopes[0];
            network.bias = network.bias - rate * slopes[1];
            network.second = network.second - rate * slopes[2];

            if (const auto done = engine().evaluate({loss, network.first, network.bias, network.second});
                !done) {
                return std::unexpected(done.error());
            }

            return loss;
        }
    };

    TEST_F(ml_training, every_gradient_rule_matches_finite_differences) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto adds = path_of_sums().has_value();
        auto differentiated = std::set<std::string_view>{};
        for (const auto& rule : rules()) {
            if (!rule.scatters || adds) {
                expect_slopes_match_differences(rule, rule.output);
            }

            const auto output = rule.output(constant(rule.shape, 1.0F));
            for (const auto& array : ml::detail::reachable(std::array{output})) {
                const auto& source = operation::of(array);
                if (!source.inputs().empty() && array.dtype() != ml::dtype::boolean) {
                    differentiated.insert(ml::detail::name_of(source.node()));
                }
            }
        }

        constexpr auto split_by_name = 3uz;
        constexpr auto without_a_rule = 6uz;
        EXPECT_EQ(differentiated.size(),
                  magic_enum::enum_count<nodes::function>() + magic_enum::enum_count<nodes::binary>() +
                      magic_enum::enum_count<nodes::reduction>() + std::variant_size_v<ml::detail::node> -
                      split_by_name - without_a_rule)
            << testing::PrintToString(differentiated);

        const auto slopes_of = [&](const ml::array& output, const ml::array& input) -> std::vector<float> {
            return values_of<float>(ml::gradients(ml::sum(output), {input}).front());
        };
        const auto left = floats({3}, {1.0F, 5.0F, 4.0F});
        const auto right = floats({3}, {2.0F, 5.0F, 3.0F});
        EXPECT_EQ(slopes_of(ml::maximum(left, right), left), (std::vector{0.0F, 0.0F, 1.0F}));
        EXPECT_EQ(slopes_of(ml::maximum(left, right), right), (std::vector{1.0F, 1.0F, 0.0F}));
        EXPECT_EQ(slopes_of(ml::minimum(left, right), left), (std::vector{1.0F, 0.0F, 0.0F}));
        EXPECT_EQ(slopes_of(ml::minimum(left, right), right), (std::vector{0.0F, 1.0F, 1.0F}));

        const auto tied = floats({6}, {1.0F, 3.0F, 3.0F, 2.0F, 3.0F, 3.0F});
        EXPECT_EQ(slopes_of(ml::max(tied) * 8.0F, tied), (std::vector{0.0F, 2.0F, 2.0F, 0.0F, 2.0F, 2.0F}));
        EXPECT_EQ(slopes_of(ml::relu(left - 1.0F), left), (std::vector{0.0F, 1.0F, 1.0F}));

        const auto many = ml::full({65536}, 1, ml::dtype::float16);
        const auto share = ml::gradients(ml::max(many) * 32768, {many}).front();
        EXPECT_EQ(std::ranges::count(values_of<float>(ml::convert(share, ml::dtype::float32)), 0.5F), 65536);

        const auto chained = [](const ml::array& input, ml::precision precision) -> ml::array {
            const auto above_one = ml::exp(input, precision) + 1.0F;
            return ml::sigmoid(ml::tanh(ml::log(above_one, precision), precision), precision);
        };
        const auto input = constant({3, 5}, -0.9375F);
        const auto half = ml::convert(input, ml::dtype::float16);
        const auto native = ml::gradients(ml::sum(chained(half, ml::precision::native)), {half}).front();
        const auto in_half = values_of<float>(ml::convert(native, ml::dtype::float32));
        const auto in_full = slopes_of(chained(input, ml::precision::full), input);
        ASSERT_EQ(in_half.size(), in_full.size());
        for (auto i = 0uz; i < in_full.size(); i++) {
            EXPECT_NEAR(in_half[i], in_full[i], 1e-3F) << "element " << i;
        }
    }

    TEST_F(ml_training, gradients_of_gradients_match_finite_differences) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto adds = path_of_sums().has_value();
        for (const auto& rule : rules()) {
            if (rule.scatters && !adds) {
                continue;
            }

            const auto slope = [&](const ml::array& input) -> ml::array {
                return slope_of(rule.output, input);
            };
            if (rule.has_second_order) {
                expect_slopes_match_differences(rule, slope);
                continue;
            }

            const auto refused = slope_of(slope, constant(rule.shape, rule.lowest));
            EXPECT_TRUE(has_error(refused, ml::error_code::no_kernel)) << rule.name;
        }
    }

    TEST_F(ml_training, slopes_at_a_kink_are_those_of_pytorch) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto input = floats({3}, {-2.0F, 0.0F, 3.0F});
        const auto slope_through = [&](const ml::array& output) -> std::vector<float> {
            return values_of<float>(ml::gradients(ml::sum(output), {input}).front());
        };
        EXPECT_EQ(slope_through(ml::relu(input)), (std::vector{0.0F, 0.0F, 1.0F}));
        EXPECT_EQ(slope_through(ml::leaky_relu(input, 0.25)), (std::vector{0.25F, 0.25F, 1.0F}));
        EXPECT_EQ(slope_through(ml::absolute(input)), (std::vector{-1.0F, 0.0F, 1.0F}));
    }

    TEST_F(ml_training, a_two_layer_network_learns_its_target) {
        make_engine();
        if (!ready()) {
            return;
        }

        auto network = drawn_network();
        auto loss = take_a_step(network);
        ASSERT_TRUE(loss) << loss.error();
        EXPECT_NEAR(values_of<float>(*loss).front(), 2.648F, 1e-3F);

        for (auto step = 2; step <= 300; step++) {
            loss = take_a_step(network);
            ASSERT_TRUE(loss) << loss.error();
        }
        EXPECT_LT(values_of<float>(*loss).front(), 0.02F);
    }

    TEST_F(ml_training, a_thousand_steps_take_no_more_memory_than_ten) {
        make_engine();
        if (!ready()) {
            return;
        }

        auto network = drawn_network();
        auto loss = take_a_step(network);
        auto after_ten = ml::engine_memory{};
        for (auto step = 2; step <= 1000; step++) {
            loss = take_a_step(network);
            ASSERT_TRUE(loss) << loss.error();

            if (step == 10) {
                after_ten = engine().memory();
            }
        }
        const auto after_all = engine().memory();
        EXPECT_EQ(after_all.used + after_all.spare, after_ten.used + after_ten.spare);
        EXPECT_EQ(after_all.peak, after_ten.peak);
        EXPECT_GT(after_all.spare, 0U);

        engine().trim();
        EXPECT_EQ(engine().memory().used, after_all.used);
        EXPECT_EQ(engine().memory().spare, 0U);
        EXPECT_LT(values_of<float>(*loss).front(), 0.02F);
    }
} // namespace
