#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/array.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/neural/groups.hpp"
#include "rei/ml/backend/neural/text.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/tails.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/norm.hpp"
#include "rei/ml/pool.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/checks.hpp"

namespace ml = rei::ml;

namespace {
    namespace backend = ml::backend;
    namespace neural = ml::backend::neural;
    namespace nodes = ml::detail::nodes;
    using ml::detail::operation;
    using names = std::vector<std::string>;

    struct graph {
        std::string_view name;
        names expected;
        std::function<auto()->ml::array> made;
    };

    class ml_groups : public ml::tests::checks {
      protected:
        static constexpr auto channels = std::uint64_t{64};
        static constexpr auto side = std::uint64_t{192};

        static auto halves(const ml::shape& shape) -> ml::array {
            return ml::array{*ml::tensor::make(ml::dtype::float16, shape)};
        }

        static auto picture() -> ml::array { return halves({1, channels, side, side}); }
        static auto factors() -> ml::array { return halves({1, channels, 1, 1}); }

        static auto layer(const ml::array& value, std::uint32_t stride = 1) -> ml::array {
            return ml::convolve(value, halves({channels, channels, 3, 3}), std::nullopt,
                                {.stride = {stride, stride}, .padding = {1, 1}});
        }

        static auto turned_layer(const ml::array& value) -> ml::array {
            return ml::convolve_transposed(value, halves({channels, channels, 4, 4}), halves({channels}),
                                           {.stride = {2, 2}, .padding = {1, 1}});
        }

        static auto planned(const ml::array& result) -> backend::plan {
            auto plan = backend::plan_of({&result, 1});
            neural::find_groups(plan);

            return plan;
        }

        static auto steps_of(const backend::plan& plan, const backend::group& group) -> std::string {
            return group.steps | std::views::transform([&](std::size_t index) -> std::string_view {
                       return ml::detail::name_of(operation::of(plan.order[index]).node());
                   }) |
                   std::views::join_with(std::string_view{" "}) | std::ranges::to<std::string>();
        }

        static auto groups_of(const backend::plan& plan) -> names {
            return plan.groups | std::views::transform([&](const backend::group& group) -> std::string {
                       return steps_of(plan, group);
                   }) |
                   std::ranges::to<std::vector>();
        }
    };

    TEST_F(ml_groups, residual_blocks_are_cut_between_two_residuals) {
        constexpr auto one = std::string_view{"convolve multiply add leaky_relu"};
        constexpr auto two = std::string_view{"convolve relu convolve add relu"};
        const auto given = picture();
        const auto expect_a_chain = [&](const backend::plan& plan) -> void {
            for (auto i = 0uz; i < plan.groups.size(); i++) {
                const auto& inputs = plan.groups[i].inputs;
                ASSERT_EQ(inputs.size(), 1U);
                EXPECT_EQ(inputs.front(), i + 1 == plan.groups.size() ? plan.index_of(given)
                                                                      : plan.groups[i + 1].steps.back());
            }
        };

        const auto single = planned([&] -> ml::array {
            auto value = given;
            for (auto i = 0; i < 7; i++) {
                value = ml::leaky_relu((layer(value) * factors()) + value, 0.2);
            }
            return turned_layer(value);
        }());
        EXPECT_EQ(groups_of(single), (names{
                                         std::format("{0} {0} convolve", one),
                                         std::format("{0} {0} {0}", one),
                                         std::format("{0} {0}", one),
                                     }));
        expect_a_chain(single);
        EXPECT_TRUE(single.groups.front().text.contains("= leaky_relu("));

        const auto paired = planned([&] -> ml::array {
            auto value = given;
            for (auto i = 0; i < 3; i++) {
                value = ml::relu(layer(ml::relu(layer(value))) + value);
            }
            return value;
        }());
        EXPECT_EQ(groups_of(paired), names(3, std::string{two}));
        expect_a_chain(paired);
    }

    TEST_F(ml_groups, a_norm_stays_inside_its_group) {
        const auto given = picture();
        const auto weight = halves({channels, channels, 3, 3});
        const auto bias = halves({channels});
        const auto norm = ml::batch_norm{
            .weight = halves({channels}),
            .bias = halves({channels}),
            .statistics = {.mean = halves({channels}), .variance = halves({channels})},
            .options = {},
        };
        const auto normalized = [&](const ml::array& offset) -> ml::array {
            return ml::relu(norm(ml::convolve(given, weight, offset, {.padding = {1, 1}})));
        };
        const auto result = normalized(bias);
        auto plan = planned(result);
        ASSERT_EQ(groups_of(plan), names{"convolve convert subtract multiply add convert relu"});
        const auto& group = plan.groups.front();
        EXPECT_EQ(group.inputs, std::vector{plan.index_of(given)});

        const auto constants = group.constants |
                               std::views::transform([](const ml::array& constant) -> ml::tensor {
                                   return *ml::tensor::make(ml::dtype::float16, constant.shape());
                               }) |
                               std::ranges::to<std::vector>();
        const auto file = neural::weights_of(constants);
        auto rest = std::string_view{group.text};
        for (const auto elements : {channels * channels * 9, channels, channels, channels, channels}) {
            constexpr auto before = std::string_view{"offset = uint64("};
            rest.remove_prefix(rest.find(before) + before.size());
            auto offset = std::size_t{};
            std::from_chars(rest.data(), rest.data() + rest.size(), offset);
            ASSERT_LT(offset, file.size());

            auto described = std::array<std::uint64_t, 3>{};
            std::memcpy(described.data(), file.data() + offset, sizeof(described));
            EXPECT_EQ(described[0], 0x1DEADBEEFU);
            EXPECT_EQ(described[1], elements * 2);
            EXPECT_EQ(described[2], offset + 64);
            EXPECT_LE(described[2] + described[1], file.size());
        }
        EXPECT_FALSE(rest.contains("offset"));

        const auto again = planned(ml::concatenate({ml::sigmoid(given), normalized(bias)}, 1));
        EXPECT_EQ(again.groups.front().text, group.text);
        EXPECT_EQ(again.groups.front().origins, group.origins);
        const auto with_a_new_weight = planned(normalized(halves({channels})));
        EXPECT_EQ(with_a_new_weight.groups.front().text, group.text);
        EXPECT_NE(with_a_new_weight.groups.front().origins, group.origins);

        const auto leaky = planned([&] -> ml::array {
            const auto value = norm(ml::convolve(given, weight, bias, {.padding = {1, 1}}));
            return ml::leaky_relu(value * 2.0F, 0.2);
        }());
        EXPECT_EQ(groups_of(leaky),
                  names{"convolve convert subtract multiply add convert multiply leaky_relu"});
        EXPECT_FALSE(leaky.groups.front().text.contains("= leaky_relu("));

        neural::join(plan, 0);
        const auto steps = backend::explained(plan);
        ASSERT_EQ(steps.size(), 1U);
        EXPECT_EQ(steps.front().operation, "convolve");
        EXPECT_EQ(steps.front().kernel, "neural_engine");
        EXPECT_EQ(steps.front().path, ml::path::hardware);
        EXPECT_EQ(steps.front().fused, (std::vector<std::string_view>{"convert", "subtract", "multiply",
                                                                      "add", "convert", "relu"}));
    }

    TEST_F(ml_groups, what_does_not_fit_the_form_stays_out) {
        constexpr auto least_layer = channels * channels * 9 * (side / 3) * (side / 3);
        static_assert(least_layer >= std::uint64_t{1} << 26U);
        constexpr auto padded = ml::convolution_options{.padding = {1, 1}};
        const auto weight = [] -> ml::array { return halves({channels, channels, 3, 3}); };
        const auto matrix = [] -> ml::array { return halves({512, 512}); };
        const auto held = layer(picture());

        for (const auto& [name, expected, made] : std::vector<graph>{
                 {
                     .name = "a stride of 2",
                     .expected = {"convolve"},
                     .made = [] -> ml::array { return layer(picture(), 2); },
                 },
                 {
                     .name = "a stride of 3",
                     .expected = {},
                     .made = [] -> ml::array { return layer(picture(), 3); },
                 },
                 {
                     .name = "a small picture",
                     .expected = {},
                     .made = [] -> ml::array { return layer(halves({1, channels, 16, 16})); },
                 },
                 {
                     .name = "weights that the program may write",
                     .expected = {},
                     .made = [&] -> ml::array {
                         const auto wrapped = weight();
                         operation::output_of(wrapped).value = backend::storage{.wrapped = true};
                         return ml::convolve(picture(), wrapped, std::nullopt, padded);
                     },
                 },
                 {
                     .name = "weights that are computed",
                     .expected = {},
                     .made = [&] -> ml::array {
                         return ml::convolve(picture(), ml::tanh(weight()), std::nullopt, padded);
                     },
                 },
                 {
                     .name = "products in int8",
                     .expected = {},
                     .made = [&] -> ml::array {
                         return ml::convolve(picture(), weight(), std::nullopt,
                                             {.padding = {1, 1}, .multiply_in = ml::dtype::int8});
                     },
                 },
                 {
                     .name = "a second layer in float32",
                     .expected = {"convolve"},
                     .made = [&] -> ml::array {
                         const auto wide =
                             floats({channels, channels, 3, 3}, std::vector<float>(channels * channels * 9));
                         const auto first = ml::convert(layer(picture()), ml::dtype::float32);
                         return ml::convert(ml::convolve(first, wide, std::nullopt, padded),
                                            ml::dtype::float16);
                     },
                 },
                 {
                     .name = "a dilation of 2",
                     .expected = {},
                     .made = [&] -> ml::array {
                         return ml::convolve(picture(), weight(), std::nullopt,
                                             {.padding = {2, 2}, .dilation = {2, 2}});
                     },
                 },
                 {
                     .name = "a transposed convolution with a dilation",
                     .expected = {},
                     .made = [&] -> ml::array {
                         return ml::convolve_transposed(picture(), weight(), std::nullopt,
                                                        {.padding = {1, 1}, .dilation = {1, 2}});
                     },
                 },
                 {
                     .name = "a step behind a transposed convolution",
                     .expected = {"convolve"},
                     .made = [] -> ml::array { return ml::relu(turned_layer(picture())); },
                 },
                 {
                     .name = "a transposed convolution in front of a layer",
                     .expected = {"convolve", "convolve"},
                     .made = [] -> ml::array { return layer(turned_layer(picture())); },
                 },
                 {
                     .name = "constants in front of a layer",
                     .expected = {"convolve"},
                     .made = [] -> ml::array {
                         return layer(ml::leaky_relu((picture() * factors()) + 1.0F, 0.2));
                     },
                 },
                 {
                     .name = "constants that take many steps",
                     .expected = {"convolve"},
                     .made = [] -> ml::array {
                         auto factor = factors();
                         for (auto i = 0; i < 40; i++) {
                             factor = ml::tanh(factor);
                         }
                         return layer(picture()) * factor;
                     },
                 },
                 {
                     .name = "constants behind a sum",
                     .expected = {"convolve add"},
                     .made = [] -> ml::array { return (layer(picture()) + picture()) * factors(); },
                 },
                 {
                     .name = "constants on an array that another step reads as well",
                     .expected = {"convolve", "convolve"},
                     .made = [] -> ml::array {
                         const auto shared = layer(picture());
                         const auto beside = layer(picture());
                         const auto scaled = shared * factors();
                         return ml::concatenate({ml::leaky_relu(beside + scaled, 0.2), ml::sigmoid(shared)},
                                                1);
                     },
                 },
                 {
                     .name = "a rectifier behind an array that the program holds",
                     .expected = {"convolve"},
                     .made = [&] -> ml::array { return ml::relu(held); },
                 },
                 {
                     .name = "a second rectifier",
                     .expected = {"convolve relu"},
                     .made = [] -> ml::array { return ml::leaky_relu(ml::relu(layer(picture())), 0.2); },
                 },
                 {
                     .name = "a sum behind a rectifier",
                     .expected = {"convolve relu"},
                     .made = [] -> ml::array { return ml::relu(layer(picture())) + picture(); },
                 },
                 {
                     .name = "a product of two computed arrays",
                     .expected = {"convolve"},
                     .made = [] -> ml::array { return layer(picture()) * picture(); },
                 },
                 {
                     .name = "sigmoid",
                     .expected = {"convolve"},
                     .made = [] -> ml::array { return ml::sigmoid(layer(picture())); },
                 },
                 {
                     .name = "a pool with a stride of 3",
                     .expected = {"convolve"},
                     .made = [] -> ml::array { return ml::max_pool(layer(picture()), {.window = {3, 3}}); },
                 },
                 {
                     .name = "a step behind a product",
                     .expected = {"matmul"},
                     .made = [&] -> ml::array { return ml::relu(ml::matmul(matrix(), matrix())); },
                 },
                 {
                     .name = "products behind each other",
                     .expected = {"matmul", "matmul"},
                     .made = [&] -> ml::array {
                         return ml::matmul(ml::matmul(matrix(), matrix()), matrix());
                     },
                 },
                 {
                     .name = "products with an extent that is no multiple of 32",
                     .expected = {},
                     .made = [&] -> ml::array {
                         return ml::sum(ml::matmul(halves({780, 512}), matrix())) +
                                ml::sum(ml::matmul(halves({512, 780}), halves({780, 512}))) +
                                ml::sum(ml::matmul(matrix(), halves({512, 780})));
                     },
                 },
                 {
                     .name = "a matrix product of two computed sides",
                     .expected = {},
                     .made = [&] -> ml::array { return ml::matmul(ml::tanh(matrix()), ml::tanh(matrix())); },
                 },
                 {
                     .name = "a weight that is turned twice",
                     .expected = {},
                     .made = [&] -> ml::array {
                         const auto turned = ml::transpose(matrix(), {1, 0});
                         return ml::matmul(matrix(), ml::transpose(turned, {1, 0}));
                     },
                 },
                 {
                     .name = "the slope behind a frozen convolution",
                     .expected = {"convolve"},
                     .made = [] -> ml::array {
                         const auto given = picture();
                         return ml::gradients(ml::sum(ml::tanh(layer(given))), {given}).front();
                     },
                 },
                 {
                     .name = "the slope behind a frozen product",
                     .expected = {"matmul"},
                     .made = [&] -> ml::array {
                         const auto given = matrix();
                         const auto value = ml::matmul(given, matrix());
                         return ml::gradients(ml::sum(ml::tanh(value)), {given}).front();
                     },
                 },
                 {
                     .name = "a product between convolutions",
                     .expected = {"convolve", "matmul", "convolve"},
                     .made = [] -> ml::array { return layer(ml::matmul(layer(picture()), picture())); },
                 },
             }) {
            SCOPED_TRACE(name);
            const auto result = made();
            ASSERT_FALSE(result.error()) << *result.error();
            EXPECT_EQ(groups_of(planned(result)), expected);
        }

        const auto trained = matrix();
        const auto given = matrix();
        for (const auto& [left, right] : {
                 std::array{given, trained},
                 std::array{given, ml::transpose(trained, {1, 0})},
                 std::array{ml::transpose(given, {1, 0}), trained},
                 std::array{ml::tanh(given), trained},
                 std::array{trained, ml::tanh(given)},
             }) {
            const auto plan = planned(ml::matmul(left, right));
            ASSERT_EQ(groups_of(plan), names{"matmul"});
            const auto& group = plan.groups.front();
            EXPECT_EQ(group.origins, std::format("#{}", operation::id_of(trained)));
            EXPECT_TRUE(std::ranges::is_permutation(group.inputs,
                                                    std::array{plan.index_of(left), plan.index_of(right)}));
        }

        const auto with_every_tail = [](const ml::array& result) -> backend::plan {
            auto plan = planned(result);
            EXPECT_EQ(plan.groups.size(), 1U);
            neural::join(plan, 0);
            backend::join_tails(plan,
                                [](const nodes::convolve&, const backend::choice&, const ml::array&) -> bool {
                                    return true;
                                });
            return plan;
        };
        const auto behind_a_group = ml::relu(turned_layer(picture()));
        EXPECT_FALSE(with_every_tail(behind_a_group).steps.back().tail);
        const auto beside_a_group =
            layer(picture()) + ml::convolve(picture(), ml::tanh(weight()), std::nullopt, padded);
        EXPECT_FALSE(with_every_tail(beside_a_group).steps.back().tail);
    }
} // namespace
