#include <algorithm>
#include <any>
#include <array>
#include <cstdint>
#include <format>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/kernel.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::tests {
    namespace {
        using detail::operation;
        namespace nodes = detail::nodes;

        auto settle(const ml::array& array) -> void {
            operation::of(array).settle({std::any{*ml::tensor::make(array.dtype(), array.shape())}});
        }
    } // namespace

    TEST(ml_gradients, only_what_leads_to_a_parameter_is_differentiated) {
        const auto batch = ml::full({8, 3}, 1);
        const auto weights = ml::full({3, 4}, 1);
        const auto bias = ml::full({4}, 1);
        const auto hidden = ml::tanh(ml::matmul(batch, weights) + bias);
        const auto loss = ml::sum(hidden * ml::detach(hidden) / ml::max(batch)) + ml::sum(weights * weights);

        const auto before = operation::id_of(ml::full({}, 1));
        const auto line = std::source_location::current().line() + 1;
        const auto slopes = ml::gradients(loss, {weights, bias});
        const auto made = operation::id_of(ml::full({}, 1)) - before - 1;

        ASSERT_EQ(slopes.size(), 2U);
        ASSERT_FALSE(slopes[0].error()) << slopes[0].error()->detail();
        EXPECT_EQ(slopes[0].shape(), weights.shape());
        EXPECT_EQ(slopes[1].shape(), bias.shape());

        auto needed = std::uint64_t{};
        auto products = std::uint64_t{};
        for (const auto& array : detail::reachable(slopes)) {
            if (operation::id_of(array) > before) {
                const auto& source = operation::of(array);

                needed++;
                products += std::holds_alternative<nodes::matmul>(source.node()) ? 1 : 0;
                EXPECT_EQ(source.location().line(), line) << detail::name_of(source.node());
            }
        }
        EXPECT_EQ(made, needed);
        EXPECT_EQ(products, 1U);

        const auto small = ml::array{*ml::tensor::make(ml::dtype::float8_e4m3, {2, 2})};
        const auto slope = ml::gradients(ml::sum(ml::matmul(small, small)), {small}).front();
        ASSERT_FALSE(slope.error()) << slope.error()->detail();
        EXPECT_EQ(slope.dtype(), ml::dtype::float32);
        EXPECT_EQ(slope.shape(), small.shape());

        const auto places = ml::array{*ml::tensor::make(ml::dtype::int32, {3})};
        const auto of_table =
            ml::gradients(ml::sum(ml::convert(ml::take(small, places), ml::dtype::float32)), {small}).front();
        ASSERT_FALSE(of_table.error()) << of_table.error()->detail();
        EXPECT_EQ(of_table.dtype(), ml::dtype::float32);

        const auto picture = ml::reshape(small, {1, 1, 2, 2});
        const auto of_picture = ml::gradients(ml::sum(ml::convolve(picture, picture, {})), {picture}).front();
        ASSERT_FALSE(of_picture.error()) << of_picture.error()->detail();
        EXPECT_EQ(of_picture.dtype(), ml::dtype::float32);
        EXPECT_EQ(of_picture.shape(), picture.shape());

        for (const auto dtype : {ml::dtype::bfloat16, ml::dtype::float16, ml::dtype::float64}) {
            const auto typed = ml::full({2}, 1, dtype);
            const auto own = ml::gradients(ml::sum(typed * typed), {typed}).front();
            ASSERT_FALSE(own.error()) << own.error()->detail();
            EXPECT_EQ(own.dtype(), dtype);
        }
    }

    TEST(ml_gradients, a_slope_that_failed_keeps_its_reason_behind_a_lookup) {
        const auto table = ml::full({5}, 1);
        const auto places = ml::array{*ml::tensor::make(ml::dtype::int32, {1, 2, 1, 3})};
        const auto sampled = ml::sample(ml::full({1, 1, 4, 4}, 1), ml::take(table, places));
        const auto slope = ml::gradients(ml::sum(sampled * sampled), {table}).front();
        ASSERT_FALSE(slope.error()) << slope.error()->detail();

        const auto second = ml::gradients(ml::sum(slope * slope), {table}).front();
        ASSERT_TRUE(second.error());
        EXPECT_TRUE(second.error()->detail().contains("sample")) << second.error()->detail();
    }

    TEST(ml_gradients, a_gradient_of_ones_own_is_asked_once_for_all_inputs) {
        const auto left = ml::full({2, 3}, 1);
        const auto right = ml::full({3}, 1);
        const auto places = ml::full({2}, 1, ml::dtype::int32);
        const auto outputs = std::vector<ml::kernel_output>{
            {.dtype = ml::dtype::float32, .shape = {2, 3}},
            {.dtype = ml::dtype::float32, .shape = {4}},
        };
        auto asked = 0;
        auto given = std::vector<ml::shape>{};
        const auto run_with = [&](ml::kernel_gradient gradient) -> std::vector<ml::array> {
            return ml::run({.source = "text", .gradient = std::move(gradient), .name = "twist"},
                           {left, right, places}, outputs);
        };

        const auto results =
            run_with([&](std::span<const ml::array> inputs, std::span<const ml::array> made,
                         std::span<const ml::array> slopes) -> std::vector<std::optional<ml::array>> {
                asked++;
                given = slopes | std::views::transform(&ml::array::shape) | std::ranges::to<std::vector>();
                EXPECT_EQ(made.size(), 2U);
                EXPECT_TRUE(std::ranges::none_of(slopes, [](const ml::array& slope) -> bool {
                    return std::holds_alternative<ml::detail::nodes::full>(
                        ml::detail::operation::of(slope).node());
                }));

                return {inputs[0] * 2, inputs[1] * 3, std::nullopt};
            });
        ASSERT_EQ(results.size(), 2U);
        const auto part = ml::slice(results[0], 1, {.end = 2});
        const auto loss = ml::sum(part * part) + ml::sum(ml::slice(results[1], 0, {.end = 2}));
        const auto slopes = ml::gradients(loss, {left, right});
        EXPECT_EQ(asked, 1);
        EXPECT_EQ(given, (std::vector<ml::shape>{{2, 3}, {4}}));
        ASSERT_EQ(slopes.size(), 2U);
        EXPECT_EQ(slopes[0].shape(), left.shape());
        EXPECT_EQ(slopes[1].shape(), right.shape());

        const auto refusal_of = [&](ml::kernel_gradient gradient) -> std::string {
            const auto made = run_with(std::move(gradient));
            const auto slope = ml::gradients(ml::sum(made[1]), {left}).front();
            return slope.error() ? slope.error()->detail() : std::string{};
        };
        using arrays = std::span<const ml::array>;
        using answer = std::vector<std::optional<ml::array>>;
        EXPECT_TRUE(refusal_of({}).contains("gradients of twist: it was given no gradient"));
        EXPECT_TRUE(refusal_of([](arrays, arrays, arrays) -> answer {
                        return {};
                    }).contains("its gradient gives 0 slopes for 3 inputs"));
        EXPECT_TRUE(refusal_of([](arrays, arrays, arrays) -> answer {
                        return {std::nullopt, std::nullopt, std::nullopt};
                    }).contains("its gradient gives none for input 0"));
        EXPECT_TRUE(refusal_of([](arrays inputs, arrays, arrays) -> answer {
                        return {inputs[1], std::nullopt, std::nullopt};
                    }).contains("its gradient gives float32 [3] for input 0, float32 [2, 3]"));
    }

    TEST(ml_gradients, slopes_of_slices_are_joined_into_one_array) {
        const auto pictures = ml::full({2, 13, 4}, 1);
        const auto flow = ml::slice(pictures, 1, {.begin = 0, .end = 4});
        const auto mask = ml::slice(pictures, 1, {.begin = 4, .end = 5});
        const auto features = ml::slice(pictures, -2, {.begin = 7, .end = 13});
        const auto loss =
            ml::sum(flow * flow) + ml::sum(mask * mask) + ml::sum(mask * 3) + ml::sum(features * features);

        const auto slope = ml::gradients(loss, {pictures}).front();
        ASSERT_FALSE(slope.error()) << slope.error()->detail();
        EXPECT_EQ(slope.shape(), pictures.shape());

        const auto& joined = operation::of(slope);
        ASSERT_TRUE(std::holds_alternative<nodes::concatenate>(joined.node()));
        ASSERT_EQ(joined.inputs().size(), 4U);
        EXPECT_EQ(joined.inputs()[2].shape(), (ml::shape{2, 2, 4}));
        EXPECT_TRUE(std::holds_alternative<nodes::full>(operation::of(joined.inputs()[2]).node()));

        const auto overlapping =
            ml::sum(flow * flow) + ml::sum(ml::slice(pictures, 1, {.begin = 3, .end = 13}) * 2) +
            ml::sum(ml::slice(pictures, 2, {.begin = 1, .end = 2}) * 5) + ml::sum(pictures);
        const auto layers = ml::gradients(overlapping, {pictures}).front();
        ASSERT_FALSE(layers.error()) << layers.error()->detail();
        EXPECT_EQ(layers.shape(), pictures.shape());
        EXPECT_EQ(std::ranges::count_if(detail::reachable(std::array{layers}),
                                        [](const ml::array& array) -> bool {
                                            return std::holds_alternative<nodes::concatenate>(
                                                operation::of(array).node());
                                        }),
                  3);
    }

    TEST(ml_gradients,
         refuse_a_loss_of_several_elements_a_parameter_it_does_not_depend_on_and_a_part_already_evaluated) {
        const auto inputs = ml::full({2}, 1);
        const auto weights = ml::full({2}, 3);
        const auto counts = ml::full({2}, 1, ml::dtype::int32);

        const auto several = ml::gradients(inputs * weights, {weights, inputs});
        ASSERT_EQ(several.size(), 2U);
        for (const auto& slope : several) {
            ASSERT_TRUE(slope.error());
            EXPECT_EQ(slope.error()->code(), ml::error_code::invalid_argument);
            EXPECT_TRUE(slope.error()->detail().starts_with("gradients of float32 [2]: "));
        }
        EXPECT_TRUE(ml::gradients(ml::sum(counts), {counts}).front().error());

        const auto unused = ml::full({3}, 1);
        const auto detached = ml::full({2}, 1);
        const auto compared = ml::full({2}, 1);
        const auto cut = ml::full({2}, 1);
        const auto cut_to_integers = ml::convert(ml::convert(cut, ml::dtype::int32), ml::dtype::float32);
        const auto chosen = ml::select(compared > 0, weights, ml::detach(detached));
        const auto slopes =
            ml::gradients(ml::sum(chosen * cut_to_integers), {weights, unused, detached, compared, cut});
        ASSERT_EQ(slopes.size(), 5U);
        EXPECT_FALSE(slopes[0].error());
        for (auto i = 1uz; i < slopes.size(); i++) {
            ASSERT_TRUE(slopes[i].error()) << i;
            EXPECT_TRUE(slopes[i].error()->detail().contains(std::format("parameter {}", i))) << i;
        }

        const auto line = std::source_location::current().line() + 1;
        const auto hidden = inputs * weights;
        const auto loss = ml::sum(hidden * hidden) + 0.5F * ml::sum(weights * weights);
        EXPECT_FALSE(ml::gradients(loss, {weights}).front().error());

        settle(hidden);
        const auto partial = ml::gradients(loss, {weights}).front();
        ASSERT_TRUE(partial.error());
        EXPECT_TRUE(partial.error()->detail().contains(
            std::format("multiply at {}:{}", std::source_location::current().file_name(), line)))
            << partial.error()->detail();

        const auto accepted = [](const ml::array& constant, const ml::array& parameter) -> bool {
            return !ml::gradients(ml::sum(constant * parameter), {parameter}).front().error();
        };
        EXPECT_FALSE(accepted(hidden, weights));
        EXPECT_TRUE(accepted(ml::detach(hidden), weights));
        EXPECT_TRUE(accepted(hidden, ml::full({2}, 1)));

        const auto constant = ml::detach(inputs * 2);
        settle(constant);
        EXPECT_TRUE(accepted(constant, weights));
        settle(compared);
        EXPECT_TRUE(accepted(compared, weights));

        const auto updated = weights - 0.1F * weights;
        settle(updated);
        EXPECT_TRUE(accepted(inputs, updated));
    }
} // namespace rei::ml::tests
