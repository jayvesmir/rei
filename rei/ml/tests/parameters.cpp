#include <algorithm>
#include <any>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <ranges>
#include <source_location>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/tests.hpp"
#include "rei/ml/adamw.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/convolution.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/norm.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::tests {
    namespace {
        using detail::operation;

        struct block {
            std::vector<ml::convolution> layers;
            ml::array scale;

            [[nodiscard]] auto parameters() -> ml::parameters {
                return {{"layers", layers}, {"scale", scale}};
            }
        };

        struct network {
            block encoder;
            ml::transposed_convolution last;

            [[nodiscard]] auto parameters() -> ml::parameters {
                return {{"encoder", encoder}, {"last", last}};
            }
        };

        auto made_network() -> network {
            auto random = std::mt19937{5};
            const auto shape = ml::convolution_shape{.inputs = 2, .outputs = 3, .kernel = {3, 1}};

            return {
                .encoder =
                    {
                        .layers =
                            {
                                ml::convolution::make(random, shape),
                                ml::convolution::make(
                                    random, {.inputs = 3, .outputs = 3, .kernel = {1, 1}, .bias = false}),
                            },
                        .scale = ml::full({1, 3, 1, 1}, 1),
                    },
                .last = ml::transposed_convolution::make(random, shape),
            };
        }

        auto names_of(const ml::parameters& parameters) -> std::vector<std::string> {
            return parameters.entries() | std::views::transform(&ml::parameters::entry::name) |
                   std::ranges::to<std::vector>();
        }

        auto file_for(const ml::parameters& parameters) -> ml::model {
            auto model = ml::model{};
            for (const auto& [name, array, kind] : parameters.entries()) {
                EXPECT_TRUE(model.add(name, *ml::tensor::make(array.get().dtype(), array.get().shape())));
            }

            return model;
        }
    } // namespace

    TEST(ml_parameters, names_follow_the_structs_and_name_the_arrays_themselves) {
        auto network = made_network();
        const auto parameters = network.parameters();
        EXPECT_EQ(names_of(parameters), (std::vector<std::string>{
                                            "encoder.layers.0.weight",
                                            "encoder.layers.0.bias",
                                            "encoder.layers.1.weight",
                                            "encoder.scale",
                                            "last.weight",
                                            "last.bias",
                                        }));
        EXPECT_EQ(network.last.weight.shape(), (ml::shape{2, 3, 3, 1}));

        parameters.entries()[3].array.get() = ml::full({7}, 1);
        EXPECT_EQ(network.encoder.scale.shape(), ml::shape{7});

        const auto pictures = ml::full({1, 2, 4, 4}, 1);
        const auto loss = ml::sum(network.encoder.layers[0](pictures));
        const auto slopes = ml::gradients(loss, parameters);
        ASSERT_EQ(slopes.size(), 6U);
        EXPECT_EQ(slopes[0].shape(), network.encoder.layers[0].weight.shape());
        EXPECT_EQ(slopes[1].shape(), ml::shape{3});
        EXPECT_TRUE(slopes[2].error());
    }

    TEST(ml_parameters, assign_changes_nothing_unless_everything_fits) {
        auto network = made_network();
        const auto parameters = network.parameters();
        const auto last = parameters.entries().back();
        const auto before = operation::id_of(network.encoder.layers[0].weight);

        auto missing = ml::model{};
        for (const auto& [name, tensor] : file_for(parameters).entries()) {
            if (name != last.name) {
                ASSERT_TRUE(missing.add(name, ml::tensor{tensor}));
            }
        }
        const auto lacking = ml::assign(parameters, missing);
        ASSERT_FALSE(lacking);
        EXPECT_TRUE(lacking.error().detail().contains(last.name));

        for (const auto& wrong : {
                 *ml::tensor::make(ml::dtype::float32, {4}),
                 *ml::tensor::make(ml::dtype::float16, {3}),
             }) {
            auto file = ml::model{};
            for (const auto& [name, tensor] : missing.entries()) {
                ASSERT_TRUE(file.add(name, tensor));
            }
            ASSERT_TRUE(file.add(last.name, wrong));

            const auto unfit = ml::assign(parameters, file);
            ASSERT_FALSE(unfit);
            EXPECT_EQ(unfit.error().code(), ml::error_code::shape_mismatch);
        }
        EXPECT_EQ(operation::id_of(network.encoder.layers[0].weight), before);

        const auto file = file_for(parameters);
        network.last.weight = ml::sum(network.last.weight, {7});
        const auto broken = ml::assign(parameters, file);
        ASSERT_FALSE(broken);
        EXPECT_EQ(broken.error().detail(), network.last.weight.error()->detail());
        EXPECT_EQ(operation::id_of(network.encoder.layers[0].weight), before);
    }

    TEST(ml_parameters, assign_replaces_the_arrays_and_returns_the_names_nobody_took) {
        auto network = made_network();
        const auto parameters = network.parameters();
        const auto before = operation::id_of(network.last.weight);

        auto file = file_for(parameters);
        ASSERT_TRUE(file.add("teacher.weight", *ml::tensor::make(ml::dtype::float32, {2})));

        const auto left = ml::assign(parameters, file);
        ASSERT_TRUE(left) << left.error();
        EXPECT_EQ(*left, std::vector<std::string>{"teacher.weight"});
        EXPECT_NE(operation::id_of(network.last.weight), before);

        const auto encoder = ml::assign({{"encoder", network.encoder}}, file);
        ASSERT_TRUE(encoder) << encoder.error();
        EXPECT_EQ(encoder->size(), 3U);
    }

    TEST(ml_parameters, a_part_that_is_not_there_adds_no_names) {
        auto branch = std::optional<ml::batch_norm>{};
        auto norm = ml::batch_norm::make(3);
        const auto names = [&] -> std::vector<std::string> {
            return names_of({{"branch", branch}, {"norm", norm.weight}});
        };
        EXPECT_EQ(names(), std::vector<std::string>{"norm"});

        branch = ml::batch_norm::make(3);
        EXPECT_EQ(names(), (std::vector<std::string>{
                               "branch.weight",
                               "branch.bias",
                               "branch.running_mean",
                               "branch.running_var",
                               "norm",
                           }));
    }

    TEST(ml_parameters, two_members_that_hold_one_array_are_refused_by_name) {
        const auto made = ml::batch_norm::make(3);
        auto first = made;
        auto second = made;
        const auto copied = ml::parameters{{"first", first}, {"second", second}};
        const auto input = ml::full({2, 3}, 1);
        const auto expect_refusal = [](const std::vector<ml::array>& arrays) -> void {
            ASSERT_FALSE(arrays.empty());
            ASSERT_TRUE(arrays.front().error());
            const auto& detail = arrays.front().error()->detail();
            EXPECT_TRUE(detail.contains("first.weight and second.weight are two members")) << detail;
        };
        const auto slopes = ml::gradients(ml::sum(second(first(input))), copied);
        EXPECT_EQ(slopes.size(), 4U);
        expect_refusal(slopes);
        auto state = ml::adamw_state::make(copied);
        expect_refusal(ml::adamw(copied, std::vector(4, ml::full({3}, 1)), state));

        const auto twice = ml::parameters{{"first", first}, {"again", first}};
        for (const auto& slope : ml::gradients(ml::sum(first(input)), twice)) {
            EXPECT_FALSE(slope.error());
        }
    }

    TEST(ml_parameters, kept_arrays_are_saved_and_get_no_slope) {
        auto norm = ml::batch_norm::make(3);
        const auto parameters = ml::parameters{{"norm", norm}};
        EXPECT_EQ(names_of(parameters), (std::vector<std::string>{
                                            "norm.weight",
                                            "norm.bias",
                                            "norm.running_mean",
                                            "norm.running_var",
                                        }));

        const auto before = operation::id_of(norm.statistics.mean);
        const auto loss = ml::sum(norm.train(ml::full({2, 3}, 1)));
        const auto moved = operation::id_of(norm.statistics.mean);
        EXPECT_NE(moved, before);

        const auto slopes = ml::gradients(loss, parameters);
        ASSERT_EQ(slopes.size(), 2U);
        auto state = ml::adamw_state::make(parameters);
        const auto changed = ml::adamw(parameters, slopes, state);
        EXPECT_EQ(changed.size(), 6U);
        EXPECT_TRUE(std::ranges::contains(changed, moved, &operation::id_of));
        EXPECT_EQ(operation::id_of(norm.statistics.mean), moved);

        const auto left = ml::assign(parameters, file_for(parameters));
        ASSERT_TRUE(left) << left.error();
        EXPECT_TRUE(left->empty());
        EXPECT_NE(operation::id_of(norm.statistics.mean), moved);
    }

    TEST(ml_parameters, first_values_are_the_same_on_every_standard_library) {
        const auto network = made_network();
        const auto& layer = network.encoder.layers[0];
        const auto* const weight =
            std::any_cast<detail::given_tensor>(&operation::output_of(layer.weight).value);
        ASSERT_NE(weight, nullptr);

        const auto values = *(*weight)->values<float>();
        for (const auto value : values) {
            EXPECT_LE(std::abs(value), 0.4082483F);
        }
        const auto first = std::array{values[0], values[1], values[2], values[3]};
        EXPECT_EQ(first, (std::array{-0.226991624F, -0.363193899F, 0.302701652F, 0.270528048F}));
    }

    TEST(ml_parameters, layers_convolve_with_their_options_bias_and_callers_line) {
        constexpr auto options = ml::convolution_options{.stride = {2, 3}, .padding = {1, 0}, .groups = 2};
        auto random = std::mt19937{5};
        const auto shape = ml::convolution_shape{.inputs = 4, .outputs = 6, .kernel = {3, 3}};
        const auto forward = ml::convolution::make(random, shape, options);
        const auto transposed = ml::transposed_convolution::make(random, shape, options);

        const auto pictures = ml::full({1, 4, 8, 9}, 1);
        const auto check = [&](const auto& layer, const ml::array& expected) -> void {
            ASSERT_FALSE(expected.error()) << *expected.error();
            const auto result = layer(pictures);
            EXPECT_EQ(result.shape(), expected.shape());
            EXPECT_EQ(operation::of(result).inputs().size(), 3U);

            const auto refused = layer(ml::full({1, 5, 8, 9}, 1));
            const auto line = std::source_location::current().line() - 1;
            ASSERT_TRUE(refused.error());
            EXPECT_EQ(refused.error()->location().line(), line);
        };
        check(forward, ml::convolve(pictures, forward.weight, forward.bias, options));
        check(transposed, ml::convolve_transposed(pictures, transposed.weight, transposed.bias, options));

        const auto* const weight =
            std::any_cast<detail::given_tensor>(&operation::output_of(transposed.weight).value);
        ASSERT_NE(weight, nullptr);
        const auto largest =
            std::ranges::max(*(*weight)->values<float>() |
                             std::views::transform([](float value) -> float { return std::abs(value); }));
        EXPECT_LE(largest, 1 / std::sqrt(27.0F));
        EXPECT_GT(largest, 0.9F / std::sqrt(27.0F));
    }

    TEST(ml_parameters, sizes_that_no_weight_has_are_errors_at_the_callers_line) {
        constexpr auto huge = std::uint64_t{1} << 32U;
        auto random = std::mt19937{7};
        const auto check = [](const auto& layer, ml::error_code code, std::uint32_t line) -> void {
            const auto& error = layer.weight.error();
            ASSERT_TRUE(error);
            EXPECT_EQ(error->code(), code) << *error;
            EXPECT_EQ(error->location().line(), line);
            EXPECT_TRUE(layer.bias->error());
        };

        const auto small = ml::convolution_shape{.inputs = 4, .outputs = 4, .kernel = {3, 3}};
        const auto large = ml::convolution_shape{.inputs = huge, .outputs = huge, .kernel = {3, 3}};
        for (const auto groups : {0U, 5U}) {
            const auto options = ml::convolution_options{.groups = groups};
            const auto line = std::source_location::current().line() + 1;
            check(ml::convolution::make(random, small, options), ml::error_code::invalid_argument, line);
            check(ml::transposed_convolution::make(random, small, options), ml::error_code::invalid_argument,
                  line + 1);
        }
        const auto line = std::source_location::current().line() + 1;
        check(ml::convolution::make(random, large), ml::error_code::shape_mismatch, line);
        check(ml::transposed_convolution::make(random, large), ml::error_code::shape_mismatch, line + 1);
    }
} // namespace rei::ml::tests
