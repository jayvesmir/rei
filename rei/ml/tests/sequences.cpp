#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <optional>
#include <random>
#include <ranges>
#include <source_location>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/array.hpp"
#include "rei/ml/attention.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/convolution.hpp"
#include "rei/ml/detail/first_values.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/linear.hpp"
#include "rei/ml/loss.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/norm.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/recurrent.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;

namespace {
    struct precision {
        ml::dtype dtype;
        double error;
    };

    constexpr auto precisions = std::array{
        precision{.dtype = ml::dtype::float32, .error = 0x1p-20},
        precision{.dtype = ml::dtype::float16, .error = 0x1p-8},
        precision{.dtype = ml::dtype::bfloat16, .error = 0x1p-5},
        precision{.dtype = ml::dtype::float64, .error = 0x1p-20},
    };

    struct perceptron {
        ml::linear first;
        ml::linear second;

        [[nodiscard]] static auto make(std::mt19937& random, std::uint64_t inputs, std::uint64_t outputs)
            -> perceptron {
            constexpr auto hidden = std::uint64_t{16};

            auto first = ml::linear::make(random, {.inputs = inputs, .outputs = hidden});
            auto second = ml::linear::make(random, {.inputs = hidden, .outputs = outputs});
            return {.first = std::move(first), .second = std::move(second)};
        }

        [[nodiscard]] auto operator()(const ml::array& value) const -> ml::array {
            return second(ml::tanh(first(value)));
        }

        [[nodiscard]] auto parameters() -> ml::parameters { return {{"first", first}, {"second", second}}; }
    };

    struct residual_block {
        ml::convolution first;
        ml::batch_norm first_norm;
        ml::convolution second;
        ml::batch_norm second_norm;
        ml::convolution shortcut;
        ml::batch_norm shortcut_norm;

        [[nodiscard]] static auto make(std::mt19937& random, std::uint64_t inputs, std::uint64_t outputs)
            -> residual_block {
            const auto drawn = [&](std::uint64_t channels, std::uint64_t kernel) -> ml::convolution {
                return ml::convolution::make(random, {
                                                         .inputs = channels,
                                                         .outputs = outputs,
                                                         .kernel = {kernel, kernel},
                                                         .bias = false,
                                                     });
            };
            const auto norm = ml::batch_norm::make(outputs);
            auto first = drawn(inputs, 3);
            auto second = drawn(outputs, 3);
            auto shortcut = drawn(inputs, 1);

            return {
                .first = std::move(first),
                .first_norm = norm,
                .second = std::move(second),
                .second_norm = norm,
                .shortcut = std::move(shortcut),
                .shortcut_norm = norm,
            };
        }

        [[nodiscard]] auto parameters() -> ml::parameters {
            return {
                {"conv1", first},     {"bn1", first_norm},        {"conv2", second},
                {"bn2", second_norm}, {"downsample.0", shortcut}, {"downsample.1", shortcut_norm},
            };
        }
    };

    struct public_layers {
        residual_block block;
        ml::layer_norm norm;
        ml::embedding places;
        ml::linear last;

        [[nodiscard]] auto parameters() -> ml::parameters {
            return {{"layer2.0", block}, {"h.0.ln_1", norm}, {"wpe", places}, {"fc", last}};
        }
    };

    class ml_sequences : public ml::tests::engines {
      protected:
        static auto stored(ml::dtype dtype, std::string_view name) -> ml::array {
            const auto found = reference().find(name);
            if (!found) {
                ADD_FAILURE() << "the reference file has no " << name;
                return ml::full({}, 0, dtype);
            }

            return ml::array{*ml::convert(found->get(), dtype)};
        }

        auto expect_reference(const ml::array& result, std::string_view name, double error) const -> void {
            const auto expected = read<double>(stored(ml::dtype::float64, name));
            const auto numbers = read<double>(result);
            ASSERT_EQ(numbers.size(), expected.size()) << name;

            const auto largest = std::ranges::max(
                expected | std::views::transform([](double number) -> double { return std::abs(number); }));
            for (auto i = 0uz; i < numbers.size(); i++) {
                EXPECT_NEAR(numbers[i], expected[i], error * largest) << name << ", element " << i;
            }
        }

        static auto expect_refusal(const ml::array& array, ml::error_code code, std::string_view detail,
                                   std::uint32_t line) -> void {
            const auto& error = array.error();
            ASSERT_TRUE(error);
            EXPECT_EQ(error->code(), code);
            EXPECT_TRUE(error->detail().contains(detail)) << error->detail();
            EXPECT_EQ(error->location().line(), line);
        }

        static auto begun([[maybe_unused]] const ml::lstm& cell, ml::dtype dtype) -> ml::lstm_state {
            return {.output = stored(dtype, "lstm.start.0"), .cell = stored(dtype, "lstm.start.1")};
        }
        static auto begun([[maybe_unused]] const ml::gru& cell, ml::dtype dtype) -> ml::array {
            return stored(dtype, "gru.start.0");
        }
        static auto output_of(const ml::lstm_state& state) -> const ml::array& { return state.output; }
        static auto output_of(const ml::array& state) -> const ml::array& { return state; }

        template <typename CellType>
        auto expect_reference_over_35_steps(std::string_view name, const precision& wanted) const -> void {
            constexpr auto shape = ml::recurrent_shape{.inputs = 3, .outputs = 4};
            const auto [dtype, error] = wanted;
            const auto named = [&](std::string_view key) -> std::string {
                return std::format("{}.{}", name, key);
            };

            auto random = std::mt19937{7};
            auto cell = CellType::make(random, shape);
            for (const auto& entry : cell.parameters().entries()) {
                auto weight = stored(dtype, named(entry.name));
                EXPECT_EQ(entry.array.get().shape(), weight.shape()) << entry.name;
                entry.array.get() = std::move(weight);
            }

            const auto inputs = stored(dtype, named("value"));
            auto state = begun(cell, dtype);
            auto outputs = std::vector<ml::array>{};
            for (auto step = std::uint64_t{0}; step < 35; step++) {
                const auto input = ml::slice(inputs, 0, {.begin = step, .end = step + 1});
                state = cell(ml::reshape(input, {2, 3}), state);
                outputs.push_back(ml::reshape(output_of(state), {1, 2, 4}));
            }

            const auto result = ml::concatenate(outputs, 0);
            auto arrays =
                ml::gradients(ml::sum(result * stored(dtype, named("slope"))), {
                                                                                   inputs,
                                                                                   cell.input_weight,
                                                                                   cell.state_weight,
                                                                                   cell.input_bias,
                                                                                   cell.state_bias,
                                                                               });
            arrays.push_back(result);
            const auto done = engine().evaluate(arrays);
            ASSERT_TRUE(done) << done.error();

            const auto keys = std::array{
                "value_slope",   "weight_ih_slope", "weight_hh_slope",
                "bias_ih_slope", "bias_hh_slope",   "result",
            };
            for (const auto& [array, key] : std::views::zip(arrays, keys)) {
                EXPECT_EQ(array.dtype(), dtype);
                expect_reference(array, named(key), error);
            }
        }

        static auto counted(const ml::shape& shape, float first) -> ml::tensor {
            auto tensor = *ml::tensor::make(ml::dtype::float32, shape);
            std::ranges::generate(*tensor.values<float>(), [&] -> float { return first++; });

            return tensor;
        }

        [[nodiscard]] auto first_of(const ml::array& array) const -> float {
            return values_of<float>(array).front();
        }

        [[nodiscard]] auto evaluated(const std::vector<ml::array>& arrays) const
            -> std::vector<std::vector<float>> {
            const auto done = engine().evaluate(arrays);
            EXPECT_TRUE(done) << done.error();

            return arrays | std::views::transform([&](const ml::array& array) -> std::vector<float> {
                       return values_of<float>(array);
                   }) |
                   std::ranges::to<std::vector>();
        }
    };

    TEST_F(ml_sequences, attention_equals_pytorch_with_and_without_a_mask) {
        make_engine({}, {.narrow_float64 = true});
        if (!ready()) {
            return;
        }

        for (const auto& [dtype, error] : precisions) {
            for (const auto& [name, mask] : {
                     std::pair{"attention.open", std::optional<ml::array>{}},
                     std::pair{"attention.causal", std::optional{ml::causal_mask(6)}},
                 }) {
                SCOPED_TRACE(std::format("{} in {}", name, dtype));
                const auto named = [&](std::string_view key) -> std::string {
                    return std::format("{}.{}", name, key);
                };
                const auto query = stored(dtype, named("query"));
                const auto key = stored(dtype, named("key"));
                const auto value = stored(dtype, named("value"));

                const auto result = ml::attention(query, key, value, mask);
                const auto loss = ml::sum(result * stored(dtype, named("slope")));
                const auto slopes = ml::gradients(loss, {query, key, value});
                EXPECT_EQ(result.dtype(), dtype);
                expect_reference(result, named("result"), error);
                expect_reference(slopes[0], named("query_slope"), error);
                expect_reference(slopes[1], named("key_slope"), error);
                expect_reference(slopes[2], named("value_slope"), error);
            }
        }

        const auto query = stored(ml::dtype::float32, "attention.open.query");
        const auto key = stored(ml::dtype::float32, "attention.open.key");
        const auto value = stored(ml::dtype::float32, "attention.open.value");
        const auto visible = ml::range{.begin = 0, .end = 3};
        const auto places = array_of<std::uint32_t>(ml::dtype::uint32, {5}, std::array{0U, 1U, 2U, 3U, 4U});
        const auto hidden = values_of<float>(ml::attention(query, key, value, places < 3));
        const auto absent =
            values_of<float>(ml::attention(query, ml::slice(key, 2, visible), ml::slice(value, 2, visible)));
        ASSERT_EQ(hidden.size(), absent.size());
        for (auto i = 0uz; i < hidden.size(); i++) {
            EXPECT_NEAR(hidden[i], absent[i], 0x1p-20) << i;
        }

        const auto blind = array_of<std::uint32_t>(ml::dtype::uint32, {3, 1}, std::array{5U, 0U, 5U});
        const auto partly = ml::attention(query, key, value, places < blind);
        const auto slopes = ml::gradients(ml::sum(partly), {query, key, value});
        const auto numbers = values_of<float>(partly);
        const auto open = values_of<float>(ml::attention(query, key, value));
        const auto width = value.shape().extents().back();
        ASSERT_EQ(numbers.size(), open.size());
        for (auto i = 0uz; i < numbers.size(); i++) {
            const auto is_blind = i / width % 3 == 1;
            EXPECT_NEAR(numbers[i], is_blind ? 0 : open[i], 0x1p-20) << i;
        }
        for (const auto& slope : slopes) {
            EXPECT_TRUE(std::ranges::all_of(values_of<float>(slope),
                                            [](float number) -> bool { return std::isfinite(number); }));
        }

        const auto rows = [](std::uint64_t count, std::uint64_t width,
                             ml::dtype dtype = ml::dtype::float32) -> ml::array {
            return ml::full({count, width}, 1, dtype);
        };
        const auto queries = ml::full({2, 3, 4}, 1);
        const auto keys = ml::full({2, 5, 4}, 1);
        const auto mismatch = std::string_view{"queries as wide as the keys, and a value for each key"};
        const auto line = std::source_location::current().line() + 1;
        const auto narrow = ml::attention(rows(3, 4), rows(5, 6), rows(5, 2));
        const auto short_of_values = ml::attention(rows(3, 4), rows(5, 4), rows(4, 2));
        const auto flat = ml::attention(rows(3, 4), rows(5, 4), ml::full({5}, 1));
        const auto mixed = ml::attention(rows(3, 4), rows(5, 4, ml::dtype::float16), rows(5, 2));
        const auto whole = ml::attention(rows(3, 4, ml::dtype::int32), rows(5, 4), rows(5, 2));
        const auto unmasked = ml::attention(rows(3, 4), rows(5, 4), rows(5, 2), ml::causal_mask(3));
        const auto stacked = ml::attention(rows(3, 4), rows(5, 4), rows(5, 2), ml::full({7, 3, 5}, 1) > 0);
        const auto unsplit = ml::attention(queries, keys, keys, ml::full({2, 1, 3, 5}, 1) > 0);
        const auto failed = ml::attention(rows(3, 4), rows(5, 4), rows(5, 2), narrow);
        expect_refusal(narrow, ml::error_code::shape_mismatch, mismatch, line);
        expect_refusal(short_of_values, ml::error_code::shape_mismatch, mismatch, line + 1);
        expect_refusal(flat, ml::error_code::shape_mismatch, mismatch, line + 2);
        expect_refusal(mixed, ml::error_code::shape_mismatch,
                       "attention of float32 [3, 4] and float16 [5, 4]", line + 3);
        expect_refusal(whole, ml::error_code::no_kernel, "attention of int32 [3, 4]", line + 4);
        expect_refusal(unmasked, ml::error_code::shape_mismatch,
                       "attention of float32 [3, 4] and float32 [5, 4] and boolean [3, 3]", line + 5);
        expect_refusal(stacked, ml::error_code::shape_mismatch,
                       "boolean [7, 3, 5]: the mask does not broadcast to the scores, [3, 5]", line + 6);
        expect_refusal(unsplit, ml::error_code::shape_mismatch,
                       "boolean [2, 1, 3, 5]: the mask does not broadcast to the scores, [2, 3, 5]",
                       line + 7);
        expect_refusal(failed, ml::error_code::shape_mismatch, mismatch, line);
    }

    TEST_F(ml_sequences, recurrent_cells_equal_pytorch_over_35_steps) {
        make_engine({}, {.narrow_float64 = true});
        if (!ready()) {
            return;
        }

        for (const auto& wanted : precisions) {
            SCOPED_TRACE(ml::to_string(wanted.dtype));
            expect_reference_over_35_steps<ml::lstm>("lstm", wanted);
            expect_reference_over_35_steps<ml::gru>("gru", wanted);
        }

        auto random = std::mt19937{7};
        const auto lstm = ml::lstm::make(random, {.inputs = 3, .outputs = 16});
        const auto gru = ml::gru::make(random, {.inputs = 3, .outputs = 16});
        for (const auto& weight : {
                 lstm.input_weight,
                 lstm.state_weight,
                 lstm.input_bias,
                 lstm.state_bias,
                 gru.input_weight,
                 gru.state_weight,
                 gru.input_bias,
                 gru.state_bias,
             }) {
            const auto largest = first_of(ml::max(ml::absolute(weight)));
            EXPECT_LE(largest, 0.25F) << std::format("{}", weight.shape());
            EXPECT_GT(largest, 0.225F) << std::format("{}", weight.shape());
        }

        const auto state = ml::full({2, 16}, 1);
        const auto wide = ml::full({2, 5}, 1);
        const auto line = std::source_location::current().line() + 1;
        const auto of_lstm = lstm(wide, {.output = state, .cell = state});
        const auto of_gru = gru(wide, state);
        const auto of_wide_cell = lstm(ml::full({2, 3}, 1), {.output = state, .cell = wide});
        expect_refusal(of_lstm.output, ml::error_code::shape_mismatch, "5 columns do not fit 3 rows", line);
        expect_refusal(of_lstm.cell, ml::error_code::shape_mismatch, "5 columns do not fit 3 rows", line);
        expect_refusal(of_gru, ml::error_code::shape_mismatch, "5 columns do not fit 3 rows", line + 1);
        expect_refusal(of_wide_cell.output, ml::error_code::shape_mismatch, "do not broadcast", line + 2);
    }

    TEST_F(ml_sequences, sizes_that_no_layer_has_are_errors_at_the_callers_line) {
        constexpr auto huge = std::uint64_t{1} << 40U;

        auto random = std::mt19937{7};
        const auto line = std::source_location::current().line() + 1;
        auto linear = ml::linear::make(random, {.inputs = huge, .outputs = huge});
        auto lstm = ml::lstm::make(random, {.inputs = huge, .outputs = huge});
        auto gru = ml::gru::make(random, {.inputs = huge, .outputs = huge});
        const auto made = std::array{linear.parameters(), lstm.parameters(), gru.parameters()};
        for (auto index = std::uint32_t{}; index < made.size(); index++) {
            for (const auto& entry : made[index].entries()) {
                SCOPED_TRACE(entry.name);
                expect_refusal(entry.array, ml::error_code::shape_mismatch, "", line + index);
            }
        }
    }

    TEST_F(ml_sequences, layers_take_the_names_of_public_files) {
        make_engine();
        if (!ready()) {
            return;
        }

        auto random = std::mt19937{3};
        auto block = residual_block::make(random, 64, 128);
        auto places = ml::embedding::make(random, {.rows = 1024, .width = 768});
        auto last = ml::linear::make(random, {.inputs = 512, .outputs = 1000});
        auto layers = public_layers{
            .block = std::move(block),
            .norm = ml::layer_norm::make(768),
            .places = std::move(places),
            .last = std::move(last),
        };
        const auto largest = first_of(ml::max(ml::absolute(layers.last.weight)));
        EXPECT_LE(largest, 1 / std::sqrt(512.0F));
        EXPECT_GT(largest, 0.99F / std::sqrt(512.0F));
        EXPECT_NEAR(first_of(ml::mean(layers.places.weight * layers.places.weight)), 1, 0.01);

        const auto names = std::vector<std::pair<std::string, ml::shape>>{
            {"layer2.0.conv1.weight", {128, 64, 3, 3}},
            {"layer2.0.bn1.weight", {128}},
            {"layer2.0.bn1.bias", {128}},
            {"layer2.0.bn1.running_mean", {128}},
            {"layer2.0.bn1.running_var", {128}},
            {"layer2.0.conv2.weight", {128, 128, 3, 3}},
            {"layer2.0.bn2.weight", {128}},
            {"layer2.0.bn2.bias", {128}},
            {"layer2.0.bn2.running_mean", {128}},
            {"layer2.0.bn2.running_var", {128}},
            {"layer2.0.downsample.0.weight", {128, 64, 1, 1}},
            {"layer2.0.downsample.1.weight", {128}},
            {"layer2.0.downsample.1.bias", {128}},
            {"layer2.0.downsample.1.running_mean", {128}},
            {"layer2.0.downsample.1.running_var", {128}},
            {"h.0.ln_1.weight", {768}},
            {"h.0.ln_1.bias", {768}},
            {"wpe.weight", {1024, 768}},
            {"fc.weight", {1000, 512}},
            {"fc.bias", {1000}},
        };
        const auto first_value = [&](std::string_view name) -> float {
            const auto found = std::ranges::find(names, name, &std::pair<std::string, ml::shape>::first);
            return static_cast<float>(1000 * (1 + std::ranges::distance(names.begin(), found)));
        };

        auto file = ml::model{};
        for (const auto& [name, shape] : names) {
            ASSERT_TRUE(file.add(name, counted(shape, first_value(name))));
        }
        const auto untaken = std::vector<std::string>{
            "layer2.0.bn1.num_batches_tracked",
            "layer2.0.bn2.num_batches_tracked",
            "layer2.0.downsample.1.num_batches_tracked",
        };
        for (const auto& name : untaken) {
            ASSERT_TRUE(file.add(name, *ml::tensor::make(ml::dtype::int64, {})));
        }

        const auto left = ml::assign(layers.parameters(), file);
        ASSERT_TRUE(left) << left.error();
        EXPECT_EQ(*left, untaken);
        for (const auto& [name, array] : {
                 std::pair{"layer2.0.conv2.weight", layers.block.second.weight},
                 std::pair{"layer2.0.bn1.weight", layers.block.first_norm.weight},
                 std::pair{"layer2.0.bn1.bias", layers.block.first_norm.bias},
                 std::pair{"layer2.0.bn1.running_mean", layers.block.first_norm.statistics.mean},
                 std::pair{"layer2.0.bn1.running_var", layers.block.first_norm.statistics.variance},
                 std::pair{"layer2.0.downsample.0.weight", layers.block.shortcut.weight},
                 std::pair{"h.0.ln_1.weight", layers.norm.weight},
                 std::pair{"h.0.ln_1.bias", layers.norm.bias},
             }) {
            EXPECT_EQ(first_of(array), first_value(name)) << name;
        }

        auto hot = std::vector<float>(1024);
        hot[3] = 1;
        hot[512 + 511] = 1;
        const auto scores = values_of<float>(layers.last(array_of<float>(ml::dtype::float32, {2, 512}, hot)));
        ASSERT_EQ(scores.size(), 2000U);
        for (const auto& [row, input] : {std::pair{0U, 3U}, std::pair{1U, 511U}}) {
            for (const auto output : {0U, 1U, 999U}) {
                EXPECT_EQ(scores[(row * 1000) + output],
                          first_value("fc.weight") + static_cast<float>((output * 512) + input) +
                              first_value("fc.bias") + static_cast<float>(output));
            }
        }

        const auto wanted = std::array{5, 0, 1023, 5};
        const auto rows = layers.places(array_of<std::int32_t>(ml::dtype::int32, {2, 2}, wanted));
        EXPECT_EQ(rows.shape(), (ml::shape{2, 2, 768}));
        const auto numbers = values_of<float>(rows);
        ASSERT_EQ(numbers.size(), 4U * 768U);
        for (auto i = 0uz; i < wanted.size(); i++) {
            const auto begin = first_value("wpe.weight") + static_cast<float>(wanted[i] * 768);
            EXPECT_EQ(numbers[i * 768], begin);
            EXPECT_EQ(numbers[(i * 768) + 767], begin + 767);
        }

        auto plain = ml::linear::make(random, {.inputs = 2, .outputs = 3, .bias = false});
        const auto entries = plain.parameters();
        ASSERT_EQ(entries.entries().size(), 1U);
        EXPECT_EQ(entries.entries()[0].name, "weight");
        EXPECT_EQ(plain(ml::full({4, 5, 2}, 1)).shape(), (ml::shape{4, 5, 3}));
    }

    TEST_F(ml_sequences, two_losses_over_one_graph_give_the_slopes_of_two_runs) {
        make_engine();
        if (!ready()) {
            return;
        }

        auto random = std::mt19937{11};
        auto generator = perceptron::make(random, 3, 5);
        auto critic = perceptron::make(random, 5, 1);
        const auto location = std::source_location::current();
        const auto noise = ml::detail::drawn_within(random, {6, 3}, 1, location);
        const auto real = ml::detail::drawn_within(random, {6, 5}, 1, location);
        const auto judged = [&](const ml::array& pictures, double truth) -> ml::array {
            return ml::binary_cross_entropy(critic(pictures), ml::full({6, 1}, truth));
        };
        const auto loss_of_critic = [&](const ml::array& made) -> ml::array {
            return judged(real, 1) + judged(ml::detach(made), 0);
        };
        const auto slopes_of_generator = [&](const ml::array& made) -> std::vector<ml::array> {
            return ml::gradients(judged(made, 1), generator.parameters());
        };
        const auto slopes_of_critic = [&](const ml::array& made) -> std::vector<ml::array> {
            return ml::gradients(loss_of_critic(made), critic.parameters());
        };

        const auto made = generator(noise);
        auto together = slopes_of_generator(made);
        together.append_range(slopes_of_critic(made));
        const auto at_once = evaluated(together);

        auto apart = evaluated(slopes_of_generator(generator(noise)));
        apart.append_range(evaluated(slopes_of_critic(generator(noise))));

        ASSERT_EQ(at_once.size(), 8U);
        for (const auto& [slope, expected] : std::views::zip(at_once, apart)) {
            EXPECT_EQ(slope, expected);
            EXPECT_TRUE(std::ranges::any_of(slope, [](float value) -> bool { return value != 0; }));
        }
        for (const auto& slope : ml::gradients(loss_of_critic(generator(noise)), generator.parameters())) {
            EXPECT_TRUE(slope.error());
        }
    }
} // namespace
