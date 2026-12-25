#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;

namespace {
    using ml::detail::nodes::role;
    using ml::tests::without;

    constexpr auto infinity = std::numeric_limits<double>::infinity();
    constexpr auto no_number = std::numeric_limits<double>::quiet_NaN();

    struct figures {
        std::array<std::uint64_t, 4> extents{};
        std::vector<double> values{};
    };

    struct problem {
        bool is_transposed{false};
        ml::convolution_options options{};
        figures value{};
        figures weight{};
        std::optional<std::vector<double>> bias{};
        figures result{};
        figures slope{};
        figures value_slope{};
        figures weight_slope{};
        std::vector<double> bias_slope{};
    };

    struct outline {
        std::string_view name{};
        bool is_transposed{false};
        std::array<std::uint64_t, 4> value{};
        std::array<std::uint64_t, 4> weight{};
        ml::convolution_options options{};
    };

    template <typename CallableType> auto for_each_product(const problem& given, CallableType&& add) -> void {
        const auto [outputs, inputs, rows, columns] = given.weight.extents;
        const auto& options = given.options;
        const auto& [small, large] = given.is_transposed
                                         ? std::pair{given.value.extents, given.result.extents}
                                         : std::pair{given.result.extents, given.value.extents};
        const auto [pictures, small_channels, small_rows, small_columns] = small;
        const auto [same_pictures, large_channels, large_rows, large_columns] = large;
        for (auto i = 0uz; i < given.weight.values.size(); i++) {
            const auto output = i / columns / rows / inputs;
            const auto input = (i / columns / rows % inputs) + (output / (outputs / options.groups) * inputs);
            const auto down = (i / columns % rows * options.dilation[0]) - options.padding[0];
            const auto across = (i % columns * options.dilation[1]) - options.padding[1];
            for (auto line = 0uz; line < pictures * small_rows; line++) {
                const auto picture = line / small_rows;
                const auto row = line % small_rows;
                const auto large_row = (row * options.stride[0]) + down;
                if (large_row >= large_rows) {
                    continue;
                }

                const auto in_small = (((picture * small_channels) + output) * small_rows) + row;
                const auto in_large = (((picture * large_channels) + input) * large_rows) + large_row;
                for (auto j = 0uz; j < small_columns; j++) {
                    const auto large_column = (j * options.stride[1]) + across;
                    if (large_column >= large_columns) {
                        continue;
                    }

                    const auto at_small = (in_small * small_columns) + j;
                    const auto at_large = (in_large * large_columns) + large_column;
                    given.is_transposed ? add(at_small, i, at_large) : add(at_large, i, at_small);
                }
            }
        }
    }

    auto solved(problem given) -> problem {
        const auto [outputs, inputs, rows, columns] = given.weight.extents;
        const auto& options = given.options;
        const auto channels = given.is_transposed ? inputs * options.groups : outputs;

        auto& result = given.result;
        result.extents = {given.value.extents[0], channels};
        for (auto axis = 0uz; axis < 2; axis++) {
            const auto extent = given.value.extents[axis + 2];
            const auto reach = ((given.weight.extents[axis + 2] - 1) * options.dilation[axis]) + 1;
            const auto around = 2 * std::uint64_t{options.padding[axis]};
            result.extents[axis + 2] = given.is_transposed
                                           ? ((extent - 1) * options.stride[axis]) + reach - around
                                           : ((extent + around - reach) / options.stride[axis]) + 1;
        }

        const auto pixels = result.extents[2] * result.extents[3];
        result.values.resize(result.extents[0] * channels * pixels);
        for (auto i = 0uz; i < result.values.size(); i++) {
            result.values[i] = given.bias ? (*given.bias)[i / pixels % channels] : 0;
        }
        for_each_product(given, [&](std::size_t from, std::size_t weight, std::size_t onto) -> void {
            result.values[onto] += given.value.values[from] * given.weight.values[weight];
        });

        return given;
    }

    auto sloped(problem given) -> problem {
        given.value_slope = {
            .extents = given.value.extents,
            .values = std::vector<double>(given.value.values.size()),
        };
        given.weight_slope = {
            .extents = given.weight.extents,
            .values = std::vector<double>(given.weight.values.size()),
        };
        for_each_product(given, [&](std::size_t from, std::size_t weight, std::size_t onto) -> void {
            const auto slope = given.slope.values[onto];
            given.value_slope.values[from] += slope * given.weight.values[weight];
            given.weight_slope.values[weight] += slope * given.value.values[from];
        });

        const auto channels = given.slope.extents[1];
        const auto pixels = given.slope.extents[2] * given.slope.extents[3];
        given.bias_slope.assign(channels, 0);
        for (auto i = 0uz; i < given.slope.values.size(); i++) {
            given.bias_slope[i / pixels % channels] += given.slope.values[i];
        }

        return given;
    }

    auto drawn(const outline& given) -> problem {
        auto random = std::mt19937{7};
        const auto figures_in = [&](const std::array<std::uint64_t, 4>& extents) -> figures {
            auto result = figures{
                .extents = extents,
                .values = std::vector<double>(extents[0] * extents[1] * extents[2] * extents[3]),
            };
            std::ranges::generate(result.values,
                                  [&] -> double { return static_cast<double>(random() % 11) - 5; });

            return result;
        };

        const auto channels = given.weight[given.is_transposed ? 1 : 0] * given.options.groups;
        auto result = solved({
            .is_transposed = given.is_transposed,
            .options = given.options,
            .value = figures_in(given.value),
            .weight = figures_in(given.weight),
            .bias = figures_in({channels, 1, 1, 1}).values,
        });
        result.slope = figures_in(result.result.extents);

        return sloped(std::move(result));
    }

    auto fitted_to(ml::dtype dtype, problem given) -> problem {
        if (ml::bits(dtype) != 8) {
            return given;
        }

        const auto raise = [](std::vector<double>& values, double step) -> void {
            std::ranges::for_each(values, [&](double& value) -> void { value += step; });
        };
        if (dtype == ml::dtype::uint8) {
            raise(given.value.values, 250);
            raise(given.weight.values, 250);
        }
        if (given.bias) {
            const auto is_whole = dtype == ml::dtype::int8 || dtype == ml::dtype::uint8;
            raise(*given.bias, is_whole ? 1'000'000'007 : 70'000);
        }

        return solved(std::move(given));
    }

    auto times_powers_of_two(problem given, std::int32_t of_the_value, std::int32_t of_the_weight)
        -> problem {
        const auto multiply = [](std::vector<double>& values, std::int32_t power) -> void {
            for (auto& value : values) {
                value = std::ldexp(value, power);
            }
        };
        multiply(given.value.values, of_the_value);
        multiply(given.weight.values, of_the_weight);
        multiply(given.result.values, of_the_value + of_the_weight);
        if (given.bias) {
            multiply(*given.bias, of_the_value + of_the_weight);
        }
        multiply(given.slope.values, of_the_weight);
        multiply(given.value_slope.values, 2 * of_the_weight);
        multiply(given.weight_slope.values, of_the_value + of_the_weight);
        multiply(given.bias_slope, of_the_weight);

        return given;
    }

    auto spread_along(figures given, std::size_t axis) -> figures {
        auto inner = 1uz;
        for (const auto extent : given.extents | std::views::drop(axis + 1)) {
            inner *= extent;
        }
        for (auto i = 0uz; i < given.values.size(); i++) {
            given.values[i] = given.values[i - (i / inner % given.extents[axis] * inner)];
        }

        return given;
    }

    class ml_convolution : public ml::tests::engines {
      private:
        static auto _figures_of(const std::string& name) -> figures {
            const auto& tensor = reference().find(name)->get();

            auto result = figures{.values = doubles_of(tensor)};
            std::ranges::copy(tensor.shape().extents(), result.extents.begin());

            return result;
        }

      protected:
        static auto array_of(ml::dtype dtype, ml::shape shape, const std::vector<double>& values)
            -> ml::array {
            constexpr auto in_e4m3 = std::array{0x00U, 0x38U, 0x40U, 0x44U, 0x48U, 0x4AU};
            constexpr auto in_e5m2 = std::array{0x00U, 0x3CU, 0x40U, 0x42U, 0x44U, 0x45U};
            const auto is_float8 = dtype == ml::dtype::float8_e4m3 || dtype == ml::dtype::float8_e5m2;
            if (!is_float8 && dtype != ml::dtype::int8 && dtype != ml::dtype::uint8 &&
                dtype != ml::dtype::int32 && dtype != ml::dtype::uint32) {
                return numbers<double>(dtype, std::move(shape), values);
            }

            auto tensor = *ml::tensor::make(dtype, std::move(shape));
            const auto width = ml::bits(dtype) / 8;
            for (auto i = 0uz; i < values.size(); i++) {
                auto bits = static_cast<std::uint32_t>(static_cast<std::int64_t>(values[i]));
                if (is_float8) {
                    const auto& up_to_five = dtype == ml::dtype::float8_e4m3 ? in_e4m3 : in_e5m2;
                    const auto sign = values[i] < 0 ? 0x80U : 0U;
                    bits = up_to_five[static_cast<std::size_t>(std::abs(values[i]))] | sign;
                }
                std::memcpy(&tensor.bytes()[i * width], &bits, width);
            }

            return ml::array{std::move(tensor)};
        }

        static auto array_of(ml::dtype dtype, const figures& given) -> ml::array {
            const auto [pictures, channels, rows, columns] = given.extents;
            return array_of(dtype, {pictures, channels, rows, columns}, given.values);
        }

        static auto convolved(const problem& given, const ml::array& value, const ml::array& weight,
                              const std::optional<ml::array>& bias) -> ml::array {
            return given.is_transposed ? ml::convolve_transposed(value, weight, bias, given.options)
                                       : ml::convolve(value, weight, bias, given.options);
        }

        static auto behind_others(const ml::array& value) -> ml::array {
            const auto others = ml::slice(value, 0, {.begin = 0, .end = 1});
            const auto longer = ml::concatenate({others, value}, 0);
            return ml::slice(longer, 0, {.begin = 1, .end = longer.shape().extents()[0]});
        }

        static auto problem_of(std::uint32_t index) -> problem {
            const auto name = std::format("convolve.{}", index);
            const auto given = reference().find(name + ".options");
            const auto options = *given->get().values<std::uint32_t>();

            auto result = problem{
                .is_transposed = options[7] == 1,
                .options =
                    {
                        .stride = {options[0], options[1]},
                        .padding = {options[2], options[3]},
                        .dilation = {options[4], options[5]},
                        .groups = options[6],
                    },
                .value = _figures_of(name + ".value"),
                .weight = _figures_of(name + ".weight"),
                .result = _figures_of(name + ".result"),
                .slope = _figures_of(name + ".slope"),
                .value_slope = _figures_of(name + ".value_slope"),
                .weight_slope = _figures_of(name + ".weight_slope"),
            };
            if (const auto bias = reference().find(name + ".bias")) {
                result.bias = doubles_of(bias->get());
                result.bias_slope = doubles_of(reference().find(name + ".bias_slope")->get());
            }

            return result;
        }

        auto make_engine_on(bool matrices) -> void {
            if (matrices) {
                make_engine({}, {.prefer = ml::preference::matrices});
            } else {
                make_engine({without::matrices});
            }
        }

        [[nodiscard]] auto path_of(ml::dtype dtype, const problem& given) const -> ml::path {
            const auto narrow = given.options.multiply_in;
            if (given.options.groups == 1 && std::ranges::max(given.options.stride) < (1U << 28U) &&
                std::ranges::contains(built_matrices(), narrow.value_or(dtype))) {
                return ml::path::hardware;
            }

            return plain_path_of(dtype, given);
        }

        static auto plain_path_of(ml::dtype dtype, const problem& given) -> ml::path {
            return given.options.multiply_in || ml::bits(dtype) == 8 ? ml::path::converted
                                                                     : ml::path::generic;
        }

        [[nodiscard]] auto path_of_a_weights_slope(ml::dtype dtype, const problem& given) const -> ml::path {
            return tiles_slopes_of_weights ? path_of(dtype, given) : plain_path_of(dtype, given);
        }

        auto expect(const ml::array& result, const std::vector<double>& values, ml::path path) const -> void {
            EXPECT_EQ(engine().path(result), path);

            const auto found = read<double>(result);
            const auto expected = read<double>(array_of(result.dtype(), {values.size()}, values));
            ASSERT_EQ(found.size(), expected.size());
            const auto wrong = std::ranges::mismatch(found, expected, [](double left, double right) -> bool {
                return left == right || (std::isnan(left) && std::isnan(right));
            });
            EXPECT_TRUE(wrong.in1 == found.end()) << "element " << wrong.in1 - found.begin() << " is "
                                                  << *wrong.in1 << " and not " << *wrong.in2;
        }

        auto check(ml::dtype dtype, const problem& given, ml::path path) const -> void {
            const auto value = array_of(dtype, given.value);
            const auto weight = array_of(dtype, given.weight);
            const auto bias = given.bias.transform([&](const std::vector<double>& values) -> ml::array {
                return array_of(convolved(given, value, weight, {}).dtype(), {values.size()}, values);
            });
            {
                SCOPED_TRACE("behind other elements");
                expect(convolved(given, behind_others(value), behind_others(weight),
                                 bias.transform(behind_others)),
                       given.result.values, path);
            }

            for (const auto& order : {ml::axes{0, 1, 2, 3}, ml::axes{1, 0, 3, 2}}) {
                SCOPED_TRACE(std::format("parts of larger arrays in the order {}", order));
                const auto part_of_a_bias = bias.transform(
                    [](const ml::array& values) -> ml::array { return part_of_a_larger_one(values, {0}); });
                expect(convolved(given, part_of_a_larger_one(value, order),
                                 part_of_a_larger_one(weight, order), part_of_a_bias),
                       given.result.values, path);
            }

            SCOPED_TRACE("spread");
            const auto spread = [](const ml::array& array, std::int32_t axis) -> ml::array {
                return ml::broadcast(ml::slice(array, axis, {.begin = 0, .end = 1}), array.shape());
            };
            const auto spread_bias =
                bias.transform([&](const ml::array& values) -> ml::array { return spread(values, 0); });
            auto repeated = given;
            repeated.value = spread_along(given.value, 1);
            repeated.weight = spread_along(given.weight, 2);
            if (repeated.bias) {
                std::ranges::fill(*repeated.bias, repeated.bias->front());
            }
            expect(convolved(given, spread(value, 1), spread(weight, 2), spread_bias),
                   solved(std::move(repeated)).result.values, path);
        }

        auto check_slopes(ml::dtype dtype, const problem& given, ml::path path) const -> void {
            const auto value = array_of(dtype, given.value);
            const auto weight = array_of(dtype, given.weight);
            const auto slope = array_of(dtype, given.slope);
            const auto bias = given.bias.transform([&](const std::vector<double>& values) -> ml::array {
                return numbers<double>(dtype, {values.size()}, values);
            });
            const auto path_of_the_weights =
                path == ml::path::hardware ? path_of_a_weights_slope(dtype, given) : path;
            const auto expect_slopes = [&](const problem& expected, const ml::array& from,
                                           const ml::array& factor, const auto& loss_of) -> void {
                const auto result = convolved(given, from, factor, bias);
                const auto slopes = ml::gradients(loss_of(result), {factor, from, bias.value_or(from)});
                expect(slopes[0], expected.weight_slope.values, path_of_the_weights);
                expect(slopes[1], expected.value_slope.values, path);
                if (bias) {
                    EXPECT_EQ(read<double>(slopes[2]), rounded<double>(dtype, expected.bias_slope));
                }
            };

            const auto times_the_slope = [&](const ml::array& result) -> ml::array {
                return ml::sum(result * slope);
            };
            {
                SCOPED_TRACE("behind other elements");
                expect_slopes(given, behind_others(value), behind_others(weight), times_the_slope);
            }
            for (const auto& order : {ml::axes{0, 1, 2, 3}, ml::axes{1, 0, 3, 2}}) {
                SCOPED_TRACE(std::format("parts of larger arrays in the order {}", order));
                expect_slopes(given, part_of_a_larger_one(value, order), part_of_a_larger_one(weight, order),
                              times_the_slope);
            }

            SCOPED_TRACE("spread");
            auto repeated = given;
            repeated.value = spread_along(given.value, 1);
            std::ranges::fill(repeated.slope.values, 1);
            const auto first = ml::slice(value, 1, {.begin = 0, .end = 1});
            expect_slopes(sloped(std::move(repeated)), ml::broadcast(first, value.shape()), weight,
                          [](const ml::array& result) -> ml::array { return ml::sum(result); });
        }
    };

    TEST_F(ml_convolution, whole_numbers_equal_pytorch_in_every_dtype) {
        auto problems = std::vector<problem>{};
        for (auto index = 0U; index < 10; index++) {
            const auto& given = problems.emplace_back(problem_of(index));
            EXPECT_EQ(solved(given).result.values, given.result.values) << index;
        }

        problems.push_back(drawn({
            .is_transposed = true,
            .value = {1, 4, 1, 1},
            .weight = {4, 8, 4, 4},
            .options = {.stride = {1U << 29U, 1U << 29U}, .padding = {1, 1}},
        }));

        for (const auto with_matrices : {true, false}) {
            make_engine_on(with_matrices);
            if (!ready()) {
                return;
            }

            for (auto index = 0uz; index < problems.size(); index++) {
                for (const auto dtype : {
                         ml::dtype::float32,
                         ml::dtype::float16,
                         ml::dtype::bfloat16,
                         ml::dtype::float64,
                         ml::dtype::int8,
                         ml::dtype::uint8,
                         ml::dtype::float8_e4m3,
                         ml::dtype::float8_e5m2,
                     }) {
                    if (dtype == ml::dtype::float64 && !computes(ml::dtype::float64)) {
                        continue;
                    }

                    SCOPED_TRACE(std::format("case {} in {}", index, dtype));
                    const auto given = fitted_to(dtype, problems[index]);
                    check(dtype, given, path_of(dtype, given));
                }
            }

            SCOPED_TRACE("a sum past the end of an int32");
            const auto lowest = figures{
                .extents = {1, 139, 31, 31},
                .values = std::vector<double>(139uz * 31 * 31, -128),
            };
            const auto wrapped = solved({.value = lowest, .weight = lowest});
            const auto operand = array_of(ml::dtype::int8, lowest);
            expect(convolved(wrapped, operand, operand, {}), wrapped.result.values,
                   path_of(ml::dtype::int8, wrapped));
        }

        make_engine({without::float64}, {.narrow_float64 = true});
        if (!ready()) {
            return;
        }

        for (auto index = 0uz; index < problems.size(); index++) {
            SCOPED_TRACE(std::format("case {} in a narrowed float64", index));
            check(ml::dtype::float64, problems[index], ml::path::converted);
        }
    }

    TEST_F(ml_convolution, slopes_equal_pytorch_in_every_dtype) {
        auto problems = std::vector<problem>{};
        for (auto index = 0U; index < 10; index++) {
            const auto& given = problems.emplace_back(problem_of(index));
            const auto expected = sloped(given);
            EXPECT_EQ(expected.weight_slope.values, given.weight_slope.values) << index;
            EXPECT_EQ(expected.value_slope.values, given.value_slope.values) << index;
            EXPECT_TRUE(!given.bias || expected.bias_slope == given.bias_slope) << index;
        }

        for (const auto with_matrices : {true, false}) {
            make_engine_on(with_matrices);
            if (!ready()) {
                return;
            }

            for (auto index = 0uz; index < problems.size(); index++) {
                for (const auto dtype : ml::detail::floating_dtypes) {
                    if (dtype == ml::dtype::float64 && !computes(ml::dtype::float64)) {
                        continue;
                    }

                    SCOPED_TRACE(std::format("case {} in {}", index, dtype));
                    check_slopes(dtype, problems[index], path_of(dtype, problems[index]));
                }
                for (const auto& [dtype, narrow] : {
                         std::pair{ml::dtype::float32, ml::dtype::float8_e4m3},
                         std::pair{ml::dtype::bfloat16, ml::dtype::float8_e5m2},
                         std::pair{ml::dtype::float16, ml::dtype::int8},
                     }) {
                    SCOPED_TRACE(std::format("case {} of {} in {}", index, dtype, narrow));
                    auto given = problems[index];
                    given.options.multiply_in = narrow;
                    check_slopes(dtype, given, path_of(dtype, given));
                }
            }
        }

        make_engine({without::float64}, {.narrow_float64 = true});
        if (!ready()) {
            return;
        }

        for (auto index = 0uz; index < problems.size(); index++) {
            SCOPED_TRACE(std::format("case {} in a narrowed float64", index));
            check_slopes(ml::dtype::float64, problems[index], ml::path::converted);
        }
    }

    TEST_F(ml_convolution, a_slope_over_more_positions_than_one_chunk_is_exact) {
        constexpr auto outlines = std::array{
            outline{
                .name = "more than 128 chunks",
                .value = {2, 2, 98, 133},
                .weight = {2, 2, 2, 3},
            },
            outline{
                .name = "small pictures, several a chunk and fewer in the last",
                .value = {50, 3, 10, 25},
                .weight = {2, 3, 9, 9},
            },
        };

        for (const auto with_matrices : {true, false}) {
            make_engine_on(with_matrices);
            if (!ready()) {
                return;
            }

            for (const auto& outline : outlines) {
                const auto given = drawn(outline);
                for (const auto dtype : {ml::dtype::float32, ml::dtype::float16, ml::dtype::bfloat16}) {
                    SCOPED_TRACE(std::format("{} in {}", outline.name, dtype));
                    check_slopes(dtype, given, path_of(dtype, given));
                }
            }

            if (with_matrices && std::ranges::contains(built_matrices(), ml::dtype::int8)) {
                SCOPED_TRACE("more products than an int32 holds");
                const auto value = ml::full({1, 1, 8575, 32}, 127, ml::dtype::float32);
                const auto weight = ml::full({1, 1, 192, 17}, 1, ml::dtype::float32);
                const auto result = ml::convolve(value, weight, {}, {.multiply_in = ml::dtype::int8});
                expect(ml::gradients(ml::sum(result * 127), {weight})[0],
                       std::vector<double>(192uz * 17, 127.0 * 127 * 8384 * 16), ml::path::hardware);
            }
        }
    }

    TEST_F(ml_convolution, accuracy_keeps_what_one_long_sum_would_lose) {
        constexpr auto large = 0x1p24;
        constexpr auto lanes = std::uint64_t{64};
        constexpr auto channels = std::uint64_t{4096};
        constexpr auto rows = std::uint64_t{68};
        constexpr auto of_a_step = std::uint64_t{4};

        make_engine({}, {.prefer = ml::preference::accuracy});
        if (!ready()) {
            return;
        }

        const auto one_large = [&](std::uint64_t count, std::uint64_t of_a_kind) -> std::vector<double> {
            auto values = std::vector<double>(count, 1);
            std::ranges::fill_n(values.begin(), static_cast<std::ptrdiff_t>(of_a_step * of_a_kind), 0);
            std::ranges::fill_n(values.begin(), static_cast<std::ptrdiff_t>(of_a_kind), large);

            return values;
        };
        const auto expect_all = [&](const ml::array& array, double expected) -> void {
            const auto tensor = engine().read(array);
            ASSERT_TRUE(tensor) << tensor.error();
            for (const auto value : *tensor->values<float>()) {
                ASSERT_EQ(value, expected);
            }
        };

        const auto value = array_of(ml::dtype::float32, {1, channels, 1, 1}, one_large(channels, 1));
        const auto over_channels = large + channels - of_a_step;
        expect_all(ml::convolve(value, ml::full({3, channels, 1, 1}, 1), {}, {}), over_channels);
        expect_all(ml::convolve_transposed(value, ml::full({channels, 3, 1, 1}, 1), {}, {}), over_channels);

        const auto weight = ml::full({lanes, lanes, 3, 3}, 1);
        const auto made = ml::convolve(ml::full({1, lanes, rows + 2, lanes + 2}, 1), weight, {}, {});
        const auto slope = ml::broadcast(
            array_of(ml::dtype::float32, {1, 1, rows, lanes}, one_large(rows * lanes, lanes)), made.shape());
        expect_all(ml::gradients(ml::sum(made * slope), {weight})[0], lanes * (large + rows - of_a_step));
    }

    TEST_F(ml_convolution, multiply_in_reaches_values_far_below_the_types_range) {
        auto problems = std::vector<problem>{};
        for (auto index = 0U; index < 10; index++) {
            problems.push_back(times_powers_of_two(problem_of(index), -60, -50));
        }
        problems.push_back(times_powers_of_two(problem_of(0), 70, -60));
        problems.push_back(drawn({
            .value = {1, 1, 1, 1},
            .weight = {1, 1, 1, 1},
        }));
        auto& late = problems.emplace_back(drawn({
            .value = {1, 1, 2, 5000},
            .weight = {1, 1, 1, 1},
        }));
        late.value.values.back() = 64;
        late.slope.values.back() = 64;
        late = sloped(solved(std::move(late)));
        auto& nothing = problems.emplace_back(problems.front());
        std::ranges::fill(nothing.value.values, 0.0);
        nothing = sloped(solved(std::move(nothing)));

        const auto vanishing = times_powers_of_two(problem_of(0), -123, -113);
        auto beyond = solved({
            .value = {.extents = {1, 1, 2, 3}, .values = {0, 1, -2, 3, -4, 5}},
            .weight = {.extents = {1, 1, 1, 1}, .values = {3}},
        });
        beyond = times_powers_of_two(std::move(beyond), 100, 60);

        struct rounding {
            ml::dtype narrow;
            std::vector<double> value;
            std::vector<double> becomes;
        };
        const auto roundings = std::array{
            rounding{
                .narrow = ml::dtype::float16,
                .value = {8191, -8191, 2049, 2051, -2053, 0x3p-26},
                .becomes = {8192, -8192, 2048, 2052, -2052, 0x3p-26},
            },
            rounding{
                .narrow = ml::dtype::bfloat16,
                .value = {8191, -8191, 257, 259, -261, 0x3p-26},
                .becomes = {8192, -8192, 256, 260, -260, 0x3p-26},
            },
            rounding{
                .narrow = ml::dtype::float8_e4m3,
                .value = {8191, -8191, 17, 19, -21, 0x3p-4},
                .becomes = {8192, -8192, 16, 20, -20, 0x3p-4},
            },
            rounding{
                .narrow = ml::dtype::float8_e5m2,
                .value = {8191, -8191, 9, 11, -13, 0x3p-18},
                .becomes = {8192, -8192, 8, 12, -12, 0x3p-18},
            },
            rounding{
                .narrow = ml::dtype::int8,
                .value = {8191, -8191, 160, 224, -161, 192},
                .becomes = {8128, -8128, 128, 256, -192, 192},
            },
        };

        for (const auto with_matrices : {true, false}) {
            make_engine_on(with_matrices);
            if (!ready()) {
                return;
            }

            for (auto index = 0uz; index < problems.size(); index++) {
                for (const auto& [dtype, narrow] : {
                         std::pair{ml::dtype::float32, ml::dtype::float16},
                         std::pair{ml::dtype::float32, ml::dtype::bfloat16},
                         std::pair{ml::dtype::float32, ml::dtype::float8_e4m3},
                         std::pair{ml::dtype::float32, ml::dtype::float8_e5m2},
                         std::pair{ml::dtype::float32, ml::dtype::int8},
                         std::pair{ml::dtype::float64, ml::dtype::float16},
                     }) {
                    if (dtype == ml::dtype::float64 && !computes(ml::dtype::float64)) {
                        continue;
                    }

                    SCOPED_TRACE(std::format("case {} of {} in {}", index, dtype, narrow));
                    auto given = problems[index];
                    given.options.multiply_in = narrow;
                    check(dtype, given, path_of(dtype, given));
                    check_slopes(dtype, given, path_of(dtype, given));
                }
            }

            for (const auto& [narrow, value, becomes] : roundings) {
                SCOPED_TRACE(std::format("the ends of the range in {}", narrow));
                auto rounded_once = solved({
                    .value = {.extents = {1, 1, 1, 6}, .values = becomes},
                    .weight = {.extents = {1, 1, 1, 1}, .values = {3}},
                });
                rounded_once.value.values = value;
                for (auto given : {vanishing, beyond, rounded_once}) {
                    given.options.multiply_in = narrow;
                    expect(convolved(given, array_of(ml::dtype::float32, given.value),
                                     array_of(ml::dtype::float32, given.weight), {}),
                           given.result.values, path_of(ml::dtype::float32, given));
                }
            }
        }
    }

    TEST_F(ml_convolution, multiply_in_keeps_nan_and_infinity) {
        constexpr auto outlines = std::array{
            outline{
                .name = "forward, two rows of taps beside the picture",
                .value = {1, 17, 5, 19},
                .weight = {3, 17, 3, 3},
                .options = {.stride = {1, 2}, .padding = {3, 1}, .dilation = {4, 1}},
            },
            outline{
                .name = "transposed",
                .is_transposed = true,
                .value = {1, 17, 5, 6},
                .weight = {17, 3, 4, 7},
                .options = {.stride = {5, 2}, .padding = {1, 1}},
            },
        };

        for (const auto with_matrices : {true, false}) {
            make_engine_on(with_matrices);
            if (!ready()) {
                return;
            }

            for (const auto& outline : outlines) {
                for (const auto& [dtype, given, becomes] : {
                         std::tuple{ml::dtype::float32, infinity, infinity},
                         std::tuple{ml::dtype::float32, no_number, no_number},
                         std::tuple{ml::dtype::float64, 1e300, infinity},
                     }) {
                    if (dtype == ml::dtype::float64 && !computes(ml::dtype::float64)) {
                        continue;
                    }

                    for (const auto narrow : {
                             ml::dtype::float16,
                             ml::dtype::bfloat16,
                             ml::dtype::float8_e4m3,
                             ml::dtype::float8_e5m2,
                             ml::dtype::int8,
                         }) {
                        SCOPED_TRACE(
                            std::format("{} with a {} of {} in {}", outline.name, given, dtype, narrow));
                        auto problem = drawn(outline);
                        problem.options.multiply_in = narrow;
                        const auto is_scaled = narrow != ml::dtype::bfloat16;
                        const auto in_the_weight = is_scaled && outline.is_transposed;
                        auto& operand = in_the_weight ? problem.weight : problem.value;
                        const auto [pictures, channels, rows, columns] = operand.extents;
                        const auto place = (((16 * rows) + 2) * columns) + 3;
                        operand.values[place] = given;
                        const auto from = array_of(dtype, problem.value);
                        const auto weight = array_of(dtype, problem.weight);
                        operand.values[place] = becomes;
                        if (is_scaled) {
                            std::ranges::fill(operand.values, no_number);
                        }
                        problem = sloped(solved(std::move(problem)));
                        if (narrow == ml::dtype::int8) {
                            auto& slope = in_the_weight ? problem.value_slope : problem.weight_slope;
                            std::ranges::fill(problem.result.values, no_number);
                            std::ranges::fill(slope.values, no_number);
                        }

                        const auto bias = numbers<double>(dtype, {problem.bias->size()}, *problem.bias);
                        const auto result = convolved(problem, from, weight, bias);
                        const auto slopes =
                            ml::gradients(ml::sum(result * array_of(dtype, problem.slope)), {weight, from});
                        expect(result, problem.result.values, path_of(dtype, problem));
                        expect(slopes[0], problem.weight_slope.values,
                               path_of_a_weights_slope(dtype, problem));
                        expect(slopes[1], problem.value_slope.values, path_of(dtype, problem));
                    }
                }
            }
        }
    }

    TEST_F(ml_convolution, every_matrix_type_the_device_lists_takes_the_hardware_path) {
        constexpr auto outlines = std::array{
            outline{
                .name = "rows of 24 pixels",
                .value = {2, 5, 3, 24},
                .weight = {18, 5, 3, 3},
                .options = {.padding = {1, 1}},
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
                .name = "2048 pixels and more of each phase",
                .is_transposed = true,
                .value = {1, 18, 46, 45},
                .weight = {18, 3, 4, 4},
                .options = {.stride = {2, 2}, .padding = {1, 1}},
            },
            outline{
                .name = "a stride wider than the kernel",
                .value = {1, 17, 9, 71},
                .weight = {18, 17, 1, 2},
                .options = {.stride = {2, 4}},
            },
            outline{
                .name = "225 phases, 15 of them with a tap",
                .is_transposed = true,
                .value = {1, 3, 6, 5},
                .weight = {3, 18, 3, 5},
                .options = {.stride = {9, 25}, .padding = {1, 1}, .dilation = {3, 5}},
            },
            outline{
                .name = "taps further apart than the pixels of a tile",
                .value = {2, 17, 37, 53},
                .weight = {3, 17, 3, 2},
                .options = {.padding = {3, 4}, .dilation = {5, 20}},
            },
            outline{
                .name = "more taps and channels than fit in shared memory",
                .value = {1, 33, 65, 51},
                .weight = {1, 33, 65, 35},
            },
            outline{
                .name = "a row of taps that does not fit in shared memory",
                .value = {1, 2, 2, 2102},
                .weight = {1, 2, 2, 2100},
            },
            outline{
                .name = "phases whose last band has no rows of taps left",
                .is_transposed = true,
                .value = {2, 17, 3, 3},
                .weight = {17, 1, 65, 35},
                .options = {.stride = {2, 1}, .dilation = {2, 1}},
            },
            outline{
                .name = "phases whose last band has no columns of taps left",
                .is_transposed = true,
                .value = {1, 17, 3, 3},
                .weight = {17, 1, 2, 2101},
                .options = {.stride = {1, 2}, .dilation = {1, 2}},
            },
            outline{
                .name = "an odd number of shares of the outputs",
                .value = {1, 3, 9, 20},
                .weight = {130, 3, 3, 3},
            },
            outline{
                .name = "rows of a stride that the dilation does not divide",
                .value = {1, 3, 40, 32},
                .weight = {5, 3, 3, 3},
                .options = {.stride = {3, 1}, .padding = {2, 1}, .dilation = {2, 1}},
            },
            outline{
                .name = "a stride beyond all rows of taps",
                .value = {1, 3, 40, 21},
                .weight = {5, 3, 3, 3},
                .options = {.stride = {5, 1}, .padding = {1, 0}},
            },
            outline{
                .name = "phases too far apart for one box in shared memory",
                .is_transposed = true,
                .value = {1, 3, 2, 3},
                .weight = {3, 33, 2, 2},
                .options = {.stride = {2, 3}, .padding = {1, 2}, .dilation = {101, 101}},
            },
        };

        make_engine_on(true);
        if (!ready()) {
            return;
        }
        const auto listed = built_matrices();
        if (listed.empty()) {
            GTEST_SKIP() << "the device lists no matrices in a shape that was built";
        }

        const auto has_sixteen = side_of_matrices() >= 16;
        for (const auto& outline : outlines) {
            const auto given = drawn(outline);
            const auto is_first = outline.name == outlines.front().name;
            for (const auto dtype : listed) {
                if (ml::bits(dtype) == 8 && !has_sixteen && !is_first) {
                    continue;
                }

                SCOPED_TRACE(std::format("{} in {}", outline.name, dtype));
                check(dtype, fitted_to(dtype, given), ml::path::hardware);
                if (dtype == ml::dtype::uint8) {
                    continue;
                }

                auto multiplied = given;
                if (ml::bits(dtype) == 8) {
                    multiplied.options.multiply_in = dtype;
                }
                check_slopes(multiplied.options.multiply_in ? ml::dtype::float32 : dtype, multiplied,
                             ml::path::hardware);
            }
        }
        for (const auto dtype : listed) {
            std::cout << std::format("hardware convolve of {}\n", dtype);
        }
    }

    TEST_F(ml_convolution, an_infinity_stays_where_its_taps_are) {
        constexpr auto outlines = std::array{
            outline{
                .name = "forward",
                .value = {1, 17, 9, 19},
                .weight = {3, 17, 3, 3},
                .options = {.stride = {2, 2}, .padding = {1, 1}},
            },
            outline{
                .name = "transposed",
                .is_transposed = true,
                .value = {1, 17, 5, 6},
                .weight = {17, 3, 4, 4},
                .options = {.stride = {2, 2}, .padding = {1, 1}},
            },
        };

        for (const auto with_matrices : {true, false}) {
            make_engine_on(with_matrices);
            if (!ready()) {
                return;
            }

            for (const auto& outline : outlines) {
                auto problem = drawn(outline);
                std::ranges::replace(problem.weight.values, 0.0, 3.0);
                problem.value.values[16 * outline.value[2] * outline.value[3]] = infinity;
                problem.value.values.back() = infinity;
                problem = solved(std::move(problem));

                for (const auto dtype : {ml::dtype::float32, ml::dtype::float16, ml::dtype::bfloat16}) {
                    SCOPED_TRACE(std::format("{} in {}", outline.name, dtype));
                    check(dtype, problem, path_of(dtype, problem));
                }
            }

            for (const auto& [name, picture] : {
                     std::pair{std::string_view{"an infinite value"}, &problem::value},
                     std::pair{std::string_view{"an infinite slope"}, &problem::slope},
                 }) {
                auto given = drawn({
                    .value = {1, 17, 9, 19},
                    .weight = {3, 17, 3, 3},
                    .options = {.stride = {2, 2}},
                });
                (given.*picture).values.back() = infinity;
                given = sloped(std::move(given));
                for (const auto dtype : {ml::dtype::float32, ml::dtype::float16, ml::dtype::bfloat16}) {
                    SCOPED_TRACE(std::format("slopes of {} in {}", name, dtype));
                    check_slopes(dtype, given, path_of(dtype, given));
                }
            }
        }
    }

    TEST_F(ml_convolution, more_pixels_than_one_axis_of_groups_takes_are_all_computed) {
        make_engine_on(true);
        if (!ready()) {
            return;
        }

        const auto check_dense = [&](ml::dtype dtype, const outline& outline) -> void {
            SCOPED_TRACE(std::format("{} by {} pixels in {}", outline.value[2], outline.value[3], dtype));
            const auto given = drawn(outline);
            const auto bias = numbers<double>(dtype, {given.bias->size()}, *given.bias);
            expect(convolved(given, array_of(dtype, given.value), array_of(dtype, given.weight), bias),
                   given.result.values, path_of(dtype, given));
        };
        check_dense(ml::dtype::float32, {
                                            .value = {1, 1, 1, (65535 * 64) + 8},
                                            .weight = {1, 1, 1, 2},
                                        });
        check_dense(ml::dtype::float32, {
                                            .is_transposed = true,
                                            .value = {33, 1, 2, 2},
                                            .weight = {1, 1, 1, 1},
                                            .options = {.stride = {255, 258}},
                                        });

        auto wide = drawn({
            .value = {1, 1025, 1, 1},
            .weight = {4097, 1025, 1, 1},
        });
        wide.bias.reset();
        wide.weight.values.back() = 1024;
        wide = sloped(solved(std::move(wide)));
        const auto value = array_of(ml::dtype::float32, wide.value);
        const auto weight = array_of(ml::dtype::float32, wide.weight);
        const auto slope = array_of(ml::dtype::float32, wide.slope);
        const auto loss = ml::sum(convolved(wide, value, weight, {}) * slope);
        expect(ml::gradients(loss, {weight})[0], wide.weight_slope.values,
               path_of_a_weights_slope(ml::dtype::float32, wide));
        wide.options.multiply_in = ml::dtype::float16;
        expect(convolved(wide, value, weight, {}), wide.result.values, path_of(ml::dtype::float32, wide));

        for (const auto dtype : built_matrices() | std::views::filter([](ml::dtype listed) -> bool {
                                    return ml::bits(listed) == 16;
                                })) {
            check_dense(dtype, {
                                   .is_transposed = true,
                                   .value = {2, 1, 2, 2},
                                   .weight = {1, 1, 1, 1},
                                   .options = {.stride = {1449, 1451}},
                               });
        }
    }
} // namespace
