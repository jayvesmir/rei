#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <ranges>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/tests/support.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/engine.hpp"
#include "rei/ml/vk/kernels/convolve.hpp"
#include "rei/ml/vk/kernels/convolve_tiles.hpp"
#include "rei/ml/vk/kernels/correlate.hpp"
#include "rei/ml/vk/kernels/correlate_tiles.hpp"
#include "rei/ml/vk/support.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    using gpu::vk::component_type;
    using gpu::vk::feature;
    using ml::detail::nodes::role;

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
        static auto _numbers_of(const ml::tensor_view& tensor) -> std::vector<double> {
            if (const auto bytes = tensor.values<std::int8_t>()) {
                return std::ranges::to<std::vector<double>>(*bytes);
            }

            return std::ranges::to<std::vector<double>>(*tensor.values<std::int16_t>());
        }

        static auto _figures_of(const std::string& name) -> figures {
            const auto& tensor = reference().find(name)->get();

            auto result = figures{.values = _numbers_of(tensor)};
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
                result.bias = _numbers_of(bias->get());
                result.bias_slope = _numbers_of(reference().find(name + ".bias_slope")->get());
            }

            return result;
        }

        [[nodiscard]] auto path_of(ml::dtype dtype, const problem& given) const -> ml::path {
            const auto narrow = given.options.multiply_in;
            if (device().has(feature::cooperative_matrix_khr) && given.options.groups == 1 &&
                std::ranges::max(given.options.stride) < (1U << 28U) &&
                std::ranges::contains(built_matrices(), narrow.value_or(dtype))) {
                return ml::path::hardware;
            }

            return narrow || ml::bits(dtype) == 8 ? ml::path::converted : ml::path::generic;
        }

        [[nodiscard]] auto numbers_in(const ml::array& array) const -> std::vector<double> {
            switch (array.dtype()) {
            case ml::dtype::int32:
                return std::ranges::to<std::vector<double>>(values_of<std::int32_t>(array));
            case ml::dtype::uint32:
                return std::ranges::to<std::vector<double>>(values_of<std::uint32_t>(array));
            default:
                return read<double>(array);
            }
        }

        auto expect(const ml::array& result, const std::vector<double>& values, ml::path path) const -> void {
            EXPECT_EQ(engine().path(result), path);

            const auto found = numbers_in(result);
            const auto expected = numbers_in(array_of(result.dtype(), {values.size()}, values));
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
            const auto expect_slopes = [&](const problem& expected, const ml::array& from,
                                           const ml::array& factor, const auto& loss_of) -> void {
                const auto result = convolved(given, from, factor, bias);
                const auto slopes = ml::gradients(loss_of(result), {factor, from, bias.value_or(from)});
                expect(slopes[0], expected.weight_slope.values, path);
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
            with_matrices ? make_engine() : make_engine({feature::cooperative_matrix_khr});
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
                    if (dtype == ml::dtype::float64 && !device().has(feature::shader_float64)) {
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

        make_engine({feature::shader_float64}, {.narrow_float64 = true});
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
            with_matrices ? make_engine() : make_engine({feature::cooperative_matrix_khr});
            if (!ready()) {
                return;
            }

            for (auto index = 0uz; index < problems.size(); index++) {
                for (const auto dtype :
                     {ml::dtype::float32, ml::dtype::float16, ml::dtype::bfloat16, ml::dtype::float64}) {
                    if (dtype == ml::dtype::float64 && !device().has(feature::shader_float64)) {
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

        make_engine({feature::shader_float64}, {.narrow_float64 = true});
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
            with_matrices ? make_engine() : make_engine({feature::cooperative_matrix_khr});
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

        make_engine({}, {.prefer = ml::vk::preference::accuracy});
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
            with_matrices ? make_engine() : make_engine({feature::cooperative_matrix_khr});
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
                    if (dtype == ml::dtype::float64 && !device().has(feature::shader_float64)) {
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
            with_matrices ? make_engine() : make_engine({feature::cooperative_matrix_khr});
            if (!ready()) {
                return;
            }

            for (const auto& outline : outlines) {
                for (const auto& [dtype, given, becomes] : {
                         std::tuple{ml::dtype::float32, infinity, infinity},
                         std::tuple{ml::dtype::float32, no_number, no_number},
                         std::tuple{ml::dtype::float64, 1e300, infinity},
                     }) {
                    if (dtype == ml::dtype::float64 && !device().has(feature::shader_float64)) {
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
                        expect(slopes[0], problem.weight_slope.values, path_of(dtype, problem));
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

        make_engine();
        if (!ready()) {
            return;
        }
        const auto listed = built_matrices();
        if (listed.empty()) {
            GTEST_SKIP() << "the device lists no matrices in a shape that was built";
        }

        const auto has_sixteen = std::ranges::contains(*device().cooperative_matrices(), 16U,
                                                       &gpu::vk::cooperative_matrix_properties::rows);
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

    TEST_F(ml_convolution, the_choice_follows_from_the_facts_alone) {
        using tiled = ml::vk::kernels::convolve_tiles::variant;
        using plain = ml::vk::kernels::convolve::variant;
        using summed_tiles = ml::vk::kernels::correlate_tiles::variant;
        using summed = ml::vk::kernels::correlate::variant;

        const auto entry = [](std::uint32_t size, component_type element,
                              component_type total) -> gpu::vk::cooperative_matrix_properties {
            return {
                .rows = size,
                .columns = size,
                .inner = size,
                .left = element,
                .right = element,
                .addend = total,
                .result = total,
                .saturating = false,
                .scope = gpu::vk::scope::subgroup,
            };
        };
        const auto choose = [](const ml::vk::detail::facts& facts, ml::dtype dtype,
                               const outline& given) -> ml::vk::detail::chosen {
            const auto zeros = [&](const std::array<std::uint64_t, 4>& extents) -> ml::array {
                return ml::detail::operation::make(ml::detail::nodes::full{.bits = 0}, {}, dtype,
                                                   {extents[0], extents[1], extents[2], extents[3]},
                                                   std::source_location::current());
            };
            const auto node = ml::detail::nodes::convolve{
                .target = given.is_transposed ? role::first : role::result,
                .options = given.options,
            };
            return ml::vk::detail::choose(facts, node,
                                          convolved(
                                              {
                                                  .is_transposed = given.is_transposed,
                                                  .options = given.options,
                                              },
                                              zeros(given.value), zeros(given.weight), {}));
        };
        const auto expect_choice = [](const ml::vk::detail::chosen& chosen, ml::path path, auto variant,
                                      std::optional<std::uint32_t> lanes) -> void {
            ASSERT_TRUE(chosen) << chosen.error();
            EXPECT_EQ(chosen->path, path);
            EXPECT_EQ(chosen->variant, std::to_underlying(variant));
            EXPECT_EQ(chosen->lanes, lanes);
        };

        auto rdna4 = ml::vk::detail::facts{
            .features = ml::vk::engine::features(),
            .subgroups = {.min = 32, .max = 64, .selectable = true},
            .largest_buffer = std::uint64_t{1} << 32U,
        };
        for (const auto element : {component_type::float16, component_type::bfloat16}) {
            rdna4.matrices.push_back(entry(16, element, element));
            rdna4.matrices.push_back(entry(16, element, component_type::float32));
        }
        rdna4.matrices.push_back(entry(16, component_type::float8_e4m3, component_type::float32));
        rdna4.matrices.push_back(entry(16, component_type::float8_e5m2, component_type::float32));
        rdna4.matrices.push_back(entry(16, component_type::sint8, component_type::sint32));
        rdna4.matrices.push_back(entry(16, component_type::uint8, component_type::uint32));

        constexpr auto small = outline{
            .name = "2016 pixels",
            .value = {1, 3, 32, 63},
            .weight = {5, 3, 3, 3},
            .options = {.padding = {1, 1}},
        };
        constexpr auto large = outline{
            .name = "2048 pixels",
            .value = {1, 3, 32, 64},
            .weight = {5, 3, 3, 3},
            .options = {.padding = {1, 1}},
        };
        for (const auto& [dtype, low, tall, without_matrices] : {
                 std::tuple{ml::dtype::float16, tiled::float16_16, tiled::float16_16_tall,
                            plain::float16_generic},
                 std::tuple{ml::dtype::bfloat16, tiled::bfloat16_16, tiled::bfloat16_16_tall,
                            plain::bfloat16},
                 std::tuple{ml::dtype::float8_e4m3, tiled::float8_e4m3_16, tiled::float8_e4m3_16_tall,
                            plain::float32},
                 std::tuple{ml::dtype::float8_e5m2, tiled::float8_e5m2_16, tiled::float8_e5m2_16_tall,
                            plain::float32},
                 std::tuple{ml::dtype::int8, tiled::int8_16, tiled::int8_16_tall, plain::int32},
                 std::tuple{ml::dtype::uint8, tiled::uint8_16, tiled::uint8_16_tall, plain::int32},
             }) {
            SCOPED_TRACE(ml::to_string(dtype));
            const auto off_matrices = ml::bits(dtype) == 8 ? ml::path::converted : ml::path::generic;
            for (const auto& [given, variant, lanes] : {
                     std::tuple{small, low, 32U},
                     std::tuple{large, tall, 64U},
                     std::tuple{outline{
                                    .name = "2048 pixels in a batch",
                                    .value = {8, 3, 16, 16},
                                    .weight = {5, 3, 1, 1},
                                },
                                tall, 64U},
                     std::tuple{outline{
                                    .name = "a stride",
                                    .value = {1, 3, 128, 128},
                                    .weight = {5, 3, 3, 3},
                                    .options = {.stride = {1, 2}},
                                },
                                low, 32U},
                     std::tuple{outline{
                                    .name = "2048 pixels of each phase",
                                    .is_transposed = true,
                                    .value = {1, 3, 32, 64},
                                    .weight = {3, 5, 4, 4},
                                    .options = {.stride = {2, 2}, .padding = {1, 1}},
                                },
                                tall, 64U},
                     std::tuple{outline{
                                    .name = "fewer pixels of each phase",
                                    .is_transposed = true,
                                    .value = {1, 3, 32, 63},
                                    .weight = {3, 5, 4, 4},
                                    .options = {.stride = {2, 2}, .padding = {1, 1}},
                                },
                                low, 32U},
                 }) {
                SCOPED_TRACE(given.name);
                expect_choice(choose(rdna4, dtype, given), ml::path::hardware, variant, {lanes});
            }

            auto needed = std::ranges::to<std::vector>(*ml::vk::matrix_features(dtype));
            needed.push_back(feature::vulkan_memory_model_device_scope);
            for (const auto missing : needed) {
                SCOPED_TRACE(std::to_underlying(missing));
                auto without = rdna4;
                std::erase(without.features, missing);
                const auto chosen = choose(without, dtype, large);
                EXPECT_TRUE(!chosen || chosen->path == off_matrices);
            }

            auto unscoped = rdna4;
            std::erase(unscoped.features, feature::vulkan_memory_model_device_scope);
            expect_choice(choose(unscoped, dtype, large), off_matrices, without_matrices, {});
            auto unlisted = rdna4;
            unlisted.matrices.clear();
            expect_choice(choose(unlisted, dtype, large), off_matrices, without_matrices, {});
            const auto two_groups = outline{
                .value = {1, 6, 32, 64},
                .weight = {4, 3, 3, 3},
                .options = {.groups = 2},
            };
            expect_choice(choose(rdna4, dtype, two_groups), off_matrices, without_matrices, {});
        }

        for (const auto axis : {0uz, 1uz}) {
            auto given = outline{
                .is_transposed = true,
                .value = {1, 3, 1, 1},
                .weight = {3, 5, 4, 4},
            };
            given.options.stride[axis] = (1U << 28U) - 1;
            expect_choice(choose(rdna4, ml::dtype::float16, given), ml::path::hardware, tiled::float16_16,
                          {32});
            given.options.stride[axis]++;
            expect_choice(choose(rdna4, ml::dtype::float16, given), ml::path::generic, plain::float16_generic,
                          {});
        }

        for (const auto& [outputs, tiles] : {std::pair{16U, 1U}, std::pair{17U, 2U}, std::pair{33U, 4U}}) {
            SCOPED_TRACE(outputs);
            const auto given = outline{
                .value = {1, 5, 8, 8},
                .weight = {outputs, 5, 3, 3},
            };
            for (const auto dtype : {ml::dtype::float16, ml::dtype::int8}) {
                auto facts = rdna4;
                facts.largest_buffer = std::uint64_t{tiles} * 3 * 3 * 16 * 16 * ml::bits(dtype) / 8;
                EXPECT_EQ(choose(facts, dtype, given)->path, ml::path::hardware);
                facts.largest_buffer--;
                EXPECT_NE(choose(facts, dtype, given)->path, ml::path::hardware);
            }
        }

        auto narrow = rdna4;
        narrow.subgroups = {.min = 32, .max = 32, .selectable = false};
        expect_choice(choose(narrow, ml::dtype::float16, large), ml::path::hardware, tiled::float16_16_tall,
                      {32});
        narrow.subgroups = {.min = 8, .max = 32, .selectable = false};
        expect_choice(choose(narrow, ml::dtype::float16, large), ml::path::generic, plain::float16_generic,
                      {});

        auto lavapipe = rdna4;
        lavapipe.subgroups = {.min = 8, .max = 8, .selectable = true};
        lavapipe.matrices = {
            entry(8, component_type::float16, component_type::float16),
            entry(8, component_type::float16, component_type::float32),
            entry(8, component_type::sint8, component_type::sint32),
            entry(8, component_type::uint8, component_type::uint32),
        };
        expect_choice(choose(lavapipe, ml::dtype::float16, large), ml::path::hardware, tiled::float16_8, {8});
        expect_choice(choose(lavapipe, ml::dtype::bfloat16, large), ml::path::generic, plain::bfloat16, {});
        expect_choice(choose(lavapipe, ml::dtype::int8, large), ml::path::hardware, tiled::int8_8, {8});
        expect_choice(choose(lavapipe, ml::dtype::uint8, large), ml::path::hardware, tiled::uint8_8, {8});
        auto both_sizes = lavapipe;
        both_sizes.matrices.append_range(rdna4.matrices);
        for (const auto& [dtype, variant] : {
                 std::pair{ml::dtype::float16, tiled::float16_16},
                 std::pair{ml::dtype::int8, tiled::int8_16},
                 std::pair{ml::dtype::uint8, tiled::uint8_16},
             }) {
            expect_choice(choose(both_sizes, dtype, small), ml::path::hardware, variant, {8});
        }

        expect_choice(choose(rdna4, ml::dtype::float32, large), ml::path::generic, plain::float32, {});
        expect_choice(choose(rdna4, ml::dtype::float64, large), ml::path::generic, plain::float64, {});
        expect_choice(choose({.narrow_float64 = true}, ml::dtype::float64, large), ml::path::converted,
                      plain::float64_narrowed, {});

        const auto refuses = [](const ml::vk::detail::chosen& chosen, ml::error_code code) -> bool {
            return !chosen && chosen.error().code() == code;
        };
        for (const auto& [narrow, tall, of_eight] : {
                 std::tuple{ml::dtype::float16, tiled::float16_16_tall_to_float32,
                            std::optional{tiled::float16_8_to_float32}},
                 std::tuple{ml::dtype::bfloat16, tiled::bfloat16_16_tall_to_float32, std::optional<tiled>{}},
                 std::tuple{ml::dtype::float8_e4m3, tiled::float8_e4m3_16_tall, std::optional<tiled>{}},
                 std::tuple{ml::dtype::float8_e5m2, tiled::float8_e5m2_16_tall, std::optional<tiled>{}},
                 std::tuple{ml::dtype::int8, tiled::int8_16_tall_to_float32,
                            std::optional{tiled::int8_8_to_float32}},
             }) {
            auto multiplied = large;
            multiplied.options.multiply_in = narrow;
            for (const auto dtype : {ml::dtype::float32, ml::dtype::float64}) {
                SCOPED_TRACE(std::format("{} in {}", dtype, narrow));
                expect_choice(choose(rdna4, dtype, multiplied), ml::path::hardware, tall, {64});
                const auto on_eight = choose(lavapipe, dtype, multiplied);
                of_eight ? expect_choice(on_eight, ml::path::hardware, *of_eight, {8})
                         : expect_choice(on_eight, ml::path::converted, plain::float32, {});
                expect_choice(choose(both_sizes, dtype, multiplied), ml::path::hardware, tall, {8});

                auto unlisted = rdna4;
                unlisted.matrices.clear();
                expect_choice(choose(unlisted, dtype, multiplied), ml::path::converted, plain::float32, {});
                EXPECT_TRUE(refuses(choose({}, dtype, multiplied), ml::error_code::no_kernel));
            }

            if (ml::bits(narrow) == 8) {
                auto wordless = rdna4;
                std::erase(wordless.features, feature::storage_buffer16_bit_access);
                EXPECT_TRUE(
                    refuses(choose(wordless, ml::dtype::float16, multiplied), ml::error_code::no_kernel));
            }
        }
        for (const auto& [given, fits] : {
                 std::pair{outline{
                               .name = "132,618 products",
                               .value = {1, 138, 31, 31},
                               .weight = {1, 138, 31, 31},
                           },
                           true},
                 std::pair{outline{
                               .name = "133,579 products",
                               .value = {1, 139, 31, 31},
                               .weight = {1, 139, 31, 31},
                           },
                           false},
                 std::pair{outline{
                               .name = "133,144 products in one of four phases",
                               .is_transposed = true,
                               .value = {1, 979, 1, 1},
                               .weight = {979, 1, 16, 33},
                               .options = {.stride = {2, 2}},
                           },
                           true},
                 std::pair{outline{
                               .name = "133,145 products in one of four phases",
                               .is_transposed = true,
                               .value = {1, 859, 1, 1},
                               .weight = {859, 1, 9, 62},
                               .options = {.stride = {2, 2}},
                           },
                           false},
             }) {
            SCOPED_TRACE(given.name);
            auto multiplied = given;
            multiplied.options.multiply_in = ml::dtype::int8;
            const auto chosen = choose(rdna4, ml::dtype::float32, multiplied);
            fits ? expect_choice(chosen, ml::path::hardware, tiled::int8_16_to_float32, {32})
                 : expect_choice(chosen, ml::path::converted, plain::float32, {});
            multiplied.options.multiply_in = ml::dtype::float8_e5m2;
            EXPECT_EQ(choose(rdna4, ml::dtype::float32, multiplied)->path, ml::path::hardware);
            EXPECT_EQ(choose(rdna4, ml::dtype::int8, given)->path, ml::path::hardware);
        }

        const auto choose_slope = [&](const ml::vk::detail::facts& facts, ml::dtype dtype,
                                      const ml::shape& small, const ml::shape& large,
                                      const ml::convolution_options& options) -> ml::vk::detail::chosen {
            const auto node = ml::detail::nodes::convolve{.target = role::second, .options = options};
            const auto weight = ml::shape{small.extents()[1], large.extents()[1] / options.groups, 3, 3};
            return ml::vk::detail::choose(
                facts, node,
                ml::detail::operation::make(node, {ml::full(small, 0, dtype), ml::full(large, 0, dtype)},
                                            dtype, weight, std::source_location::current()));
        };
        for (const auto& [dtype, narrow, tiled_slope, plain_slope] : {
                 std::tuple{ml::dtype::float16, std::optional<ml::dtype>{}, summed_tiles::float16_16,
                            summed::float16_generic},
                 std::tuple{ml::dtype::bfloat16, std::optional<ml::dtype>{}, summed_tiles::bfloat16_16,
                            summed::bfloat16},
                 std::tuple{ml::dtype::float32, std::optional{ml::dtype::float16}, summed_tiles::float16_16,
                            summed::float32},
                 std::tuple{ml::dtype::float64, std::optional{ml::dtype::bfloat16}, summed_tiles::bfloat16_16,
                            summed::float32},
                 std::tuple{ml::dtype::float32, std::optional{ml::dtype::float8_e4m3},
                            summed_tiles::float8_e4m3_16, summed::float32},
                 std::tuple{ml::dtype::float16, std::optional{ml::dtype::float8_e5m2},
                            summed_tiles::float8_e5m2_16, summed::float32},
                 std::tuple{ml::dtype::float32, std::optional{ml::dtype::int8}, summed_tiles::int8_16,
                            summed::float32},
             }) {
            SCOPED_TRACE(std::format("the slope of a weight in {}", dtype));
            const auto off_matrices = narrow ? ml::path::converted : ml::path::generic;
            const auto choose_in = [&](const ml::vk::detail::facts& facts,
                                       std::uint32_t groups) -> ml::vk::detail::chosen {
                return choose_slope(facts, dtype, {2, 18, 6, 7}, {2, 34, 8, 9},
                                    {.groups = groups, .multiply_in = narrow});
            };
            expect_choice(choose_in(rdna4, 1), ml::path::hardware, tiled_slope, {64});
            expect_choice(choose_in(rdna4, 2), off_matrices, plain_slope, {});
            auto unscoped = rdna4;
            std::erase(unscoped.features, feature::vulkan_memory_model_device_scope);
            expect_choice(choose_in(unscoped, 1), off_matrices, plain_slope, {});
            auto unsummed = rdna4;
            std::erase_if(unsummed.matrices,
                          [](const gpu::vk::cooperative_matrix_properties& matrix) -> bool {
                              return matrix.addend == component_type::float32;
                          });
            expect_choice(choose_in(unsummed, 1), off_matrices, plain_slope, {});

            auto exact = rdna4;
            exact.largest_buffer = std::uint64_t{32} * 48 * 3 * 3 * 4;
            expect_choice(choose_in(exact, 1), ml::path::hardware, tiled_slope, {64});
            exact.largest_buffer--;
            expect_choice(choose_in(exact, 1), off_matrices, plain_slope, {});
        }
        for (const auto& [narrow, of_eight, of_sixteen] : {
                 std::tuple{ml::dtype::float16, summed_tiles::float16_8, summed_tiles::float16_16},
                 std::tuple{ml::dtype::int8, summed_tiles::int8_8, summed_tiles::int8_16},
             }) {
            SCOPED_TRACE(ml::to_string(narrow));
            for (const auto& [facts, variant] :
                 {std::pair{lavapipe, of_eight}, std::pair{both_sizes, of_sixteen}}) {
                expect_choice(choose_slope(facts, ml::dtype::float32, {2, 18, 6, 7}, {2, 34, 8, 9},
                                           {.multiply_in = narrow}),
                              ml::path::hardware, variant, {8});
            }
        }
        for (const auto& [narrow, chunks] :
             {std::pair{ml::dtype::float8_e4m3, 1U}, std::pair{ml::dtype::int8, 26U}}) {
            SCOPED_TRACE(std::format("840,000 positions in {}", narrow));
            auto facts = rdna4;
            facts.largest_buffer = std::uint64_t{chunks} * 32 * 48 * 3 * 3 * 4;
            const auto choose_in = [&] -> ml::vk::detail::chosen {
                return choose_slope(facts, ml::dtype::float32, {2, 18, 600, 700}, {2, 34, 602, 702},
                                    {.multiply_in = narrow});
            };
            EXPECT_EQ(choose_in()->path, ml::path::hardware);
            facts.largest_buffer--;
            EXPECT_EQ(choose_in()->path, ml::path::converted);
        }
        auto four_lanes = rdna4;
        four_lanes.subgroups = {.min = 4, .max = 4, .selectable = false};
        expect_choice(choose_slope(four_lanes, ml::dtype::float16, {2, 40, 6, 7}, {2, 34, 8, 9}, {}),
                      ml::path::hardware, summed_tiles::float16_16, {4});
        four_lanes.matrices.clear();
        expect_choice(choose_slope(four_lanes, ml::dtype::float16, {2, 40, 6, 7}, {2, 34, 8, 9}, {}),
                      ml::path::generic, summed::float16_generic, {});

        constexpr auto many = std::uint64_t{1} << 16U;
        EXPECT_TRUE(choose_slope(rdna4, ml::dtype::float32, {1, 1, many - 1, many / 2},
                                 {1, 1, many + 1, (many / 2) + 2}, {}));
        EXPECT_TRUE(refuses(choose_slope(rdna4, ml::dtype::float32, {1, 1, many, many / 2},
                                         {1, 1, many + 2, (many / 2) + 2}, {}),
                            ml::error_code::too_large));
        EXPECT_TRUE(
            refuses(choose_slope(rdna4, ml::dtype::float32, {1, 1, 1, 1}, {1, 1, 1, many * many / 2}, {}),
                    ml::error_code::too_large));

        auto endless = large;
        endless.options.padding = {1, std::numeric_limits<std::int32_t>::max()};
        EXPECT_TRUE(refuses(choose({}, ml::dtype::float64, large), ml::error_code::no_kernel));
        EXPECT_TRUE(refuses(choose(rdna4, ml::dtype::float32, endless), ml::error_code::too_large));
    }

    TEST_F(ml_convolution, a_group_has_no_more_subgroups_than_the_device_runs) {
        namespace detail = ml::vk::detail;
        namespace kernels = ml::vk::kernels;

        make_engine();
        if (!ready()) {
            return;
        }
        if (!std::ranges::contains(built_matrices(), ml::dtype::float16)) {
            GTEST_SKIP() << "the device lists no matrices of float16 in a shape that was built";
        }

        const auto expect_subgroups = [&](const ml::array& array, auto constants) -> void {
            auto resources = *detail::resources_of(device(), {});
            resources.facts.subgroups_of_a_group = constants.subgroups;
            auto recorder = detail::recorder{resources, "another device"};
            const auto scratch = [&](const ml::array& each) -> detail::tensor {
                return *recorder.scratch(each.dtype(),
                                         std::ranges::to<detail::extents>(each.shape().extents()));
            };

            const auto& source = ml::detail::operation::of(array);
            const auto& node = std::get<ml::detail::nodes::convolve>(source.node());
            const auto choice = detail::choose(resources.facts, node, array);
            ASSERT_TRUE(choice) << choice.error();
            const auto operands =
                source.inputs() | std::views::transform(scratch) | std::ranges::to<std::vector>();
            const auto recorded = detail::record(recorder, node, *choice, operands, scratch(array));
            ASSERT_TRUE(recorded) << recorded.error();

            const auto kernel = choice->kernel.value_or("no kernel");
            constants.lanes = choice->lanes.value_or(0);
            const auto given = constants.values();
            const auto& key =
                recorder.key_of(kernel, choice->variant, std::span{given}.first(2), std::nullopt);
            EXPECT_TRUE(
                std::ranges::any_of(resources.pipelines | std::views::keys,
                                    [&](const std::string& made) -> bool { return made.starts_with(key); }))
                << kernel;
        };

        const auto weight = ml::full({1024, 16, 1, 1}, 1, ml::dtype::float16);
        const auto made = ml::convolve(ml::full({1, 16, 32, 32}, 1, ml::dtype::float16), weight, {}, {});
        expect_subgroups(made, kernels::convolve_tiles::specializations{.subgroups = 16});
        expect_subgroups(ml::gradients(ml::sum(made), {weight})[0],
                         kernels::correlate_tiles::specializations{.subgroups = 1});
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
            with_matrices ? make_engine() : make_engine({feature::cooperative_matrix_khr});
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
        make_engine();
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
        expect(ml::gradients(loss, {weight})[0], wide.weight_slope.values, path_of(ml::dtype::float32, wide));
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
