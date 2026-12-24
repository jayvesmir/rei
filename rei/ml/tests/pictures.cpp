#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <source_location>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tests/support.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/scatter.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    using gpu::vk::feature;
    using ml::detail::operation;
    using ml::detail::nodes::role;
    namespace nodes = ml::detail::nodes;

    constexpr auto infinity = std::numeric_limits<float>::infinity();
    constexpr auto dtypes =
        std::array{ml::dtype::float32, ml::dtype::float16, ml::dtype::bfloat16, ml::dtype::float64};

    const auto as_it_is = ml::axes{0, 1, 2, 3};
    const auto turned = ml::axes{1, 0, 3, 2};

    class ml_pictures : public ml::tests::engines {
      protected:
        auto make_engine_on(ml::path path) -> void {
            if (path != ml::path::hardware) {
                make_engine(
                    {feature::shader_float16, feature::shader_float64, feature::shader_buffer_int64_atomics},
                    {.narrow_float64 = true});
                return;
            }

            make_engine();
            if (ready() && !device().has(feature::shader_float64)) {
                make_engine({}, {.narrow_float64 = true});
            }
        }

        [[nodiscard]] auto path_of(ml::dtype dtype) const -> ml::path {
            switch (dtype) {
            case ml::dtype::float16:
                return device().has(feature::shader_float16) ? ml::path::hardware : ml::path::generic;
            case ml::dtype::bfloat16:
                return ml::path::generic;
            case ml::dtype::float64:
                return device().has(feature::shader_float64) ? ml::path::hardware : ml::path::converted;
            default:
                return ml::path::hardware;
            }
        }

        [[nodiscard]] auto path_of_sums() const -> std::optional<ml::path> {
            if (device().has(feature::shader_buffer_int64_atomics)) {
                return ml::path::hardware;
            }
            if (device().has(feature::shader_buffer_float32_atomic_add_ext)) {
                return ml::path::generic;
            }

            return std::nullopt;
        }

        static auto slope_of_picture(const ml::array& slope, const ml::array& positions,
                                     const ml::shape& shape) -> ml::array {
            return operation::make(nodes::sample{role::first}, {slope, positions}, slope.dtype(), shape,
                                   std::source_location::current());
        }

        static auto reference_in(ml::dtype dtype, const std::string& name) -> ml::array {
            const auto& tensor = reference().find(name)->get();
            if (const auto whole = tensor.values<std::int8_t>()) {
                return numbers<double>(dtype, tensor.shape(), std::ranges::to<std::vector<double>>(*whole));
            }

            return ml::array{*ml::convert(tensor, dtype)};
        }

        auto expect_reference(const ml::array& result, const std::string& name, double error) const -> void {
            EXPECT_EQ(engine().path(result), path_of(result.dtype()));

            const auto expected = *ml::convert(reference().find(name)->get(), ml::dtype::float64);
            const auto rounded_beside = [&](double distance) -> std::vector<double> {
                return rounded<double>(
                    result.dtype(),
                    *expected.values<double>() | std::views::transform([=](double number) -> double {
                        return number + distance;
                    }) | std::ranges::to<std::vector>());
            };
            const auto lowest = rounded_beside(-error);
            const auto highest = rounded_beside(error);

            const auto numbers = read<double>(result);
            ASSERT_EQ(numbers.size(), lowest.size());
            for (auto i = 0uz; i < numbers.size(); i++) {
                EXPECT_TRUE(numbers[i] >= lowest[i] && numbers[i] <= highest[i])
                    << "element " << i << " is " << numbers[i] << " and not from " << lowest[i] << " to "
                    << highest[i];
            }
        }

        auto expect_the_same_from_one_part(const ml::array& value, const auto& computed) const -> void {
            for (const auto axis : {0, 1}) {
                SCOPED_TRACE(std::format("one part for the whole of axis {}", axis));
                const auto part = ml::slice(value, axis, {.begin = 0, .end = 1});
                const auto spread = ml::broadcast(part, value.shape());
                EXPECT_EQ(read<double>(computed(spread)), read<double>(computed(spread * 1)));
            }
        }

        auto expect_refusal(const ml::array& array, ml::error_code code) const -> void {
            const auto refused = engine().evaluate({array});
            ASSERT_FALSE(refused);
            EXPECT_EQ(refused.error().code(), code) << refused.error();
            EXPECT_EQ(engine().path(array), std::nullopt);
        }

        static auto views_of(const ml::array& value) -> std::vector<std::pair<std::string, ml::array>> {
            return {
                {"dense", value},
                {"a part of a larger one", part_of_a_larger_one(value, as_it_is)},
                {"a part of a turned one", part_of_a_larger_one(value, turned)},
            };
        }

        static auto whole_numbers(const ml::shape& shape, std::uint32_t most) -> ml::array {
            const auto values = std::views::iota(std::uint64_t{0}, *shape.elements()) |
                                std::views::transform([=](std::uint64_t index) -> double {
                                    return static_cast<double>(1 + ((index * 5) % most));
                                }) |
                                std::ranges::to<std::vector>();
            return numbers<double>(ml::dtype::float32, shape, values);
        }

        static auto one_pixel_each(std::uint64_t pictures) -> ml::array {
            const auto values = std::views::iota(0U, pictures) |
                                std::views::transform([](auto index) -> double { return index % 251; }) |
                                std::ranges::to<std::vector>();
            return numbers<double>(ml::dtype::bfloat16, {pictures, 1, 1, 1}, values);
        }
    };

    constexpr auto pictures_past_one_axis_of_groups = std::uint64_t{70001};
    constexpr auto side_too_long = (std::uint64_t{1} << 23U) + 1;

    TEST_F(ml_pictures, resizing_equals_pytorch) {
        for (const auto path : {ml::path::hardware, ml::path::generic}) {
            make_engine_on(path);
            if (!ready()) {
                return;
            }

            for (const auto dtype : dtypes) {
                for (auto index = 0; index < 6; index++) {
                    const auto name = std::format("resize.{}", index);
                    SCOPED_TRACE(std::format("{} in {}", name, dtype));
                    const auto value = reference_in(dtype, name + ".value");
                    const auto extents = reference().find(name + ".result")->get().shape().extents();
                    const auto size = std::array{extents[2], extents[3]};
                    for (const auto& [view, given] : views_of(value)) {
                        SCOPED_TRACE(view);
                        expect_reference(ml::resize(given, size), name + ".result",
                                         index < 4 ? 0.0 : 0x1p-16);
                    }
                    expect_the_same_from_one_part(
                        value, [&](const ml::array& given) -> ml::array { return ml::resize(given, size); });
                }
            }

            for (const auto columns : {2U, 5U, 40U}) {
                const auto values = std::views::iota(0U, 6 * columns) |
                                    std::views::transform([](auto index) -> double {
                                        return static_cast<double>(index * 5 % 13) - 6;
                                    }) |
                                    std::ranges::to<std::vector>();
                for (const auto factor : {2U, 4U, 8U, 16U}) {
                    const auto size = std::array<std::uint64_t, 2>{3 * factor, columns * factor};
                    const auto enlarged = [&](ml::dtype dtype) -> std::vector<double> {
                        const auto value = numbers<double>(dtype, {1, 2, 3, columns}, values);
                        return read<double>(ml::resize(part_of_a_larger_one(value, as_it_is), size));
                    };
                    const auto exact = enlarged(ml::dtype::float64);
                    for (const auto dtype : {ml::dtype::float16, ml::dtype::bfloat16}) {
                        SCOPED_TRACE(std::format("{} columns times {} in {}", columns, factor, dtype));
                        EXPECT_EQ(enlarged(dtype), rounded<double>(dtype, exact));
                    }
                }
            }
        }

        const auto pixels = one_pixel_each(pictures_past_one_axis_of_groups);
        const auto pairs = ml::resize(part_of_a_larger_one(pixels, as_it_is), {1, 2});
        EXPECT_EQ(read<double>(pairs), read<double>(ml::broadcast(pixels, pairs.shape())));

        const auto line = ml::broadcast(ml::full({1, 1, 1, 1}, 1), {1, 1, 1, side_too_long});
        const auto small = ml::resize(line, {1, 4});
        expect_refusal(small, ml::error_code::too_large);
        expect_refusal(ml::gradients(ml::sum(small), {line}).front(), ml::error_code::too_large);
    }

    TEST_F(ml_pictures, slopes_of_resizing_equal_pytorch) {
        const auto slope_of = [](const ml::array& slope, const ml::shape& shape) -> ml::array {
            return operation::make(nodes::resize{role::first}, {slope}, slope.dtype(), shape,
                                   std::source_location::current());
        };

        for (const auto path : {ml::path::hardware, ml::path::generic}) {
            make_engine_on(path);
            if (!ready()) {
                return;
            }

            for (const auto dtype : dtypes) {
                for (auto index = 0; index < 6; index++) {
                    const auto name = std::format("resize.{}", index);
                    SCOPED_TRACE(std::format("{} in {}", name, dtype));
                    const auto value = reference_in(dtype, name + ".value");
                    const auto slope = reference_in(dtype, name + ".slope");
                    const auto size = std::array{slope.shape().extents()[2], slope.shape().extents()[3]};
                    const auto expect_slope = [&](const ml::array& result) -> void {
                        expect_reference(result, name + ".value_slope", index < 4 ? 0.0 : 0x1p-16);
                    };

                    expect_slope(ml::gradients(ml::sum(ml::resize(value, size) * slope), {value}).front());
                    for (const auto& [view, given] : views_of(slope)) {
                        SCOPED_TRACE(view);
                        expect_slope(slope_of(given, value.shape()));
                    }
                    expect_the_same_from_one_part(slope, [&](const ml::array& given) -> ml::array {
                        return slope_of(given, value.shape());
                    });
                }
            }

            const auto expect_adjoint = [&](const ml::shape& shape,
                                            std::array<std::uint64_t, 2> size) -> void {
                SCOPED_TRACE(std::format("{} to {}", shape, size));
                const auto picture = whole_numbers(shape, 11);
                const auto resized = ml::resize(picture, size);
                const auto slope = whole_numbers(resized.shape(), 3);
                const auto result = read<double>(slope_of(slope, shape));
                const auto sum_of = [](const std::vector<double>& left,
                                       const std::vector<double>& right) -> double {
                    return std::inner_product(left.begin(), left.end(), right.begin(), 0.0);
                };
                EXPECT_EQ(sum_of(read<double>(slope), read<double>(resized)),
                          sum_of(result, read<double>(picture)));

                for (const auto dtype : {ml::dtype::float16, ml::dtype::bfloat16}) {
                    SCOPED_TRACE(std::format("{}", dtype));
                    EXPECT_EQ(read<double>(slope_of(ml::convert(slope, dtype), shape)),
                              rounded<double>(dtype, result));
                }
            };
            for (const auto rows : {1U, 4U, 16U, 64U, 256U}) {
                for (const auto columns : {2U, 32U, 512U}) {
                    expect_adjoint({1, 2, 16, 32}, {rows, columns});
                }
            }
            expect_adjoint({2, 3, 2, 1}, {2048, 1});
            expect_adjoint({2, 3, 1, 2}, {1, 2048});
        }

        const auto pixels = whole_numbers({1, 1, 2049, 2048}, 7);
        EXPECT_EQ(read<double>(slope_of(pixels, pixels.shape())), read<double>(pixels));
    }

    TEST_F(ml_pictures, sampling_equals_pytorch) {
        for (const auto path : {ml::path::hardware, ml::path::generic}) {
            make_engine_on(path);
            if (!ready()) {
                return;
            }

            for (const auto dtype : dtypes) {
                for (auto index = 0; index < 2; index++) {
                    const auto name = std::format("sample.{}", index);
                    SCOPED_TRACE(std::format("{} in {}", name, dtype));
                    const auto value = reference_in(dtype, name + ".value");
                    const auto positions = reference_in(ml::dtype::float32, name + ".positions");
                    const auto expected = reference_in(dtype, name + ".result");
                    const auto with_negated = [](const ml::array& channels) -> ml::array {
                        return ml::concatenate({channels, -channels}, 1);
                    };

                    for (const auto& [view, result, wanted] : {
                             std::tuple{"dense", ml::sample(value, positions), expected},
                             std::tuple{"a part of a turned value",
                                        ml::sample(part_of_a_larger_one(value, turned),
                                                   part_of_a_larger_one(positions, as_it_is)),
                                        expected},
                             std::tuple{"a part of turned positions",
                                        ml::sample(part_of_a_larger_one(value, as_it_is),
                                                   part_of_a_larger_one(positions, turned)),
                                        expected},
                             std::tuple{"twice the channels", ml::sample(with_negated(value), positions),
                                        with_negated(expected)},
                         }) {
                        SCOPED_TRACE(view);
                        EXPECT_EQ(engine().path(result), path_of(dtype));
                        EXPECT_EQ(read<double>(result), read<double>(wanted));
                    }

                    expect_the_same_from_one_part(value, [&](const ml::array& given) -> ml::array {
                        return ml::sample(given, positions);
                    });
                    expect_the_same_from_one_part(positions, [&](const ml::array& given) -> ml::array {
                        return ml::sample(value, given);
                    });
                }
            }
        }

        const auto pixels = one_pixel_each(pictures_past_one_axis_of_groups);
        const auto beside = ml::full({pictures_past_one_axis_of_groups, 2, 1, 1}, 0.5F);
        EXPECT_EQ(read<double>(ml::sample(part_of_a_larger_one(pixels, as_it_is), beside)),
                  read<double>(pixels));

        const auto last_column = numbers<double>(ml::dtype::float32, {1, 1, 3, 1}, {5, 6, 8});
        const auto before = ml::full({1, 1, 3, 3}, infinity);
        const auto wide = ml::concatenate({before, last_column}, 3);
        const auto columns = numbers<double>(ml::dtype::float32, {1, 1, 1, 4}, {3, 3, 3, 9});
        const auto rows = numbers<double>(ml::dtype::float32, {1, 1, 1, 4}, {0, 1.5, 2, 7});
        const auto at_the_edge = std::vector<double>{5, 7, 8, 8};
        EXPECT_EQ(read<double>(ml::sample(wide, ml::concatenate({columns, rows}, 1))), at_the_edge);
        EXPECT_EQ(
            read<double>(ml::sample(ml::transpose(wide, {0, 1, 3, 2}), ml::concatenate({rows, columns}, 1))),
            at_the_edge);

        const auto line = ml::broadcast(ml::full({1, 1, 1, 1}, 1), {1, 1, 1, side_too_long});
        const auto place = ml::full({1, 2, 1, 1}, 0.5F);
        const auto sampled = ml::sample(line, place);
        const auto slopes = ml::gradients(ml::sum(sampled), {line, place});
        expect_refusal(sampled, ml::error_code::too_large);
        expect_refusal(slopes[0], path_of_sums() ? ml::error_code::too_large : ml::error_code::no_kernel);
        expect_refusal(slopes[1], ml::error_code::too_large);
    }

    TEST_F(ml_pictures, slopes_of_sampling_equal_pytorch) {
        const auto slopes_of = [](const ml::array& slope, const ml::array& value,
                                  const ml::array& positions) -> std::array<ml::array, 2> {
            return {
                slope_of_picture(slope, positions, value.shape()),
                operation::make(nodes::sample{role::second}, {slope, value, positions}, ml::dtype::float32,
                                positions.shape(), std::source_location::current()),
            };
        };
        const auto repeated = [](const ml::array& value,
                                 std::initializer_list<std::int32_t> axes) -> ml::array {
            auto result = value;
            for (const auto axis : axes) {
                result = ml::concatenate(std::vector(7, result), axis);
            }
            return result;
        };

        for (const auto path : {ml::path::hardware, ml::path::generic}) {
            make_engine_on(path);
            if (!ready()) {
                return;
            }
            const auto adds = path_of_sums();

            for (const auto dtype : dtypes) {
                const auto is_converted = dtype == ml::dtype::float64;
                const auto scatters = adds && (!is_converted || path_of(dtype) == ml::path::converted);
                const auto expect_slopes = [&](std::span<const ml::array> slopes, const ml::array& of_value,
                                               const ml::array& of_positions) -> void {
                    EXPECT_EQ(engine().path(slopes[1]), path_of(dtype));
                    EXPECT_EQ(read<double>(slopes[1]), read<double>(of_positions));
                    if (scatters) {
                        EXPECT_EQ(engine().path(slopes[0]), is_converted ? ml::path::converted : *adds);
                        EXPECT_EQ(read<double>(slopes[0]), read<double>(of_value));
                    } else {
                        expect_refusal(slopes[0], ml::error_code::no_kernel);
                    }
                };

                for (auto index = 0; index < 2; index++) {
                    const auto name = std::format("sample.{}", index);
                    SCOPED_TRACE(std::format("{} in {}", name, dtype));
                    const auto value = reference_in(dtype, name + ".value");
                    const auto positions = reference_in(ml::dtype::float32, name + ".positions");
                    const auto slope = reference_in(dtype, name + ".slope");
                    const auto of_value = reference_in(dtype, name + ".value_slope");
                    const auto of_positions = reference_in(ml::dtype::float32, name + ".positions_slope");

                    expect_slopes(
                        ml::gradients(ml::sum(ml::sample(value, positions) * slope), {value, positions}),
                        of_value, of_positions);
                    for (const auto& order : {as_it_is, turned}) {
                        SCOPED_TRACE(std::format("parts of larger arrays in the order {}", order));
                        expect_slopes(slopes_of(part_of_a_larger_one(slope, order),
                                                part_of_a_larger_one(value, order),
                                                part_of_a_larger_one(positions, order)),
                                      of_value, of_positions);
                    }
                    {
                        SCOPED_TRACE("49 times the positions");
                        expect_slopes(slopes_of(repeated(slope, {2, 3}), value, repeated(positions, {2, 3})),
                                      of_value * 49, repeated(of_positions, {2, 3}));
                    }
                    {
                        SCOPED_TRACE("7 times the channels");
                        expect_slopes(slopes_of(repeated(slope, {1}), repeated(value, {1}), positions),
                                      repeated(of_value, {1}), of_positions * 7);
                    }
                    for (const auto& [given, slot] :
                         {std::pair{slope, 0U}, std::pair{value, 1U}, std::pair{positions, 2U}}) {
                        SCOPED_TRACE(std::format("operand {}", slot));
                        for (const auto target : {0U, 1U}) {
                            if (target == 0 && !scatters) {
                                continue;
                            }
                            expect_the_same_from_one_part(given, [&](const ml::array& other) -> ml::array {
                                auto operands = std::array{slope, value, positions};
                                operands[slot] = other;
                                return slopes_of(operands[0], operands[1], operands[2])[target];
                            });
                        }
                    }
                }
            }

            const auto value = whole_numbers({1, 1, 3, 4}, 7);
            const auto between = numbers<double>(ml::dtype::float32, {1, 2, 1, 2}, {1.5, 0.5, 1, 0.5});
            const auto of_one = slopes_of(ml::full({1, 1, 1, 2}, 1.0F), value, between)[1];
            const auto of_many =
                slopes_of(ml::full({1, 1030, 1, 2}, 1.0F), ml::broadcast(value, {1, 1030, 3, 4}), between)[1];
            EXPECT_EQ(read<double>(of_many), read<double>(of_one * 1030));

            const auto pixels = one_pixel_each(pictures_past_one_axis_of_groups);
            const auto ramp = ml::broadcast(numbers<double>(pixels.dtype(), {1, 1, 1, 2}, {0, 1}),
                                            {pictures_past_one_axis_of_groups, 1, 1, 2});
            const auto beside = ml::full({pictures_past_one_axis_of_groups, 2, 1, 1}, 0.5F);
            const auto [of_ramp, of_beside] = slopes_of(pixels, ramp, beside);
            EXPECT_EQ(read<double>(of_beside), read<double>(ml::concatenate({pixels, pixels * 0}, 1)));
            if (!adds) {
                continue;
            }
            EXPECT_EQ(read<double>(of_ramp),
                      read<double>(ml::concatenate({pixels * 0.5F, pixels * 0.5F}, 3)));

            const auto expect_pixels = [&](const ml::array& scattered,
                                           const std::vector<double>& pixels) -> void {
                const auto numbers = read<double>(scattered);
                if (adds == ml::path::hardware) {
                    EXPECT_TRUE(std::ranges::all_of(numbers, [](double number) -> bool {
                        return std::isnan(number);
                    })) << testing::PrintToString(numbers);
                } else {
                    EXPECT_EQ(numbers, pixels);
                }
            };
            struct scatter {
                std::vector<double> places;
                std::vector<double> slopes;
                std::vector<double> pixels;
            };
            for (const auto& [places, slopes, pixels] : std::vector<scatter>{
                     {
                         .places = {3, 1, 2, 1},
                         .slopes = {infinity, 1},
                         .pixels = {0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, infinity},
                     },
                     {
                         .places = {3, 0, 0.5, 1.5},
                         .slopes = {infinity, 1},
                         .pixels = {0, 0, 0, infinity, 0.5, 0, 0, infinity, 0.5, 0, 0, 0},
                     },
                     {
                         .places = {1.5, 0.5, 2, 2},
                         .slopes = {1, infinity},
                         .pixels = {0, 0, 0, 0, 0, 0, 0, 0, infinity, infinity, 0.5, 0},
                     },
                     {
                         .places = {3, 3, 1.5, 0.5},
                         .slopes = {1, infinity},
                         .pixels = {0, 0, 0, infinity, 0, 0, 0, infinity, 0, 0, 0, 0.5},
                     },
                 }) {
                SCOPED_TRACE(std::format("slopes {} at x and y of {}", slopes, places));
                const auto given = numbers<double>(ml::dtype::float32, {1, 1, 1, 2}, slopes);
                const auto positions = numbers<double>(ml::dtype::float32, {1, 2, 1, 2}, places);
                expect_pixels(slopes_of(given, value, positions)[0], pixels);
            }

            const auto grid = numbers<double>(
                ml::dtype::float32, {1, 2, 37, 51},
                std::views::iota(0U, 2U * 37 * 51) | std::views::transform([](auto index) -> double {
                    const auto place = index % (37 * 51);
                    return index == place ? place % 51 : place / 51;
                }) | std::ranges::to<std::vector>());
            auto random = std::mt19937_64{7};
            auto drawn = std::vector<double>(4 * 37 * 51);
            std::ranges::generate(drawn, [&] -> double { return static_cast<double>(random() % 12) / 4; });
            for (const auto& [picture, positions] : {
                     std::pair{whole_numbers({2, 5, 40, 60}, 11),
                               ml::broadcast(grid + 0.25F, {2, 2, 37, 51})},
                     std::pair{whole_numbers({2, 5, 4, 4}, 11),
                               numbers<double>(ml::dtype::float32, {2, 2, 37, 51}, drawn)},
                 }) {
                const auto slope = whole_numbers({2, 5, 37, 51}, 13);
                const auto sampled = ml::sample(picture, positions);
                const auto scattered = slopes_of(slope, picture, positions)[0];
                EXPECT_EQ(read<double>(ml::sum(scattered * picture, {2, 3})),
                          read<double>(ml::sum(slope * sampled, {2, 3})));
            }

            auto one_slope = std::vector<double>(37 * 51);
            auto four_pixels = std::vector<double>(40 * 60);
            one_slope[(6 * 51) + 17] = infinity;
            for (const auto pixel : {(6 * 60) + 17, (6 * 60) + 18, (7 * 60) + 17, (7 * 60) + 18}) {
                four_pixels[pixel] = infinity;
            }
            expect_pixels(slopes_of(numbers<double>(ml::dtype::float32, {1, 1, 37, 51}, one_slope),
                                    ml::full({1, 1, 40, 60}, 0.0F), grid + 0.25F)[0],
                          four_pixels);

            const auto pile = whole_numbers({2, 5, 40, 70}, 3);
            const auto totals = read<double>(ml::sum(pile, {2, 3}));
            auto on_one = std::vector<double>(totals.size() * 12);
            auto on_four = on_one;
            for (auto plane = 0uz; plane < totals.size(); plane++) {
                const auto corner = (plane * 12) + 6;
                on_one[corner] = totals[plane];
                for (const auto pixel : {corner, corner + 1, corner + 4, corner + 5}) {
                    on_four[pixel] = totals[plane] / 4;
                }
            }
            const auto spread = ml::broadcast(value, {2, 5, 3, 4});
            const auto place =
                ml::broadcast(numbers<double>(ml::dtype::float32, {1, 2, 1, 1}, {2, 1}), {2, 2, 40, 70});
            EXPECT_EQ(read<double>(slopes_of(pile, spread, place)[0]), on_one);
            EXPECT_EQ(read<double>(slopes_of(pile, spread, place + 0.5F)[0]), on_four);
        }

        make_engine({}, {.narrow_float64 = true});
        if (path_of_sums()) {
            const auto picture = numbers<double>(ml::dtype::float64, {1, 1, 2, 2}, {1, 2, 5, 6});
            const auto scattered = slopes_of(picture, picture, ml::full({1, 2, 2, 2}, 0.5F))[0];
            EXPECT_EQ(engine().path(scattered), ml::path::converted);
            EXPECT_EQ(read<double>(scattered), (std::vector<double>{3.5, 3.5, 3.5, 3.5}));
        }
    }

    TEST_F(ml_pictures, the_slope_for_a_sampled_picture_repeats_bit_for_bit) {
        constexpr auto count = 96uz * 128;
        constexpr auto side = 5uz;
        auto random = std::mt19937_64{11};
        auto slopes = std::vector<double>(6 * count);
        std::ranges::generate(slopes, [&] -> double {
            const auto number = static_cast<double>(random() % 256) - 64;
            return std::ldexp(number, -static_cast<std::int32_t>(random() % 11));
        });
        auto places = std::vector<double>(4 * count);
        std::ranges::generate(places, [&] -> double { return static_cast<double>(random() % 17) / 4; });

        auto totals = std::vector<double>(6 * side * side);
        for (auto i = 0uz; i < slopes.size(); i++) {
            const auto plane = i / count;
            const auto place = (plane / 3 * 2 * count) + (i % count);
            for (auto pixel = 0uz; pixel < side * side; pixel++) {
                const auto across = std::abs(places[place] - static_cast<double>(pixel % side));
                const auto down = std::abs(places[place + count] - static_cast<double>(pixel / side));
                totals[(plane * side * side) + pixel] +=
                    slopes[i] * std::max(1 - across, 0.0) * std::max(1 - down, 0.0);
            }
        }

        for (const auto dtype : {ml::dtype::float32, ml::dtype::float16, ml::dtype::bfloat16}) {
            for (const auto turn : {1, 2}) {
                SCOPED_TRACE(std::format("{} on engine {}", dtype, turn));
                make_engine();
                if (!ready()) {
                    return;
                }
                if (path_of_sums() != ml::path::hardware) {
                    GTEST_SKIP() << "the device adds no int64 atomically";
                }

                const auto slope = numbers<double>(dtype, {2, 3, 96, 128}, slopes);
                const auto positions = numbers<double>(ml::dtype::float32, {2, 2, 96, 128}, places);
                for (auto time = 0; time < 4; time++) {
                    const auto added = slope_of_picture(slope, positions, {2, 3, side, side});
                    EXPECT_EQ(engine().path(added), ml::path::hardware);
                    EXPECT_EQ(read<double>(added), rounded<double>(dtype, totals));
                }

                constexpr auto most_of_twelve_bits = 4095U;
                const auto largest = ml::full({1, 1, 1, most_of_twelve_bits}, 0xFFp-8, dtype);
                const auto on_one_pixel = ml::full({1, 2, 1, most_of_twelve_bits}, 0);
                EXPECT_EQ(read<double>(slope_of_picture(largest, on_one_pixel, {1, 1, 1, 1})),
                          rounded<double>(dtype, {most_of_twelve_bits * 0xFFp-8}));
            }
            std::cout << std::format("hardware sample of {}\n", dtype);
        }
    }

    TEST_F(ml_pictures, a_device_that_cannot_add_up_a_slope_refuses_it) {
        constexpr auto whole = feature::shader_buffer_int64_atomics;
        constexpr auto floating = feature::shader_buffer_float32_atomic_add_ext;
        const auto expect_slopes = [&](std::optional<ml::path> path) -> void {
            const auto picture = numbers<double>(ml::dtype::float32, {1, 1, 2, 2}, {1, 2, 5, 6});
            const auto place = ml::full({1, 2, 1, 1}, 0.5F);
            const auto slopes = ml::gradients(ml::sum(ml::sample(picture, place)), {picture, place});
            EXPECT_EQ(read<double>(slopes[1]), (std::vector<double>{1, 4}));
            if (path) {
                EXPECT_EQ(engine().path(slopes[0]), path);
                EXPECT_EQ(read<double>(slopes[0]), std::vector(4, 0.25));
            } else {
                expect_refusal(slopes[0], ml::error_code::no_kernel);
            }
        };

        make_engine({floating});
        if (!ready()) {
            return;
        }
        expect_slopes(path_of_sums());
        make_engine({whole});
        expect_slopes(path_of_sums());
        make_engine({whole, floating});
        expect_slopes(std::nullopt);
        make_engine({feature::vulkan_memory_model_device_scope});
        expect_slopes(std::nullopt);

        auto facts = ml::vk::detail::facts{
            .features = {whole, floating, feature::shader_int64},
            .largest_buffer = 800,
        };
        const auto chosen = [&](std::uint64_t elements) -> ml::vk::detail::summing {
            return *ml::vk::detail::choose_summing(facts, "", ml::dtype::float32, elements, 200);
        };
        EXPECT_EQ(chosen(100), ml::vk::detail::summing::whole);
        EXPECT_EQ(chosen(101), ml::vk::detail::summing::floating);
        const auto refused = ml::vk::detail::choose_summing(facts, "a sum", ml::dtype::float32, 1, 201);
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().code(), ml::error_code::too_large);
        EXPECT_TRUE(std::ranges::contains(ml::vk::engine::features(), whole));
        facts.features.pop_back();
        EXPECT_EQ(chosen(100), ml::vk::detail::summing::floating);

        make_engine({feature::shader_int16});
        const auto half = ml::full({1, 1, 2, 2}, 1, ml::dtype::float16);
        const auto place = ml::full({1, 2, 1, 1}, 0.5F);
        for (const auto& made : {ml::resize(half, {3, 5}), ml::sample(half, place)}) {
            expect_refusal(ml::gradients(ml::sum(made), {half}).front(), ml::error_code::no_kernel);
        }
    }

    TEST_F(ml_pictures, a_position_that_is_no_number_reads_inside_the_picture) {
        make_engine();
        if (!ready()) {
            return;
        }

        constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
        constexpr auto largest = std::numeric_limits<float>::max();
        const auto places = std::vector{nan, infinity, largest, 0x1p32F, -nan, -infinity, -largest, -0x1p32F};
        const auto count = places.size();

        auto positions = std::vector<float>(4 * count, 1.0F);
        std::ranges::copy(places, positions.begin());
        std::ranges::copy(places, positions.begin() + static_cast<std::ptrdiff_t>(3 * count));

        const auto pixels = std::vector<double>{11, 12, 13, 14, 21, 22, 23, 24, 31, 32, 33, 34};
        const auto picture = numbers<double>(ml::dtype::float32, {1, 1, 3, 4}, pixels);
        const auto place = array_of<float>(ml::dtype::float32, {1, 2, 2, count}, positions);
        const auto sampled = ml::sample(part_of_a_larger_one(picture, as_it_is), place);
        const auto slopes = ml::gradients(ml::sum(sampled), {picture, place});
        const auto result = read<double>(sampled);
        ASSERT_EQ(result.size(), 2 * count);
        for (auto i = 0uz; i < count; i++) {
            SCOPED_TRACE(places[i]);
            const auto is_edge = [&](double pixel, double first, double last) -> bool {
                return (pixel == first && !(places[i] > 0)) || (pixel == last && !(places[i] < 0));
            };
            EXPECT_TRUE(is_edge(result[i], 21, 24)) << result[i];
            EXPECT_TRUE(is_edge(result[count + i], 12, 32)) << result[count + i];
        }

        auto expected = std::vector<double>(4 * count);
        std::fill_n(expected.begin() + static_cast<std::ptrdiff_t>(count), count, 1);
        std::fill_n(expected.begin() + static_cast<std::ptrdiff_t>(2 * count), count, 10);
        EXPECT_EQ(read<double>(slopes[1]), expected);
        if (path_of_sums()) {
            EXPECT_EQ(read<double>(ml::sum(slopes[0])), std::vector{static_cast<double>(2 * count)});
        }
    }
} // namespace
