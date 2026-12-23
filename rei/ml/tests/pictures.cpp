#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <ranges>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    using gpu::vk::feature;

    constexpr auto infinity = std::numeric_limits<float>::infinity();
    constexpr auto dtypes =
        std::array{ml::dtype::float32, ml::dtype::float16, ml::dtype::bfloat16, ml::dtype::float64};

    const auto as_it_is = ml::axes{0, 1, 2, 3};
    const auto turned = ml::axes{1, 0, 3, 2};

    class ml_pictures : public ml::tests::engines {
      protected:
        auto make_engine_on(ml::path path) -> void {
            if (path == ml::path::hardware) {
                make_engine();
            } else {
                make_engine({feature::shader_float16, feature::shader_float64}, {.narrow_float64 = true});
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

        static auto reference_in(ml::dtype dtype, const std::string& name) -> ml::array {
            const auto& tensor = reference().find(name)->get();
            if (const auto whole = tensor.values<std::int8_t>()) {
                return numbers<double>(dtype, tensor.shape(), std::ranges::to<std::vector<double>>(*whole));
            }

            return ml::array{*ml::convert(tensor, dtype)};
        }

        static auto part_of_a_larger_one(const ml::array& value, const ml::axes& order) -> ml::array {
            auto larger = ml::transpose(value, order);
            for (auto axis = 0; axis < 4; axis++) {
                auto extents = std::ranges::to<std::vector>(larger.shape().extents());
                extents[axis] = 1;
                const auto around = ml::full(ml::shape{std::move(extents)}, infinity, value.dtype());
                larger = ml::concatenate({around, larger, around}, axis);
            }

            auto result = ml::transpose(larger, order);
            for (auto axis = 0; axis < 4; axis++) {
                result = ml::slice(result, axis, {.begin = 1, .end = 1 + value.shape().extents()[axis]});
            }

            return result;
        }

        auto expect_refusal(const ml::array& array, ml::error_code code) const -> void {
            const auto refused = engine().evaluate({array});
            ASSERT_FALSE(refused);
            EXPECT_EQ(refused.error().code(), code) << refused.error();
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
                    const auto value = reference_in(dtype, name + ".value");
                    const auto expected =
                        *ml::convert(reference().find(name + ".result")->get(), ml::dtype::float64);
                    const auto size = expected.shape().extents().last<2>();
                    const auto error = index < 4 ? 0.0 : 0x1p-16;
                    const auto rounded_beside = [&](double distance) -> std::vector<double> {
                        return rounded<double>(dtype, *expected.values<double>() |
                                                          std::views::transform([=](double number) -> double {
                                                              return number + distance;
                                                          }) |
                                                          std::ranges::to<std::vector>());
                    };
                    const auto lowest = rounded_beside(-error);
                    const auto highest = rounded_beside(error);

                    for (const auto& [view, given] : {
                             std::pair{"dense", value},
                             std::pair{"a part of a larger one", part_of_a_larger_one(value, as_it_is)},
                             std::pair{"a part of a turned one", part_of_a_larger_one(value, turned)},
                         }) {
                        SCOPED_TRACE(std::format("{} in {}, {}", name, dtype, view));
                        const auto result = ml::resize(given, {size[0], size[1]});
                        EXPECT_EQ(engine().path(result), path_of(dtype));

                        const auto numbers = read<double>(result);
                        ASSERT_EQ(numbers.size(), lowest.size());
                        for (auto i = 0uz; i < numbers.size(); i++) {
                            EXPECT_TRUE(numbers[i] >= lowest[i] && numbers[i] <= highest[i])
                                << "element " << i << " is " << numbers[i] << " and not from " << lowest[i]
                                << " to " << highest[i];
                        }
                    }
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
        const auto picture = ml::full({1, 1, 2, 2}, 1);
        const auto slopes = ml::gradients(ml::sum(ml::resize(picture, {4, 4})), {picture});
        expect_refusal(ml::resize(line, {1, 4}), ml::error_code::too_large);
        expect_refusal(slopes.front(), ml::error_code::no_kernel);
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

                    for (auto picture = 0uz; picture < value.shape().extents()[0]; picture++) {
                        SCOPED_TRACE(std::format("picture {} for the whole batch", picture));
                        const auto only = [&](const ml::array& batch) -> ml::array {
                            return ml::slice(batch, 0, {.begin = picture, .end = picture + 1});
                        };
                        const auto wanted = read<double>(only(expected));
                        const auto one_value = ml::broadcast(only(value), value.shape());
                        const auto one_place = ml::broadcast(only(positions), positions.shape());
                        EXPECT_EQ(read<double>(only(ml::sample(one_value, positions))), wanted);
                        EXPECT_EQ(read<double>(only(ml::sample(value, one_place))), wanted);
                    }
                }
            }
        }

        const auto pixels = one_pixel_each(pictures_past_one_axis_of_groups);
        const auto beside = ml::full({pictures_past_one_axis_of_groups, 2, 1, 1}, 0.5F);
        EXPECT_EQ(read<double>(ml::sample(part_of_a_larger_one(pixels, as_it_is), beside)),
                  read<double>(pixels));

        const auto line = ml::broadcast(ml::full({1, 1, 1, 1}, 1), {1, 1, 1, side_too_long});
        const auto place = ml::full({1, 2, 1, 1}, 0.5F);
        const auto picture = ml::full({1, 1, 2, 2}, 1);
        const auto slopes = ml::gradients(ml::sum(ml::sample(picture, place)), {picture, place});
        expect_refusal(ml::sample(line, place), ml::error_code::too_large);
        expect_refusal(slopes[0], ml::error_code::no_kernel);
        expect_refusal(slopes[1], ml::error_code::no_kernel);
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
        const auto result =
            read<double>(ml::sample(part_of_a_larger_one(picture, as_it_is),
                                    array_of<float>(ml::dtype::float32, {1, 2, 2, count}, positions)));
        ASSERT_EQ(result.size(), 2 * count);
        for (auto i = 0uz; i < count; i++) {
            SCOPED_TRACE(places[i]);
            const auto is_edge = [&](double pixel, double first, double last) -> bool {
                return (pixel == first && !(places[i] > 0)) || (pixel == last && !(places[i] < 0));
            };
            EXPECT_TRUE(is_edge(result[i], 21, 24)) << result[i];
            EXPECT_TRUE(is_edge(result[count + i], 12, 32)) << result[count + i];
        }
    }
} // namespace
