#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <random>
#include <ranges>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/array.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;

namespace {
    using ml::matrix_units;

    constexpr auto infinity = std::numeric_limits<float>::infinity();
    constexpr auto no_number = std::numeric_limits<float>::quiet_NaN();

    struct outline {
        std::string_view name{};
        std::array<std::uint64_t, 4> value{};
        std::uint64_t outputs{};
        std::array<std::uint32_t, 2> padding{1, 1};
        std::array<std::uint32_t, 2> stride{1, 1};
        std::optional<ml::dtype> multiply_in{};
    };

    struct arrays {
        ml::array value;
        ml::array weight;
        ml::array bias;
        ml::array slope;
    };

    constexpr auto ways = std::array{
        std::pair{"forward", 0U},
        std::pair{"transposed", 1U},
        std::pair{"transposed with a stride", 2U},
    };

    auto made_in(const ml::array& value, const ml::array& weight, std::uint32_t stride) -> ml::array {
        if (stride == 0) {
            return ml::convolve(value, weight, std::nullopt, {.padding = {1, 1}});
        }

        return ml::convolve_transposed(value, weight, std::nullopt,
                                       {.stride = {stride, stride}, .padding = {1, 1}});
    }

    class ml_winograd : public ml::tests::engines_apart {
      private:
        std::optional<engine_type> m_direct;

      protected:
        auto TearDown() -> void override {
            m_direct.reset();
            engines_apart::TearDown();
        }

        auto make_all(matrix_units matrices = winograd_stands_before_tiles ? matrix_units::where_faster
                                                                           : matrix_units::never) -> void {
            m_direct.reset();
            make_engines({}, {.matrices = matrices});
            if (!ready()) {
                return;
            }

            m_direct = another_engine({.prefer = ml::preference::accuracy});
        }

        [[nodiscard]] auto direct() const -> const engine_type& { return *m_direct; }

        static auto drawn(const ml::shape& shape, std::uint32_t seed) -> std::vector<float> {
            auto random = std::mt19937{seed};
            auto values = std::vector<float>(*shape.elements());
            std::ranges::generate(values, [&] -> float { return static_cast<float>(random() % 11) - 5; });

            return values;
        }

        static auto fractions(const ml::shape& shape, std::uint32_t seed) -> ml::array {
            auto random = std::mt19937{seed};
            return engines::fractions(random, shape);
        }

        static auto arrays_of(const outline& given) -> arrays {
            const auto [pictures, inputs, height, width] = given.value;
            const auto value = ml::shape{pictures, inputs, height, width};
            const auto weight = ml::shape{given.outputs, inputs, 3, 3};
            const auto slope = ml::shape{
                pictures,
                given.outputs,
                ((height + (2 * std::uint64_t{given.padding[0]}) - 3) / given.stride[0]) + 1,
                ((width + (2 * std::uint64_t{given.padding[1]}) - 3) / given.stride[1]) + 1,
            };

            return {
                .value = floats(value, drawn(value, 1)),
                .weight = floats(weight, drawn(weight, 2)),
                .bias = floats({given.outputs}, drawn({given.outputs}, 3)),
                .slope = floats(slope, drawn(slope, 4)),
            };
        }

        static auto kernel_of(const engine_type& engine, const ml::array& array) -> std::string_view {
            return product_step_of(engine, array).kernel.value_or("no kernel");
        }

        template <typename MakeType>
        [[nodiscard]] auto by_both(const MakeType& make) const
            -> std::pair<std::vector<float>, std::vector<float>> {
            const auto array = make();
            EXPECT_EQ(kernel_of(engine(), array), "winograd");
            const auto again = make();
            EXPECT_NE(kernel_of(direct(), again), "winograd");

            return {values_of<float>(engine(), array), values_of<float>(direct(), again)};
        }

        template <typename MakeType> auto expect_the_direct_sums(const MakeType& make) const -> void {
            const auto [found, expected] = by_both(make);
            ASSERT_EQ(found.size(), expected.size());
            const auto largest = std::ranges::max(
                expected | std::views::transform([](float value) -> float { return std::abs(value); }));
            for (auto i = 0uz; i < found.size(); i++) {
                ASSERT_EQ(std::round(found[i]), expected[i]) << "element " << i << " is " << found[i];
                ASSERT_LE(std::abs(found[i] - expected[i]), 1e-5F * largest) << "element " << i;
            }
        }

        template <typename LayType>
        auto expect_values_and_slopes(const outline& given, const LayType& lay) const -> void {
            const auto options =
                ml::convolution_options{.padding = given.padding, .multiply_in = given.multiply_in};
            {
                SCOPED_TRACE("value");
                expect_the_direct_sums([&] -> ml::array {
                    const auto all = arrays_of(given);
                    return ml::convolve(lay(all.value), lay(all.weight), all.bias, options);
                });
            }
            {
                SCOPED_TRACE("transposed");
                expect_the_direct_sums([&] -> ml::array {
                    const auto all = arrays_of(given);
                    const auto inputs = given.value[1];
                    return ml::convolve_transposed(lay(all.slope), lay(all.weight),
                                                   floats({inputs}, drawn({inputs}, 5)), options);
                });
            }
            {
                SCOPED_TRACE("slope for the weight");
                expect_the_direct_sums([&] -> ml::array {
                    const auto all = arrays_of(given);
                    const auto weight = lay(all.weight);
                    const auto made = ml::convolve(lay(all.value), weight, std::nullopt, options);
                    return ml::gradients(ml::sum(made * lay(all.slope)), {weight})[0];
                });
            }
        }

        static auto as_it_is(const ml::array& array) -> ml::array { return array; }

        static auto zeros(const ml::shape& shape, ml::dtype dtype = ml::dtype::float32) -> ml::array {
            return ml::full(shape, 0, dtype);
        }
    };

    TEST_F(ml_winograd, values_and_slopes_equal_the_direct_sums) {
        make_all();
        if (!ready()) {
            return;
        }

        constexpr auto first = outline{
            .name = "tiles that end beyond the edge",
            .value = {2, 48, 13, 9},
            .outputs = 52,
        };
        for (const auto& given : {
                 first,
                 outline{
                     .name = "no padding",
                     .value = {1, 100, 6, 7},
                     .outputs = 48,
                     .padding = {0, 0},
                 },
                 outline{
                     .name = "two rows of padding and no columns",
                     .value = {1, 50, 3, 11},
                     .outputs = 67,
                     .padding = {2, 0},
                 },
                 outline{
                     .name = "one row of pixels",
                     .value = {3, 48, 1, 7},
                     .outputs = 48,
                 },
                 outline{
                     .name = "two by two pixels",
                     .value = {2, 64, 2, 2},
                     .outputs = 49,
                 },
                 outline{
                     .name = "two blocks of weights",
                     .value = {1, 700, 5, 6},
                     .outputs = 300,
                 },
                 outline{
                     .name = "whole weights over two slices, their slope in blocks",
                     .value = {6, 1024, 12, 16},
                     .outputs = 200,
                 },
             }) {
            SCOPED_TRACE(given.name);
            expect_values_and_slopes(given, &ml_winograd::as_it_is);
        }
        {
            SCOPED_TRACE("blocks of weights over two slices");
            expect_the_direct_sums([] -> ml::array {
                const auto all = arrays_of({.value = {1, 8192, 2, 130}, .outputs = 256});
                return ml::convolve(all.value, all.weight, all.bias, {.padding = {1, 1}});
            });
        }

        for (const auto& order : {ml::axes{0, 1, 2, 3}, ml::axes{1, 0, 3, 2}}) {
            SCOPED_TRACE(std::format("parts of larger arrays in the order {}", order));
            expect_values_and_slopes(first, [&](const ml::array& array) -> ml::array {
                return part_of_a_larger_one(array, order);
            });
        }
        for (const auto axis : {0, 1, 3}) {
            SCOPED_TRACE(std::format("spread along axis {}", axis));
            expect_values_and_slopes(first, [&](const ml::array& array) -> ml::array {
                return ml::broadcast(ml::slice(array, axis, {.begin = 0, .end = 1}), array.shape());
            });
        }
    }

    TEST_F(ml_winograd, it_stands_in_for_products_in_16_bits) {
        make_all();
        if (!ready()) {
            return;
        }

        for (const auto narrow : {ml::dtype::float16, ml::dtype::bfloat16}) {
            SCOPED_TRACE(std::format("multiplied in {}", narrow));
            expect_values_and_slopes(
                {
                    .value = {3, 256, 2, 2},
                    .outputs = 260,
                    .multiply_in = narrow,
                },
                &ml_winograd::as_it_is);
        }
    }

    TEST_F(ml_winograd, slopes_of_strides_equal_the_direct_sums) {
        make_all(matrix_units::never);
        if (!ready()) {
            return;
        }

        for (const auto& given : {
                 outline{
                     .name = "odd sides",
                     .value = {2, 64, 13, 9},
                     .outputs = 130,
                     .stride = {2, 2},
                 },
                 outline{
                     .name = "a last row and a last column that no slope reaches",
                     .value = {2, 64, 14, 10},
                     .outputs = 130,
                     .padding = {0, 0},
                     .stride = {2, 2},
                 },
                 outline{
                     .name = "two rows of padding, a stride down alone",
                     .value = {1, 64, 12, 11},
                     .outputs = 128,
                     .padding = {2, 1},
                     .stride = {2, 1},
                 },
                 outline{
                     .name = "a stride across alone",
                     .value = {3, 64, 9, 16},
                     .outputs = 128,
                     .stride = {1, 2},
                 },
                 outline{
                     .name = "two by two pixels",
                     .value = {4, 64, 2, 2},
                     .outputs = 128,
                     .stride = {2, 2},
                 },
                 outline{
                     .name = "two blocks of weights",
                     .value = {1, 300, 10, 12},
                     .outputs = 700,
                     .stride = {2, 2},
                 },
             }) {
            SCOPED_TRACE(given.name);
            const auto options = ml::convolution_options{.stride = given.stride, .padding = given.padding};
            for (const auto place : {0uz, 1uz}) {
                SCOPED_TRACE(place == 0 ? "slope for the picture" : "slope for the weight");
                expect_the_direct_sums([&] -> ml::array {
                    const auto all = arrays_of(given);
                    const auto made = ml::convolve(all.value, all.weight, std::nullopt, options);
                    return ml::gradients(ml::sum(made * all.slope), {all.value, all.weight})[place];
                });
            }

            SCOPED_TRACE("transposed");
            expect_the_direct_sums([&] -> ml::array {
                const auto all = arrays_of(given);
                const auto inputs = given.value[1];
                return ml::convolve_transposed(all.slope, all.weight, floats({inputs}, drawn({inputs}, 5)),
                                               options);
            });
        }
    }

    TEST_F(ml_winograd, a_long_sum_keeps_its_digits) {
        constexpr auto large = 0x1p24F;
        constexpr auto terms = std::uint64_t{1024};
        constexpr auto of_a_part = 8;
        constexpr auto channels = std::uint64_t{48};

        make_all();
        if (!ready()) {
            return;
        }

        const auto one_large = [&](const ml::shape& shape, float others) -> ml::array {
            auto values = std::vector<float>(terms, others);
            std::ranges::fill_n(values.begin(), of_a_part, 0.0F);
            values[0] = large;
            const auto along_the_sum =
                shape.extents()[0] == 1 ? ml::shape{1, terms, 1, 1} : ml::shape{terms, 1, 1, 1};

            return ml::broadcast(floats(along_the_sum, values), shape);
        };
        const auto expect_all = [&](const ml::array& array, float expected) -> void {
            EXPECT_EQ(kernel_of(engine(), array), "winograd");
            for (const auto value : values_of<float>(engine(), array)) {
                ASSERT_EQ(value, expected);
            }
        };

        const auto value = one_large({1, terms, 4, 4}, 2);
        const auto over_channels = 9 * (large + (2 * (terms - of_a_part)));
        expect_all(ml::convolve(value, ml::full({channels, terms, 3, 3}, 1), std::nullopt), over_channels);
        expect_all(ml::convolve_transposed(value, ml::full({terms, channels, 3, 3}, 1), std::nullopt,
                                           {.padding = {2, 2}}),
                   over_channels);

        const auto weight = ml::full({channels, channels, 3, 3}, 1);
        const auto made = ml::convolve(ml::full({terms, channels, 4, 4}, 1), weight, std::nullopt);
        expect_all(ml::gradients(ml::sum(made * one_large(made.shape(), 1)), {weight})[0],
                   4 * (large + (terms - of_a_part)));
    }

    TEST_F(ml_winograd, a_convolution_with_a_tail_has_the_bits_of_its_separate_steps) {
        make_all();
        if (!ready()) {
            return;
        }

        for (const auto& [inputs, outputs, side] : {
                 std::tuple{64U, 64U, 9U},
                 std::tuple{64U, 64U, 2U},
                 std::tuple{700U, 300U, 5U},
             }) {
            const auto rectified = [&](bool leaks) -> ml::array {
                const auto made =
                    ml::convolve(fractions({2, inputs, side, side}, 1), fractions({outputs, inputs, 3, 3}, 2),
                                 fractions({outputs}, 3), {.padding = {1, 1}});
                const auto shifted =
                    (made * fractions({1, outputs, 1, 1}, 4)) + fractions({2, outputs, side, side}, 5);
                return leaks ? ml::leaky_relu(shifted, 0.2) : ml::relu(shifted);
            };

            for (const auto leaks : {true, false}) {
                SCOPED_TRACE(std::format("{} to {} channels, {} by {} pixels, {}", inputs, outputs, side,
                                         side, leaks ? "leaky" : "not leaky"));
                const auto with_a_tail = rectified(leaks);
                EXPECT_EQ(kernel_of(engine(), with_a_tail), "winograd");
                EXPECT_EQ(steps_of(engine(), with_a_tail).size(), 1U);
                const auto separate = rectified(leaks);
                EXPECT_EQ(kernel_of(apart(), separate), "winograd");
                EXPECT_EQ(steps_of(apart(), separate).size(), 4U);
                expect_as_apart(with_a_tail, separate);
            }
        }
    }

    TEST_F(ml_winograd, an_infinity_never_vanishes) {
        constexpr auto side = std::uint64_t{12};
        constexpr auto pictures = side * side;
        constexpr auto channels = std::uint64_t{64};
        constexpr auto most_reached = 25;

        make_all();
        if (!ready()) {
            return;
        }

        const auto shape = ml::shape{pictures, channels, side, side};
        for (const auto bad : {infinity, no_number}) {
            auto values = drawn(shape, 2);
            for (auto picture = 0uz; picture < pictures; picture++) {
                values[(((picture * channels) + 3) * pictures) + picture] = bad;
            }

            for (const auto& [name, stride] : ways) {
                if (stride > 1 && winograd_stands_before_tiles) {
                    continue;
                }

                SCOPED_TRACE(std::format("{}, {}", bad, name));
                const auto [found, expected] = by_both([&] -> ml::array {
                    const auto value = floats(shape, values);
                    const auto taps = fractions({channels, channels, 3, 3}, 1);
                    return made_in(value, taps, stride);
                });
                const auto of_a_plane = found.size() / (pictures * channels);
                for (auto plane = 0uz; plane < pictures * channels; plane++) {
                    auto reached = 0;
                    for (auto i = plane * of_a_plane; i < (plane + 1) * of_a_plane; i++) {
                        ASSERT_TRUE(std::isfinite(expected[i]) || !std::isfinite(found[i])) << i;
                        reached += std::isfinite(found[i]) ? 0 : 1;
                    }
                    ASSERT_LE(reached, most_reached) << "plane " << plane;
                }
            }

            SCOPED_TRACE(std::format("the slope for a weight with a {}", bad));
            const auto [found, expected] = by_both([&] -> ml::array {
                const auto taps = zeros({channels, channels, 3, 3}) + 1;
                const auto made =
                    ml::convolve(floats(shape, values), taps, std::nullopt, {.padding = {1, 1}});
                return ml::gradients(ml::sum(made * fractions(shape, 3)), {taps})[0];
            });
            for (auto i = 0uz; i < found.size(); i++) {
                ASSERT_EQ(std::isfinite(found[i]), std::isfinite(expected[i])) << i;
            }
        }
    }

    TEST_F(ml_winograd, an_empty_window_stays_zero_and_hides_nothing) {
        constexpr auto side = std::uint64_t{18};
        constexpr auto channels = std::uint64_t{64};

        make_all();
        if (!ready()) {
            return;
        }

        const auto shape = ml::shape{2, channels, side, side};
        const auto taps = ml::shape{channels, channels, 3, 3};
        for (const auto bad : {0.0F, no_number, infinity}) {
            for (const auto has_an_object : {true, false}) {
                auto values = drawn(shape, 1);
                for (auto i = 0uz; i < values.size(); i++) {
                    const auto row = i / side % side;
                    const auto column = i % side;
                    const auto is_inside = row > 5 && row < 11 && column > 2 && column < 12;
                    const auto nothing = i % 2 == 0 ? 0.0F : -0.0F;
                    values[i] = has_an_object && is_inside ? values[i] : nothing;
                }
                auto weights = drawn(taps, 2);
                if (bad != 0) {
                    weights[(((7 * channels) + 40) * 9) + 2] = bad;
                }

                for (const auto& [name, stride] : ways) {
                    if (stride > 1 && winograd_stands_before_tiles) {
                        continue;
                    }

                    SCOPED_TRACE(std::format("a weight of {}, {}, {}", bad,
                                             has_an_object ? "an object" : "nothing at all", name));
                    const auto [found, expected] = by_both([&] -> ml::array {
                        return made_in(floats(shape, values), floats(taps, weights), stride);
                    });
                    const auto step = std::max(stride, 1U);
                    const auto made = ((side - 1) * step) + 1;
                    for (auto i = 0uz; i < found.size(); i++) {
                        const auto row = (i / made % made) + 1;
                        const auto column = (i % made) + 1;
                        const auto sees_nothing = !has_an_object || row < 6 * step || row > (10 * step) + 2 ||
                                                  column < 3 * step || column > (11 * step) + 2;
                        ASSERT_TRUE(std::isfinite(expected[i]) || !std::isfinite(found[i])) << i;
                        if (std::isfinite(found[i]) && sees_nothing) {
                            ASSERT_EQ(std::bit_cast<std::uint32_t>(found[i]), 0U) << i;
                        }
                    }
                }
            }
        }
    }

} // namespace
