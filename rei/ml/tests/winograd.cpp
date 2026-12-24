#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <random>
#include <ranges>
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
#include "rei/ml/gradients.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tests/support.hpp"
#include "rei/ml/vk/detail/choices.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/winograd.hpp"
#include "rei/ml/vk/engine.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    namespace detail = ml::vk::detail;
    namespace nodes = ml::detail::nodes;
    using gpu::vk::component_type;
    using ml::vk::preference;

    constexpr auto infinity = std::numeric_limits<float>::infinity();
    constexpr auto no_number = std::numeric_limits<float>::quiet_NaN();

    using floats = std::vector<float>;

    struct outline {
        std::string_view name{};
        std::array<std::uint64_t, 4> value{};
        std::uint64_t outputs{};
        std::array<std::uint32_t, 2> padding{1, 1};
        std::array<std::uint32_t, 2> stride{1, 1};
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
        std::optional<ml::vk::engine> m_direct;

      protected:
        auto TearDown() -> void override {
            m_direct.reset();
            engines_apart::TearDown();
        }

        auto make_both() -> void {
            m_direct.reset();
            make_engines();
            if (!ready()) {
                return;
            }

            auto direct = ml::vk::engine::make(device(), {.prefer = preference::accuracy});
            ASSERT_TRUE(direct) << direct.error();
            m_direct = std::move(*direct);
        }

        [[nodiscard]] auto direct() const -> const ml::vk::engine& { return *m_direct; }

        static auto drawn(const ml::shape& shape, std::uint32_t seed) -> floats {
            auto random = std::mt19937{seed};
            auto values = floats(*shape.elements());
            std::ranges::generate(values, [&] -> float { return static_cast<float>(random() % 11) - 5; });

            return values;
        }

        static auto array_of(const ml::shape& shape, const floats& values) -> ml::array {
            return engines::array_of<float>(ml::dtype::float32, shape, values);
        }

        static auto fractions(const ml::shape& shape, std::uint32_t seed) -> ml::array {
            auto random = std::mt19937{seed};
            auto values = floats(*shape.elements());
            std::ranges::generate(
                values, [&] -> float { return (static_cast<float>(random() >> 8U) / 0x1p23F) - 1.0F; });

            return array_of(shape, values);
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
                .value = array_of(value, drawn(value, 1)),
                .weight = array_of(weight, drawn(weight, 2)),
                .bias = array_of({given.outputs}, drawn({given.outputs}, 3)),
                .slope = array_of(slope, drawn(slope, 4)),
            };
        }

        static auto kernel_of(const ml::vk::engine& engine, const ml::array& array) -> std::string {
            const auto steps = engine.explain({array});
            EXPECT_TRUE(steps) << steps.error();
            const auto found =
                std::ranges::find(*steps, std::string_view{"convolve"}, &ml::engine_step::operation);

            return found == steps->end() ? "no convolution"
                                         : std::string{found->kernel.value_or("no kernel")};
        }

        static auto floats_in(const ml::vk::engine& engine, const ml::array& array) -> floats {
            const auto tensor = engine.read(array);
            EXPECT_TRUE(tensor) << tensor.error();

            return tensor ? std::ranges::to<std::vector>(*tensor->values<float>()) : floats{};
        }

        template <typename MakeType>
        [[nodiscard]] auto by_both(const MakeType& make) const -> std::pair<floats, floats> {
            const auto array = make();
            EXPECT_EQ(kernel_of(engine(), array), "winograd");
            const auto again = make();
            EXPECT_NE(kernel_of(direct(), again), "winograd");

            return {floats_in(engine(), array), floats_in(direct(), again)};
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
            const auto options = ml::convolution_options{.padding = given.padding};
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
                                                   array_of({inputs}, drawn({inputs}, 5)), options);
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

        static auto facts_of_a_card() -> detail::facts {
            const auto listed = [](component_type total) -> gpu::vk::cooperative_matrix_properties {
                return {
                    .rows = 16,
                    .columns = 16,
                    .inner = 16,
                    .left = component_type::float16,
                    .right = component_type::float16,
                    .addend = total,
                    .result = total,
                    .saturating = false,
                    .scope = gpu::vk::scope::subgroup,
                };
            };

            return {
                .features = ml::vk::engine::features(),
                .matrices = {listed(component_type::float16), listed(component_type::float32)},
                .subgroups = {.min = 32, .max = 64, .selectable = true},
                .largest_buffer = std::uint64_t{1} << 32U,
            };
        }

        static auto zeros(const ml::shape& shape, ml::dtype dtype = ml::dtype::float32) -> ml::array {
            return ml::full(shape, 0, dtype);
        }

        static auto convolution_of(const outline& given, const ml::convolution_options& options = {},
                                   std::uint64_t side = 3, ml::dtype dtype = ml::dtype::float32)
            -> ml::array {
            const auto [pictures, inputs, height, width] = given.value;
            auto padded = options;
            padded.padding = given.padding;

            return ml::convolve(zeros({pictures, inputs, height, width}, dtype),
                                zeros({given.outputs, inputs / options.groups, side, side}, dtype),
                                std::nullopt, padded);
        }

        static auto slope_of(nodes::role role, const outline& given, std::optional<ml::dtype> narrow = {})
            -> ml::array {
            const auto [pictures, inputs, height, width] = given.value;
            const auto value = zeros({pictures, inputs, height, width});
            const auto weight = zeros({given.outputs, inputs, 3, 3});
            const auto made = ml::convolve(value, weight, std::nullopt,
                                           {
                                               .stride = given.stride,
                                               .padding = given.padding,
                                               .multiply_in = narrow,
                                           });
            const auto slopes = ml::gradients(ml::sum(made * zeros(made.shape())), {value, weight});

            return slopes[role == nodes::role::first ? 0 : 1];
        }

        static auto chosen(const detail::facts& facts, const ml::array& array) -> std::string {
            const auto& node = std::get<nodes::convolve>(ml::detail::operation::of(array).node());
            const auto choice = detail::choose(facts, node, array);
            EXPECT_TRUE(choice) << choice.error();

            return choice ? detail::describe(node, *choice) : "";
        }
    };

    TEST_F(ml_winograd, values_and_slopes_equal_the_direct_sums) {
        make_both();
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

    TEST_F(ml_winograd, slopes_of_strides_equal_the_direct_sums) {
        make_both();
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
                return ml::convolve_transposed(all.slope, all.weight, array_of({inputs}, drawn({inputs}, 5)),
                                               options);
            });
        }
    }

    TEST_F(ml_winograd, a_long_sum_keeps_its_digits) {
        constexpr auto large = 0x1p24F;
        constexpr auto terms = std::uint64_t{1024};
        constexpr auto of_a_part = 8;
        constexpr auto channels = std::uint64_t{48};

        make_both();
        if (!ready()) {
            return;
        }

        const auto one_large = [&](const ml::shape& shape, float others) -> ml::array {
            auto values = floats(terms, others);
            std::ranges::fill_n(values.begin(), of_a_part, 0.0F);
            values[0] = large;
            const auto along_the_sum =
                shape.extents()[0] == 1 ? ml::shape{1, terms, 1, 1} : ml::shape{terms, 1, 1, 1};

            return ml::broadcast(array_of(along_the_sum, values), shape);
        };
        const auto expect_all = [&](const ml::array& array, float expected) -> void {
            EXPECT_EQ(kernel_of(engine(), array), "winograd");
            for (const auto value : floats_in(engine(), array)) {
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

    TEST_F(ml_winograd, a_folded_convolution_has_the_bits_of_its_separate_steps) {
        make_both();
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
                const auto folded = rectified(leaks);
                EXPECT_EQ(kernel_of(engine(), folded), "winograd");
                EXPECT_EQ(steps_of(engine(), folded).size(), 1U);
                const auto separate = rectified(leaks);
                EXPECT_EQ(kernel_of(apart(), separate), "winograd");
                EXPECT_EQ(steps_of(apart(), separate).size(), 4U);
                expect_as_apart(folded, separate);
            }
        }
    }

    TEST_F(ml_winograd, an_infinity_never_vanishes) {
        constexpr auto side = std::uint64_t{12};
        constexpr auto pictures = side * side;
        constexpr auto channels = std::uint64_t{64};
        constexpr auto most_reached = 25;

        make_both();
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
                SCOPED_TRACE(std::format("{}, {}", bad, name));
                const auto [found, expected] = by_both([&] -> ml::array {
                    const auto value = array_of(shape, values);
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
                    ml::convolve(array_of(shape, values), taps, std::nullopt, {.padding = {1, 1}});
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

        make_both();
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
                    SCOPED_TRACE(std::format("a weight of {}, {}, {}", bad,
                                             has_an_object ? "an object" : "nothing at all", name));
                    const auto [found, expected] = by_both([&] -> ml::array {
                        return made_in(array_of(shape, values), array_of(taps, weights), stride);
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

    TEST_F(ml_winograd, the_choice_follows_from_shapes_and_facts) {
        using enum nodes::role;
        constexpr auto by_fours = "tiles of 4 by Winograd";
        constexpr auto by_twos = "tiles of 2 by Winograd";
        constexpr auto directly = "plain";
        constexpr auto on_matrices = "tiles of 16";
        constexpr auto float16 = ml::dtype::float16;

        const auto card = facts_of_a_card();
        auto without_matrices = card;
        without_matrices.matrices.clear();
        const auto shape_of = [](nodes::role role, const outline& given,
                                 std::optional<ml::dtype> narrow = {}) -> ml::array {
            return role == result ? convolution_of(given, {.multiply_in = narrow})
                                  : slope_of(role, given, narrow);
        };

        for (const auto pictures : {1U, 64U}) {
            for (const auto& [role, inputs, outputs, height, width, expected] : {
                     std::tuple{result, 64U, 64U, 100U, 200U, by_fours},
                     std::tuple{result, 63U, 64U, 16U, 16U, by_fours},
                     std::tuple{result, 64U, 48U, 16U, 16U, by_fours},
                     std::tuple{result, 63U, 127U, 16U, 17U, directly},
                     std::tuple{result, 48U, 128U, 16U, 17U, by_fours},
                     std::tuple{result, 47U, 64U, 8U, 8U, directly},
                     std::tuple{result, 64U, 47U, 8U, 8U, directly},
                     std::tuple{first, 64U, 64U, 100U, 200U, by_fours},
                     std::tuple{first, 127U, 48U, 16U, 17U, directly},
                     std::tuple{first, 128U, 48U, 16U, 17U, by_fours},
                     std::tuple{first, 64U, 47U, 8U, 8U, directly},
                     std::tuple{second, 48U, 48U, 100U, 200U, by_fours},
                     std::tuple{second, 47U, 48U, 8U, 8U, directly},
                     std::tuple{result, 64U, 64U, 2U, 40U, by_twos},
                     std::tuple{first, 64U, 64U, 40U, 2U, by_twos},
                     std::tuple{second, 64U, 64U, 1U, 40U, by_twos},
                     std::tuple{result, 1023U, 64U, 16U, 16U, by_fours},
                     std::tuple{result, 1024U, 64U, 18U, 18U, by_twos},
                     std::tuple{result, 1024U, 64U, 18U, 19U, by_fours},
                     std::tuple{first, 64U, 1024U, 18U, 18U, by_twos},
                     std::tuple{second, 1024U, 48U, 18U, 18U, by_twos},
                     std::tuple{result, 64U, 2047U, 8U, 8U, by_twos},
                     std::tuple{result, 64U, 2048U, 15U, 17U, directly},
                     std::tuple{result, 64U, 2048U, 16U, 16U, by_twos},
                     std::tuple{result, 2560U, 64U, 8U, 8U, by_twos},
                     std::tuple{first, 2560U, 64U, 16U, 19U, directly},
                     std::tuple{first, 2560U, 64U, 16U, 20U, by_twos},
                     std::tuple{first, 64U, 2560U, 8U, 8U, by_twos},
                     std::tuple{second, 2560U, 2560U, 8U, 8U, by_twos},
                     std::tuple{result, 8192U, 64U, 8U, 8U, by_twos},
                     std::tuple{result, 8193U, 64U, 8U, 8U, directly},
                     std::tuple{first, 8193U, 64U, 100U, 200U, directly},
                     std::tuple{second, 64U, 8193U, 8U, 8U, directly},
                 }) {
                SCOPED_TRACE(std::format("role {}, {} to {} channels, {} by {} pixels, {} pictures",
                                         std::to_underlying(role), inputs, outputs, height, width, pictures));
                const auto given = outline{.value = {pictures, inputs, height, width}, .outputs = outputs};
                EXPECT_EQ(chosen(card, shape_of(role, given)), expected);
            }

            for (const auto& [role, channels, height, width, beside_matrices, without] : {
                     std::tuple{result, 256U, 2U, 2U, by_twos, by_twos},
                     std::tuple{result, 256U, 2U, 3U, on_matrices, by_twos},
                     std::tuple{result, 256U, 28U, 28U, on_matrices, by_fours},
                     std::tuple{result, 255U, 2U, 2U, on_matrices, directly},
                     std::tuple{first, 256U, 2U, 2U, by_twos, by_twos},
                     std::tuple{first, 256U, 4U, 4U, on_matrices, by_fours},
                     std::tuple{second, 256U, 8U, 8U, by_fours, by_fours},
                     std::tuple{second, 256U, 8U, 9U, on_matrices, by_fours},
                     std::tuple{second, 255U, 4U, 4U, on_matrices, directly},
                     std::tuple{result, 1280U, 8U, 8U, on_matrices, by_twos},
                     std::tuple{first, 2560U, 8U, 8U, on_matrices, directly},
                 }) {
                SCOPED_TRACE(std::format("role {} in float16, {} channels, {} by {} pixels, {} pictures",
                                         std::to_underlying(role), channels, height, width, pictures));
                const auto given = outline{.value = {pictures, channels, height, width}, .outputs = channels};
                EXPECT_TRUE(chosen(card, shape_of(role, given, float16)).starts_with(beside_matrices));
                EXPECT_EQ(chosen(without_matrices, shape_of(role, given, float16)), without);
            }
        }

        for (const auto& [role, inputs, outputs, stride, expected] : {
                 std::tuple{first, 48U, 48U, 2U, by_fours},
                 std::tuple{first, 48U, 47U, 2U, directly},
                 std::tuple{first, 64U, 64U, 3U, directly},
                 std::tuple{second, 64U, 128U, 2U, by_fours},
                 std::tuple{second, 63U, 128U, 2U, directly},
                 std::tuple{second, 512U, 127U, 2U, directly},
                 std::tuple{second, 64U, 128U, 3U, directly},
             }) {
            SCOPED_TRACE(std::format("role {}, {} to {} channels, stride {}", std::to_underlying(role),
                                     inputs, outputs, stride));
            const auto given =
                outline{.value = {1, inputs, 28, 28}, .outputs = outputs, .stride = {1, stride}};
            EXPECT_EQ(chosen(card, slope_of(role, given)), expected);
        }
        constexpr auto with_a_stride = outline{.value = {1, 256, 4, 4}, .outputs = 256, .stride = {2, 2}};
        for (const auto role : {first, second}) {
            EXPECT_TRUE(chosen(card, slope_of(role, with_a_stride, float16)).starts_with(on_matrices));
            EXPECT_EQ(chosen(without_matrices, slope_of(role, with_a_stride, float16)), directly);
        }

        constexpr auto plain = outline{.value = {1, 64, 12, 12}, .outputs = 64};
        EXPECT_EQ(chosen(card, convolution_of({.value = {1, 64, 1, 12}, .outputs = 64, .padding = {2, 1}})),
                  by_twos);
        EXPECT_EQ(chosen(card, convolution_of({.value = {1, 64, 12, 12}, .outputs = 64, .padding = {3, 1}})),
                  directly);
        EXPECT_EQ(chosen(card, convolution_of(plain, {.stride = {1, 2}})), directly);
        EXPECT_EQ(chosen(card, convolution_of(plain, {.dilation = {2, 1}})), directly);
        EXPECT_EQ(chosen(card, convolution_of({.value = {1, 128, 12, 12}, .outputs = 128}, {.groups = 2})),
                  directly);
        EXPECT_EQ(chosen(card, convolution_of(plain, {}, 5)), directly);
        EXPECT_EQ(chosen(card, convolution_of(plain, {}, 3, ml::dtype::float64)), directly);
        EXPECT_TRUE(chosen(card, convolution_of(plain, {}, 3, float16)).starts_with(on_matrices));

        auto exact = card;
        exact.prefer = preference::accuracy;
        for (const auto role : {result, first, second}) {
            EXPECT_EQ(chosen(exact, shape_of(role, plain)), directly);
        }
        auto on_tiles = card;
        on_tiles.prefer = preference::matrices;
        constexpr auto deep = outline{.value = {1, 256, 2, 2}, .outputs = 256};
        EXPECT_TRUE(chosen(on_tiles, shape_of(result, deep, float16)).starts_with(on_matrices));
        EXPECT_EQ(chosen(on_tiles, shape_of(result, plain)), by_fours);

        for (const auto& [role, given] : {
                 std::pair{result, outline{.value = {1, 63, 16, 17}, .outputs = 64}},
                 std::pair{result, outline{.value = {1, 64, 8, 8}, .outputs = 2048}},
                 std::pair{first, outline{.value = {1, 2560, 8, 8}, .outputs = 1280}},
             }) {
            const auto array = shape_of(role, given);
            const auto& node = std::get<nodes::convolve>(ml::detail::operation::of(array).node());
            EXPECT_EQ(detail::candidates(card, node, array).back().choice.kernel, "winograd");
        }

        auto small = card;
        small.largest_buffer = std::uint64_t{128} << 20U;
        for (const auto role : {result, first, second}) {
            for (const auto& given : {plain, outline{.value = {4, 8192, 32, 32}, .outputs = 8192}}) {
                EXPECT_EQ(chosen(small, shape_of(role, given)), by_fours);
            }
        }

        const auto stays_whole = [&](const outline& given) -> bool {
            const auto array = slope_of(second, given);
            const auto& node = std::get<nodes::convolve>(ml::detail::operation::of(array).node());
            return detail::winograd_keeps_whole_numbers(node, array);
        };
        EXPECT_TRUE(stays_whole({.value = {64, 48, 224, 224}, .outputs = 48}));
        EXPECT_FALSE(stays_whole({.value = {64, 48, 224, 225}, .outputs = 48}));
    }
} // namespace
