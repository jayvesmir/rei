#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <optional>
#include <random>
#include <ranges>
#include <string_view>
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
    class ml_metal_convolution : public ml::tests::engines {
      protected:
        static auto drawn(std::uint32_t seed, const ml::shape& shape) -> ml::array {
            auto random = std::mt19937{seed};
            auto values = std::vector<float>(*shape.elements());
            std::ranges::generate(values, [&] -> float { return static_cast<float>(random() % 11) - 5; });

            return floats(shape, values);
        }
    };

    TEST_F(ml_metal_convolution, strides_are_taken_as_products_of_laid_out_taps) {
        struct outline {
            std::string_view name;
            ml::shape value;
            ml::shape weight;
            ml::convolution_options options{.stride = {2, 2}, .padding = {1, 1}};
        };
        const auto outlines = std::array{
            outline{
                .name = "a sheet for each picture",
                .value = {3, 8, 7, 15},
                .weight = {256, 8, 3, 3},
            },
            outline{
                .name = "all pictures on one sheet",
                .value = {5, 6, 11, 9},
                .weight = {272, 6, 3, 2},
                .options = {.stride = {2, 3}, .dilation = {2, 1}},
            },
            outline{
                .name = "sheets of more than 32 MiB",
                .value = {19, 128, 39, 39},
                .weight = {256, 128, 3, 3},
            },
        };

        make_engine();
        if (!ready()) {
            return;
        }
        if (!std::ranges::contains(built_matrices(), ml::dtype::float32)) {
            GTEST_SKIP() << "the device has no matrices of float32";
        }

        const auto direct = another_engine({.prefer = ml::preference::accuracy});
        for (const auto& given : outlines) {
            SCOPED_TRACE(given.name);
            const auto value_and_slopes = [&] -> std::vector<ml::array> {
                const auto value = drawn(1, given.value);
                const auto weight = drawn(2, given.weight);
                const auto made = ml::convolve(value, weight, std::nullopt, given.options);
                auto arrays = ml::gradients(ml::sum(made * drawn(3, made.shape())), {value, weight});
                arrays.push_back(made);

                return arrays;
            };

            const auto found = value_and_slopes();
            for (const auto& array : found) {
                EXPECT_EQ(product_step_of(engine(), array).kernel, "unfold");
            }
            for (const auto& [array, again] : std::views::zip(found, value_and_slopes())) {
                EXPECT_TRUE(std::ranges::equal(values_of<float>(array), values_of<float>(direct, again)));
            }
        }
    }

    TEST_F(ml_metal_convolution, winograd_keeps_its_error_over_many_channels) {
        constexpr auto limit = 2.5e-6;
        constexpr auto side = std::uint64_t{16};
        constexpr auto outputs = std::uint64_t{64};
        constexpr auto taps = std::uint64_t{3};
        make_engine();
        if (!ready()) {
            return;
        }

        for (const auto& [inputs, seed] : {std::pair{192U, 20U}, std::pair{256U, 8U}}) {
            SCOPED_TRACE(std::format("{} channels", inputs));
            auto random = std::mt19937{seed};
            const auto normal_numbers = [&](std::uint64_t count) -> std::vector<float> {
                auto normal = std::normal_distribution<float>{};
                auto numbers = std::vector<float>(count);
                std::ranges::generate(numbers, [&] -> float { return normal(random); });
                return numbers;
            };
            const auto value = normal_numbers(inputs * side * side);
            const auto weight = normal_numbers(outputs * inputs * taps * taps);
            const auto made = ml::convolve(floats({1, inputs, side, side}, value),
                                           floats({outputs, inputs, taps, taps}, weight), std::nullopt,
                                           {.padding = {1, 1}});
            EXPECT_EQ(product_step_of(engine(), made).kernel, "winograd");

            const auto exact = [&](std::uint64_t output, std::uint64_t row, std::uint64_t column) -> double {
                auto sum = 0.0;
                for (auto i = std::uint64_t{}; i < inputs * taps * taps; i++) {
                    const auto from_row = row + (i / taps % taps);
                    const auto from_column = column + (i % taps);
                    if (from_row >= 1 && from_row <= side && from_column >= 1 && from_column <= side) {
                        const auto pixel = ((from_row - 1) * side) + from_column - 1;
                        sum += double{weight[(output * inputs * taps * taps) + i]} *
                               value[(i / taps / taps * side * side) + pixel];
                    }
                }
                return sum;
            };
            const auto found = values_of<float>(made);
            ASSERT_EQ(found.size(), outputs * side * side);
            auto error = 0.0;
            auto largest = 0.0;
            for (auto i = 0uz; i < found.size(); i++) {
                const auto expected = exact(i / side / side, i / side % side, i % side);
                error = std::max(error, std::abs(found[i] - expected));
                largest = std::max(largest, std::abs(expected));
            }
            EXPECT_LE(error, limit * largest);
        }
    }
} // namespace
