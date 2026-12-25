#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <random>
#include <ranges>
#include <string_view>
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
} // namespace
