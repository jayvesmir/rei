#include <array>
#include <cstdint>
#include <format>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/kernels/matrices.hpp"
#include "rei/ml/backend/gpu/kernels/winograd_apart.hpp"
#include "rei/ml/backend/gpu/kernels/winograd_together.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/rules.hpp"
#include "rei/ml/backend/gpu/winograd.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tests/checks.hpp"
#include "rei/ml/tests/devices.hpp"
#include "rei/ml/tests/dispatches.hpp"

namespace ml = rei::ml;

namespace {
    namespace backend = ml::backend;
    namespace nodes = ml::detail::nodes;
    using ml::tests::chosen;

    struct outline {
        std::string_view name{};
        std::array<std::uint64_t, 4> value{};
        std::uint64_t outputs{};
        std::array<std::uint32_t, 2> padding{1, 1};
        std::array<std::uint32_t, 2> stride{1, 1};
    };

    class ml_winograd : public ml::tests::checks {
      protected:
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
    };

    TEST_F(ml_winograd, the_choice_follows_from_shapes_and_facts) {
        using enum nodes::role;
        constexpr auto by_fours = "tiles of 4 by Winograd";
        constexpr auto by_twos = "tiles of 2 by Winograd";
        constexpr auto directly = "plain";
        constexpr auto on_matrices = "tiles of 16";
        constexpr auto float16 = ml::dtype::float16;

        const auto card = ml::tests::rdna4();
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
        exact.prefer = ml::preference::accuracy;
        for (const auto role : {result, first, second}) {
            EXPECT_EQ(chosen(exact, shape_of(role, plain)), directly);
        }
        auto on_tiles = card;
        on_tiles.matrix_units = ml::matrix_units::wherever_possible;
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
            EXPECT_EQ(backend::candidates(card, node, array).back().choice.kernel, "winograd");
        }

        auto small = card;
        small.largest_buffer = std::uint64_t{128} << 20U;
        for (const auto role : {result, first, second}) {
            for (const auto& given : {plain, outline{.value = {4, 8192, 32, 32}, .outputs = 8192}}) {
                EXPECT_EQ(chosen(small, shape_of(role, given)), by_fours);
            }
        }

        constexpr auto tiled = std::array{
            backend::convolution_tiling{
                .variant = 0,
                .dtype = ml::dtype::float32,
                .sum = ml::dtype::float32,
                .result = ml::dtype::float32,
                .side = 8,
                .lines = 2,
                .lanes = 32,
            },
        };
        constexpr auto kinds = std::array{
            backend::convolution_kind{.target = result, .stride = 1},
            backend::convolution_kind{.target = first, .stride = 1},
        };
        auto in_float32 = ml::tests::m4();
        in_float32.multiplied.add(ml::dtype::float32);
        in_float32.matrices.push_back({
            .rows = 8,
            .columns = 8,
            .inner = 8,
            .left = ml::dtype::float32,
            .right = ml::dtype::float32,
            .addend = ml::dtype::float32,
            .result = ml::dtype::float32,
        });
        in_float32.rules.convolutions = tiled;
        constexpr auto with_two_steps = outline{.value = {1, 64, 12, 12}, .outputs = 64, .stride = {2, 2}};
        for (const auto role : {result, first}) {
            EXPECT_TRUE(chosen(in_float32, shape_of(role, plain)).starts_with("tiles of 8 in 2 lines"));
        }
        in_float32.rules.winograd_before_tiles = kinds;
        for (const auto role : {result, first}) {
            EXPECT_EQ(chosen(in_float32, shape_of(role, plain)), by_fours);
        }
        EXPECT_TRUE(chosen(in_float32, slope_of(first, with_two_steps)).starts_with("tiles of 8 in 2 lines"));
        in_float32.rules.fewest_channels_of_winograd = 65;
        EXPECT_TRUE(chosen(in_float32, shape_of(result, plain)).starts_with("tiles of 8 in 2 lines"));

        const auto stays_whole = [&](const outline& given) -> bool {
            const auto array = slope_of(second, given);
            const auto& node = std::get<nodes::convolve>(ml::detail::operation::of(array).node());
            return backend::winograd_keeps_whole_numbers(node, array);
        };
        EXPECT_TRUE(stays_whole({.value = {64, 48, 224, 224}, .outputs = 48}));
        EXPECT_FALSE(stays_whole({.value = {64, 48, 224, 225}, .outputs = 48}));
    }

    TEST_F(ml_winograd, its_products_fill_whole_tiles_of_matrices) {
        using apart = backend::kernels::winograd_apart::variant;
        using together = backend::kernels::winograd_together::variant;
        using tiled = backend::kernels::matrices::variant;
        using enum nodes::role;

        struct product {
            std::string kernel;
            std::uint32_t variant;
            std::uint32_t rows;
            std::uint32_t inner;
            std::uint32_t splits;
            apart before;
            together after;

            auto operator==(const product& other) const -> bool = default;
        };
        const auto product_on = [](const backend::facts& facts, const ml::array& array) -> product {
            auto target = ml::tests::noting_target{};
            auto recorder = backend::recorder{facts, target};
            const auto tensor_of = [&](const ml::array& each) -> backend::tensor {
                return *recorder.scratch(ml::dtype::float32,
                                         std::ranges::to<backend::extents>(each.shape().extents()));
            };
            const auto& source = ml::detail::operation::of(array);
            const auto operands =
                source.inputs() | std::views::transform(tensor_of) | std::ranges::to<std::vector>();
            const auto recorded = backend::record_winograd(recorder, std::get<nodes::convolve>(source.node()),
                                                           {.variant = 4}, operands, {}, tensor_of(array));
            EXPECT_TRUE(recorded) << recorded.error();

            const auto noted = target.noted();
            EXPECT_EQ(noted.size(), 4U);
            const auto& multiplied = noted[2];
            const auto is_tiled = multiplied.kernel == "matrices";
            return {
                .kernel = multiplied.kernel,
                .variant = multiplied.variant,
                .rows = is_tiled ? multiplied.pushed[8] / multiplied.pushed[1] : multiplied.pushed[0],
                .inner = is_tiled ? multiplied.pushed[0] : multiplied.pushed[1],
                .splits = is_tiled ? multiplied.constants[1].bits / multiplied.constants[0].bits : 1,
                .before = static_cast<apart>(noted[0].variant),
                .after = static_cast<together>(noted[3].variant),
            };
        };

        const auto facts = ml::tests::m4_with_matrices();
        const auto low = std::to_underlying(tiled::float32_8);
        const auto low_in_parts = std::to_underlying(tiled::float32_8_in_parts);
        const auto tall = std::to_underlying(tiled::float32_8_tall);
        const auto in_parts = std::to_underlying(tiled::float32_8_tall_in_parts);
        constexpr auto uneven = outline{.value = {1, 64, 20, 28}, .outputs = 96};
        constexpr auto more_than_64_channels = outline{.value = {1, 80, 20, 28}, .outputs = 96};
        constexpr auto off_the_tiles = outline{.value = {1, 64, 20, 28}, .outputs = 100};
        constexpr auto whole = outline{.value = {4, 64, 16, 32}, .outputs = 64};
        EXPECT_EQ(
            product_on(facts, convolution_of(uneven)),
            (product{"matrices", low, 48, 64, 1, apart::float32_in_sixteens, together::float32_in_sixteens}));
        EXPECT_EQ(product_on(facts, slope_of(second, uneven)),
                  (product{"matrices", in_parts, 96, 48, 1, apart::float32_in_sixteens, together::float32}));
        EXPECT_EQ(product_on(facts, convolution_of(whole)),
                  (product{"matrices", tall, 128, 64, 1, apart::float32, together::float32}));
        EXPECT_EQ(product_on(facts, convolution_of(more_than_64_channels)),
                  (product{"matrices", low_in_parts, 48, 80, 1, apart::float32_in_sixteens,
                           together::float32_in_sixteens}));

        auto plain = facts;
        plain.matrix_units = ml::matrix_units::never;
        for (const auto& [without, given] : {
                 std::pair{facts, off_the_tiles},
                 std::pair{ml::tests::m4(), uneven},
                 std::pair{plain, uneven},
             }) {
            EXPECT_EQ(product_on(without, convolution_of(given)),
                      (product{"matmul", 0, 35, 64, 1, apart::float32, together::float32}));
        }
    }
} // namespace
