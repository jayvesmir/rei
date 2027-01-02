#include <algorithm>
#include <any>
#include <array>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <ranges>
#include <set>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/attention.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/detail/places.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/kernel.hpp"
#include "rei/ml/linear.hpp"
#include "rei/ml/loss.hpp"
#include "rei/ml/norm.hpp"
#include "rei/ml/pool.hpp"
#include "rei/ml/random.hpp"
#include "rei/ml/recurrent.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::tests {
    namespace {
        using detail::operation;
        namespace nodes = detail::nodes;

        constexpr auto huge = std::uint64_t{1} << 40;

        auto zeros(ml::dtype dtype, ml::shape shape) -> ml::array {
            return ml::array{*ml::tensor::make(dtype, std::move(shape))};
        }

        auto indices(ml::shape shape, const std::vector<std::int32_t>& values) -> ml::array {
            return ml::array::make(std::move(shape), values);
        }

        auto refusal(const ml::array& array) -> std::optional<std::error_code> {
            return array.error().transform(&rei::error::code);
        }
    } // namespace

    TEST(ml_array, shapes_broadcast_and_reductions_drop_their_axes_unless_told_to_keep_them) {
        struct broadcast {
            ml::shape left;
            ml::shape right;
            ml::shape common;
        };

        const auto table = std::array{
            broadcast{.left = {2, 3}, .right = {2, 3}, .common = {2, 3}},
            broadcast{.left = {2, 3}, .right = {3}, .common = {2, 3}},
            broadcast{.left = {2, 1}, .right = {1, 3}, .common = {2, 3}},
            broadcast{.left = {5, 1, 4}, .right = {3, 1}, .common = {5, 3, 4}},
            broadcast{.left = {}, .right = {4}, .common = {4}},
            broadcast{.left = {1}, .right = {1, 1}, .common = {1, 1}},
        };
        for (const auto& [left, right, common] : table) {
            for (const auto& [first, second] : {std::pair{left, right}, std::pair{right, left}}) {
                const auto made = ml::full(first, 1) + ml::full(second, 2);
                ASSERT_FALSE(made.error()) << made.error()->detail();
                EXPECT_EQ(made.shape(), common);

                for (const auto& input : operation::of(made).inputs()) {
                    EXPECT_EQ(input.shape(), common);
                }
            }
        }

        const auto mask = ml::full({2, 1, 1}, 1) > 0;
        EXPECT_EQ(mask.dtype(), ml::dtype::boolean);
        EXPECT_EQ(ml::select(mask, ml::full({3, 1}, 1), ml::full({4}, 0)).shape(), (ml::shape{2, 3, 4}));

        const auto cube = ml::full({2, 3, 4}, 1);
        for (const auto& [dropped, kept] : {
                 std::pair{ml::sum(cube), ml::sum(cube, ml::reduced_axes::keep)},
                 std::pair{ml::max(cube), ml::max(cube, ml::reduced_axes::keep)},
                 std::pair{ml::min(cube), ml::min(cube, ml::reduced_axes::keep)},
                 std::pair{ml::mean(cube), ml::mean(cube, ml::reduced_axes::keep)},
             }) {
            EXPECT_EQ(dropped.shape(), ml::shape{});
            EXPECT_EQ(kept.shape(), (ml::shape{1, 1, 1}));
        }
        EXPECT_EQ(ml::sum(cube, {1}).shape(), (ml::shape{2, 4}));
        EXPECT_EQ(ml::argmax(cube, -1, ml::reduced_axes::keep).shape(), (ml::shape{2, 3, 1}));

        const auto places = ml::argmax(ml::full({6, 3}, 1), 1);
        EXPECT_EQ(ml::equal(places, ml::full({6}, 0, ml::dtype::int32)).shape(), (ml::shape{6}));

        for (const auto& [reduced, shape] : {
                 std::pair{ml::reduced_axes::drop, ml::shape{3}},
                 std::pair{ml::reduced_axes::keep, ml::shape{1, 3, 1}},
             }) {
            const auto folded = ml::max(cube, {-1, 0}, reduced);
            EXPECT_EQ(folded.shape(), shape);
            EXPECT_EQ(std::get<nodes::reduce>(operation::of(folded).node()).axes,
                      (std::vector<std::uint32_t>{0, 2}));
        }

        EXPECT_EQ(ml::matmul(ml::full({2, 3}, 1), ml::full({3, 4}, 1)).shape(), (ml::shape{2, 4}));
        EXPECT_EQ(ml::transpose(cube, {2, 0, -2}).shape(), (ml::shape{4, 2, 3}));
        EXPECT_EQ(ml::reshape(cube, {6, 4}).shape(), (ml::shape{6, 4}));
        EXPECT_EQ(ml::broadcast(cube, {5, 2, 3, 4}).shape(), (ml::shape{5, 2, 3, 4}));

        const auto line = ml::full({1, 3}, 1);
        EXPECT_EQ(ml::sum(line, {0}).shape(), ml::shape{3});
        for (const auto& same : {
                 ml::sum(line, {0}, ml::reduced_axes::keep),
                 ml::max(line, ml::axes{}),
                 ml::broadcast(line, {1, 3}),
                 ml::reshape(line, {1, 3}),
                 ml::convert(line, ml::dtype::float32),
             }) {
            EXPECT_EQ(operation::id_of(same), operation::id_of(line));
        }
    }

    TEST(ml_array, numbers_make_an_array_of_the_type_asked_for_or_of_their_own) {
        const auto tensor_in = [](const ml::array& array) -> const ml::tensor& {
            return **std::any_cast<detail::given_tensor>(&operation::output_of(array).value);
        };

        const auto table = ml::array::make({2, 3}, {1, 2.5, -3, 4U, 0x1p-20F, 6});
        ASSERT_FALSE(table.error()) << table.error()->detail();
        EXPECT_EQ(table.dtype(), ml::dtype::float32);
        EXPECT_EQ(table.shape(), (ml::shape{2, 3}));
        EXPECT_TRUE(std::ranges::equal(*tensor_in(table).values<float>(),
                                       std::array{1.0F, 2.5F, -3.0F, 4.0F, 0x1p-20F, 6.0F}));

        const auto halves = ml::array::make({2, 1}, {1, -0.5}, ml::dtype::float16);
        EXPECT_TRUE(std::ranges::equal(*tensor_in(halves).values<std::uint16_t>(),
                                       std::array<std::uint16_t, 2>{0x3C00, 0xB800}));

        const auto places = std::vector<std::int64_t>{7, -(std::int64_t{1} << 40)};
        const auto own = ml::array::make({2}, places);
        EXPECT_EQ(own.dtype(), ml::dtype::int64);
        EXPECT_TRUE(std::ranges::equal(*tensor_in(own).values<std::int64_t>(), places));
    }

    TEST(ml_array, a_mistake_names_the_operator_both_operands_and_the_callers_line) {
        const auto expect = [](const ml::array& made, ml::error_code code, std::string_view text,
                               std::source_location location = std::source_location::current()) -> void {
            ASSERT_TRUE(made.error()) << text;
            EXPECT_EQ(made.error()->code(), code) << text;
            EXPECT_TRUE(made.error()->detail().starts_with(std::format("{}: ", text)))
                << made.error()->detail();
            EXPECT_EQ(made.error()->location().line(), location.line()) << text;
            EXPECT_STREQ(made.error()->location().file_name(), location.file_name());
        };

        const auto two = ml::full({2}, 1);
        const auto three = ml::full({3}, 1);
        const auto wide = ml::full({64, 2}, 1);
        const auto counts = ml::full({2}, 1, ml::dtype::uint8);

        const auto line = std::source_location::current().line() + 1;
        const auto mask = two > 0;
        EXPECT_EQ(operation::of(mask).location().line(), line);

        for (const auto& [made, name] : {
                 std::pair{ml::relu(two), "relu"},
                 std::pair{ml::minimum(two, 0), "minimum"},
                 std::pair{two <= 0, "less_equal"},
                 std::pair{ml::max(two), "max"},
                 std::pair{ml::detach(two), "detach"},
             }) {
            EXPECT_EQ(detail::name_of(operation::of(made).node()), name);
        }

        expect(two + three, ml::error_code::shape_mismatch, "add of float32 [2] and float32 [3]");
        expect(three > two, ml::error_code::shape_mismatch, "greater of float32 [3] and float32 [2]");
        expect(ml::equal(1, 2), ml::error_code::invalid_argument, "equal of 1 and 2");
        expect(-mask, ml::error_code::no_kernel, "negate of boolean [2]");
        expect(300 - counts, ml::error_code::invalid_argument, "subtract of 300 and uint8 [2]");
        expect(ml::tanh(counts), ml::error_code::no_kernel, "tanh of uint8 [2]");
        expect(ml::select(mask, two, three), ml::error_code::shape_mismatch,
               "select of boolean [2] and float32 [2] and float32 [3]");
        expect(ml::select(two, 0, two), ml::error_code::no_kernel,
               "select of float32 [2] and 0 and float32 [2]");
        expect(ml::matmul(wide, wide), ml::error_code::shape_mismatch,
               "matmul of float32 [64, 2] and float32 [64, 2]");
        expect(ml::matmul(wide, two), ml::error_code::shape_mismatch,
               "matmul of float32 [64, 2] and float32 [2]");
        expect(ml::sum(wide, {2}), ml::error_code::invalid_argument, "sum of float32 [64, 2]");
        expect(ml::sum(wide, {-3}), ml::error_code::invalid_argument, "sum of float32 [64, 2]");
        expect(ml::max(wide, {0, -2}), ml::error_code::invalid_argument, "max of float32 [64, 2]");
        expect(ml::min(wide, {0, -2}), ml::error_code::invalid_argument, "min of float32 [64, 2]");
        expect(ml::argmin(wide, 2), ml::error_code::invalid_argument, "argmin of float32 [64, 2]");
        expect(ml::argmax(mask, 0), ml::error_code::no_kernel, "argmax of boolean [2]");
        expect(ml::sort(wide, -3), ml::error_code::invalid_argument, "sort of float32 [64, 2]");
        expect(ml::argsort(mask, 0), ml::error_code::no_kernel, "argsort of boolean [2]");
        expect(ml::sort(ml::array{*ml::tensor::make(ml::dtype::float32, {0, 3})}, 1),
               ml::error_code::invalid_argument, "array of float32 [0, 3]");
        expect(ml::power(counts, 2), ml::error_code::no_kernel, "power of uint8 [2] and 2");
        expect(ml::transpose(wide, {0, 0}), ml::error_code::invalid_argument, "transpose of float32 [64, 2]");
        expect(ml::transpose(wide, {1}), ml::error_code::invalid_argument, "transpose of float32 [64, 2]");
        expect(ml::reshape(wide, {7}), ml::error_code::shape_mismatch, "reshape of float32 [64, 2]");
        expect(ml::broadcast(wide, {64, 3}), ml::error_code::shape_mismatch, "broadcast of float32 [64, 2]");
        expect(ml::broadcast(wide, {2}), ml::error_code::shape_mismatch, "broadcast of float32 [64, 2]");
        expect(ml::mean(wide, {2}), ml::error_code::invalid_argument, "mean of float32 [64, 2]");
        expect(ml::absolute(counts), ml::error_code::no_kernel, "absolute of uint8 [2]");
        expect(ml::slice(wide, 2, {.begin = 0, .end = 1}), ml::error_code::invalid_argument,
               "slice of float32 [64, 2]");
        expect(ml::slice(wide, -1, {.begin = 1, .end = 3}), ml::error_code::invalid_argument,
               "slice of float32 [64, 2]");
        expect(ml::slice(wide, 0, {.begin = 5, .end = 5}), ml::error_code::invalid_argument,
               "slice of float32 [64, 2]");
        expect(ml::concatenate({}, 0), ml::error_code::invalid_argument, "concatenate of 0 arrays on axis 0");
        expect(ml::concatenate({two}, 1), ml::error_code::invalid_argument,
               "concatenate of 1 arrays on axis 1");
        expect(ml::concatenate({two, counts}, 0), ml::error_code::shape_mismatch,
               "concatenate of 2 arrays on axis 0");
        expect(ml::concatenate({wide, wide, ml::full({64, 2, 1}, 1)}, 0), ml::error_code::shape_mismatch,
               "concatenate of 3 arrays on axis 0");
        expect(ml::resize(wide, {4, 4}), ml::error_code::shape_mismatch, "resize of float32 [64, 2]");
        expect(ml::full({2}, 0.5, ml::dtype::int32), ml::error_code::invalid_argument, "full of 0.5");
        expect(ml::array::make({2, 2}, {1, 300, 0, 0}, ml::dtype::uint8), ml::error_code::invalid_argument,
               "make of 300");
        expect(ml::array::make({2, 3}, {1, 2}), ml::error_code::shape_mismatch, "make of float32 [2, 3]");
        expect(ml::array::make({huge, huge}, std::vector<float>(1)), ml::error_code::shape_mismatch,
               "make of float32 [1099511627776, 1099511627776]");
        expect(ml::array{*ml::tensor::make(ml::dtype::float32, {0, 3})}, ml::error_code::invalid_argument,
               "array of float32 [0, 3]");
        expect(ml::matmul(ml::full({huge, 1}, 1), ml::full({1, huge}, 1)), ml::error_code::too_large,
               "matmul of float32 [1099511627776, 1] and float32 [1, 1099511627776]");
        expect(ml::full({huge, 1}, 1) + ml::full({1, huge}, 1), ml::error_code::too_large,
               "add of float32 [1099511627776, 1] and float32 [1, 1099511627776]");
    }

    TEST(ml_array, a_convolution_that_does_not_fit_names_both_shapes) {
        const auto pictures = ml::full({2, 6, 9, 8}, 1);
        const auto weights = ml::full({4, 3, 3, 2}, 1);
        const auto options = ml::convolution_options{
            .stride = {2, 3},
            .padding = {1, 0},
            .dilation = {2, 1},
            .groups = 2,
        };
        EXPECT_EQ(ml::convolve(pictures, weights, ml::full({4}, 1), options).shape(),
                  (ml::shape{2, 4, 4, 3}));
        EXPECT_EQ(
            ml::convolve_transposed(ml::full({2, 4, 4, 3}, 1), weights, ml::full({6}, 1), options).shape(),
            (ml::shape{2, 6, 9, 8}));

        const auto refused = [&](const ml::array& made, ml::error_code code,
                                 std::string_view wrong = {}) -> void {
            ASSERT_TRUE(made.error());
            EXPECT_EQ(made.error()->code(), code);
            EXPECT_TRUE(made.error()->detail().contains(wrong)) << made.error()->detail();
            EXPECT_TRUE(made.error()->detail().contains(
                std::format("float32 {} and float32 {}: ", pictures.shape(), weights.shape())))
                << made.error()->detail();
        };
        const auto with = [&](const ml::convolution_options& changed) -> ml::array {
            return ml::convolve(pictures, weights, {}, changed);
        };
        const auto mismatch = ml::error_code::shape_mismatch;
        const auto invalid = ml::error_code::invalid_argument;
        refused(with({}), mismatch);
        refused(with({.groups = 0}), invalid, "groups 0");
        refused(with({.stride = {1, 0}, .groups = 2}), invalid, "strides [1, 0]");
        refused(with({.dilation = {5, 1}, .groups = 2}), mismatch, "dilations [5, 1]");
        refused(with({.groups = 2, .multiply_in = ml::dtype::float32}), invalid);
        refused(with({.groups = 2, .multiply_in = ml::dtype::uint8}), invalid,
                "uint8 is not one of [float16, bfloat16, float8_e4m3, float8_e5m2, int8]");
        refused(ml::convolve(pictures, weights, ml::full({6}, 1), options), mismatch);
        refused(ml::convolve(pictures, weights, ml::full({4}, 1, ml::dtype::float16), options), mismatch);
        refused(ml::convolve_transposed(pictures, weights, {}, {.groups = 2}), mismatch);

        const auto single = ml::full({1, 4, 1, 1}, 1);
        EXPECT_FALSE(ml::convolve_transposed(single, weights, {}, {.padding = {1, 0}}).error());
        EXPECT_TRUE(ml::convolve_transposed(single, weights, {}, {.padding = {1, 1}}).error());

        const auto half = ml::full({1, 4, 3, 3}, 1, ml::dtype::float16);
        EXPECT_FALSE(ml::convolve(half, half, {}).error());
        EXPECT_TRUE(ml::convolve(half, half, {}, {.multiply_in = ml::dtype::bfloat16}).error());
        EXPECT_FALSE(ml::convolve(half, half, {}, {.multiply_in = ml::dtype::int8}).error());

        const auto small = ml::full({1, 4, 3, 3}, 1, ml::dtype::int8);
        EXPECT_FALSE(ml::convolve(small, small, ml::full({1}, 1, ml::dtype::int32)).error());
        EXPECT_TRUE(ml::convolve(small, small, ml::full({1}, 1, ml::dtype::int8)).error());
        EXPECT_TRUE(ml::convolve(small, small, {}, {.multiply_in = ml::dtype::float8_e4m3}).error());

        const auto endless = ml::full({1, 1, huge, 1}, 1);
        EXPECT_EQ(refusal(ml::convolve(endless, ml::full({1, 1, 1, 1}, 1), {})),
                  make_error_code(ml::error_code::too_large));

        const auto positions = ml::full({2, 2, 5, 7}, 1);
        EXPECT_EQ(ml::sample(pictures, positions).shape(), (ml::shape{2, 6, 5, 7}));
        EXPECT_TRUE(ml::sample(pictures, ml::full({1, 2, 5, 7}, 1)).error());
        EXPECT_TRUE(ml::sample(pictures, ml::convert(positions, ml::dtype::float16)).error());
        EXPECT_EQ(ml::resize(pictures, {3, 16}).shape(), (ml::shape{2, 6, 3, 16}));
        const auto flat = ml::resize(pictures, {0, 16});
        ASSERT_TRUE(flat.error());
        EXPECT_TRUE(flat.error()->detail().contains("[0, 16]")) << flat.error()->detail();
        EXPECT_EQ(operation::id_of(ml::resize(pictures, {9, 8})), operation::id_of(pictures));
        EXPECT_EQ(operation::id_of(ml::slice(pictures, 1, {.begin = 0, .end = 6})),
                  operation::id_of(pictures));
    }

    TEST(ml_array, stacks_of_matrices_broadcast_in_front_of_their_last_two_axes) {
        struct product {
            ml::shape left;
            ml::shape right;
            ml::shape result;
            std::size_t axes_of_the_kernel;
        };

        const auto table = std::array{
            product{.left = {3, 4}, .right = {4, 5}, .result = {3, 5}, .axes_of_the_kernel = 2},
            product{.left = {2, 3, 4}, .right = {4, 5}, .result = {2, 3, 5}, .axes_of_the_kernel = 2},
            product{.left = {3, 4}, .right = {2, 4, 5}, .result = {2, 3, 5}, .axes_of_the_kernel = 3},
            product{.left = {2, 3, 4}, .right = {2, 4, 5}, .result = {2, 3, 5}, .axes_of_the_kernel = 3},
            product{
                .left = {6, 1, 3, 4},
                .right = {2, 4, 5},
                .result = {6, 2, 3, 5},
                .axes_of_the_kernel = 4,
            },
        };
        for (const auto& [left, right, result, axes] : table) {
            const auto made = ml::matmul(ml::full(left, 1), ml::full(right, 1));
            ASSERT_FALSE(made.error()) << *made.error();
            EXPECT_EQ(made.shape(), result);

            const auto needed = detail::reachable(std::array{made});
            const auto kernel = std::ranges::find_if(needed, [](const ml::array& array) -> bool {
                return std::holds_alternative<nodes::matmul>(operation::of(array).node());
            });
            ASSERT_NE(kernel, needed.end());
            EXPECT_EQ(kernel->shape().extents().size(), axes) << std::format("{}", result);
            for (const auto& input : operation::of(*kernel).inputs()) {
                EXPECT_EQ(input.shape().extents().size(), axes) << std::format("{}", result);
            }
        }

        const auto refused = [](const ml::shape& left, const ml::shape& right,
                                std::string_view wrong) -> void {
            const auto made = ml::matmul(ml::full(left, 1), ml::full(right, 1));
            ASSERT_TRUE(made.error());
            EXPECT_EQ(made.error()->code(), ml::error_code::shape_mismatch);
            EXPECT_TRUE(made.error()->detail().contains(wrong)) << made.error()->detail();
        };
        refused({4}, {4, 5}, "two matrices or stacks of them");
        refused({2, 3, 4}, {2, 5, 4}, "4 columns do not fit 5 rows");
        refused({2, 3, 4}, {3, 4, 5}, "the stacks do not broadcast");
    }

    TEST(ml_array, a_lookup_names_an_index_of_the_host_outside_its_table) {
        const auto rows = ml::full({5, 2, 3}, 1);
        EXPECT_EQ(ml::take(rows, indices({2, 2}, {0, 4, 4, 1})).shape(), (ml::shape{2, 2, 2, 3}));
        EXPECT_EQ(ml::take(ml::full({5}, 1), indices({}, {4})).shape(), ml::shape{});

        for (const auto outside : {5, -1, std::numeric_limits<std::int32_t>::min()}) {
            const auto refused = ml::take(rows, indices({3}, {0, outside, 1}));
            const auto line = std::source_location::current().line() - 1;
            ASSERT_TRUE(refused.error()) << outside;
            EXPECT_EQ(refused.error()->code(), ml::error_code::invalid_argument);
            EXPECT_EQ(refused.error()->location().line(), line);
            EXPECT_TRUE(refused.error()->detail().contains(
                std::format("float32 [5, 2, 3] and int32 [3]: the index {} is outside the 5 rows", outside)))
                << refused.error()->detail();
        }

        auto places = *ml::tensor::make(ml::dtype::uint32, {2});
        for (const auto outside : {5U, std::numeric_limits<std::uint32_t>::max()}) {
            places.values<std::uint32_t>()->back() = outside;
            const auto refused = ml::take(rows, ml::array{places});
            ASSERT_TRUE(refused.error()) << outside;
            EXPECT_TRUE(refused.error()->detail().contains(
                std::format("uint32 [2]: the index {} is outside the 5 rows", outside)))
                << refused.error()->detail();
        }

        const auto computed = ml::convert(ml::full({3}, 9), ml::dtype::uint32);
        EXPECT_FALSE(ml::take(rows, computed).error());
        EXPECT_EQ(refusal(ml::take(rows, ml::full({3}, 1))), make_error_code(ml::error_code::no_kernel));
        EXPECT_EQ(refusal(ml::take(ml::full({}, 1), computed)),
                  make_error_code(ml::error_code::shape_mismatch));
    }

    TEST(ml_array, every_step_of_a_composed_operator_stands_at_the_callers_line) {
        const auto value = ml::full({4, 6}, 1);
        const auto pictures = ml::full({2, 4, 6, 6}, 1);
        const auto numbers = indices({4}, {0, 5, 1, 2});
        const auto cell = ml::recurrent_shape{.inputs = 6, .outputs = 3};
        const auto state = ml::full({4, 3}, 1);
        auto random = std::mt19937{7};
        const auto lstm = ml::lstm::make(random, cell);
        const auto gru = ml::gru::make(random, cell);
        const auto linear = ml::linear::make(random, {.inputs = 6, .outputs = 2});
        auto norm = ml::batch_norm::make(4);
        const auto given = detail::reachable(std::vector{
            value,
            pictures,
            numbers,
            state,
            lstm.input_weight,
            lstm.state_weight,
            lstm.input_bias,
            lstm.state_bias,
            gru.input_weight,
            gru.state_weight,
            gru.input_bias,
            gru.state_bias,
            linear.weight,
            *linear.bias,
            norm.weight,
            norm.bias,
            norm.statistics.mean,
            norm.statistics.variance,
        });

        const auto line = std::source_location::current().line();
        const auto results = std::vector<ml::array>{
            ml::gelu(value),
            ml::gelu_tanh(value),
            ml::silu(value),
            ml::argmax(value, 1),
            ml::argmin(value, 0),
            ml::sort(value, 1),
            ml::min(value),
            ml::softmax(value, 1),
            ml::log_softmax(value, 1),
            ml::pad(value, 0, {.before = 1, .after = 2}, 3),
            ml::pixel_shuffle(pictures, 2),
            ml::max_pool(pictures, {.window = {3, 3}, .stride = {{2, 2}}, .padding = {1, 1}}),
            ml::average_pool(pictures),
            ml::normalize(value, {1}),
            norm(pictures),
            norm.train(pictures),
            ml::group_norm::make(4, 2)(pictures),
            ml::layer_norm::make(6)(value),
            ml::rms_norm::make(6)(value),
            ml::cross_entropy(value, numbers),
            ml::binary_cross_entropy(value, value),
            ml::dropout(value, {7}, 0.5),
            ml::attention(value, value, value, ml::causal_mask(4)),
            linear(value),
            lstm(value, {.output = state, .cell = state}).cell,
            gru(value, state),
        };
        for (auto i = 0uz; i < results.size(); i++) {
            ASSERT_FALSE(results[i].error()) << results[i].error()->detail();
            for (const auto& array : detail::reachable(std::array{results[i]})) {
                if (std::ranges::contains(given, operation::id_of(array), &operation::id_of)) {
                    continue;
                }

                const auto location = operation::of(array).location();
                EXPECT_TRUE(std::string_view{location.file_name()}.ends_with("tests/array.cpp"))
                    << i << ": " << detail::name_of(operation::of(array).node()) << " at "
                    << location.file_name() << ':' << location.line();
                EXPECT_GT(location.line(), line);
            }
        }
    }

    TEST(ml_array, a_shader_of_ones_own_is_refused_at_once_when_it_cannot_run) {
        const auto input = ml::full({3}, 1);
        const auto outputs = std::vector<ml::kernel_output>{
            {.dtype = ml::dtype::float32, .shape = {3}},
            {.dtype = ml::dtype::int32, .shape = {2, 2}},
        };
        const auto made = ml::run({.source = "text"}, {input}, outputs);
        ASSERT_EQ(made.size(), 2U);
        EXPECT_EQ(made[0].shape(), ml::shape{3});
        EXPECT_EQ(made[1].dtype(), ml::dtype::int32);

        const auto expect_refusals = [](const std::vector<ml::array>& results, ml::error_code code,
                                        std::string_view wrong) -> void {
            ASSERT_EQ(results.size(), 2U);
            for (const auto& result : results) {
                ASSERT_TRUE(result.error());
                EXPECT_EQ(result.error()->code(), code);
                EXPECT_TRUE(result.error()->detail().contains(wrong)) << result.error()->detail();
            }
        };
        const auto invalid = ml::error_code::invalid_argument;
        expect_refusals(ml::run({.source = std::string{}, .name = "twist"}, {input}, outputs), invalid,
                        "twist: it has no shader");
        expect_refusals(ml::run({.source = "text", .groups = {4, 0, 1}, .name = "twist"}, {input}, outputs),
                        invalid, "twist: [4, 0, 1] work groups compute nothing");
        expect_refusals(ml::run({.source = "text"}, {input},
                                {outputs[0], {.dtype = ml::dtype::float32, .shape = {2, 0}}}),
                        invalid, "[2, 0] has no elements");
        expect_refusals(ml::run({.source = "text"}, {input, ml::sum(input, {7})}, outputs), invalid,
                        "sum of float32 [3]");
    }

    TEST(ml_array, the_first_error_travels_through_every_operator) {
        const auto good = ml::full({2, 2}, 1);
        const auto half = ml::full({3}, 1, ml::dtype::float16);
        const auto mask = good > 0;
        const auto broken = ml::matmul(good, ml::full({3, 2}, 1));
        const auto other = ml::matmul(good, ml::full({5, 2}, 1));

        ASSERT_TRUE(broken.error());
        EXPECT_EQ(broken.shape(), ml::shape{});
        EXPECT_FALSE(broken.evaluated());

        const auto after_broken = std::vector{
            -broken,
            broken + good,
            half + broken,
            2 - broken,
            broken * 2,
            broken / other,
            ml::maximum(half, broken),
            ml::minimum(broken, half),
            ml::power(half, broken),
            (broken < half),
            (half <= broken),
            (broken > other),
            (1 >= broken),
            ml::equal(broken, half),
            ml::not_equal(half, broken),
            ml::select(broken, other, 0),
            ml::select(mask, broken, other),
            ml::select(mask, half, broken),
            ml::exp(broken),
            ml::log(broken),
            ml::sqrt(broken),
            ml::reciprocal(broken),
            ml::tanh(broken),
            ml::sigmoid(broken),
            ml::sin(broken),
            ml::cos(broken),
            ml::silu(broken),
            ml::relu(broken),
            ml::leaky_relu(broken, 0.2),
            ml::absolute(broken),
            ml::floor(broken),
            ml::ceil(broken),
            ml::trunc(broken),
            ml::round(broken),
            ml::erf(broken),
            ml::mean(broken),
            ml::sum(broken),
            ml::sum(broken, {5}),
            ml::max(broken),
            ml::max(broken, {5}),
            ml::min(broken),
            ml::min(broken, {5}),
            ml::argmax(broken, 5),
            ml::argmin(broken, 5),
            ml::sort(broken, 5),
            ml::cumsum(broken, 5),
            ml::take(broken, half, 5),
            ml::argsort(broken, 5),
            ml::matmul(broken, other),
            ml::matmul(half, broken),
            ml::convolve(broken, other, {}),
            ml::convolve(half, broken, {}),
            ml::convolve_transposed(half, half, broken),
            ml::resize(broken, {0, 0}),
            ml::sample(broken, other),
            ml::sample(half, broken),
            ml::slice(broken, 5, {}),
            ml::concatenate({half, broken}, 5),
            ml::broadcast(broken, {0}),
            ml::reshape(broken, {7}),
            ml::transpose(broken, {5}),
            ml::convert(broken, ml::dtype::boolean),
            ml::detach(broken),
            ml::gradients(broken, {good}).front(),
        };
        for (auto i = 0uz; i < after_broken.size(); i++) {
            EXPECT_EQ(operation::id_of(after_broken[i]), operation::id_of(broken)) << i;
        }
        EXPECT_EQ(operation::id_of(other - broken), operation::id_of(other));
    }

    TEST(ml_array, what_no_kernel_could_compute_is_refused_at_once) {
        const auto functions = std::set{
            ml::dtype::float16,
            ml::dtype::bfloat16,
            ml::dtype::float32,
            ml::dtype::float64,
        };
        const auto arithmetic = std::set{
            ml::dtype::float16, ml::dtype::bfloat16, ml::dtype::float32, ml::dtype::float64,
            ml::dtype::int8,    ml::dtype::uint8,    ml::dtype::int16,   ml::dtype::uint16,
            ml::dtype::int32,   ml::dtype::uint32,   ml::dtype::int64,   ml::dtype::uint64,
        };
        const auto products = std::map<ml::dtype, ml::dtype>{
            {ml::dtype::float16, ml::dtype::float16},     {ml::dtype::bfloat16, ml::dtype::bfloat16},
            {ml::dtype::float32, ml::dtype::float32},     {ml::dtype::float64, ml::dtype::float64},
            {ml::dtype::int8, ml::dtype::int32},          {ml::dtype::uint8, ml::dtype::uint32},
            {ml::dtype::int16, ml::dtype::int32},         {ml::dtype::uint16, ml::dtype::uint32},
            {ml::dtype::int32, ml::dtype::int32},         {ml::dtype::uint32, ml::dtype::uint32},
            {ml::dtype::float8_e4m3, ml::dtype::float32}, {ml::dtype::float8_e5m2, ml::dtype::float32},
        };
        const auto multiplied_only = std::set{
            ml::dtype::int16,
            ml::dtype::uint16,
            ml::dtype::int32,
            ml::dtype::uint32,
        };
        const auto inconvertible = std::set{ml::dtype::complex64, ml::dtype::float8_e8m0};

        const auto mask = ml::full({8, 1}, 1) > 0;
        const auto no_kernel = std::optional{make_error_code(ml::error_code::no_kernel)};
        const auto no_conversion = std::optional{make_error_code(ml::error_code::unsupported_conversion)};

        for (auto i = 0U; i <= std::to_underlying(ml::dtype::uint64); i++) {
            const auto dtype = static_cast<ml::dtype>(i);
            const auto name = ml::to_string(dtype);
            const auto array = zeros(dtype, {8, 8});

            if (ml::bits(dtype) < 8) {
                EXPECT_EQ(refusal(array), no_kernel) << name;
                continue;
            }
            ASSERT_EQ(refusal(array), std::nullopt) << name;
            EXPECT_TRUE(array.evaluated()) << name;
            EXPECT_TRUE(std::any_cast<detail::given_tensor>(&operation::output_of(array).value) != nullptr)
                << name;

            const auto computed = arithmetic.contains(dtype) ? std::nullopt : no_kernel;
            EXPECT_EQ(refusal(array + array), computed) << name;
            EXPECT_EQ(refusal(-array), computed) << name;
            EXPECT_EQ(refusal(array <= array), computed) << name;
            EXPECT_EQ(refusal(ml::sum(array)), computed) << name;
            EXPECT_EQ(refusal(ml::min(array)), computed) << name;
            EXPECT_EQ(refusal(ml::argmax(array, 0)), computed) << name;
            const auto on_floats = functions.contains(dtype) ? std::nullopt : no_kernel;
            EXPECT_EQ(refusal(ml::sqrt(array)), on_floats) << name;
            EXPECT_EQ(refusal(ml::sin(array)), on_floats) << name;
            EXPECT_EQ(refusal(ml::power(array, array)), on_floats) << name;

            const auto product = ml::matmul(array, array);
            EXPECT_EQ(refusal(product), products.contains(dtype) ? std::nullopt : no_kernel) << name;
            if (!product.error()) {
                EXPECT_EQ(product.dtype(), products.at(dtype)) << name;
            }

            const auto picture = ml::reshape(array, {1, 1, 8, 8});
            const auto convolved = ml::convolve(picture, picture, {});
            EXPECT_EQ(refusal(convolved), multiplied_only.contains(dtype) ? no_kernel : refusal(product))
                << name;
            if (!convolved.error()) {
                EXPECT_EQ(convolved.dtype(), products.at(dtype)) << name;
            }

            const auto turned = ml::reshape(ml::transpose(array, {1, 0}), {4, 16});
            const auto moved = ml::detach(ml::select(ml::broadcast(mask, {8, 8}), array, array));
            EXPECT_EQ(refusal(turned), std::nullopt) << name;
            EXPECT_EQ(refusal(moved), std::nullopt) << name;
            EXPECT_EQ(moved.dtype(), dtype) << name;

            const auto same = std::optional<std::error_code>{};
            const auto widened = ml::convert(array, ml::dtype::float32);
            EXPECT_EQ(refusal(widened), inconvertible.contains(dtype) ? no_conversion : same) << name;
            for (const auto target : {ml::dtype::boolean, ml::dtype::float8_e4m3, ml::dtype::complex64}) {
                EXPECT_EQ(refusal(ml::convert(array, target)), dtype == target ? same : no_conversion)
                    << name;
            }
        }

        const auto small = zeros(ml::dtype::float8_e4m3, {2});
        EXPECT_TRUE((small * small).error()->detail().contains("convert to float32 first"));

        const auto is_empty = std::optional{make_error_code(ml::error_code::invalid_argument)};
        EXPECT_EQ(refusal(zeros(ml::dtype::float32, {0, 3})), is_empty);
        EXPECT_EQ(refusal(ml::full({3, 0}, 1)), is_empty);
        EXPECT_EQ(refusal(ml::broadcast(ml::full({3}, 1), {0, 3})), is_empty);

        const auto too_large = std::optional{make_error_code(ml::error_code::too_large)};
        EXPECT_EQ(*too_large, std::errc::value_too_large);
        const auto one = ml::full({1}, 1);
        EXPECT_EQ(refusal(ml::reshape(one, ml::shape{std::vector<std::uint64_t>(8, 1)})), std::nullopt);
        EXPECT_EQ(refusal(ml::reshape(one, ml::shape{std::vector<std::uint64_t>(9, 1)})), too_large);
        EXPECT_EQ(refusal(zeros(ml::dtype::float32, ml::shape{std::vector<std::uint64_t>(9, 1)})), too_large);

        EXPECT_EQ(refusal(ml::full({(std::uint64_t{1} << 58) - 1}, 1)), std::nullopt);
        EXPECT_EQ(refusal(ml::full({std::uint64_t{1} << 58}, 1, ml::dtype::uint8)), too_large);
    }

    TEST(ml_array, a_chain_of_100000_operations_is_dropped_without_recursion) {
        constexpr auto length = 100'000uz;

        const auto start = ml::full({1}, 1);
        {
            auto state = start;
            for (auto i = 0uz; i < length; i++) {
                const auto holding =
                    [state](std::span<const ml::array>, std::span<const ml::array>,
                            std::span<const ml::array>) -> std::vector<std::optional<ml::array>> {
                    return {state};
                };
                state = ml::run({.source = std::string{"text"}, .gradient = holding}, {state},
                                {{.dtype = ml::dtype::float32, .shape = {1}}})[0];
            }
        }

        auto end = start;
        auto middle = start;
        for (auto i = 0uz; i < length; i++) {
            end = end + start;
            if (i == length / 2) {
                middle = end;
            }
        }
        EXPECT_EQ(detail::reachable(std::array{end}).size(), length + 1);

        end = start;
        auto kept = detail::reachable(std::array{middle});
        EXPECT_EQ(kept.size(), (length / 2) + 2);
        EXPECT_TRUE(std::ranges::is_sorted(kept, {}, &operation::id_of));

        kept.clear();
        operation::of(middle).settle({std::any{*ml::tensor::make(ml::dtype::float32, {1})}});
        EXPECT_TRUE(middle.evaluated());
        EXPECT_EQ(detail::reachable(std::array{middle}).size(), 1U);
        EXPECT_EQ(operation::references_to(start), 2U);
    }

    TEST(ml_array, a_graph_that_two_threads_share_goes_with_the_last_of_them) {
        const auto start = ml::full({1}, 1);
        for (auto round = 0; round < 200; round++) {
            auto shares = std::array{start, start};
            for (auto i = 0uz; i < 1000; i++) {
                shares[i % 2] = shares[(i + 1) % 2] + start;
            }

            auto gate = std::barrier{2};
            auto threads = std::array<std::jthread, 2>{};
            for (const auto& [thread, share] : std::views::zip(threads, shares)) {
                thread = std::jthread{[&gate, held = std::optional{std::move(share)}] mutable -> void {
                    gate.arrive_and_wait();
                    held.reset();
                }};
            }
            std::ranges::for_each(threads, &std::jthread::join);
            EXPECT_EQ(operation::references_to(start), 1U);
        }
    }

    TEST(ml_array, a_place_follows_the_id_however_far_apart_the_ids_lie) {
        auto given = std::vector<std::uint64_t>{};
        for (auto i = std::uint64_t{}; i < 1000; i++) {
            given.append_range(std::array{i, huge + i, (i + 2) * huge, ~i});
        }
        std::ranges::shuffle(given, std::mt19937{7});

        auto places = detail::places{};
        for (const auto serial : given) {
            EXPECT_TRUE(places.add(serial)) << serial;
            EXPECT_FALSE(places.add(serial)) << serial;
        }

        const auto former = places.sort();
        auto sorted = given;
        std::ranges::sort(sorted);
        ASSERT_EQ(former.size(), sorted.size());
        for (auto place = std::uint32_t{}; place < former.size(); place++) {
            EXPECT_EQ(given[former[place]], sorted[place]);
            EXPECT_EQ(places.find(sorted[place]), place);
        }
        EXPECT_EQ(places.find(1000), std::nullopt);
        EXPECT_EQ(places.find(huge - 1), std::nullopt);
    }

    TEST(ml_array, mixed_dtypes_are_refused_and_plain_numbers_take_the_arrays_dtype) {
        const auto half = ml::full({4}, 1, ml::dtype::float16);
        const auto single = ml::full({4}, 1, ml::dtype::float32);

        const auto mixed = half + single;
        ASSERT_TRUE(mixed.error());
        EXPECT_TRUE(mixed.error()->detail().starts_with("add of float16 [4] and float32 [4]: "));
        EXPECT_TRUE(ml::select(half > 0, half, single).error());
        EXPECT_TRUE(ml::matmul(ml::reshape(half, {2, 2}), ml::reshape(single, {2, 2})).error());

        const auto input_bits = [](const ml::array& made, std::size_t input) -> std::uint64_t {
            return std::get<nodes::full>(operation::of(operation::of(made).inputs()[input]).node()).bits;
        };
        const auto scaled = half * 0.5F;
        const auto flipped = 1 - half;
        const auto negated = -half;
        const auto above = half > 2;
        EXPECT_EQ(scaled.dtype(), ml::dtype::float16);
        EXPECT_EQ(flipped.dtype(), ml::dtype::float16);
        EXPECT_EQ(input_bits(scaled, 1), 0x3800U);
        EXPECT_EQ(input_bits(flipped, 0), 0x3C00U);
        EXPECT_EQ(input_bits(negated, 0), 0x8000U);
        EXPECT_EQ(input_bits(above, 0), 0x4000U);
        EXPECT_EQ(std::get<nodes::comparison>(operation::of(above).node()), nodes::comparison::less);

        const auto bits_of = [](ml::number auto number, ml::dtype dtype) -> std::optional<std::uint64_t> {
            const auto made = ml::full({4}, number, dtype);

            return made.error() ? std::nullopt
                                : std::optional{std::get<nodes::full>(operation::of(made).node()).bits};
        };
        EXPECT_EQ(bits_of(0.1, ml::dtype::float16), 0x2E66U);
        EXPECT_EQ(bits_of(0.1, ml::dtype::bfloat16), 0x3DCDU);
        EXPECT_EQ(bits_of(0.1, ml::dtype::float32), 0x3DCCCCCDU);
        EXPECT_EQ(bits_of(-0.0, ml::dtype::float32), 0x80000000U);
        EXPECT_EQ(bits_of(0x1.000001p0, ml::dtype::float32), 0x3F800000U);
        EXPECT_EQ(bits_of(0x1.000003p0, ml::dtype::float32), 0x3F800002U);
        EXPECT_EQ(bits_of(0x1.8p-149, ml::dtype::float32), 2U);
        EXPECT_EQ(bits_of(0x1.fffffefp127, ml::dtype::float32), 0x7F7FFFFFU);
        EXPECT_EQ(bits_of(0x1.ffffffp127, ml::dtype::float32), std::nullopt);
        EXPECT_EQ(bits_of(0.1, ml::dtype::float64), 0x3FB999999999999AU);
        EXPECT_EQ(bits_of(-2, ml::dtype::float16), 0xC000U);
        EXPECT_EQ(bits_of(255, ml::dtype::uint8), 0xFFU);
        EXPECT_EQ(bits_of(2.0F, ml::dtype::uint8), 2U);
        EXPECT_EQ(bits_of(-128, ml::dtype::int8), 0x80U);
        EXPECT_EQ(bits_of(-1, ml::dtype::int16), 0xFFFFU);
        EXPECT_EQ(bits_of(-2147483648.0, ml::dtype::int32), 0x80000000U);
        EXPECT_EQ(bits_of(std::numeric_limits<std::uint64_t>::max(), ml::dtype::uint64), 0xFFFFFFFFFFFFFFFFU);
        EXPECT_EQ(bits_of(1, ml::dtype::boolean), 1U);
        EXPECT_EQ(bits_of(65519, ml::dtype::float16), 0x7BFFU);
        EXPECT_EQ(bits_of(-std::numeric_limits<double>::infinity(), ml::dtype::float16), 0xFC00U);

        EXPECT_EQ(bits_of(300, ml::dtype::uint8), std::nullopt);
        EXPECT_EQ(bits_of(256.0, ml::dtype::uint8), std::nullopt);
        EXPECT_EQ(bits_of(-1, ml::dtype::uint8), std::nullopt);
        EXPECT_EQ(bits_of(0.5, ml::dtype::uint8), std::nullopt);
        EXPECT_EQ(bits_of(128, ml::dtype::int8), std::nullopt);
        EXPECT_EQ(bits_of(-129.0, ml::dtype::int8), std::nullopt);
        EXPECT_EQ(bits_of(std::numeric_limits<std::uint64_t>::max(), ml::dtype::int64), std::nullopt);
        EXPECT_EQ(bits_of(18446744073709551616.0, ml::dtype::uint64), std::nullopt);
        EXPECT_EQ(bits_of(std::numeric_limits<double>::quiet_NaN(), ml::dtype::int32), std::nullopt);
        EXPECT_EQ(bits_of(2, ml::dtype::boolean), std::nullopt);
        EXPECT_EQ(bits_of(65520, ml::dtype::float16), std::nullopt);
        EXPECT_EQ(bits_of(std::numeric_limits<float>::max(), ml::dtype::bfloat16), std::nullopt);
        EXPECT_EQ(bits_of(-1e39, ml::dtype::float32), std::nullopt);
        EXPECT_TRUE(
            (half * 1e6F).error()->detail().starts_with("multiply of float16 [4] and 1e+06: float16"));
    }
} // namespace rei::ml::tests
