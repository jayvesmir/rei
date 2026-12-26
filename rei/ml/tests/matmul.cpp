#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <initializer_list>
#include <iostream>
#include <optional>
#include <random>
#include <ranges>
#include <span>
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
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/products.hpp"
#include "rei/ml/tests/support.hpp"
#include "rei/ml/tests/tensors.hpp"

namespace ml = rei::ml;

namespace {
    using ml::tests::tensor_of;
    using ml::tests::without;
    using ml::tests::products::exact_range_of;
    using ml::tests::products::extents;
    using ml::tests::products::numbers;
    using ml::tests::products::problem_of;
    using ml::tests::products::range;
    using ml::tests::products::turned;

    enum class layouts : std::uint8_t { every, dense };

    class ml_matmul : public ml::tests::engines {
      protected:
        static auto products_of(std::span<const ml::dtype> dtypes, std::span<const extents> sizes)
            -> std::vector<ml::array> {
            auto products = std::vector<ml::array>{};
            for (const auto dtype : dtypes) {
                for (const auto& [rows, inner, columns] : sizes) {
                    products.push_back(
                        ml::matmul(ml::full({rows, inner}, 1, dtype), ml::full({inner, columns}, 1, dtype)));
                    products.push_back(ml::matmul(ml::full({3, rows, inner}, 1, dtype),
                                                  ml::full({3, inner, columns}, 1, dtype)));
                }
            }

            return products;
        }

        auto check(ml::dtype dtype, const extents& size, const range& range, ml::path path,
                   layouts given = layouts::every) -> void {
            const auto [rows, inner, columns] = size;
            SCOPED_TRACE(std::format("{} {} x {} x {}", dtype, rows, inner, columns));

            const auto exact = problem_of(size, range);
            const auto left = tensor_of(dtype, {rows, inner}, exact.left);
            const auto right = tensor_of(dtype, {inner, columns}, exact.right);
            const auto left_turned =
                ml::transpose(tensor_of(dtype, {inner, rows}, turned(exact.left, rows, inner)), {1, 0});
            const auto right_turned = ml::transpose(
                tensor_of(dtype, {columns, inner}, turned(exact.right, inner, columns)), {1, 0});

            auto products = std::vector{
                std::pair{"dense", ml::matmul(left, right)},
                std::pair{"wrapped, the left one off", ml::matmul(wrapped(left, 8), wrapped(right, 256))},
                std::pair{"wrapped, the right one off", ml::matmul(wrapped(left, 256), wrapped(right, 8))},
            };
            if (given == layouts::every) {
                products.emplace_back("the left one turned", ml::matmul(left_turned, right));
                products.emplace_back("the right one turned", ml::matmul(left, right_turned));
                products.emplace_back("both turned", ml::matmul(left_turned, right_turned));
            }
            const auto expected = tensor_of(products[0].second.dtype(), {rows, columns}, exact.product);

            for (const auto& [name, product] : products) {
                SCOPED_TRACE(name);
                EXPECT_EQ(engine().path(product), path);

                const auto read = engine().read(product);
                ASSERT_TRUE(read) << read.error();
                EXPECT_EQ(engine().path(product), path);
                EXPECT_TRUE(std::ranges::equal(read->bytes(), expected.bytes()));
            }

            if (given == layouts::dense) {
                return;
            }

            const auto one = ml::array{tensor_of(dtype, {1, 1}, {1})};
            const auto left_ones =
                tensor_of(dtype, {rows, inner}, std::vector<std::int64_t>(rows * inner, 1));
            const auto right_ones =
                tensor_of(dtype, {inner, columns}, std::vector<std::int64_t>(inner * columns, 1));
            for (const auto& [name, spread, dense] : {
                     std::tuple{"the left one spread", ml::matmul(ml::broadcast(one, {rows, inner}), right),
                                ml::matmul(left_ones, right)},
                     std::tuple{"the right one spread",
                                ml::matmul(left, ml::broadcast(one, {inner, columns})),
                                ml::matmul(left, right_ones)},
                 }) {
                SCOPED_TRACE(name);
                EXPECT_EQ(engine().path(spread), path);

                const auto read = engine().read(spread);
                ASSERT_TRUE(read) << read.error();
                const auto same = engine().read(dense);
                ASSERT_TRUE(same) << same.error();
                EXPECT_TRUE(std::ranges::equal(read->bytes(), same->bytes()));
            }
        }

        static auto stored(std::uint32_t index, std::string_view name, ml::dtype dtype) -> ml::tensor {
            const auto& tensor = reference().find(std::format("matmul.{}.{}", index, name))->get();
            if (const auto small = tensor.values<std::int8_t>()) {
                return tensor_of(dtype, tensor.shape(), {small->begin(), small->end()});
            }

            const auto large = *tensor.values<std::int16_t>();
            return tensor_of(dtype, tensor.shape(), {large.begin(), large.end()});
        }

        static auto laid_out(const ml::array& value, const ml::axes& order) -> ml::array {
            const auto moved = ml::transpose(value, order);
            const auto in_a_row = ml::reshape(moved, {*moved.shape().elements()});

            return ml::transpose(ml::reshape(in_a_row, moved.shape()), order);
        }

        auto expect(const ml::array& computed, ml::path path, const ml::tensor& expected) -> void {
            const auto steps = engine().explain({computed});
            ASSERT_TRUE(steps) << steps.error();
            EXPECT_EQ(std::ranges::find(*steps, "matmul", &ml::engine_step::operation)->path, path);

            const auto read = engine().read(computed);
            ASSERT_TRUE(read) << read.error();
            EXPECT_EQ(read->shape(), expected.shape());
            EXPECT_TRUE(std::ranges::equal(read->bytes(), expected.bytes()));
        }
    };

    TEST_F(ml_matmul, whole_numbers_are_exact_in_every_dtype_and_shape) {
        constexpr auto sizes = std::array{
            extents{.rows = 1, .inner = 1, .columns = 1},    extents{.rows = 1, .inner = 60, .columns = 1},
            extents{.rows = 5, .inner = 1, .columns = 6},    extents{.rows = 32, .inner = 8, .columns = 64},
            extents{.rows = 33, .inner = 17, .columns = 70},
        };

        make_engine({without::matrices}, {.narrow_float64 = true});
        if (!ready()) {
            return;
        }

        for (const auto& size : sizes) {
            check(ml::dtype::float32, size, exact_range_of(ml::dtype::float32), ml::path::generic);
        }
        check(ml::dtype::int8, sizes.back(), exact_range_of(ml::dtype::int8), ml::path::converted);
        for (const auto dtype : {
                 ml::dtype::float16,
                 ml::dtype::bfloat16,
                 ml::dtype::int32,
                 ml::dtype::uint32,
             }) {
            check(dtype, sizes.back(), exact_range_of(dtype), ml::path::generic, layouts::dense);
        }
        for (const auto dtype : {
                 ml::dtype::uint8,
                 ml::dtype::int16,
                 ml::dtype::uint16,
                 ml::dtype::float8_e4m3,
                 ml::dtype::float8_e5m2,
             }) {
            check(dtype, sizes.back(), exact_range_of(dtype), ml::path::converted, layouts::dense);
        }
        if (computes(ml::dtype::float64)) {
            check(ml::dtype::float64, sizes.back(), exact_range_of(ml::dtype::float64), ml::path::generic,
                  layouts::dense);

            constexpr auto fills_shared_memory = extents{.rows = 13, .inner = 263, .columns = 70};
            const auto exact = problem_of(fills_shared_memory, exact_range_of(ml::dtype::float64));
            const auto right = tensor_of(ml::dtype::float64, {70, 263}, turned(exact.right, 263, 70));
            expect(ml::matmul(tensor_of(ml::dtype::float64, {13, 263}, exact.left),
                              ml::transpose(right, {1, 0})),
                   ml::path::generic, tensor_of(ml::dtype::float64, {13, 70}, exact.product));
        }

        constexpr auto more_than_one_axis_of_groups = std::uint64_t{(65535 * 32) + 7};
        for (const auto& size : {
                 extents{.rows = 2, .inner = 1, .columns = more_than_one_axis_of_groups},
                 extents{.rows = more_than_one_axis_of_groups, .inner = 1, .columns = 2},
             }) {
            check(ml::dtype::int32, size, exact_range_of(ml::dtype::int32), ml::path::generic,
                  layouts::dense);
        }

        constexpr auto more_layers_than_groups_on_an_axis = std::uint64_t{65535 + 8};
        const auto stack = problem_of({.rows = 2, .inner = 1, .columns = 3}, exact_range_of(ml::dtype::int32),
                                      more_layers_than_groups_on_an_axis);
        expect(
            ml::matmul(tensor_of(ml::dtype::int32, {more_layers_than_groups_on_an_axis, 2, 1}, stack.left),
                       tensor_of(ml::dtype::int32, {more_layers_than_groups_on_an_axis, 1, 3}, stack.right)),
            ml::path::generic,
            tensor_of(ml::dtype::int32, {more_layers_than_groups_on_an_axis, 2, 3}, stack.product));

        make_engine({without::matrices, without::float64}, {.narrow_float64 = true});
        if (!ready()) {
            return;
        }

        check(ml::dtype::float64, sizes.back(), exact_range_of(ml::dtype::float32), ml::path::converted,
              layouts::dense);
    }

    TEST_F(ml_matmul,
           every_matrix_type_the_device_lists_takes_the_hardware_path_and_agrees_with_the_generic_one) {
        constexpr auto sizes = std::array{
            extents{.rows = 32, .inner = 32, .columns = 32},
            extents{.rows = 128, .inner = 64, .columns = 128},
            extents{.rows = 33, .inner = 50, .columns = 70},
            extents{.rows = 150, .inner = 40, .columns = 90},
            extents{.rows = 128, .inner = 192, .columns = 256},
            extents{.rows = 70, .inner = 100, .columns = 192},
        };

        make_engine({}, {.matrices = ml::matrix_units::wherever_possible});
        if (!ready()) {
            return;
        }
        const auto listed = built_matrices();
        if (listed.empty()) {
            GTEST_SKIP() << "the device lists no matrices in a shape that was built";
        }

        for (const auto dtype : listed) {
            for (const auto& size : sizes) {
                check(dtype, size, exact_range_of(dtype), ml::path::hardware);
            }
            std::cout << std::format("hardware matmul of {}\n", dtype);
        }

        if (open_with_other_tilings(products_of(listed, sizes))) {
            for (const auto dtype : listed) {
                for (const auto& size : sizes) {
                    check(dtype, size, exact_range_of(dtype), ml::path::hardware);

                    const auto [rows, inner, columns] = size;
                    const auto exact = problem_of(size, exact_range_of(dtype), 3);
                    const auto product = ml::matmul(tensor_of(dtype, {3, rows, inner}, exact.left),
                                                    tensor_of(dtype, {3, inner, columns}, exact.right));
                    expect(product, ml::path::hardware,
                           tensor_of(product.dtype(), {3, rows, columns}, exact.product));
                }
            }
        }

        make_engine({without::matrices});
        if (!ready()) {
            return;
        }

        for (const auto dtype : listed) {
            const auto path = ml::bits(dtype) == 8 ? ml::path::converted : ml::path::generic;
            for (const auto& size : sizes) {
                check(dtype, size, exact_range_of(dtype), path, layouts::dense);
            }
        }
    }

    TEST_F(ml_matmul, stacks_equal_pytorch_on_every_path) {
        constexpr auto shared_on_both_sides = 1U;
        constexpr auto of_several_tiles = 4U;
        const auto check_each = [&](std::span<const ml::dtype> dtypes,
                                    std::initializer_list<std::uint32_t> products) -> void {
            const auto listed = built_matrices();
            for (const auto dtype : dtypes) {
                const auto has_matrices = std::ranges::contains(listed, dtype);
                const auto plain = ml::bits(dtype) == 8 ? ml::path::converted : ml::path::generic;

                for (const auto index : products) {
                    SCOPED_TRACE(std::format("product {} in {}", index, dtype));
                    const auto path = has_matrices ? ml::path::hardware : plain;
                    const auto left = ml::array{stored(index, "left", dtype)};
                    const auto right = ml::array{stored(index, "right", dtype)};
                    const auto product = ml::matmul(left, right);
                    const auto total = product.dtype();

                    if (total == ml::dtype::int32 || total == ml::dtype::uint32) {
                        expect(ml::convert(product, ml::dtype::int8), path,
                               stored(index, "result", ml::dtype::int8));
                        continue;
                    }
                    if (dtype != ml::dtype::float32 && path != ml::path::hardware) {
                        expect(product, path, stored(index, "result", total));
                        continue;
                    }

                    const auto slope = ml::array{stored(index, "slope", total)};
                    const auto slopes = ml::gradients(ml::sum(product * slope), {left, right});
                    const auto path_of_slopes = total == dtype ? path : ml::path::generic;
                    expect(slopes[0], path_of_slopes, stored(index, "left_slope", total));
                    expect(slopes[1], path_of_slopes, stored(index, "right_slope", total));
                    expect(product, path, stored(index, "result", total));
                }

                if (has_matrices) {
                    std::cout << std::format("hardware matmul of a stack of {}\n", dtype);
                }
            }
        };

        make_engine({}, {.matrices = ml::matrix_units::wherever_possible});
        if (!ready()) {
            return;
        }
        const auto listed = built_matrices();
        check_each(std::array{ml::dtype::float32}, {0, 1, 2, 3, 4});
        check_each(
            std::array{
                ml::dtype::float16,
                ml::dtype::bfloat16,
                ml::dtype::float8_e4m3,
                ml::dtype::float8_e5m2,
                ml::dtype::int8,
                ml::dtype::uint8,
                ml::dtype::int32,
            },
            {shared_on_both_sides, of_several_tiles});

        make_engine({without::matrices});
        if (!ready()) {
            return;
        }

        check_each(listed, {shared_on_both_sides, of_several_tiles});
    }

    TEST_F(ml_matmul, stacks_that_share_a_side_or_are_views) {
        constexpr auto sizes = std::array{
            extents{.rows = 5, .inner = 3, .columns = 6},
            extents{.rows = 70, .inner = 40, .columns = 130},
            extents{.rows = 64, .inner = 64, .columns = 64},
        };
        const auto orders = std::vector<ml::axes>{{0, 1, 2, 3}, {0, 2, 1, 3}, {0, 1, 3, 2}, {3, 2, 1, 0}};

        make_engine({}, {.matrices = ml::matrix_units::wherever_possible});
        if (!ready()) {
            return;
        }

        const auto listed = built_matrices();
        auto taken = listed | std::views::transform([](ml::dtype dtype) -> std::pair<ml::dtype, ml::path> {
                         return {dtype, ml::path::hardware};
                     }) |
                     std::ranges::to<std::vector>();
        taken.emplace_back(ml::dtype::float32, ml::path::generic);
        for (const auto& [dtype, path] : taken) {
            const auto is_tiled = path == ml::path::hardware;
            if (!is_tiled && std::ranges::contains(listed, dtype)) {
                make_engine({without::matrices});
            }
            for (const auto& size : sizes) {
                const auto [rows, inner, columns] = size;
                if (is_tiled ? rows < 32 : rows == 64) {
                    continue;
                }

                const auto range = exact_range_of(dtype);
                SCOPED_TRACE(std::format("{} {} x {} x {}", dtype, rows, inner, columns));

                const auto exact = problem_of(size, range, 6);
                const auto left = ml::array{tensor_of(dtype, {2, 3, rows, inner}, exact.left)};
                const auto right = ml::array{tensor_of(dtype, {2, 3, inner, columns}, exact.right)};
                const auto total = ml::matmul(left, right).dtype();
                const auto expected = tensor_of(total, {2, 3, rows, columns}, exact.product);
                for (auto i = 0uz; i < orders.size(); i++) {
                    const auto& order = orders[i];
                    const auto& other = orders[(i + 1) % orders.size()];
                    SCOPED_TRACE(std::format("orders {} and {}", order, other));
                    expect(ml::matmul(laid_out(left, order), laid_out(right, other)), path, expected);
                    expect(ml::matmul(part_of_a_larger_one(left, other), part_of_a_larger_one(right, order)),
                           path, expected);
                }

                for (const auto& [down, across] : {
                         std::pair{1U, 1U},
                         std::pair{1U, 3U},
                         std::pair{2U, 1U},
                         std::pair{2U, 3U},
                     }) {
                    SCOPED_TRACE(std::format("{} x {} blocks of one product", down, across));
                    const auto whole = extents{
                        .rows = down * rows,
                        .inner = inner,
                        .columns = across * columns,
                    };
                    const auto large = problem_of(whole, range);
                    const auto rows_of_blocks = ml::reshape(tensor_of(dtype, {whole.rows, inner}, large.left),
                                                            {down, 1, rows, inner});
                    const auto columns_of_blocks =
                        ml::transpose(ml::reshape(tensor_of(dtype, {inner, whole.columns}, large.right),
                                                  {1, inner, across, columns}),
                                      {0, 2, 1, 3});
                    const auto blocks = ml::matmul(rows_of_blocks, columns_of_blocks);
                    expect(ml::reshape(ml::transpose(blocks, {0, 2, 1, 3}), {whole.rows, whole.columns}),
                           path, tensor_of(total, {whole.rows, whole.columns}, large.product));
                }
            }
        }

        constexpr auto less_than_a_copy_for_each_layer = std::uint64_t{16} << 20U;
        for (const auto& [dtype, columns] : {
                 std::pair{ml::dtype::int16, 1U},
                 std::pair{ml::dtype::float16, 64U},
             }) {
            SCOPED_TRACE(std::format("one matrix of {} for 32 layers", dtype));
            make_engine();
            const auto matrix = ml::array{*ml::tensor::make(dtype, {500, 500})};
            const auto stack = ml::array{*ml::tensor::make(dtype, {32, 500, columns})};
            const auto done = engine().evaluate({ml::matmul(matrix, stack)});
            ASSERT_TRUE(done) << done.error();
            EXPECT_LT(engine().memory().peak, less_than_a_copy_for_each_layer);
        }
    }

    TEST_F(ml_matmul, a_products_bits_do_not_depend_on_how_its_operands_lie) {
        make_engine();
        if (!ready()) {
            return;
        }

        auto random = std::mt19937{7};
        const auto three_of = [](const ml::array& matrix) -> ml::array {
            const auto extents = matrix.shape().extents();
            const auto layer = ml::reshape(matrix, {1, extents[0], extents[1]});
            return ml::concatenate({layer, layer, layer}, 0);
        };

        for (const auto& [rows, inner, columns] : {
                 extents{.rows = 800, .inner = 300, .columns = 20},
                 extents{.rows = 200, .inner = 230, .columns = 130},
                 extents{.rows = 300, .inner = 100, .columns = 1200},
                 extents{.rows = 1030, .inner = 9, .columns = 1030},
             }) {
            SCOPED_TRACE(std::format("{} x {} x {}", rows, inner, columns));
            const auto left = fractions(random, {rows, inner});
            const auto right = fractions(random, {inner, columns});
            const auto expected = engine().read(ml::matmul(left, right));
            ASSERT_TRUE(expected) << expected.error();

            for (const auto& [name, product] : {
                     std::pair{"again", ml::matmul(left, right)},
                     std::pair{"the left one turned", ml::matmul(laid_out(left, {1, 0}), right)},
                     std::pair{"the right one turned", ml::matmul(left, laid_out(right, {1, 0}))},
                     std::pair{"both turned", ml::matmul(laid_out(left, {1, 0}), laid_out(right, {1, 0}))},
                     std::pair{"parts of larger ones", ml::matmul(part_of_a_larger_one(left, {0, 1}),
                                                                  part_of_a_larger_one(right, {0, 1}))},
                 }) {
                SCOPED_TRACE(name);
                const auto read = engine().read(product);
                ASSERT_TRUE(read) << read.error();
                EXPECT_TRUE(std::ranges::equal(read->bytes(), expected->bytes()));
            }

            const auto stack = engine().read(ml::matmul(three_of(left), three_of(right)));
            ASSERT_TRUE(stack) << stack.error();
            const auto one = expected->bytes().size();
            for (auto i = 0uz; i < stack->bytes().size(); i += one) {
                EXPECT_TRUE(std::ranges::equal(stack->bytes().subspan(i, one), expected->bytes()));
            }
        }
    }

    TEST_F(ml_matmul, accuracy_keeps_what_one_long_sum_would_lose) {
        constexpr auto large = 0x1p24F;
        constexpr auto inner = std::uint64_t{1024};
        constexpr auto of_a_part = 8;

        make_engine({}, {.prefer = ml::preference::accuracy});
        if (!ready()) {
            return;
        }

        auto values = std::vector<float>(inner, 1);
        std::ranges::fill_n(values.begin(), of_a_part, 0.0F);
        values[0] = large;
        const auto factors = floats({1, inner}, values);
        for (const auto& [rows, columns] : {std::pair{3U, 5U}, std::pair{100U, 70U}}) {
            const auto turned = ml::transpose(ml::broadcast(factors, {columns, inner}), {1, 0});
            for (const auto& [name, product] : {
                     std::pair{"dense", ml::matmul(ml::broadcast(factors, {rows, inner}),
                                                   ml::full({inner, columns}, 1))},
                     std::pair{"turned", ml::matmul(ml::full({rows, inner}, 1), turned)},
                     std::pair{"in a stack", ml::matmul(ml::broadcast(factors, {2, rows, inner}),
                                                        ml::full({2, inner, columns}, 1))},
                 }) {
                SCOPED_TRACE(std::format("{} rows, {} columns, {}", rows, columns, name));
                const auto tensor = engine().read(product);
                ASSERT_TRUE(tensor) << tensor.error();
                for (const auto value : *tensor->values<float>()) {
                    ASSERT_EQ(value, large + inner - of_a_part);
                }
            }
        }
    }

    TEST_F(ml_matmul, sixteen_bit_products_round_once_to_nearest_even) {
        constexpr auto beyond_sixteen_bits = range{.low = 0, .high = 30};
        constexpr auto sizes = std::array{
            extents{.rows = 64, .inner = 64, .columns = 64},
            extents{.rows = 64, .inner = 64, .columns = 128},
        };

        make_engine();
        if (!ready()) {
            return;
        }
        auto listed = built_matrices();
        std::erase_if(listed, [](ml::dtype dtype) -> bool { return ml::bits(dtype) != 16; });
        for (const auto dtype : listed) {
            for (const auto& size : sizes) {
                check(dtype, size, beyond_sixteen_bits, ml::path::hardware);
            }
        }
        if (open_with_other_tilings(products_of(listed, sizes))) {
            for (const auto dtype : listed) {
                for (const auto& size : sizes) {
                    check(dtype, size, beyond_sixteen_bits, ml::path::hardware);
                }
            }
        }

        make_engine({without::matrices});
        if (!ready()) {
            return;
        }

        for (const auto& size : sizes) {
            for (const auto dtype : {ml::dtype::float16, ml::dtype::bfloat16}) {
                check(dtype, size, beyond_sixteen_bits, ml::path::generic, layouts::dense);
            }
        }
    }

    TEST_F(ml_matmul, products_of_many_blocks_and_of_long_sums_are_exact) {
        constexpr auto many_blocks = extents{.rows = 256, .inner = 32, .columns = 512};
        constexpr auto long_sums = extents{.rows = 32, .inner = 512, .columns = 64};
        constexpr auto sums_in_uneven_parts = extents{.rows = 48, .inner = 80, .columns = 64};

        make_engine();
        if (!ready()) {
            return;
        }

        const auto listed = built_matrices();
        for (const auto& [dtype, size, given] : {
                 std::tuple{ml::dtype::float32, many_blocks, layouts::every},
                 std::tuple{ml::dtype::float32, long_sums, layouts::every},
                 std::tuple{ml::dtype::float32, sums_in_uneven_parts, layouts::dense},
                 std::tuple{ml::dtype::float16, many_blocks, layouts::dense},
                 std::tuple{ml::dtype::float16, long_sums, layouts::dense},
                 std::tuple{ml::dtype::bfloat16, many_blocks, layouts::dense},
                 std::tuple{ml::dtype::bfloat16, long_sums, layouts::dense},
             }) {
            const auto path = std::ranges::contains(listed, dtype) ? ml::path::hardware : ml::path::generic;
            check(dtype, size, exact_range_of(dtype), path, given);
        }
    }
} // namespace
