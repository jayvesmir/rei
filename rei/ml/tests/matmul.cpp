#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/choices.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/kernels/matmul.hpp"
#include "rei/ml/backend/gpu/kernels/matrices.hpp"
#include "rei/ml/backend/gpu/matrices.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/pool.hpp"
#include "rei/ml/backend/vk/device.hpp"
#include "rei/ml/backend/vk/shaders.hpp"
#include "rei/ml/backend/vk/tuned.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/devices.hpp"
#include "rei/ml/tests/dispatches.hpp"
#include "rei/ml/tests/support.hpp"
#include "rei/ml/vk/engine.hpp"
#include "rei/ml/vk/support.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    namespace backend = ml::backend;
    namespace kernels = ml::backend::kernels;
    using gpu::vk::component_type;
    using gpu::vk::feature;
    using ml::tests::square_matrix;
    using numbers = std::vector<std::int64_t>;

    struct extents {
        std::uint64_t rows;
        std::uint64_t inner;
        std::uint64_t columns;
    };

    struct range {
        std::int64_t low;
        std::int64_t high;
    };

    struct problem {
        numbers left;
        numbers right;
        numbers product;
    };

    enum class layouts : std::uint8_t { every, dense };

    auto exact_range_of(ml::dtype dtype) -> range {
        switch (dtype) {
        case ml::dtype::int8:
            return {.low = -128, .high = 127};
        case ml::dtype::uint8:
            return {.low = 0, .high = 255};
        case ml::dtype::int16:
            return {.low = -32768, .high = 32767};
        case ml::dtype::uint16:
            return {.low = 0, .high = 65535};
        case ml::dtype::int32:
            return {.low = -2147483648, .high = 2147483647};
        case ml::dtype::uint32:
            return {.low = 0, .high = 4294967295};
        case ml::dtype::float64:
            return {.low = -1048576, .high = 1048576};
        case ml::dtype::float32:
            return {.low = -400, .high = 400};
        case ml::dtype::float16:
            return {.low = -5, .high = 5};
        default:
            return {.low = -2, .high = 2};
        }
    }

    auto problem_of(const extents& size, const range& range, std::uint64_t layers = 1) -> problem {
        const auto choices = static_cast<std::uint64_t>(range.high - range.low + 1);
        auto random = std::mt19937{7};
        const auto drawn = [&](std::uint64_t count) -> numbers {
            auto values = numbers(count);
            std::ranges::generate(values, [&] -> std::int64_t {
                return range.low + static_cast<std::int64_t>(random() % choices);
            });

            return values;
        };

        auto result = problem{
            .left = drawn(layers * size.rows * size.inner),
            .right = drawn(layers * size.inner * size.columns),
            .product = numbers(layers * size.rows * size.columns),
        };
        for (auto i = 0uz; i < layers * size.rows; i++) {
            const auto first = i / size.rows * size.inner * size.columns;
            for (auto j = 0uz; j < size.columns; j++) {
                auto sum = std::uint64_t{};
                for (auto k = 0uz; k < size.inner; k++) {
                    sum += static_cast<std::uint64_t>(result.left[(i * size.inner) + k]) *
                           static_cast<std::uint64_t>(result.right[first + (k * size.columns) + j]);
                }
                result.product[(i * size.columns) + j] = static_cast<std::int64_t>(sum);
            }
        }

        return result;
    }

    auto turned(const numbers& values, std::uint64_t rows, std::uint64_t columns) -> numbers {
        auto result = numbers(values.size());
        for (auto i = 0uz; i < values.size(); i++) {
            result[(i % columns * rows) + (i / columns)] = values[i];
        }

        return result;
    }

    auto tensor_of(ml::dtype dtype, const ml::shape& shape, const numbers& values) -> ml::tensor {
        switch (dtype) {
        case ml::dtype::float16:
        case ml::dtype::bfloat16:
        case ml::dtype::float32:
        case ml::dtype::float64: {
            const auto doubles = std::vector<double>(values.begin(), values.end());
            const auto view =
                ml::tensor_view::make(ml::dtype::float64, shape, std::as_bytes(std::span{doubles}));
            return *ml::convert(*view, dtype);
        }
        default:
            break;
        }

        auto tensor = *ml::tensor::make(dtype, shape);
        const auto width = tensor.bytes().size() / values.size();
        for (auto i = 0uz; i < values.size(); i++) {
            auto bits = static_cast<std::uint64_t>(values[i]);
            if (dtype == ml::dtype::float8_e4m3) {
                bits = std::array{0xC0U, 0xB8U, 0x00U, 0x38U, 0x40U}[bits + 2];
            } else if (dtype == ml::dtype::float8_e5m2) {
                bits = std::array{0xC0U, 0xBCU, 0x00U, 0x3CU, 0x40U}[bits + 2];
            }
            std::memcpy(&tensor.bytes()[i * width], &bits, width);
        }

        return tensor;
    }

    class ml_matmul : public ml::tests::engines {
      protected:
        [[nodiscard]] auto wide_blocks(std::span<const ml::dtype> dtypes,
                                       std::span<const extents> sizes) const -> ml::vk::tuning {
            const auto facts = backend::vk::device::make(device(), {})->facts();
            auto table = ml::vk::tuning{.device = device().physical().name};
            const auto ask_for = [&](const ml::array& product) -> void {
                const auto given = backend::candidates(facts, product);
                const auto wide = std::ranges::find_if(given, [&](const backend::candidate& each) -> bool {
                    return each.choice.path == ml::path::hardware &&
                           each.choice.variant != given.front().choice.variant;
                });
                if (wide != given.end()) {
                    table.operations.push_back(*backend::vk::entry_of(product, *wide));
                }
            };

            for (const auto dtype : dtypes) {
                for (const auto& [rows, inner, columns] : sizes) {
                    ask_for(
                        ml::matmul(ml::full({rows, inner}, 1, dtype), ml::full({inner, columns}, 1, dtype)));
                    ask_for(ml::matmul(ml::full({3, rows, inner}, 1, dtype),
                                       ml::full({3, inner, columns}, 1, dtype)));
                }
            }

            return table;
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

        [[nodiscard]] auto product_with(const backend::facts& facts, const ml::tensor& left,
                                        const ml::tensor& right, bool turns_right) const
            -> std::vector<std::byte> {
            auto another = *backend::vk::device::make(device(), {});
            const auto pool =
                std::make_shared<backend::memory_pool<backend::vk::device>>(another, std::nullopt);
            auto recording = another.record("another device", pool->lender());
            auto recorder = backend::recorder{facts, recording.target()};

            auto operands = std::vector<backend::tensor>{};
            for (const auto& tensor : {left, right}) {
                operands.push_back(*recorder.scratch(
                    tensor.dtype(), std::ranges::to<backend::extents>(tensor.shape().extents())));
                recording.commands().upload(backend::vk::buffer_of(operands.back().storage.memory),
                                            tensor.bytes());
            }
            if (turns_right) {
                std::ranges::reverse(operands[1].extents);
                std::ranges::reverse(operands[1].storage.strides);
            }

            const auto product =
                *recorder.scratch(left.dtype(), {operands[0].extents[0], operands[1].extents[1]});
            const auto choice = backend::choice{
                .path = ml::path::generic,
                .variant = std::to_underlying(
                    backend::variant_of<kernels::matmul::variant>(left.dtype(), ml::path::generic)),
            };
            const auto recorded =
                backend::record(recorder, ml::detail::nodes::matmul{}, choice, operands, product);
            EXPECT_TRUE(recorded) << recorded.error();
            recorder.wait_for_writes();

            auto bytes =
                std::vector<std::byte>(backend::elements(product.extents) * ml::bits(left.dtype()) / 8);
            const auto target =
                *gpu::vk::buffer::make(device(), {
                                                     .size = bytes.size(),
                                                     .usage = gpu::vk::buffer_usage::transfer_dst,
                                                     .host = gpu::vk::host_access::read_write,
                                                 });
            recording.commands().copy(backend::vk::buffer_of(product.storage.memory), target,
                                      {.size = bytes.size()});
            const auto ticket = another.submit(std::move(recording), {});
            EXPECT_TRUE(ticket) << ticket.error();
            EXPECT_TRUE(device().wait(*ticket));
            EXPECT_TRUE(target.read(bytes));

            return bytes;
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

        make_engine({feature::cooperative_matrix_khr}, {.narrow_float64 = true});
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
        if (device().has(feature::shader_float64)) {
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

        make_engine({feature::cooperative_matrix_khr, feature::shader_float64}, {.narrow_float64 = true});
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

        make_engine();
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

        if (auto table = wide_blocks(listed, sizes); !table.operations.empty()) {
            make_engine({}, {.tuning = std::move(table)});
            EXPECT_TRUE(engine().unused_tuning().empty());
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

        make_engine({feature::cooperative_matrix_khr});
        for (const auto dtype : listed) {
            const auto path = ml::bits(dtype) == 16 ? ml::path::generic : ml::path::converted;
            for (const auto& size : sizes) {
                check(dtype, size, exact_range_of(dtype), path, layouts::dense);
            }
        }
    }

    TEST_F(ml_matmul, stacks_equal_pytorch_on_every_path) {
        constexpr auto shared_on_both_sides = 1U;
        constexpr auto large_enough_for_matrices = 4U;
        const auto check_each = [&](std::span<const ml::dtype> dtypes,
                                    std::initializer_list<std::uint32_t> products) -> void {
            const auto listed = built_matrices();
            for (const auto dtype : dtypes) {
                const auto has_matrices = std::ranges::contains(listed, dtype);
                const auto plain = ml::bits(dtype) == 8 ? ml::path::converted : ml::path::generic;

                for (const auto index : products) {
                    SCOPED_TRACE(std::format("product {} in {}", index, dtype));
                    const auto path =
                        has_matrices && index == large_enough_for_matrices ? ml::path::hardware : plain;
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

        make_engine();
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
            {shared_on_both_sides, large_enough_for_matrices});

        make_engine({feature::cooperative_matrix_khr});
        check_each(listed, {large_enough_for_matrices});
    }

    TEST_F(ml_matmul, stacks_that_share_a_side_or_are_views) {
        constexpr auto sizes = std::array{
            extents{.rows = 5, .inner = 3, .columns = 6},
            extents{.rows = 70, .inner = 40, .columns = 130},
            extents{.rows = 64, .inner = 64, .columns = 64},
        };
        const auto orders = std::vector<ml::axes>{{0, 1, 2, 3}, {0, 2, 1, 3}, {0, 1, 3, 2}, {3, 2, 1, 0}};

        make_engine();
        if (!ready()) {
            return;
        }

        auto dtypes = built_matrices();
        dtypes.push_back(ml::dtype::float32);
        for (const auto dtype : dtypes) {
            for (const auto& size : sizes) {
                const auto [rows, inner, columns] = size;
                if (dtype == ml::dtype::float32 ? rows == 64 : rows < 32) {
                    continue;
                }

                const auto path = dtype == ml::dtype::float32 ? ml::path::generic : ml::path::hardware;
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

    TEST_F(ml_matmul, the_path_of_a_stack_follows_from_its_matrices) {
        const auto facts = [] -> backend::facts {
            auto listing = ml::tests::facts_listing({
                square_matrix(16, component_type::float16, component_type::float16),
                square_matrix(16, component_type::float16, component_type::float32),
            });
            listing.lanes = {.min = 32, .max = 64, .selectable = true};
            listing.largest_buffer = 4 * 250 * 128 * 128 * 2;

            return listing;
        }();
        const auto choose = [&](std::vector<std::uint64_t> left, std::vector<std::uint64_t> right,
                                const extents& size) -> backend::choice {
            left.append_range(std::array{size.rows, size.inner});
            right.append_range(std::array{size.inner, size.columns});
            const auto product = ml::matmul(ml::full(ml::shape{std::move(left)}, 1, ml::dtype::float16),
                                            ml::full(ml::shape{std::move(right)}, 1, ml::dtype::float16));
            const auto chosen = backend::choose(facts, ml::detail::nodes::matmul{}, product);
            EXPECT_TRUE(chosen) << chosen.error();

            return chosen.value_or(backend::choice{});
        };

        constexpr auto plain = std::to_underlying(kernels::matmul::variant::float16_generic);
        constexpr auto narrow = std::to_underlying(kernels::matrices::variant::float16_16_narrow);
        constexpr auto wide = std::to_underlying(kernels::matrices::variant::float16_16);
        for (const auto& [size, path, variant, variant_of_a_stack] : {
                 std::tuple{extents{.rows = 1024, .inner = 64, .columns = 1024}, ml::path::hardware, narrow,
                            wide},
                 std::tuple{extents{.rows = 1024, .inner = 1024, .columns = 64}, ml::path::hardware, narrow,
                            narrow},
                 std::tuple{extents{.rows = 64, .inner = 32, .columns = 64}, ml::path::hardware, narrow,
                            narrow},
                 std::tuple{extents{.rows = 31, .inner = 64, .columns = 64}, ml::path::generic, plain, plain},
                 std::tuple{extents{.rows = 9, .inner = 4, .columns = 9}, ml::path::generic, plain, plain},
             }) {
            SCOPED_TRACE(std::format("{} x {} x {}", size.rows, size.inner, size.columns));
            const auto one = choose({}, {}, size);
            const auto many = choose({4, 3}, {4, 3}, size);
            EXPECT_EQ(one.path, path);
            EXPECT_EQ(many.path, path);
            EXPECT_EQ(one.variant, variant);
            EXPECT_EQ(many.variant, variant_of_a_stack);
        }

        for (const auto& size : {
                 extents{.rows = 128, .inner = 128, .columns = 64},
                 extents{.rows = 64, .inner = 128, .columns = 128},
                 extents{.rows = 128, .inner = 64, .columns = 128},
                 extents{.rows = 100, .inner = 65, .columns = 64},
             }) {
            SCOPED_TRACE(std::format("{} x {} x {}", size.rows, size.inner, size.columns));
            EXPECT_EQ(choose({250, 4}, {250, 4}, size).path, ml::path::hardware);
            EXPECT_EQ(choose({251, 4}, {251, 4}, size).path, ml::path::generic);
            EXPECT_EQ(choose({251, 1}, {1, 4}, size).path, ml::path::generic);
        }

        constexpr auto large_on_the_left = extents{.rows = 128, .inner = 128, .columns = 64};
        constexpr auto large_on_the_right = extents{.rows = 64, .inner = 128, .columns = 128};
        for (const auto layers : {1004U, 2000U}) {
            EXPECT_EQ(choose({}, {layers}, large_on_the_left).path, ml::path::hardware);
            EXPECT_EQ(choose({layers}, {1}, large_on_the_right).path, ml::path::hardware);
        }
        EXPECT_EQ(choose({}, {2001}, large_on_the_left).path, ml::path::generic);
        EXPECT_EQ(choose({2001}, {1}, large_on_the_right).path, ml::path::generic);

        const auto matrix = ml::full({128, 128}, 1, ml::dtype::float16);
        const auto stack = ml::full({1004, 128, 64}, 1, ml::dtype::float16);
        const auto slope = ml::gradients(ml::sum(ml::matmul(matrix, stack)), {stack})[0];
        EXPECT_EQ(backend::choose(facts, ml::detail::nodes::matmul{}, slope)->path, ml::path::hardware);
    }

    TEST_F(ml_matmul, the_choice_follows_from_the_facts_alone) {
        using tiled = kernels::matrices::variant;
        using plain = kernels::matmul::variant;

        const auto choose =
            [](const backend::facts& facts, ml::dtype dtype,
               const extents& size = {.rows = 64, .inner = 64, .columns = 64}) -> backend::chosen {
            const auto product = ml::matmul(*ml::tensor::make(dtype, {size.rows, size.inner}),
                                            *ml::tensor::make(dtype, {size.inner, size.columns}));
            return backend::choose(facts, ml::detail::nodes::matmul{}, product);
        };

        const auto rdna4 = ml::tests::rdna4();
        for (const auto& [dtype, wide, narrow] : {
                 std::tuple{ml::dtype::float16, tiled::float16_16, tiled::float16_16_narrow},
                 std::tuple{ml::dtype::bfloat16, tiled::bfloat16_16, tiled::bfloat16_16_narrow},
                 std::tuple{ml::dtype::float8_e4m3, tiled::float8_e4m3_16, tiled::float8_e4m3_16_narrow},
                 std::tuple{ml::dtype::float8_e5m2, tiled::float8_e5m2_16, tiled::float8_e5m2_16_narrow},
                 std::tuple{ml::dtype::int8, tiled::int8_16, tiled::int8_16_narrow},
                 std::tuple{ml::dtype::uint8, tiled::uint8_16, tiled::uint8_16_narrow},
             }) {
            SCOPED_TRACE(ml::to_string(dtype));
            for (const auto& [rows, columns, variant, lanes] : {
                     std::tuple{16384U, 128U, wide, 64U},
                     std::tuple{16383U, 128U, narrow, 32U},
                     std::tuple{32768U, 64U, narrow, 32U},
                 }) {
                const auto chosen = choose(rdna4, dtype, {.rows = rows, .inner = 64, .columns = columns});
                ASSERT_TRUE(chosen) << chosen.error();
                EXPECT_EQ(chosen->path, ml::path::hardware);
                EXPECT_EQ(chosen->variant, std::to_underlying(variant));
                EXPECT_EQ(chosen->lanes, lanes);
            }

            auto needed = std::ranges::to<std::vector>(*ml::vk::matrix_features(dtype));
            needed.push_back(ml::bits(dtype) == 16 ? feature::shader_int16 : feature::shader_int8);
            for (const auto missing : needed) {
                const auto other = choose(ml::tests::rdna4({missing}), dtype);
                EXPECT_TRUE(!other || other->path != ml::path::hardware) << std::to_underlying(missing);
            }
        }
        for (const auto& [dtype, path, variant] : {
                 std::tuple{ml::dtype::float32, ml::path::generic, plain::float32},
                 std::tuple{ml::dtype::float64, ml::path::generic, plain::float64},
                 std::tuple{ml::dtype::int32, ml::path::generic, plain::int32},
                 std::tuple{ml::dtype::uint32, ml::path::generic, plain::int32},
                 std::tuple{ml::dtype::int16, ml::path::converted, plain::int32},
                 std::tuple{ml::dtype::uint16, ml::path::converted, plain::int32},
             }) {
            SCOPED_TRACE(ml::to_string(dtype));
            const auto chosen = choose(rdna4, dtype);
            ASSERT_TRUE(chosen) << chosen.error();
            EXPECT_EQ(chosen->path, path);
            EXPECT_EQ(chosen->variant, std::to_underlying(variant));
        }

        const auto kept_in_half = square_matrix(16, component_type::float16, component_type::float16);
        const auto added_in_float = square_matrix(16, component_type::float16, component_type::float32);
        auto misses = std::vector(10, std::vector{kept_in_half, added_in_float});
        misses[0][1].rows = 8;
        misses[1][1].columns = 8;
        misses[2][1].inner = 32;
        misses[3][1].left = component_type::bfloat16;
        misses[4][1].right = component_type::bfloat16;
        misses[5][1].addend = component_type::float16;
        misses[6][1].result = component_type::float16;
        misses[7][1].saturating = true;
        misses[8][1].scope = gpu::vk::scope::workgroup;
        misses[9][0] = added_in_float;
        for (auto i = 0uz; i < misses.size(); i++) {
            auto facts = rdna4;
            facts.matrices = ml::tests::facts_listing(misses[i]).matrices;
            EXPECT_EQ(choose(facts, ml::dtype::float16)->path, ml::path::generic) << i;
        }

        for (const auto& [size, path] : {
                 std::pair{extents{.rows = 32, .inner = 32, .columns = 32}, ml::path::hardware},
                 std::pair{extents{.rows = 31, .inner = 64, .columns = 64}, ml::path::generic},
                 std::pair{extents{.rows = 64, .inner = 31, .columns = 64}, ml::path::generic},
                 std::pair{extents{.rows = 64, .inner = 64, .columns = 31}, ml::path::generic},
             }) {
            SCOPED_TRACE(std::format("{} x {} x {}", size.rows, size.inner, size.columns));
            EXPECT_EQ(choose(rdna4, ml::dtype::float16, size)->path, path);
        }

        auto small = rdna4;
        small.largest_buffer = 128 * 64 * 2;
        for (const auto& [facts, size, variant] : {
                 std::tuple{rdna4, extents{.rows = 16384, .inner = 64, .columns = 192},
                            tiled::float16_16_narrow},
                 std::tuple{rdna4, extents{.rows = 33, .inner = 64, .columns = 64}, tiled::float16_16_narrow},
                 std::tuple{rdna4, extents{.rows = 64, .inner = 100, .columns = 64},
                            tiled::float16_16_narrow},
                 std::tuple{rdna4, extents{.rows = 32768, .inner = 64, .columns = 65}, tiled::float16_16},
                 std::tuple{rdna4, extents{.rows = 65536, .inner = 64, .columns = 50}, tiled::float16_16},
                 std::tuple{small, extents{.rows = 128, .inner = 64, .columns = 50},
                            tiled::float16_16_narrow},
             }) {
            SCOPED_TRACE(std::format("{} x {} x {} in {} bytes", size.rows, size.inner, size.columns,
                                     facts.largest_buffer));
            const auto chosen = choose(facts, ml::dtype::float16, size);
            ASSERT_TRUE(chosen) << chosen.error();
            EXPECT_EQ(chosen->path, ml::path::hardware);
            EXPECT_EQ(chosen->variant, std::to_underlying(variant));
        }
        for (const auto& [size, path] : {
                 std::pair{extents{.rows = 128, .inner = 64, .columns = 64}, ml::path::hardware},
                 std::pair{extents{.rows = 128, .inner = 128, .columns = 64}, ml::path::generic},
                 std::pair{extents{.rows = 64, .inner = 128, .columns = 128}, ml::path::generic},
                 std::pair{extents{.rows = 128, .inner = 64, .columns = 128}, ml::path::generic},
                 std::pair{extents{.rows = 65, .inner = 64, .columns = 65}, ml::path::generic},
             }) {
            SCOPED_TRACE(std::format("{} x {} x {}", size.rows, size.inner, size.columns));
            EXPECT_EQ(choose(small, ml::dtype::float16, size)->path, path);
        }
        EXPECT_EQ(choose(small, ml::dtype::int8)->path, ml::path::hardware);
        EXPECT_EQ(choose(small, ml::dtype::int8, {.rows = 128, .inner = 64, .columns = 64})->path,
                  ml::path::converted);

        for (const auto& [offered, columns, variant, lanes] : {
                 std::tuple{backend::lane_range{.min = 8, .max = 128, .selectable = true}, 128U,
                            tiled::float16_16, 64U},
                 std::tuple{backend::lane_range{.min = 8, .max = 128, .selectable = true}, 64U,
                            tiled::float16_16_narrow, 32U},
                 std::tuple{backend::lane_range{.min = 128, .max = 128}, 128U, tiled::float16_16, 128U},
                 std::tuple{backend::lane_range{.min = 64, .max = 64}, 64U, tiled::float16_16_narrow, 64U},
                 std::tuple{backend::lane_range{.min = 32, .max = 32}, 128U, tiled::float16_16_narrow, 32U},
                 std::tuple{backend::lane_range{.min = 16, .max = 16}, 128U, tiled::float16_16_narrow, 16U},
             }) {
            SCOPED_TRACE(std::format("{} columns in {} to {} lanes", columns, offered.min, offered.max));
            auto facts = rdna4;
            facts.lanes = offered;
            const auto chosen =
                choose(facts, ml::dtype::float16, {.rows = 32768, .inner = 64, .columns = columns});
            ASSERT_TRUE(chosen) << chosen.error();
            EXPECT_EQ(chosen->path, ml::path::hardware);
            EXPECT_EQ(chosen->variant, std::to_underlying(variant));
            EXPECT_EQ(chosen->lanes, lanes);
        }

        auto unpinned = rdna4;
        unpinned.lanes = {.min = 8, .max = 32};
        const auto plainly = choose(unpinned, ml::dtype::float16);
        ASSERT_TRUE(plainly) << plainly.error();
        EXPECT_EQ(plainly->path, ml::path::generic);
        EXPECT_EQ(plainly->lanes, std::nullopt);

        auto lavapipe = ml::tests::lavapipe();
        EXPECT_EQ(choose(lavapipe, ml::dtype::float16)->variant, std::to_underlying(tiled::float16_8));
        EXPECT_EQ(choose(lavapipe, ml::dtype::int8)->variant, std::to_underlying(tiled::int8_8));
        EXPECT_EQ(choose(lavapipe, ml::dtype::int8)->lanes, 8U);
        EXPECT_EQ(choose(lavapipe, ml::dtype::uint8)->variant, std::to_underlying(tiled::uint8_8));
        lavapipe.matrices.pop_back();
        EXPECT_EQ(choose(lavapipe, ml::dtype::uint8)->path, ml::path::converted);
        EXPECT_EQ(choose(lavapipe, ml::dtype::bfloat16)->path, ml::path::generic);
        EXPECT_EQ(choose(lavapipe, ml::dtype::float8_e4m3)->variant, std::to_underlying(plain::float32));

        const auto has_no_kernel = [&](const backend::facts& facts,
                                       ml::dtype dtype) -> testing::AssertionResult {
            return has_error(choose(facts, dtype), ml::error_code::no_kernel);
        };
        const auto without_int16 = ml::tests::rdna4({feature::shader_int16});
        EXPECT_TRUE(has_no_kernel(without_int16, ml::dtype::float16));
        EXPECT_TRUE(has_no_kernel(without_int16, ml::dtype::bfloat16));

        auto bare = backend::facts{};
        EXPECT_TRUE(has_no_kernel(bare, ml::dtype::float64));
        bare.narrow_float64 = true;
        const auto narrowed = choose(bare, ml::dtype::float64);
        ASSERT_TRUE(narrowed) << narrowed.error();
        EXPECT_EQ(narrowed->path, ml::path::converted);
        EXPECT_EQ(narrowed->variant, std::to_underlying(plain::float64_narrowed));

        const auto one = ml::array{*ml::tensor::make(ml::dtype::float32, {1, 1})};
        const auto endless = ml::matmul(ml::broadcast(one, {1, std::uint64_t{1} << 32U}),
                                        ml::broadcast(one, {std::uint64_t{1} << 32U, 1}));
        const auto refused = backend::choose(rdna4, ml::detail::nodes::matmul{}, endless);
        EXPECT_TRUE(has_error(refused, ml::error_code::too_large));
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

    TEST_F(ml_matmul, a_product_fits_every_device_it_may_meet) {
        using backend::dense;
        constexpr auto first_with_full_subgroups = 0x00010600U;
        constexpr auto turns_of_a_line = std::uint64_t{32};
        constexpr auto factors_read_at_once = 4U;
        constexpr auto sides = std::array<std::uint64_t, 7>{1, 7, 40, 257, 768, 1500, 50257};
        auto sizes = std::vector<extents>{};
        for (const auto rows : sides) {
            for (const auto inner : sides) {
                for (const auto columns : sides) {
                    sizes.push_back({.rows = rows, .inner = inner, .columns = columns});
                }
            }
        }

        const auto plain =
            backend::vk::module_of("matmul", std::to_underlying(kernels::matmul::variant::float32));
        ASSERT_TRUE(plain) << plain.error();
        EXPECT_GE((*plain)[1], first_with_full_subgroups);
        for (const auto& lanes : {
                 backend::lane_range{.min = 1, .max = 1},
                 backend::lane_range{.min = 4, .max = 4, .selectable = true},
                 backend::lane_range{.min = 8, .max = 8, .selectable = true},
                 backend::lane_range{.min = 8, .max = 32},
                 backend::lane_range{.min = 16, .max = 32, .selectable = true},
                 backend::lane_range{.min = 32, .max = 64, .selectable = true},
                 backend::lane_range{.min = 128, .max = 128},
             }) {
            for (const auto& [threads, most_subgroups, shared] : {
                     std::tuple{128U, 32U, 16384U},
                     std::tuple{256U, 16U, 16384U},
                     std::tuple{1024U, 32U, 32768U},
                     std::tuple{1024U, 64U, 49152U},
                     std::tuple{1024U, std::numeric_limits<std::uint32_t>::max(), 65536U},
                 }) {
                const auto facts = backend::facts{
                    .lanes = lanes,
                    .shared_memory = shared,
                    .threads_of_a_group = threads,
                    .subgroups_of_a_group = most_subgroups,
                };
                for (const auto& [rows, inner, columns] : sizes) {
                    for (const auto bytes_of_a_sum : {4U, 8U}) {
                        const auto strips_in = [&](dense right, std::uint64_t layers) -> backend::strips {
                            return backend::strips_of(
                                facts,
                                {
                                    .layers = {.left = 1, .right = layers, .result = layers},
                                    .rows = rows,
                                    .columns = columns,
                                    .inner = inner,
                                },
                                right, bytes_of_a_sum);
                        };
                        const auto split = strips_in(dense::in_rows, 1).split;

                        for (const auto& [right, layers] : {
                                 std::pair{dense::in_rows, 1U},
                                 std::pair{dense::in_columns, 1U},
                                 std::pair{dense::in_neither, 1U},
                                 std::pair{dense::in_rows, 36U},
                                 std::pair{dense::in_columns, 36U},
                             }) {
                            const auto strips = strips_in(right, layers);
                            const auto lanes_of_a_line = std::uint64_t{strips.columns} * strips.lanes;
                            const auto factors =
                                strips.packs ? strips.split * turns_of_a_line * lanes_of_a_line : 0;
                            const auto sums =
                                strips.split > 1 ? strips.subgroups * strips.rows * lanes_of_a_line : 0;

                            const auto has_the_lanes =
                                !strips.pinned ||
                                (strips.lanes >= std::max(lanes.min, factors_read_at_once) &&
                                 strips.lanes <= lanes.max && strips.subgroups <= most_subgroups);
                            const auto fits_a_group = strips.subgroups % strips.split == 0 &&
                                                      strips.lanes * strips.subgroups <= threads;
                            const auto fits_shared_memory =
                                std::max(factors, sums) * bytes_of_a_sum <= shared;
                            const auto fits_the_product =
                                strips.rows <= rows && (strips.packs || strips.columns <= columns);
                            EXPECT_TRUE(strips.split == split && has_the_lanes && fits_a_group &&
                                        fits_shared_memory && fits_the_product)
                                << std::format(
                                       "{} x {} x {} in {} bytes, layout {}, {} layers, {} to {} lanes, "
                                       "{} threads, {} bytes shared",
                                       rows, inner, columns, bytes_of_a_sum, std::to_underlying(right),
                                       layers, lanes.min, lanes.max, threads, shared);
                        }
                    }
                }
            }
        }

        const auto parts_of_a_sum_on = [](std::uint32_t lanes) -> std::uint32_t {
            auto facts = ml::tests::m4();
            facts.lanes = {.min = lanes, .max = lanes};
            const auto size = backend::product_size{
                .layers = {.left = 1, .right = 1, .result = 1},
                .rows = 1024,
                .columns = 1024,
                .inner = 1024,
            };
            return backend::strips_of(facts, size, dense::in_rows, sizeof(float)).split;
        };
        EXPECT_EQ(parts_of_a_sum_on(32), 4U);
        EXPECT_EQ(parts_of_a_sum_on(64), 1U);

        make_engine();
        if (!ready()) {
            return;
        }

        const auto whole = backend::vk::device::make(device(), {})->facts();
        auto least = whole;
        least.shared_memory = 16384;
        least.threads_of_a_group = 128;
        auto smallest = whole;
        smallest.lanes.max = smallest.lanes.min;
        smallest.shared_memory = 32768;
        auto unpinned = whole;
        unpinned.lanes = {.min = 8, .max = 32};
        for (const auto& [name, facts] : {
                 std::pair{"the least that Vulkan promises", least},
                 std::pair{"the fewest lanes", smallest},
                 std::pair{"lanes that cannot be chosen", unpinned},
             }) {
            for (const auto& size : {
                     extents{.rows = 13, .inner = 263, .columns = 70},
                     extents{.rows = 300, .inner = 71, .columns = 301},
                 }) {
                const auto [rows, inner, columns] = size;
                SCOPED_TRACE(std::format("{}: {} x {} x {}", name, rows, inner, columns));
                const auto exact = problem_of(size, exact_range_of(ml::dtype::float32));
                const auto left = tensor_of(ml::dtype::float32, {rows, inner}, exact.left);
                const auto right = tensor_of(ml::dtype::float32, {inner, columns}, exact.right);
                const auto right_turned =
                    tensor_of(ml::dtype::float32, {columns, inner}, turned(exact.right, inner, columns));
                const auto expected = tensor_of(ml::dtype::float32, {rows, columns}, exact.product);

                EXPECT_TRUE(std::ranges::equal(product_with(facts, left, right, false), expected.bytes()));
                EXPECT_TRUE(
                    std::ranges::equal(product_with(facts, left, right_turned, true), expected.bytes()));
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
        if (auto table = wide_blocks(listed, sizes); !table.operations.empty()) {
            make_engine({}, {.tuning = std::move(table)});
            EXPECT_TRUE(engine().unused_tuning().empty());
            for (const auto dtype : listed) {
                for (const auto& size : sizes) {
                    check(dtype, size, beyond_sixteen_bits, ml::path::hardware);
                }
            }
        }

        make_engine({feature::cooperative_matrix_khr});
        for (const auto& size : sizes) {
            for (const auto dtype : {ml::dtype::float16, ml::dtype::bfloat16}) {
                check(dtype, size, beyond_sixteen_bits, ml::path::generic, layouts::dense);
            }
        }
    }

    TEST_F(ml_matmul, float32_takes_the_tiles_that_pay) {
        constexpr auto low = "2x4 tiles of 8, 32 lanes";
        constexpr auto tall = "4x4 tiles of 8, 32 lanes";
        constexpr auto plain = "plain";

        const auto product_of = [](const extents& size, std::uint64_t layers) -> ml::array {
            return ml::matmul(ml::full({layers, size.rows, size.inner}, 1),
                              ml::full({layers, size.inner, size.columns}, 1));
        };
        const auto facts = ml::tests::m4_with_matrices();
        for (const auto& [size, layers, tiles] : {
                 std::tuple{extents{.rows = 16, .inner = 16, .columns = 32}, 1U, low},
                 std::tuple{extents{.rows = 224, .inner = 64, .columns = 512}, 1U, low},
                 std::tuple{extents{.rows = 256, .inner = 64, .columns = 512}, 1U, tall},
                 std::tuple{extents{.rows = 32, .inner = 64, .columns = 32}, 128U, tall},
                 std::tuple{extents{.rows = 112, .inner = 1024, .columns = 1024}, 4U, low},
                 std::tuple{extents{.rows = 1000, .inner = 1000, .columns = 1000}, 1U, tall},
                 std::tuple{extents{.rows = 200, .inner = 200, .columns = 200}, 1U, low},
                 std::tuple{extents{.rows = 100, .inner = 100, .columns = 100}, 1U, plain},
                 std::tuple{extents{.rows = 1, .inner = 4096, .columns = 4096}, 1U, plain},
             }) {
            SCOPED_TRACE(std::format("{} x {} x {} x {}", layers, size.rows, size.inner, size.columns));
            EXPECT_EQ(ml::tests::chosen(facts, product_of(size, layers)), tiles);
            EXPECT_EQ(ml::tests::chosen(ml::tests::m4(), product_of(size, layers)), plain);
        }
    }

    TEST_F(ml_matmul, few_blocks_share_their_sums_among_subgroups) {
        using tiled = kernels::matrices::variant;

        const auto product_on = [](const backend::facts& facts, const extents& size) -> auto {
            auto target = ml::tests::noting_target{};
            auto recorder = backend::recorder{facts, target};
            const auto left = *recorder.scratch(ml::dtype::float32, {size.rows, size.inner});
            const auto right = *recorder.scratch(ml::dtype::float32, {size.inner, size.columns});
            const auto result = *recorder.scratch(ml::dtype::float32, {size.rows, size.columns});
            const auto product =
                ml::matmul(ml::full({size.rows, size.inner}, 1), ml::full({size.inner, size.columns}, 1));
            const auto choice = backend::choose(facts, ml::detail::nodes::matmul{}, product);
            EXPECT_TRUE(choice) << choice.error();
            const auto recorded = backend::record(recorder, ml::detail::nodes::matmul{}, *choice,
                                                  std::array{left, right}, result);
            EXPECT_TRUE(recorded) << recorded.error();
            EXPECT_EQ(target.noted().size(), 1U);

            return target.noted().front();
        };
        const auto splits_on = [&](const backend::facts& facts, const extents& size) -> std::uint32_t {
            const auto constants = product_on(facts, size).constants;
            return constants[1].bits / constants[0].bits;
        };

        const auto facts = ml::tests::m4_with_matrices();
        for (const auto& [size, splits] : {
                 std::pair{extents{.rows = 32, .inner = 1024, .columns = 128}, 8U},
                 std::pair{extents{.rows = 48, .inner = 1024, .columns = 128}, 6U},
                 std::pair{extents{.rows = 32, .inner = 1024, .columns = 256}, 4U},
                 std::pair{extents{.rows = 128, .inner = 1024, .columns = 256}, 1U},
                 std::pair{extents{.rows = 32, .inner = 48, .columns = 128}, 3U},
                 std::pair{extents{.rows = 512, .inner = 1024, .columns = 512}, 1U},
             }) {
            SCOPED_TRACE(std::format("{} x {} x {}", size.rows, size.inner, size.columns));
            EXPECT_EQ(splits_on(facts, size), splits);
        }

        constexpr auto few_blocks = extents{.rows = 32, .inner = 1024, .columns = 128};
        constexpr auto many_blocks = extents{.rows = 512, .inner = 64, .columns = 512};
        auto small = facts;
        small.shared_memory = 3 * 2 * 4 * 8 * 8 * sizeof(float);
        EXPECT_EQ(splits_on(small, few_blocks), 3U);
        small = facts;
        small.threads_of_a_group = 64;
        EXPECT_EQ(splits_on(small, few_blocks), 2U);

        auto accurate = facts;
        accurate.prefer = ml::preference::accuracy;
        for (const auto& [size, in_one_sum, in_parts] : {
                 std::tuple{few_blocks, tiled::float32_8, tiled::float32_8_in_parts},
                 std::tuple{many_blocks, tiled::float32_8_tall, tiled::float32_8_tall_in_parts},
             }) {
            EXPECT_EQ(product_on(facts, size).variant, std::to_underlying(in_one_sum));
            EXPECT_EQ(product_on(accurate, size).variant, std::to_underlying(in_parts));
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
