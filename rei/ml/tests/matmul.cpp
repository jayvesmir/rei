#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <iostream>
#include <memory>
#include <random>
#include <ranges>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/support.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/engine.hpp"
#include "rei/ml/vk/kernels/matmul.hpp"
#include "rei/ml/vk/kernels/matrices.hpp"
#include "rei/ml/vk/support.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    namespace kernels = ml::vk::kernels;
    using gpu::vk::component_type;
    using gpu::vk::feature;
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

    auto problem_of(const extents& size, const range& range) -> problem {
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
            .left = drawn(size.rows * size.inner),
            .right = drawn(size.inner * size.columns),
            .product = numbers(size.rows * size.columns),
        };
        for (auto i = 0uz; i < size.rows; i++) {
            for (auto j = 0uz; j < size.columns; j++) {
                auto sum = std::uint64_t{};
                for (auto k = 0uz; k < size.inner; k++) {
                    sum += static_cast<std::uint64_t>(result.left[(i * size.inner) + k]) *
                           static_cast<std::uint64_t>(result.right[(k * size.columns) + j]);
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

    auto tensor_of(ml::dtype dtype, std::uint64_t rows, std::uint64_t columns, const numbers& values)
        -> ml::tensor {
        switch (dtype) {
        case ml::dtype::float16:
        case ml::dtype::bfloat16:
        case ml::dtype::float32:
        case ml::dtype::float64: {
            const auto doubles = std::vector<double>(values.begin(), values.end());
            const auto view =
                ml::tensor_view::make(ml::dtype::float64, {rows, columns}, std::as_bytes(std::span{doubles}));
            return *ml::convert(*view, dtype);
        }
        default:
            break;
        }

        auto tensor = *ml::tensor::make(dtype, {rows, columns});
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
      private:
        [[nodiscard]] auto _wrapped(const ml::tensor& tensor, std::uint64_t offset) const -> ml::array {
            auto buffer = gpu::vk::buffer::make(device(), {
                                                              .size = offset + tensor.bytes().size(),
                                                              .usage = gpu::vk::buffer_usage::storage_buffer,
                                                              .host = gpu::vk::host_access::write,
                                                          });
            EXPECT_TRUE(buffer) << buffer.error();
            const auto written = buffer->write(tensor.bytes(), offset);
            EXPECT_TRUE(written) << written.error();

            return engine().wrap(std::make_shared<const gpu::vk::buffer>(std::move(*buffer)), tensor.dtype(),
                                 tensor.shape(), offset);
        }

      protected:
        [[nodiscard]] auto built_matrices() const -> std::vector<ml::dtype> {
            const auto entries = device().cooperative_matrices();
            EXPECT_TRUE(entries) << entries.error();

            auto listed = std::vector<ml::dtype>{};
            for (const auto& [dtype, element, total, smallest] : {
                     std::tuple{ml::dtype::float16, component_type::float16, component_type::float32, 8U},
                     std::tuple{ml::dtype::bfloat16, component_type::bfloat16, component_type::float32, 16U},
                     std::tuple{ml::dtype::float8_e4m3, component_type::float8_e4m3, component_type::float32,
                                16U},
                     std::tuple{ml::dtype::float8_e5m2, component_type::float8_e5m2, component_type::float32,
                                16U},
                     std::tuple{ml::dtype::int8, component_type::sint8, component_type::sint32, 8U},
                     std::tuple{ml::dtype::uint8, component_type::uint8, component_type::uint32, 8U},
                 }) {
                if (std::ranges::any_of(
                        *entries, [&](const gpu::vk::cooperative_matrix_properties& entry) -> bool {
                            return entry.left == element && entry.right == element && entry.addend == total &&
                                   entry.result == total && !entry.saturating &&
                                   entry.scope == gpu::vk::scope::subgroup && entry.rows == entry.columns &&
                                   entry.rows == entry.inner && (entry.rows == smallest || entry.rows == 16);
                        })) {
                    listed.push_back(dtype);
                }
            }

            return listed;
        }

        auto check(ml::dtype dtype, const extents& size, const range& range, ml::path path) -> void {
            const auto [rows, inner, columns] = size;
            SCOPED_TRACE(std::format("{} {} x {} x {}", dtype, rows, inner, columns));

            const auto exact = problem_of(size, range);
            const auto left = tensor_of(dtype, rows, inner, exact.left);
            const auto right = tensor_of(dtype, inner, columns, exact.right);
            const auto left_turned = tensor_of(dtype, inner, rows, turned(exact.left, rows, inner));
            const auto right_turned = tensor_of(dtype, columns, inner, turned(exact.right, inner, columns));

            const auto products = std::array{
                std::pair{"dense", ml::matmul(left, right)},
                std::pair{"the left one turned", ml::matmul(ml::transpose(left_turned, {1, 0}), right)},
                std::pair{"the right one turned", ml::matmul(left, ml::transpose(right_turned, {1, 0}))},
                std::pair{"both turned", ml::matmul(ml::transpose(left_turned, {1, 0}),
                                                    ml::transpose(right_turned, {1, 0}))},
                std::pair{"wrapped, the left one off", ml::matmul(_wrapped(left, 8), _wrapped(right, 256))},
                std::pair{"wrapped, the right one off", ml::matmul(_wrapped(left, 256), _wrapped(right, 8))},
            };
            const auto expected = tensor_of(products[0].second.dtype(), rows, columns, exact.product);

            for (const auto& [name, product] : products) {
                SCOPED_TRACE(name);
                EXPECT_EQ(engine().path(product), path);

                const auto read = engine().read(product);
                ASSERT_TRUE(read) << read.error();
                EXPECT_EQ(engine().path(product), path);
                EXPECT_TRUE(std::ranges::equal(read->bytes(), expected.bytes()));
            }

            const auto one = ml::array{tensor_of(dtype, 1, 1, {1})};
            const auto left_ones = tensor_of(dtype, rows, inner, std::vector<std::int64_t>(rows * inner, 1));
            const auto right_ones =
                tensor_of(dtype, inner, columns, std::vector<std::int64_t>(inner * columns, 1));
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
            for (const auto dtype : {
                     ml::dtype::float32,
                     ml::dtype::float16,
                     ml::dtype::bfloat16,
                     ml::dtype::int32,
                     ml::dtype::uint32,
                 }) {
                check(dtype, size, exact_range_of(dtype), ml::path::generic);
            }
            for (const auto dtype : {
                     ml::dtype::int8,
                     ml::dtype::uint8,
                     ml::dtype::int16,
                     ml::dtype::uint16,
                     ml::dtype::float8_e4m3,
                     ml::dtype::float8_e5m2,
                 }) {
                check(dtype, size, exact_range_of(dtype), ml::path::converted);
            }

            if (device().has(feature::shader_float64)) {
                check(ml::dtype::float64, size, exact_range_of(ml::dtype::float64), ml::path::generic);
            }
        }

        constexpr auto more_than_one_axis_of_groups = std::uint64_t{(65535 * 32) + 7};
        for (const auto& size : {
                 extents{.rows = 2, .inner = 1, .columns = more_than_one_axis_of_groups},
                 extents{.rows = more_than_one_axis_of_groups, .inner = 1, .columns = 2},
             }) {
            check(ml::dtype::int32, size, exact_range_of(ml::dtype::int32), ml::path::generic);
        }

        make_engine({feature::cooperative_matrix_khr, feature::shader_float64}, {.narrow_float64 = true});
        for (const auto& size : sizes) {
            check(ml::dtype::float64, size, exact_range_of(ml::dtype::float32), ml::path::converted);
        }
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

        make_engine({feature::cooperative_matrix_khr});
        for (const auto dtype : listed) {
            const auto path = ml::bits(dtype) == 16 ? ml::path::generic : ml::path::converted;
            for (const auto& size : sizes) {
                check(dtype, size, exact_range_of(dtype), path);
            }
        }
    }

    TEST_F(ml_matmul, the_choice_follows_from_the_facts_alone) {
        using tiled = kernels::matrices::variant;
        using plain = kernels::matmul::variant;
        using bits = std::vector<std::uint32_t>;

        const auto entry = [](std::uint32_t size, component_type left, component_type right,
                              component_type total) -> gpu::vk::cooperative_matrix_properties {
            return {
                .rows = size,
                .columns = size,
                .inner = size,
                .left = left,
                .right = right,
                .addend = total,
                .result = total,
                .saturating = false,
                .scope = gpu::vk::scope::subgroup,
            };
        };
        const auto choose =
            [](const ml::vk::detail::facts& facts, ml::dtype dtype,
               const extents& size = {.rows = 64, .inner = 64, .columns = 64}) -> ml::vk::detail::chosen {
            const auto product = ml::matmul(*ml::tensor::make(dtype, {size.rows, size.inner}),
                                            *ml::tensor::make(dtype, {size.inner, size.columns}));
            return ml::vk::detail::choose(facts, ml::detail::nodes::matmul{}, product);
        };
        const auto constants_of = [](const ml::vk::detail::choice& choice) -> bits {
            return choice.constants | std::views::transform(&gpu::vk::specialization::bits) |
                   std::ranges::to<std::vector>();
        };

        auto rdna4 = ml::vk::detail::facts{
            .features = ml::vk::engine::features(),
            .subgroups = {.min = 32, .max = 64, .selectable = true},
            .largest_buffer = std::uint64_t{1} << 32U,
        };
        for (const auto left : {component_type::float8_e4m3, component_type::float8_e5m2}) {
            for (const auto right : {component_type::float8_e4m3, component_type::float8_e5m2}) {
                rdna4.matrices.push_back(entry(16, left, right, component_type::float32));
            }
        }
        for (const auto left : {component_type::uint8, component_type::sint8}) {
            for (const auto right : {component_type::uint8, component_type::sint8}) {
                rdna4.matrices.push_back(entry(16, left, right, component_type::uint32));
                rdna4.matrices.push_back(entry(16, left, right, component_type::sint32));
                rdna4.matrices.push_back(entry(16, left, right, component_type::sint32));
                rdna4.matrices.back().saturating = true;
            }
        }
        for (const auto element : {component_type::float16, component_type::bfloat16}) {
            rdna4.matrices.push_back(entry(16, element, element, element));
            rdna4.matrices.push_back(entry(16, element, element, component_type::float32));
        }

        for (const auto& [dtype, wide, narrow] : {
                 std::tuple{ml::dtype::float16, tiled::float16_16, tiled::float16_16_narrow},
                 std::tuple{ml::dtype::bfloat16, tiled::bfloat16_16, tiled::bfloat16_16_narrow},
                 std::tuple{ml::dtype::float8_e4m3, tiled::float8_e4m3_16, tiled::float8_e4m3_16_narrow},
                 std::tuple{ml::dtype::float8_e5m2, tiled::float8_e5m2_16, tiled::float8_e5m2_16_narrow},
                 std::tuple{ml::dtype::int8, tiled::int8_16, tiled::int8_16_narrow},
                 std::tuple{ml::dtype::uint8, tiled::uint8_16, tiled::uint8_16_narrow},
             }) {
            SCOPED_TRACE(ml::to_string(dtype));
            for (const auto& [columns, variant, constants] : {
                     std::tuple{128U, wide, bits{64, 64, 1}},
                     std::tuple{64U, narrow, bits{32, 32, 1}},
                 }) {
                const auto chosen = choose(rdna4, dtype, {.rows = 64, .inner = 64, .columns = columns});
                ASSERT_TRUE(chosen) << chosen.error();
                EXPECT_EQ(chosen->path, ml::path::hardware);
                EXPECT_EQ(chosen->variant, std::to_underlying(variant));
                EXPECT_EQ(constants_of(*chosen), constants);
            }

            auto needed = std::ranges::to<std::vector>(*ml::vk::matrix_features(dtype));
            needed.push_back(ml::bits(dtype) == 16 ? feature::shader_int16 : feature::shader_int8);
            for (const auto missing : needed) {
                auto without = rdna4;
                std::erase(without.features, missing);
                const auto other = choose(without, dtype);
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

        const auto kept_in_half =
            entry(16, component_type::float16, component_type::float16, component_type::float16);
        const auto added_in_float =
            entry(16, component_type::float16, component_type::float16, component_type::float32);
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
            facts.matrices = misses[i];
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
                 std::tuple{rdna4, extents{.rows = 64, .inner = 64, .columns = 192},
                            tiled::float16_16_narrow},
                 std::tuple{rdna4, extents{.rows = 33, .inner = 64, .columns = 64}, tiled::float16_16_narrow},
                 std::tuple{rdna4, extents{.rows = 64, .inner = 100, .columns = 64},
                            tiled::float16_16_narrow},
                 std::tuple{rdna4, extents{.rows = 64, .inner = 64, .columns = 65}, tiled::float16_16},
                 std::tuple{rdna4, extents{.rows = 128, .inner = 64, .columns = 50}, tiled::float16_16},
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

        for (const auto& [subgroups, columns, variant, lanes] : {
                 std::tuple{gpu::vk::subgroup_sizes{.min = 8, .max = 128, .selectable = true}, 128U,
                            tiled::float16_16, 64U},
                 std::tuple{gpu::vk::subgroup_sizes{.min = 8, .max = 128, .selectable = true}, 64U,
                            tiled::float16_16_narrow, 32U},
                 std::tuple{gpu::vk::subgroup_sizes{.min = 128, .max = 128, .selectable = false}, 128U,
                            tiled::float16_16, 128U},
                 std::tuple{gpu::vk::subgroup_sizes{.min = 64, .max = 64, .selectable = false}, 64U,
                            tiled::float16_16_narrow, 64U},
                 std::tuple{gpu::vk::subgroup_sizes{.min = 32, .max = 32, .selectable = false}, 128U,
                            tiled::float16_16_narrow, 32U},
                 std::tuple{gpu::vk::subgroup_sizes{.min = 16, .max = 16, .selectable = false}, 128U,
                            tiled::float16_16_narrow, 16U},
             }) {
            SCOPED_TRACE(std::format("{} columns in {} to {} lanes", columns, subgroups.min, subgroups.max));
            auto facts = rdna4;
            facts.subgroups = subgroups;
            const auto chosen =
                choose(facts, ml::dtype::float16, {.rows = 64, .inner = 64, .columns = columns});
            ASSERT_TRUE(chosen) << chosen.error();
            EXPECT_EQ(chosen->path, ml::path::hardware);
            EXPECT_EQ(chosen->variant, std::to_underlying(variant));
            EXPECT_EQ(constants_of(*chosen), (bits{lanes, lanes, 1}));
        }

        auto unpinned = rdna4;
        unpinned.subgroups = {.min = 8, .max = 32, .selectable = false};
        const auto plainly = choose(unpinned, ml::dtype::float16);
        ASSERT_TRUE(plainly) << plainly.error();
        EXPECT_EQ(plainly->path, ml::path::generic);
        EXPECT_EQ(constants_of(*plainly), bits{});

        auto lavapipe = rdna4;
        lavapipe.subgroups = {.min = 8, .max = 8, .selectable = true};
        lavapipe.matrices = {
            entry(8, component_type::float16, component_type::float16, component_type::float16),
            entry(8, component_type::float16, component_type::float16, component_type::float32),
            entry(8, component_type::sint8, component_type::sint8, component_type::sint32),
        };
        EXPECT_EQ(choose(lavapipe, ml::dtype::float16)->variant, std::to_underlying(tiled::float16_8));
        EXPECT_EQ(choose(lavapipe, ml::dtype::int8)->variant, std::to_underlying(tiled::int8_8));
        EXPECT_EQ(constants_of(*choose(lavapipe, ml::dtype::int8)), (bits{8, 16, 3}));
        EXPECT_EQ(choose(lavapipe, ml::dtype::uint8)->path, ml::path::converted);
        EXPECT_EQ(choose(lavapipe, ml::dtype::bfloat16)->path, ml::path::generic);
        EXPECT_EQ(choose(lavapipe, ml::dtype::float8_e4m3)->variant, std::to_underlying(plain::float32));

        const auto has_no_kernel = [&](const ml::vk::detail::facts& facts, ml::dtype dtype) -> bool {
            const auto chosen = choose(facts, dtype);
            return !chosen && chosen.error().code() == ml::error_code::no_kernel;
        };
        auto without_int16 = rdna4;
        std::erase(without_int16.features, feature::shader_int16);
        EXPECT_TRUE(has_no_kernel(without_int16, ml::dtype::float16));
        EXPECT_TRUE(has_no_kernel(without_int16, ml::dtype::bfloat16));

        auto bare = ml::vk::detail::facts{};
        EXPECT_TRUE(has_no_kernel(bare, ml::dtype::float64));
        bare.narrow_float64 = true;
        const auto narrowed = choose(bare, ml::dtype::float64);
        ASSERT_TRUE(narrowed) << narrowed.error();
        EXPECT_EQ(narrowed->path, ml::path::converted);
        EXPECT_EQ(narrowed->variant, std::to_underlying(plain::float64_narrowed));

        const auto one = ml::array{*ml::tensor::make(ml::dtype::float32, {1, 1})};
        const auto endless = ml::matmul(ml::broadcast(one, {1, std::uint64_t{1} << 32U}),
                                        ml::broadcast(one, {std::uint64_t{1} << 32U, 1}));
        const auto refused = ml::vk::detail::choose(rdna4, ml::detail::nodes::matmul{}, endless);
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().code(), ml::error_code::too_large);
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
        const auto listed = built_matrices();
        for (const auto& size : sizes) {
            for (const auto dtype : {ml::dtype::float16, ml::dtype::bfloat16}) {
                check(dtype, size, beyond_sixteen_bits,
                      std::ranges::contains(listed, dtype) ? ml::path::hardware : ml::path::generic);
            }
        }

        make_engine({feature::cooperative_matrix_khr});
        for (const auto& size : sizes) {
            for (const auto dtype : {ml::dtype::float16, ml::dtype::bfloat16}) {
                check(dtype, size, beyond_sixteen_bits, ml::path::generic);
            }
        }
    }
} // namespace
