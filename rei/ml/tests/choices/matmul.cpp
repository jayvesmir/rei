#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <ranges>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/kernels/matmul.hpp"
#include "rei/ml/backend/gpu/kernels/matrices.hpp"
#include "rei/ml/backend/gpu/matrices.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/checks.hpp"
#include "rei/ml/tests/devices.hpp"
#include "rei/ml/tests/dispatches.hpp"
#include "rei/ml/tests/products.hpp"
#include "rei/ml/vk/support.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    namespace backend = ml::backend;
    namespace kernels = ml::backend::kernels;
    using gpu::vk::component_type;
    using gpu::vk::feature;
    using ml::tests::square_matrix;
    using ml::tests::products::extents;

    class ml_matmul : public ml::tests::checks {};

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

    TEST_F(ml_matmul, a_product_fits_every_device_it_may_meet) {
        using backend::dense;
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
        for (const auto& [size, tiles] : {
                 std::pair{extents{.rows = 16, .inner = 16, .columns = 32}, low},
                 std::pair{extents{.rows = 224, .inner = 64, .columns = 512}, low},
                 std::pair{extents{.rows = 256, .inner = 64, .columns = 512}, tall},
                 std::pair{extents{.rows = 112, .inner = 1024, .columns = 1024}, low},
                 std::pair{extents{.rows = 1000, .inner = 1000, .columns = 1000}, tall},
                 std::pair{extents{.rows = 250, .inner = 250, .columns = 250}, low},
                 std::pair{extents{.rows = 100, .inner = 100, .columns = 100}, plain},
                 std::pair{extents{.rows = 1070, .inner = 1743, .columns = 20}, plain},
                 std::pair{extents{.rows = 1, .inner = 4096, .columns = 4096}, plain},
             }) {
            for (const auto layers : {1U, 3U, 128U}) {
                SCOPED_TRACE(std::format("{} x {} x {} x {}", layers, size.rows, size.inner, size.columns));
                EXPECT_EQ(ml::tests::chosen(facts, product_of(size, layers)), tiles);
                EXPECT_EQ(ml::tests::chosen(ml::tests::m4(), product_of(size, layers)), plain);
            }
        }
    }

    TEST_F(ml_matmul, few_blocks_share_their_sums_among_subgroups) {
        using tiled = kernels::matrices::variant;

        const auto product_on = [](const backend::facts& facts, const extents& size, std::uint64_t layers = 1,
                                   ml::dtype dtype = ml::dtype::float32) -> ml::tests::noted_dispatch {
            auto target = ml::tests::noting_target{};
            auto recorder = backend::recorder{facts, target};
            const auto left = *recorder.scratch(dtype, {layers, size.rows, size.inner});
            const auto right = *recorder.scratch(dtype, {layers, size.inner, size.columns});
            const auto result = *recorder.scratch(dtype, {layers, size.rows, size.columns});
            const auto product = ml::matmul(ml::full({layers, size.rows, size.inner}, 1, dtype),
                                            ml::full({layers, size.inner, size.columns}, 1, dtype));
            const auto choice = backend::choose(facts, ml::detail::nodes::matmul{}, product);
            EXPECT_TRUE(choice) << choice.error();
            const auto recorded = backend::record(recorder, ml::detail::nodes::matmul{}, *choice,
                                                  std::array{left, right}, result);
            EXPECT_TRUE(recorded) << recorded.error();
            EXPECT_EQ(target.noted().size(), 1U);

            return target.noted().front();
        };
        const auto splits_on = [&](const backend::facts& facts, const extents& size, std::uint64_t layers = 1,
                                   ml::dtype dtype = ml::dtype::float32) -> std::uint32_t {
            const auto constants = product_on(facts, size, layers, dtype).constants;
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
            EXPECT_EQ(splits_on(facts, size, 100), splits);
        }

        constexpr auto few_blocks = extents{.rows = 32, .inner = 1024, .columns = 128};
        constexpr auto many_blocks = extents{.rows = 512, .inner = 64, .columns = 512};
        for (const auto dtype : {ml::dtype::float16, ml::dtype::bfloat16}) {
            EXPECT_EQ(splits_on(facts, few_blocks, 1, dtype), 8U);
            EXPECT_EQ(splits_on(facts, many_blocks, 1, dtype), 1U);
        }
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

        constexpr auto long_sums = extents{.rows = 512, .inner = 2560, .columns = 512};
        EXPECT_EQ(splits_on(facts, long_sums), 1U);
        EXPECT_EQ(splits_on(accurate, long_sums), 3U);
    }
} // namespace
