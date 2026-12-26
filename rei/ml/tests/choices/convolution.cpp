#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <optional>
#include <ranges>
#include <source_location>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/dispatch.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/kernels/convolve.hpp"
#include "rei/ml/backend/gpu/kernels/convolve_tiles.hpp"
#include "rei/ml/backend/gpu/kernels/correlate.hpp"
#include "rei/ml/backend/gpu/kernels/correlate_tiles.hpp"
#include "rei/ml/backend/gpu/kernels/unfold.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/rules.hpp"
#include "rei/ml/backend/gpu/steps.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tests/checks.hpp"
#include "rei/ml/tests/devices.hpp"
#include "rei/ml/tests/dispatches.hpp"
#include "rei/ml/vk/support.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    using gpu::vk::feature;
    using ml::detail::nodes::role;

    struct outline {
        std::string_view name{};
        bool is_transposed{false};
        std::array<std::uint64_t, 4> value{};
        std::array<std::uint64_t, 4> weight{};
        ml::convolution_options options{};
    };

    class ml_convolution : public ml::tests::checks {
      protected:
        static constexpr auto large = outline{
            .name = "2048 pixels",
            .value = {1, 3, 32, 64},
            .weight = {5, 3, 3, 3},
            .options = {.padding = {1, 1}},
        };

        static auto choose(const ml::backend::facts& facts, ml::dtype dtype, const outline& given)
            -> ml::backend::chosen {
            const auto zeros = [&](const std::array<std::uint64_t, 4>& extents) -> ml::array {
                return ml::detail::operation::make(ml::detail::nodes::full{.bits = 0}, {}, dtype,
                                                   {extents[0], extents[1], extents[2], extents[3]},
                                                   std::source_location::current());
            };
            const auto node = ml::detail::nodes::convolve{
                .target = given.is_transposed ? role::first : role::result,
                .options = given.options,
            };
            const auto value = zeros(given.value);
            const auto weight = zeros(given.weight);
            return ml::backend::choose(
                facts, node,
                given.is_transposed ? ml::convolve_transposed(value, weight, std::nullopt, given.options)
                                    : ml::convolve(value, weight, std::nullopt, given.options));
        }

        static auto choose_slope(const ml::backend::facts& facts, ml::dtype dtype, const ml::shape& made,
                                 const ml::shape& given, const ml::convolution_options& options)
            -> ml::backend::chosen {
            const auto node = ml::detail::nodes::convolve{.target = role::second, .options = options};
            const auto weight = ml::shape{made.extents()[1], given.extents()[1] / options.groups, 3, 3};
            return ml::backend::choose(
                facts, node,
                ml::detail::operation::make(node, {ml::full(made, 0, dtype), ml::full(given, 0, dtype)},
                                            dtype, weight, std::source_location::current()));
        }

        static auto expect_choice(const ml::backend::chosen& chosen, ml::path path, auto variant,
                                  std::optional<std::uint32_t> lanes) -> void {
            ASSERT_TRUE(chosen) << chosen.error();
            EXPECT_EQ(chosen->path, path);
            EXPECT_EQ(chosen->variant, std::to_underlying(variant));
            EXPECT_EQ(chosen->lanes, lanes);
        }

        static auto dispatches_of(const ml::backend::facts& facts, const ml::array& array)
            -> std::vector<ml::tests::noted_dispatch> {
            auto target = ml::tests::noting_target{};
            auto recorder = ml::backend::recorder{facts, target};
            const auto tensor_of = [&](const ml::array& each) -> ml::backend::tensor {
                return *recorder.scratch(each.dtype(),
                                         std::ranges::to<ml::backend::extents>(each.shape().extents()));
            };

            const auto& source = ml::detail::operation::of(array);
            const auto& node = std::get<ml::detail::nodes::convolve>(source.node());
            const auto operands =
                source.inputs() | std::views::transform(tensor_of) | std::ranges::to<std::vector>();
            const auto recorded =
                ml::backend::choose(facts, node, array)
                    .and_then([&](const ml::backend::choice& choice) -> ml::backend::recorded {
                        return ml::backend::record(recorder, node, choice, operands, tensor_of(array));
                    });
            EXPECT_TRUE(recorded) << recorded.error();

            return std::ranges::to<std::vector>(target.noted());
        }

        static auto lists_both_sizes() -> ml::backend::facts {
            auto facts = ml::tests::lavapipe();
            facts.matrices.append_range(ml::tests::rdna4().matrices);

            return facts;
        }
    };

    TEST_F(ml_convolution, the_choice_follows_from_the_facts_alone) {
        using tiled = ml::backend::kernels::convolve_tiles::variant;
        using plain = ml::backend::kernels::convolve::variant;

        const auto rdna4 = ml::tests::rdna4();
        constexpr auto small = outline{
            .name = "2016 pixels",
            .value = {1, 3, 32, 63},
            .weight = {5, 3, 3, 3},
            .options = {.padding = {1, 1}},
        };
        for (const auto& [dtype, low, tall, without_matrices] : {
                 std::tuple{ml::dtype::float16, tiled::float16_16, tiled::float16_16_tall,
                            plain::float16_generic},
                 std::tuple{ml::dtype::bfloat16, tiled::bfloat16_16, tiled::bfloat16_16_tall,
                            plain::bfloat16},
                 std::tuple{ml::dtype::float8_e4m3, tiled::float8_e4m3_16, tiled::float8_e4m3_16_tall,
                            plain::float32},
                 std::tuple{ml::dtype::float8_e5m2, tiled::float8_e5m2_16, tiled::float8_e5m2_16_tall,
                            plain::float32},
                 std::tuple{ml::dtype::int8, tiled::int8_16, tiled::int8_16_tall, plain::int32},
                 std::tuple{ml::dtype::uint8, tiled::uint8_16, tiled::uint8_16_tall, plain::int32},
             }) {
            SCOPED_TRACE(ml::to_string(dtype));
            const auto off_matrices = ml::bits(dtype) == 8 ? ml::path::converted : ml::path::generic;
            for (const auto& [given, variant, lanes] : {
                     std::tuple{small, low, 32U},
                     std::tuple{large, tall, 64U},
                     std::tuple{outline{
                                    .name = "2048 pixels in a batch",
                                    .value = {8, 3, 16, 16},
                                    .weight = {5, 3, 1, 1},
                                },
                                tall, 64U},
                     std::tuple{outline{
                                    .name = "a stride",
                                    .value = {1, 3, 128, 128},
                                    .weight = {5, 3, 3, 3},
                                    .options = {.stride = {1, 2}},
                                },
                                low, 32U},
                     std::tuple{outline{
                                    .name = "2048 pixels of each phase",
                                    .is_transposed = true,
                                    .value = {1, 3, 32, 64},
                                    .weight = {3, 5, 4, 4},
                                    .options = {.stride = {2, 2}, .padding = {1, 1}},
                                },
                                tall, 64U},
                     std::tuple{outline{
                                    .name = "fewer pixels of each phase",
                                    .is_transposed = true,
                                    .value = {1, 3, 32, 63},
                                    .weight = {3, 5, 4, 4},
                                    .options = {.stride = {2, 2}, .padding = {1, 1}},
                                },
                                low, 32U},
                 }) {
                SCOPED_TRACE(given.name);
                expect_choice(choose(rdna4, dtype, given), ml::path::hardware, variant, {lanes});
            }

            auto needed = std::ranges::to<std::vector>(*ml::vk::matrix_features(dtype));
            needed.push_back(feature::vulkan_memory_model_device_scope);
            for (const auto missing : needed) {
                SCOPED_TRACE(std::to_underlying(missing));
                const auto chosen = choose(ml::tests::rdna4({missing}), dtype, large);
                EXPECT_TRUE(!chosen || chosen->path == off_matrices);
            }

            const auto unscoped = ml::tests::rdna4({feature::vulkan_memory_model_device_scope});
            expect_choice(choose(unscoped, dtype, large), off_matrices, without_matrices, {});
            auto unlisted = rdna4;
            unlisted.matrices.clear();
            expect_choice(choose(unlisted, dtype, large), off_matrices, without_matrices, {});
            const auto two_groups = outline{
                .value = {1, 6, 32, 64},
                .weight = {4, 3, 3, 3},
                .options = {.groups = 2},
            };
            expect_choice(choose(rdna4, dtype, two_groups), off_matrices, without_matrices, {});
        }

        for (const auto axis : {0uz, 1uz}) {
            auto given = outline{
                .is_transposed = true,
                .value = {1, 3, 1, 1},
                .weight = {3, 5, 4, 4},
            };
            given.options.stride[axis] = (1U << 28U) - 1;
            expect_choice(choose(rdna4, ml::dtype::float16, given), ml::path::hardware, tiled::float16_16,
                          {32});
            given.options.stride[axis]++;
            expect_choice(choose(rdna4, ml::dtype::float16, given), ml::path::generic, plain::float16_generic,
                          {});
        }

        for (const auto& [outputs, tiles] : {std::pair{16U, 1U}, std::pair{17U, 2U}, std::pair{33U, 4U}}) {
            SCOPED_TRACE(outputs);
            const auto given = outline{
                .value = {1, 5, 8, 8},
                .weight = {outputs, 5, 3, 3},
            };
            for (const auto dtype : {ml::dtype::float16, ml::dtype::int8}) {
                auto facts = rdna4;
                facts.largest_buffer = std::uint64_t{tiles} * 3 * 3 * 16 * 16 * ml::bits(dtype) / 8;
                EXPECT_EQ(choose(facts, dtype, given)->path, ml::path::hardware);
                facts.largest_buffer--;
                EXPECT_NE(choose(facts, dtype, given)->path, ml::path::hardware);
            }
        }

        auto narrow = rdna4;
        narrow.lanes = {.min = 32, .max = 32};
        expect_choice(choose(narrow, ml::dtype::float16, large), ml::path::hardware, tiled::float16_16_tall,
                      {32});
        narrow.lanes = {.min = 8, .max = 32};
        expect_choice(choose(narrow, ml::dtype::float16, large), ml::path::generic, plain::float16_generic,
                      {});

        const auto lavapipe = ml::tests::lavapipe();
        expect_choice(choose(lavapipe, ml::dtype::float16, large), ml::path::hardware, tiled::float16_8, {8});
        expect_choice(choose(lavapipe, ml::dtype::bfloat16, large), ml::path::generic, plain::bfloat16, {});
        expect_choice(choose(lavapipe, ml::dtype::int8, large), ml::path::hardware, tiled::int8_8, {8});
        expect_choice(choose(lavapipe, ml::dtype::uint8, large), ml::path::hardware, tiled::uint8_8, {8});
        const auto both_sizes = lists_both_sizes();
        for (const auto& [dtype, variant] : {
                 std::pair{ml::dtype::float16, tiled::float16_16},
                 std::pair{ml::dtype::int8, tiled::int8_16},
                 std::pair{ml::dtype::uint8, tiled::uint8_16},
             }) {
            expect_choice(choose(both_sizes, dtype, small), ml::path::hardware, variant, {8});
        }

        expect_choice(choose(rdna4, ml::dtype::float32, large), ml::path::generic, plain::float32, {});
        expect_choice(choose(rdna4, ml::dtype::float64, large), ml::path::generic, plain::float64, {});
        expect_choice(choose({.narrow_float64 = true}, ml::dtype::float64, large), ml::path::converted,
                      plain::float64_narrowed, {});

        auto endless = large;
        endless.options.padding = {1, std::numeric_limits<std::int32_t>::max()};
        EXPECT_TRUE(has_error(choose({}, ml::dtype::float64, large), ml::error_code::no_kernel));
        EXPECT_TRUE(has_error(choose(rdna4, ml::dtype::float32, endless), ml::error_code::too_large));
    }

    TEST_F(ml_convolution, the_choice_follows_from_the_type_that_is_multiplied_in) {
        using tiled = ml::backend::kernels::convolve_tiles::variant;
        using plain = ml::backend::kernels::convolve::variant;

        const auto rdna4 = ml::tests::rdna4();
        const auto lavapipe = ml::tests::lavapipe();
        const auto both_sizes = lists_both_sizes();
        for (const auto& [narrow, tall, of_eight] : {
                 std::tuple{ml::dtype::float16, tiled::float16_16_tall_to_float32,
                            std::optional{tiled::float16_8_to_float32}},
                 std::tuple{ml::dtype::bfloat16, tiled::bfloat16_16_tall_to_float32, std::optional<tiled>{}},
                 std::tuple{ml::dtype::float8_e4m3, tiled::float8_e4m3_16_tall, std::optional<tiled>{}},
                 std::tuple{ml::dtype::float8_e5m2, tiled::float8_e5m2_16_tall, std::optional<tiled>{}},
                 std::tuple{ml::dtype::int8, tiled::int8_16_tall_to_float32,
                            std::optional{tiled::int8_8_to_float32}},
             }) {
            auto multiplied = large;
            multiplied.options.multiply_in = narrow;
            for (const auto dtype : {ml::dtype::float32, ml::dtype::float64}) {
                SCOPED_TRACE(std::format("{} in {}", dtype, narrow));
                expect_choice(choose(rdna4, dtype, multiplied), ml::path::hardware, tall, {64});
                const auto on_eight = choose(lavapipe, dtype, multiplied);
                of_eight ? expect_choice(on_eight, ml::path::hardware, *of_eight, {8})
                         : expect_choice(on_eight, ml::path::converted, plain::float32, {});
                expect_choice(choose(both_sizes, dtype, multiplied), ml::path::hardware, tall, {8});

                auto unlisted = rdna4;
                unlisted.matrices.clear();
                expect_choice(choose(unlisted, dtype, multiplied), ml::path::converted, plain::float32, {});
                EXPECT_TRUE(has_error(choose({}, dtype, multiplied), ml::error_code::no_kernel));
            }

            if (ml::bits(narrow) == 8) {
                const auto wordless = ml::tests::rdna4({feature::storage_buffer16_bit_access});
                EXPECT_TRUE(
                    has_error(choose(wordless, ml::dtype::float16, multiplied), ml::error_code::no_kernel));
            }
        }
        for (const auto& [given, fits] : {
                 std::pair{outline{
                               .name = "132,618 products",
                               .value = {1, 138, 31, 31},
                               .weight = {1, 138, 31, 31},
                           },
                           true},
                 std::pair{outline{
                               .name = "133,579 products",
                               .value = {1, 139, 31, 31},
                               .weight = {1, 139, 31, 31},
                           },
                           false},
                 std::pair{outline{
                               .name = "133,144 products in one of four phases",
                               .is_transposed = true,
                               .value = {1, 979, 1, 1},
                               .weight = {979, 1, 16, 33},
                               .options = {.stride = {2, 2}},
                           },
                           true},
                 std::pair{outline{
                               .name = "133,145 products in one of four phases",
                               .is_transposed = true,
                               .value = {1, 859, 1, 1},
                               .weight = {859, 1, 9, 62},
                               .options = {.stride = {2, 2}},
                           },
                           false},
             }) {
            SCOPED_TRACE(given.name);
            auto multiplied = given;
            multiplied.options.multiply_in = ml::dtype::int8;
            const auto chosen = choose(rdna4, ml::dtype::float32, multiplied);
            fits ? expect_choice(chosen, ml::path::hardware, tiled::int8_16_to_float32, {32})
                 : expect_choice(chosen, ml::path::converted, plain::float32, {});
            multiplied.options.multiply_in = ml::dtype::float8_e5m2;
            EXPECT_EQ(choose(rdna4, ml::dtype::float32, multiplied)->path, ml::path::hardware);
            EXPECT_EQ(choose(rdna4, ml::dtype::int8, given)->path, ml::path::hardware);
        }
    }

    TEST_F(ml_convolution, the_choice_for_a_weights_slope_follows_from_the_facts) {
        using summed_tiles = ml::backend::kernels::correlate_tiles::variant;
        using summed = ml::backend::kernels::correlate::variant;

        const auto rdna4 = ml::tests::rdna4();
        const auto lavapipe = ml::tests::lavapipe();
        const auto both_sizes = lists_both_sizes();
        for (const auto& [dtype, narrow, tiled_slope, plain_slope] : {
                 std::tuple{ml::dtype::float16, std::optional<ml::dtype>{}, summed_tiles::float16_16,
                            summed::float16_generic},
                 std::tuple{ml::dtype::bfloat16, std::optional<ml::dtype>{}, summed_tiles::bfloat16_16,
                            summed::bfloat16},
                 std::tuple{ml::dtype::float32, std::optional{ml::dtype::float16}, summed_tiles::float16_16,
                            summed::float32},
                 std::tuple{ml::dtype::float64, std::optional{ml::dtype::bfloat16}, summed_tiles::bfloat16_16,
                            summed::float32},
                 std::tuple{ml::dtype::float32, std::optional{ml::dtype::float8_e4m3},
                            summed_tiles::float8_e4m3_16, summed::float32},
                 std::tuple{ml::dtype::float16, std::optional{ml::dtype::float8_e5m2},
                            summed_tiles::float8_e5m2_16, summed::float32},
                 std::tuple{ml::dtype::float32, std::optional{ml::dtype::int8}, summed_tiles::int8_16,
                            summed::float32},
             }) {
            SCOPED_TRACE(std::format("the slope of a weight in {}", dtype));
            const auto off_matrices = narrow ? ml::path::converted : ml::path::generic;
            const auto choose_in = [&](const ml::backend::facts& facts,
                                       std::uint32_t groups) -> ml::backend::chosen {
                return choose_slope(facts, dtype, {2, 18, 6, 7}, {2, 34, 8, 9},
                                    {.groups = groups, .multiply_in = narrow});
            };
            expect_choice(choose_in(rdna4, 1), ml::path::hardware, tiled_slope, {64});
            expect_choice(choose_in(rdna4, 2), off_matrices, plain_slope, {});
            const auto unscoped = ml::tests::rdna4({feature::vulkan_memory_model_device_scope});
            expect_choice(choose_in(unscoped, 1), off_matrices, plain_slope, {});
            auto unsummed = rdna4;
            std::erase_if(unsummed.matrices, [](const ml::backend::matrix_unit& unit) -> bool {
                return unit.addend == ml::dtype::float32;
            });
            expect_choice(choose_in(unsummed, 1), off_matrices, plain_slope, {});

            auto exact = rdna4;
            exact.largest_buffer = std::uint64_t{32} * 48 * 3 * 3 * 4;
            expect_choice(choose_in(exact, 1), ml::path::hardware, tiled_slope, {64});
            exact.largest_buffer--;
            expect_choice(choose_in(exact, 1), off_matrices, plain_slope, {});
        }
        for (const auto& [narrow, of_eight, of_sixteen] : {
                 std::tuple{ml::dtype::float16, summed_tiles::float16_8, summed_tiles::float16_16},
                 std::tuple{ml::dtype::int8, summed_tiles::int8_8, summed_tiles::int8_16},
             }) {
            SCOPED_TRACE(ml::to_string(narrow));
            for (const auto& [facts, variant] :
                 {std::pair{lavapipe, of_eight}, std::pair{both_sizes, of_sixteen}}) {
                expect_choice(choose_slope(facts, ml::dtype::float32, {2, 18, 6, 7}, {2, 34, 8, 9},
                                           {.multiply_in = narrow}),
                              ml::path::hardware, variant, {8});
            }
        }
        for (const auto& [narrow, chunks] :
             {std::pair{ml::dtype::float8_e4m3, 1U}, std::pair{ml::dtype::int8, 26U}}) {
            SCOPED_TRACE(std::format("840,000 positions in {}", narrow));
            auto facts = rdna4;
            facts.largest_buffer = std::uint64_t{chunks} * 32 * 48 * 3 * 3 * 4;
            const auto choose_in = [&] -> ml::backend::chosen {
                return choose_slope(facts, ml::dtype::float32, {2, 18, 600, 700}, {2, 34, 602, 702},
                                    {.multiply_in = narrow});
            };
            EXPECT_EQ(choose_in()->path, ml::path::hardware);
            facts.largest_buffer--;
            EXPECT_EQ(choose_in()->path, ml::path::converted);
        }
        auto four_lanes = rdna4;
        four_lanes.lanes = {.min = 4, .max = 4};
        expect_choice(choose_slope(four_lanes, ml::dtype::float16, {2, 40, 6, 7}, {2, 34, 8, 9}, {}),
                      ml::path::hardware, summed_tiles::float16_16, {4});
        four_lanes.matrices.clear();
        expect_choice(choose_slope(four_lanes, ml::dtype::float16, {2, 40, 6, 7}, {2, 34, 8, 9}, {}),
                      ml::path::generic, summed::float16_generic, {});

        constexpr auto many = std::uint64_t{1} << 16U;
        EXPECT_TRUE(choose_slope(rdna4, ml::dtype::float32, {1, 1, many - 1, many / 2},
                                 {1, 1, many + 1, (many / 2) + 2}, {}));
        EXPECT_TRUE(has_error(choose_slope(rdna4, ml::dtype::float32, {1, 1, many, many / 2},
                                           {1, 1, many + 2, (many / 2) + 2}, {}),
                              ml::error_code::too_large));
        EXPECT_TRUE(
            has_error(choose_slope(rdna4, ml::dtype::float32, {1, 1, 1, 1}, {1, 1, 1, many * many / 2}, {}),
                      ml::error_code::too_large));
    }

    TEST_F(ml_convolution, a_group_has_no_more_subgroups_than_the_device_runs) {
        const auto expect_subgroups = [](const ml::array& array, std::string_view kernel,
                                         std::uint32_t subgroups) -> void {
            auto facts = ml::tests::rdna4();
            facts.shared_memory = 65536;
            facts.threads_of_a_group = 1024;
            facts.subgroups_of_a_group = subgroups;
            facts.most_groups = {65535, 65535, 65535};
            const auto choice = ml::backend::choose(facts, array);
            ASSERT_TRUE(choice) << choice.error();
            const auto noted = dispatches_of(facts, array);
            const auto found = std::ranges::find(noted, kernel, &ml::tests::noted_dispatch::kernel);
            ASSERT_NE(found, noted.end()) << kernel;
            ASSERT_GE(found->constants.size(), 2U);
            EXPECT_EQ(found->constants[0].bits, choice->lanes);
            EXPECT_EQ(found->constants[1].bits, subgroups);
        };

        const auto weight = ml::full({1024, 16, 1, 1}, 1, ml::dtype::float16);
        const auto made = ml::convolve(ml::full({1, 16, 32, 32}, 1, ml::dtype::float16), weight, {}, {});
        expect_subgroups(made, "convolve_tiles", 16);
        expect_subgroups(ml::gradients(ml::sum(made), {weight})[0], "correlate_tiles", 1);
    }

    TEST_F(ml_convolution, float32_takes_tiles_of_eight_where_it_fills_them) {
        using tiled = ml::backend::kernels::convolve_tiles::variant;
        using plain = ml::backend::kernels::convolve::variant;

        const auto facts = ml::tests::m4_with_matrices();
        auto accurate = facts;
        accurate.prefer = ml::preference::accuracy;
        auto on_tiles = facts;
        on_tiles.matrix_units = ml::matrix_units::wherever_possible;
        for (const auto& [given, fills] : {
                 std::pair{outline{
                               .name = "9 outputs",
                               .value = {1, 3, 32, 64},
                               .weight = {9, 3, 3, 3},
                           },
                           true},
                 std::pair{outline{
                               .name = "8 outputs",
                               .value = {1, 3, 32, 64},
                               .weight = {8, 3, 3, 3},
                           },
                           false},
                 std::pair{outline{
                               .name = "8 outputs in four phases",
                               .is_transposed = true,
                               .value = {1, 3, 32, 64},
                               .weight = {3, 8, 4, 4},
                               .options = {.stride = {2, 2}},
                           },
                           true},
                 std::pair{outline{
                               .name = "4 by 3 pixels",
                               .value = {9, 16, 4, 3},
                               .weight = {32, 16, 1, 1},
                           },
                           true},
                 std::pair{outline{
                               .name = "3 by 3 pixels",
                               .value = {9, 16, 3, 3},
                               .weight = {32, 16, 1, 1},
                           },
                           false},
             }) {
            SCOPED_TRACE(given.name);
            const auto chosen = choose(facts, ml::dtype::float32, given);
            fills ? expect_choice(chosen, ml::path::hardware, tiled::float32_8_tall, {32})
                  : expect_choice(chosen, ml::path::generic, plain::float32, {});
            expect_choice(choose(on_tiles, ml::dtype::float32, given), ml::path::hardware,
                          tiled::float32_8_tall, {32});
            for (const auto& without : {accurate, ml::tests::m4()}) {
                expect_choice(choose(without, ml::dtype::float32, given), ml::path::generic, plain::float32,
                              {});
            }
        }
    }

    TEST_F(ml_convolution, a_box_of_pictures_takes_what_its_tiling_allows) {
        constexpr auto steps = 7U;
        constexpr auto rounds = 8U;

        const auto filled_with = [](const ml::backend::facts& facts,
                                    std::uint64_t side) -> std::pair<std::uint32_t, std::uint32_t> {
            const auto padding = static_cast<std::uint32_t>(side / 2);
            const auto constants =
                dispatches_of(facts,
                              ml::convolve(ml::full({1, 28, 64, 64}, 1), ml::full({16, 28, side, side}, 1),
                                           std::nullopt, {.stride = {2, 2}, .padding = {padding, padding}}))
                    .back()
                    .constants;
            const auto value_of = [&](std::uint32_t number) -> std::uint32_t {
                return std::ranges::find(constants, number, &ml::backend::constant::id)->bits;
            };
            return {value_of(steps), value_of(rounds)};
        };

        auto facts = ml::tests::m4_with_matrices();
        EXPECT_EQ(filled_with(facts, 3), (std::pair{1U, 4U}));
        EXPECT_EQ(filled_with(facts, 7), (std::pair{1U, 4U}));
        auto without_a_limit = facts.rules.convolutions.front();
        without_a_limit.largest_box = std::nullopt;
        facts.rules.convolutions = {&without_a_limit, 1};
        EXPECT_EQ(filled_with(facts, 3), (std::pair{4U, 1U}));
    }

    TEST_F(ml_convolution, taps_are_laid_out_where_a_product_pays) {
        struct expectation {
            outline given;
            std::string_view for_values;
            std::string_view for_pictures;
            std::string_view for_weights;
        };

        const auto expect_kernels = [](const ml::backend::facts& facts, const expectation& expected) -> void {
            const auto& [given, for_values, for_pictures, for_weights] = expected;
            const auto [pictures, inputs, rows, columns] = given.value;
            const auto value = ml::full({pictures, inputs, rows, columns}, 1);
            const auto weight =
                ml::full({given.weight[0], given.weight[1], given.weight[2], given.weight[3]}, 1);
            const auto made = ml::convolve(value, weight, {}, given.options);
            const auto slopes = ml::gradients(ml::sum(made), {value, weight});
            EXPECT_EQ(ml::backend::choose(facts, made)->kernel, for_values) << given.name;
            EXPECT_EQ(ml::backend::choose(facts, slopes[0])->kernel, for_pictures) << given.name;
            EXPECT_EQ(ml::backend::choose(facts, slopes[1])->kernel, for_weights) << given.name;
        };

        const auto strided = outline{
            .name = "a stride to 256 outputs",
            .value = {64, 128, 8, 8},
            .weight = {256, 128, 3, 3},
            .options = {.stride = {2, 2}, .padding = {1, 1}},
        };
        const auto facts = ml::tests::m4_with_matrices();
        for (const auto& expected : {
                 expectation{
                     .given = strided,
                     .for_values = "unfold",
                     .for_pictures = "unfold",
                     .for_weights = "unfold",
                 },
                 expectation{
                     .given =
                         {
                             .name = "a stride to 64 outputs",
                             .value = {64, 3, 64, 64},
                             .weight = {64, 3, 7, 7},
                             .options = {.stride = {2, 2}, .padding = {3, 3}},
                         },
                     .for_values = "convolve_tiles",
                     .for_pictures = "convolve_tiles",
                     .for_weights = "unfold",
                 },
                 expectation{
                     .given =
                         {
                             .name = "a stride down alone",
                             .value = {2, 64, 16, 16},
                             .weight = {256, 64, 1, 1},
                             .options = {.stride = {2, 1}},
                         },
                     .for_values = "convolve_tiles",
                     .for_pictures = "convolve_tiles",
                     .for_weights = "unfold",
                 },
                 expectation{
                     .given =
                         {
                             .name = "every pixel, by Winograd",
                             .value = {64, 256, 4, 4},
                             .weight = {256, 256, 3, 3},
                             .options = {.padding = {1, 1}},
                         },
                     .for_values = "winograd",
                     .for_pictures = "winograd",
                     .for_weights = "winograd",
                 },
                 expectation{
                     .given =
                         {
                             .name = "outputs that end inside a block",
                             .value = {2, 64, 16, 16},
                             .weight = {264, 64, 1, 1},
                             .options = {.stride = {2, 2}},
                         },
                     .for_values = "convolve_tiles",
                     .for_pictures = "convolve_tiles",
                     .for_weights = "correlate",
                 },
                 expectation{
                     .given =
                         {
                             .name = "a picture whose taps take 64 MiB",
                             .value = {1, 512, 128, 256},
                             .weight = {256, 512, 1, 1},
                         },
                     .for_values = "convolve_tiles",
                     .for_pictures = "convolve_tiles",
                     .for_weights = "correlate",
                 },
             }) {
            expect_kernels(facts, expected);
        }

        auto accurate = facts;
        accurate.prefer = ml::preference::accuracy;
        expect_kernels(accurate, {
                                     .given = strided,
                                     .for_values = "convolve",
                                     .for_pictures = "convolve",
                                     .for_weights = "correlate",
                                 });
        expect_kernels(ml::tests::m4(), {
                                            .given = strided,
                                            .for_values = "convolve",
                                            .for_pictures = "winograd",
                                            .for_weights = "winograd",
                                        });
    }

    TEST_F(ml_convolution, taps_take_no_more_memory_than_their_rule_allows) {
        namespace unfold = ml::backend::kernels::unfold;
        constexpr auto pictures = 64U;
        constexpr auto bytes_of_a_thread = std::uint64_t{32};

        const auto facts = ml::tests::m4_with_matrices();
        const auto weight = ml::full({64, 3, 7, 7}, 1);
        const auto made = ml::convolve(ml::full({pictures, 3, 64, 64}, 1), weight, std::nullopt,
                                       {.stride = {2, 2}, .padding = {3, 3}});
        auto laid_out = 0U;
        for (const auto& each : dispatches_of(facts, ml::gradients(ml::sum(made), {weight})[0])) {
            if (each.kernel != "unfold") {
                continue;
            }

            auto pushed = unfold::constants{};
            std::memcpy(&pushed, each.pushed.data(), sizeof(pushed));
            EXPECT_LE(pushed.count * bytes_of_a_thread, facts.rules.unfoldings.back().most_bytes);
            laid_out += pushed.pictures;
        }
        EXPECT_EQ(laid_out, pictures);
    }
} // namespace
