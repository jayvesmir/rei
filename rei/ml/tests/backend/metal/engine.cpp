#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <initializer_list>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <objc/runtime.h>
#include <unistd.h>

#include "gtest/gtest.h"

#include "rei/gpu/metal.hpp"
#include "rei/gpu/tests/frugal_device.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    class ml_metal_engine : public ml::tests::engines {
      protected:
        static auto counted_on(ml::array value, std::int32_t steps) -> ml::array {
            for (auto i = 0; i < steps; i++) {
                value = value + 1.0F;
            }

            return value;
        }
    };

    TEST_F(ml_metal_engine, three_evaluations_are_under_way_at_most_and_wait_for_a_programs_own_work) {
        constexpr auto count = std::uint64_t{1000};
        constexpr auto before_it = std::uint64_t{64 * sizeof(float)};
        make_engine();
        if (!ready()) {
            return;
        }

        const auto fives = std::vector<float>(count, 5.0F);
        auto made = gpu::metal::buffer::make(device(), {.size = before_it + (count * sizeof(float))}).value();
        std::ranges::copy(std::as_bytes(std::span{fives}), made.bytes().subspan(before_it).begin());
        const auto buffer = std::make_shared<const gpu::metal::buffer>(std::move(made));
        const auto wrapped = engine().wrap(buffer, ml::dtype::float32, {count}, before_it);
        ASSERT_FALSE(wrapped.error());

        const auto evaluated =
            [&](const ml::array& array,
                std::initializer_list<gpu::metal::ticket> after = {}) -> gpu::metal::ticket {
            const auto submitted = engine().evaluate({array}, after);
            EXPECT_TRUE(submitted) << submitted.error();
            return submitted.value_or(gpu::metal::ticket{});
        };
        EXPECT_TRUE(overtakes_long_work([&](std::uint32_t length) -> bool {
            const auto results = std::array{
                counted_on(wrapped, 1),
                counted_on(wrapped, 2),
                counted_on(wrapped, 3),
            };
            const auto first = evaluated(results[0], {keep_busy(length)});
            evaluated(results[1]);
            const auto third = evaluated(results[2]);
            const auto is_ahead = !device().done(first);

            evaluated(counted_on(wrapped, 4));
            EXPECT_TRUE(device().done(first));
            EXPECT_TRUE(engine().wait(third));
            EXPECT_TRUE(device().done(third));
            for (const auto& [result, expected] : std::views::zip(results, std::array{6.0F, 7.0F, 8.0F})) {
                EXPECT_EQ(values_of<float>(result), std::vector<float>(count, expected));
            }

            return is_ahead;
        }));
        EXPECT_TRUE(overtakes_long_work([&](std::uint32_t length) -> bool {
            const auto earlier = counted_on(wrapped, 1);
            EXPECT_TRUE(engine().wait(evaluated(earlier)));
            const auto later = evaluated(counted_on(wrapped, 2), {keep_busy(length)});
            EXPECT_EQ(values_of<float>(earlier), std::vector<float>(count, 6.0F));

            return !device().done(later);
        }));

        const auto nothing = engine().wrap(nullptr, ml::dtype::float32, {4});
        EXPECT_TRUE(has_error(nothing, ml::error_code::invalid_argument));
        EXPECT_EQ(engine().device_name(), device().name());
        const auto small_engine = another_engine({.memory_limit = std::uint64_t{1} << 30U});
        const auto larger_than_a_kernel_counts = ml::full({(1U << 30U) + 64}, 1) + 1.0F;
        EXPECT_TRUE(
            has_error(small_engine.evaluate({larger_than_a_kernel_counts}), ml::error_code::too_large));
    }

    TEST_F(ml_metal_engine, the_neural_engines_framework_stays_out) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto matrix = ml::full({512, 512}, 0.5, ml::dtype::float16);
        for (auto i = 0; i < 3; i++) {
            ASSERT_TRUE(engine().evaluate({ml::matmul(matrix, matrix)}));
        }
        EXPECT_EQ(objc_getClass("_ANERequest"), nullptr);
    }

    TEST_F(ml_metal_engine, the_devices_working_set_is_its_limit) {
        constexpr auto threads = std::uint32_t{1024};
        constexpr auto working_set = std::uint64_t{1} << 20U;
        const auto frugal = gpu::tests::frugal_device{threads, working_set};
        const auto small = gpu::metal::device::adopt(frugal.handle());
        ASSERT_TRUE(small) << small.error();
        const auto engine = ml::metal::engine::make(*small);
        ASSERT_TRUE(engine) << engine.error();

        const auto refused = engine->evaluate({ml::full({working_set}, 1) + 1.0F});
        ASSERT_TRUE(has_error(refused, out_of_memory));
        EXPECT_TRUE(refused.error().detail().ends_with("the device's working set of 1048576"))
            << refused.error();
    }

    TEST_F(ml_metal_engine, no_command_buffer_holds_more_than_256_dispatches) {
        constexpr auto steps = 600;
        make_engine({}, {.fuse = false});
        if (!ready()) {
            return;
        }

        const auto start = floats({8}, std::vector<float>(8, 1.0F));
        const auto before = engine().evaluate({ml::convert(start, ml::dtype::float16)});
        ASSERT_TRUE(before) << before.error();
        const auto awaits_its_pipeline = counted_on(start, steps);
        const auto first = engine().evaluate({awaits_its_pipeline});
        ASSERT_TRUE(first) << first.error();
        EXPECT_GE(*first - *before, 3U);

        const auto finds_its_pipeline = counted_on(start, steps);
        const auto second = engine().evaluate({finds_its_pipeline});
        ASSERT_TRUE(second) << second.error();
        EXPECT_GT(*second - *first, 3U);
        for (const auto& result : {awaits_its_pipeline, finds_its_pipeline}) {
            EXPECT_EQ(values_of<float>(result), std::vector<float>(8, 1.0F + steps));
        }
    }

    TEST_F(ml_metal_engine, an_evaluation_of_any_length_comes_to_its_end) {
        constexpr auto limit = std::chrono::minutes{5};
        constexpr auto more_than_64_command_buffers = 17'000;
        constexpr auto three_command_buffers = 600;
        constexpr auto written_in_place = std::uint64_t{128 * 1024};
        make_engine({}, {.fuse = false});
        if (!ready()) {
            return;
        }

        const auto evaluate_in_time = [&](const std::vector<ml::array>& arrays) -> void {
            auto evaluated = std::packaged_task<auto()->bool>{
                [held = engine(), arrays] -> bool { return held.evaluate(arrays).has_value(); },
            };
            auto done = evaluated.get_future();
            std::thread{std::move(evaluated)}.detach();
            ASSERT_EQ(done.wait_for(limit), std::future_status::ready) << "evaluate hangs";
            EXPECT_TRUE(done.get());
        };
        const auto ones = floats({8}, std::vector<float>(8, 1.0F));

        const auto awaits_its_pipeline = counted_on(ones, more_than_64_command_buffers);
        ASSERT_NO_FATAL_FAILURE(evaluate_in_time({awaits_its_pipeline}));

        auto stored = std::optional{ml::full({written_in_place}, 2) + 1.0F};
        ASSERT_TRUE(engine().evaluate({*stored}));
        const auto doubled = *stored * 2.0F;
        stored.reset();
        const auto follows_a_write = counted_on(ones, three_command_buffers);
        ASSERT_NO_FATAL_FAILURE(evaluate_in_time({doubled, follows_a_write}));

        EXPECT_EQ(values_of<float>(doubled), std::vector<float>(written_in_place, 6.0F));
        EXPECT_EQ(values_of<float>(awaits_its_pipeline),
                  std::vector<float>(8, 1.0F + more_than_64_command_buffers));
        EXPECT_EQ(values_of<float>(follows_a_write), std::vector<float>(8, 1.0F + three_command_buffers));
    }

    TEST_F(ml_metal_engine, every_part_of_an_evaluation_waits_for_a_programs_own_work) {
        constexpr auto count = std::uint64_t{8};
        constexpr auto steps = 300;
        constexpr auto text = R"(
            kernel void fill(constant float& value [[buffer(0)]], device float* values [[buffer(1)]]) {
                for (uint i = 0; i < 8; i++) {
                    values[i] = value;
                }
            }
        )";
        make_engine({}, {.fuse = false});
        if (!ready()) {
            return;
        }

        const auto page = static_cast<std::size_t>(getpagesize());
        const auto pages = std::shared_ptr<std::byte>{
            static_cast<std::byte*>(std::aligned_alloc(page, page)),
            [](std::byte* memory) -> void { std::free(memory); },
        };
        std::ranges::fill(std::span{pages.get(), page}, std::byte{});
        const auto adopted = [&] -> gpu::metal::buffer {
            return gpu::metal::buffer::adopt(device(), {pages.get(), page}, pages).value();
        };
        const auto written = adopted();
        const auto wrapped =
            engine().wrap(std::make_shared<const gpu::metal::buffer>(adopted()), ml::dtype::float32, {count});
        const auto read_first_and_last = [&] -> ml::array { return counted_on(wrapped, steps) + wrapped; };
        const auto view = ml::reshape(wrapped, {2, count / 2});
        ASSERT_TRUE(engine().evaluate({view}));
        const auto fill = gpu::metal::compute_pipeline::make(device(), {.text = text});
        ASSERT_TRUE(fill) << fill.error();
        const auto filled_slowly = [&](float value, std::uint32_t length) -> gpu::metal::ticket {
            auto filling = device().record({.name = "fill"});
            take_long(filling, length);
            filling.bind(*fill);
            filling.push(0, std::as_bytes(std::span{&value, 1}));
            filling.bind(1, written);
            filling.dispatch(1);
            const auto filled = device().submit(std::move(filling));
            EXPECT_TRUE(filled) << filled.error();

            return filled.value_or(gpu::metal::ticket{});
        };

        const auto awaits_its_pipeline = read_first_and_last();
        const auto first = engine().evaluate({awaits_its_pipeline}, {filled_slowly(2.0F, 1)});
        ASSERT_TRUE(first) << first.error();
        EXPECT_EQ(values_of<float>(awaits_its_pipeline), std::vector<float>(count, 2.0F + steps + 2.0F));

        EXPECT_TRUE(overtakes_long_work([&](std::uint32_t length) -> bool {
            const auto value = 2.0F + static_cast<float>(length);
            const auto finds_its_pipeline = read_first_and_last();
            const auto filled = filled_slowly(value, length);
            const auto second = engine().evaluate({finds_its_pipeline}, {filled});
            EXPECT_TRUE(second) << second.error();
            const auto is_ahead = !device().done(filled);
            EXPECT_EQ(values_of<float>(view), std::vector<float>(count, value));
            EXPECT_EQ(values_of<float>(finds_its_pipeline), std::vector<float>(count, value + steps + value));

            return is_ahead;
        }));
    }
} // namespace
