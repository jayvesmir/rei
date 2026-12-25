#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <unistd.h>

#include "gtest/gtest.h"

#include "rei/gpu/metal.hpp"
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

        const auto results = std::array{
            counted_on(wrapped, 1),
            counted_on(wrapped, 2),
            counted_on(wrapped, 3),
        };
        const auto first = engine().evaluate({results[0]}, {keep_busy()});
        ASSERT_TRUE(first) << first.error();
        ASSERT_TRUE(engine().evaluate({results[1]}));
        const auto third = engine().evaluate({results[2]});
        ASSERT_TRUE(third) << third.error();
        EXPECT_FALSE(device().done(*first));

        ASSERT_TRUE(engine().evaluate({counted_on(wrapped, 4)}));
        EXPECT_TRUE(device().done(*first));
        ASSERT_TRUE(engine().wait(*third));
        EXPECT_TRUE(device().done(*third));
        for (const auto& [result, expected] : std::views::zip(results, std::array{6.0F, 7.0F, 8.0F})) {
            EXPECT_EQ(values_of<float>(result), std::vector<float>(count, expected));
        }

        const auto nothing = engine().wrap(nullptr, ml::dtype::float32, {4});
        EXPECT_TRUE(has_error(nothing, ml::error_code::invalid_argument));
        EXPECT_EQ(engine().device_name(), device().name());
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

    TEST_F(ml_metal_engine, every_part_of_an_evaluation_waits_for_a_programs_own_work) {
        constexpr auto count = std::uint64_t{8};
        constexpr auto steps = 300;
        constexpr auto text = R"(
            kernel void fill_slowly(constant float& value [[buffer(0)]], device float* values [[buffer(1)]]) {
                uint number = 1;
                for (uint i = 0; i < 10000000; i++) {
                    number = (number * 1664525u) + 1013904223u;
                }
                for (uint i = 0; i < 8; i++) {
                    values[i] = number == 0 ? 0.0f : value;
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
        const auto adopted = [&] -> gpu::metal::buffer {
            return gpu::metal::buffer::adopt(device(), {pages.get(), page}, pages).value();
        };
        const auto written = adopted();
        const auto wrapped =
            engine().wrap(std::make_shared<const gpu::metal::buffer>(adopted()), ml::dtype::float32, {count});
        const auto fill_slowly = gpu::metal::compute_pipeline::make(device(), {.text = text});
        ASSERT_TRUE(fill_slowly) << fill_slowly.error();

        for (const auto value : {2.0F, 3.0F}) {
            auto filling = device().record("fill");
            filling.bind(*fill_slowly);
            filling.push(0, std::as_bytes(std::span{&value, 1}));
            filling.bind(1, written);
            filling.dispatch(1);
            const auto filled = device().submit(std::move(filling));
            ASSERT_TRUE(filled) << filled.error();

            const auto result = counted_on(floats({count}, std::vector<float>(count, 1.0F)), steps) + wrapped;
            const auto done = engine().evaluate({result}, {*filled});
            ASSERT_TRUE(done) << done.error();
            EXPECT_FALSE(device().done(*filled));
            EXPECT_EQ(values_of<float>(result), std::vector<float>(count, 1.0F + steps + value));
        }
    }
} // namespace
