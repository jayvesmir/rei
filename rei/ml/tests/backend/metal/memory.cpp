#include <cstdint>
#include <numeric>
#include <stop_token>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/array.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;

namespace {
    class ml_metal_memory : public ml::tests::engines {};

    TEST_F(ml_metal_memory, what_a_submission_uses_lives_until_it_is_done) {
        constexpr auto side = std::uint64_t{1024};
        constexpr auto steps = 24;
        make_engine({}, {.fuse = false});
        if (!ready()) {
            return;
        }

        const auto counted_from = [](float first) -> std::vector<float> {
            auto numbers = std::vector<float>(side * side);
            std::iota(numbers.begin(), numbers.end(), first);
            return numbers;
        };
        EXPECT_TRUE(overtakes_long_work([&](std::uint32_t length) -> bool {
            auto value = floats({side, side}, counted_from(0.0F));
            for (auto i = 0; i < steps; i++) {
                value = ml::transpose(value, {1, 0}) + 1.0F;
            }
            const auto submitted = engine().evaluate({value}, {keep_busy(length)});
            EXPECT_TRUE(submitted) << submitted.error();
            engine().trim();
            EXPECT_EQ(engine().memory().spare, 0U);
            const auto is_ahead = submitted && !device().done(*submitted);
            EXPECT_TRUE(values_of<float>(value) == counted_from(static_cast<float>(steps)));

            return is_ahead;
        }));
    }

    TEST_F(ml_metal_memory, spare_memory_may_go_while_a_first_evaluation_awaits_its_pipelines) {
        constexpr auto steps = 60;
        for (auto round = 0; round < 8; round++) {
            make_engine({}, {.fuse = false});
            if (!ready()) {
                return;
            }

            auto value = floats({64, 64}, std::vector<float>(64 * 64, 1.0F));
            for (auto i = 0; i < steps; i++) {
                value = ml::transpose(value, {1, 0}) + 1.0F;
            }
            const auto trimming = std::jthread{[&](const std::stop_token& stop) -> void {
                while (!stop.stop_requested()) {
                    engine().trim();
                }
            }};
            EXPECT_EQ(values_of<float>(value), std::vector<float>(64 * 64, 1.0F + steps));
        }
    }
} // namespace
