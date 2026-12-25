#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <ranges>
#include <system_error>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/tests.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/native.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/tests/checks.hpp"

namespace ml = rei::ml;

namespace {
    class ml_portable : public ml::tests::checks {
      private:
        std::optional<ml::engine> m_engine;

      protected:
        auto SetUp() -> void override {
            auto made = ml::engine::make();
            if (!made && std::getenv("REI_GPU_VK_REQUIRE_DRIVER") == nullptr) {
                GTEST_SKIP() << made.error();
            }
            ASSERT_TRUE(made) << made.error();

            m_engine = std::move(*made);
        }

        [[nodiscard]] auto engine() const -> const ml::engine& { return *m_engine; }

        template <ml::element ValueType = float>
        static auto values_of(const ml::engine& engine, const ml::array& array) -> std::vector<ValueType> {
            const auto tensor = engine.read(array);
            EXPECT_TRUE(tensor) << tensor.error();

            return tensor ? std::ranges::to<std::vector>(*tensor->template values<ValueType>())
                          : std::vector<ValueType>{};
        }
    };

    TEST_F(ml_portable, a_program_that_names_no_backend_trains) {
        constexpr auto steps = 40;
        constexpr auto rate = 0.25F;
        constexpr auto off = 1e-6F;

        const auto inputs = floats({4, 2}, {-1, -1, -1, 1, 1, -1, 1, 1});
        const auto targets = floats({4, 1}, {2, -4, 6, 0});
        auto weight = ml::full({2, 1}, 0.0F);
        auto bias = ml::full({}, 0.0F);
        for (auto i = 0; i < steps; i++) {
            const auto error = ml::matmul(inputs, weight) + bias - targets;
            const auto slopes = ml::gradients(ml::mean(error * error), {weight, bias});
            weight = weight - (rate * slopes[0]);
            bias = bias - (rate * slopes[1]);

            const auto done = engine().evaluate(std::vector{weight, bias});
            ASSERT_TRUE(done) << done.error();
            ASSERT_TRUE(engine().wait(*done));
            ASSERT_TRUE(weight.evaluated() && bias.evaluated());
        }
        EXPECT_GT(engine().memory().spare, 0U);
        engine().trim();
        EXPECT_EQ(engine().memory().spare, 0U);

        const auto learned = values_of(engine(), weight);
        ASSERT_EQ(learned.size(), 2U);
        EXPECT_NEAR(learned[0], 2, off);
        EXPECT_NEAR(learned[1], -3, off);
        EXPECT_NEAR(values_of(engine(), bias).front(), 1, off);

        const auto whole = ml::convert(targets, ml::dtype::int8);
        EXPECT_EQ(values_of<std::int8_t>(engine(), whole + whole), (std::vector<std::int8_t>{4, -8, 12, 0}));
    }

    TEST_F(ml_portable, its_options_reach_the_engine_beneath) {
        constexpr auto large = 0x1p24F;
        constexpr auto length = std::uint64_t{1024};
        constexpr auto of_a_part = std::uint64_t{8};

        const auto chosen = ml::engine::make({
            .narrow_float64 = true,
            .fuse = false,
            .prefer = ml::preference::accuracy,
            .memory_limit = std::uint64_t{1} << 20U,
        });
        ASSERT_TRUE(chosen) << chosen.error();

        const auto wide = ml::convert(floats({2}, {1, 2}), ml::dtype::float64) * 3;
        EXPECT_EQ(values_of(*chosen, ml::convert(wide, ml::dtype::float32)), (std::vector{3.0F, 6.0F}));

        const auto chain = ml::tanh(floats({2}, {1, 2}) + 1);
        const auto together = engine().explain(std::vector{chain});
        const auto apart = chosen->explain({chain});
        ASSERT_TRUE(together && apart);
        EXPECT_EQ(together->size(), 1U);
        EXPECT_EQ(apart->size(), 2U);

        auto terms = std::vector<float>(length, 1);
        std::ranges::fill_n(terms.begin(), of_a_part, 0.0F);
        terms.front() = large;
        const auto sum = ml::matmul(floats({1, length}, terms), ml::full({length, 1}, 1));
        EXPECT_EQ(values_of(*chosen, sum), std::vector{large + length - of_a_part});

        const auto refused = chosen->evaluate({ml::full({1024, 1024}, 1) + 1});
        ASSERT_FALSE(refused);
        EXPECT_TRUE(refused.error().code() == std::errc::not_enough_memory) << refused.error();
    }

    TEST_F(ml_portable, an_engine_of_the_programs_own_lies_beneath) {
        const auto same = ml::engine{engine().native()};
        const auto value = floats({3}, {1, 2, 3}) * 2;
        EXPECT_TRUE(same.path(value));
        ASSERT_TRUE(engine().evaluate({value}));
        EXPECT_EQ(values_of(same, value), (std::vector{2.0F, 4.0F, 6.0F}));
        EXPECT_GT(same.memory().used, 0U);
        EXPECT_EQ(same.memory().used, engine().native().memory().used);
        EXPECT_EQ(same.device_name(), engine().native().device_name());

        const auto other = ml::engine::make();
        ASSERT_TRUE(other) << other.error();
        EXPECT_TRUE(has_error(other->read(value), ml::error_code::invalid_argument));
    }
} // namespace
