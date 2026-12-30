#include <algorithm>
#include <chrono>
#include <concepts>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <future>
#include <optional>
#include <ranges>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/open.hpp"
#include "rei/ml/cpu/engine.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/background.hpp"
#include "rei/ml/tests/checks.hpp"

namespace ml = rei::ml;

namespace {
    using ticket = ml::engine::ticket;
    using reading = std::expected<ml::tensor, rei::error>;

    static_assert(std::copyable<ticket> && !std::default_initializable<ticket> &&
                  !std::equality_comparable<ticket>);
    static_assert(!std::convertible_to<ticket, ml::backend::submissions> &&
                  !std::convertible_to<ml::backend::submissions, ticket>);

    template <typename WaitedType>
    concept awaited_in_a_window = requires { typename WaitedType::awaited_in_a_task; };
    static_assert(!awaited_in_a_window<ticket>);

    auto count_to(std::int32_t last, ml::engine engine, std::promise<reading>& counted)
        -> ml::tests::background {
        auto count = ml::full({4}, 0.0F);
        auto ended = std::expected<void, rei::error>{};
        for (auto i = 0; ended && i < last; i++) {
            count = count + 1.0F;
            const auto handed_over = engine.evaluate({count});
            if (handed_over) {
                ended = co_await *handed_over;
            } else {
                ended = std::unexpected(handed_over.error());
            }
        }
        counted.set_value(ended.and_then([&] -> reading { return engine.read(count); }));
    }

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

        const auto saved = engine().read({{"weight", weight}, {"bias", bias}});
        ASSERT_TRUE(saved) << saved.error();
        EXPECT_TRUE(std::ranges::equal(*saved->find("weight")->get().values<float>(), learned));

        const auto whole = ml::convert(targets, ml::dtype::int8);
        EXPECT_EQ(values_of<std::int8_t>(engine(), whole + whole), (std::vector<std::int8_t>{4, -8, 12, 0}));
    }

    TEST_F(ml_portable, one_number_is_read_in_its_own_type_or_refused) {
        const auto table = floats({2, 3}, {1, 2, 3, 6, 5, 4});
        const auto total = engine().read<float>(ml::sum(table));
        ASSERT_TRUE(total) << total.error();
        EXPECT_EQ(*total, 21.0F);

        const auto place = ml::argmax(ml::reshape(table, {6}), 0);
        const auto best = engine().read<std::int32_t>(place);
        ASSERT_TRUE(best) << best.error();
        EXPECT_EQ(*best, 3);

        EXPECT_TRUE(has_error(engine().read<float>(place), ml::error_code::shape_mismatch));
        EXPECT_TRUE(has_error(engine().read<float>(table), ml::error_code::shape_mismatch));
        EXPECT_TRUE(
            has_error(engine().read<std::int32_t>(ml::argmax(table, 2)), ml::error_code::invalid_argument));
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
        const auto own = ml::cpu::engine::make();
        ASSERT_TRUE(own) << own.error();
        const auto around = ml::engine{*own};
        const auto value = floats({3}, {1, 2, 3}) * 2;
        EXPECT_TRUE(around.path(value));
        const auto done = around.evaluate({value});
        ASSERT_TRUE(done) << done.error();
        EXPECT_EQ(values_of(*own, value), (std::vector{2.0F, 4.0F, 6.0F}));

        const auto beneath = around.native<ml::cpu::engine>();
        const auto ticket = done->native<ml::cpu::engine>();
        ASSERT_TRUE(beneath && ticket);
        EXPECT_TRUE(beneath->get().wait(*ticket));
        EXPECT_GT(own->memory().used, 0U);
        EXPECT_EQ(around.memory().used, own->memory().used);
        EXPECT_EQ(around.device_name(), own->device_name());

        const auto other = ml::engine::make();
        ASSERT_TRUE(other) << other.error();
        EXPECT_TRUE(has_error(other->read(value), ml::error_code::invalid_argument));
    }

    TEST_F(ml_portable, a_kind_is_one_that_the_build_has_or_an_error_that_names_the_flag) {
        using ml::engine_kind;
        const auto own = ml::backend::own_kind;
        EXPECT_EQ(engine().native<ml::cpu::engine>().has_value(), own == engine_kind::cpu);

        for (const auto kind : {engine_kind::vk, engine_kind::metal, engine_kind::cpu}) {
            const auto made = ml::engine::make({.kind = kind});
            if (kind != engine_kind::cpu && kind != own) {
                ASSERT_FALSE(made);
                EXPECT_TRUE(made.error().detail().contains(
                    std::format("--@rei//rei/ml:backend={}", ml::to_string(kind))))
                    << made.error();
                continue;
            }

            ASSERT_TRUE(made) << made.error();
            const auto done = made->evaluate({ml::full({2}, 1) + 1});
            ASSERT_TRUE(done) << done.error();
            EXPECT_EQ(made->native<ml::cpu::engine>().has_value(), kind == engine_kind::cpu);
            EXPECT_EQ(done->native<ml::cpu::engine>().has_value(), kind == engine_kind::cpu);
            EXPECT_EQ(values_of(*made, floats({2}, {1, 2}) + 1), (std::vector{2.0F, 3.0F}));
        }
    }

    TEST_F(ml_portable, a_coroutine_waits_for_its_tickets_and_handlers_are_told) {
        constexpr auto long_enough = std::chrono::seconds{60};
        constexpr auto steps = 50;
        auto counted = std::promise<reading>{};
        auto count = counted.get_future();
        count_to(steps, *ml::engine::make(), counted);
        ASSERT_EQ(count.wait_for(long_enough), std::future_status::ready);
        const auto last = count.get();
        ASSERT_TRUE(last) << last.error();
        EXPECT_TRUE(
            std::ranges::equal(*last->values<float>(), std::vector<float>(4, static_cast<float>(steps))));

        const auto of_another = [] -> std::expected<ticket, rei::error> {
            const auto another = ml::engine::make().value();
            auto last = another.evaluate({ml::full({4}, 1.0F) + 1.0F});
            for (const auto more : {2.0F, 3.0F}) {
                last = another.evaluate({ml::full({4}, 1.0F) + more});
            }

            return last;
        }();
        ASSERT_TRUE(of_another) << of_another.error();
        EXPECT_TRUE(engine().wait(*of_another));
        EXPECT_TRUE(engine().done(*of_another));
        auto told_on = std::promise<std::thread::id>{};
        auto told = told_on.get_future();
        engine().wait(*of_another, [&](const std::expected<void, rei::error>& ended) -> void {
            EXPECT_TRUE(ended);
            told_on.set_value(std::this_thread::get_id());
        });
        ASSERT_EQ(told.wait_for(long_enough), std::future_status::ready);
        EXPECT_NE(told.get(), std::this_thread::get_id());

        auto read = std::promise<reading>{};
        auto value = read.get_future();
        engine().read(ml::full({4}, 1.0F) + 1.0F,
                      [&](reading given) -> void { read.set_value(std::move(given)); });
        ASSERT_EQ(value.wait_for(long_enough), std::future_status::ready);
        const auto twos = value.get();
        ASSERT_TRUE(twos) << twos.error();
        EXPECT_TRUE(std::ranges::equal(*twos->values<float>(), std::vector<float>(4, 2.0F)));
    }
} // namespace
