#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <latch>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <semaphore>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <libproc.h>
#include <unistd.h>
#endif

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/awaiter.hpp"
#include "rei/ml/backend/engine.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/background.hpp"
#include "rei/ml/tests/checks.hpp"
#include "rei/ml/tests/steps/host.hpp"

namespace ml = rei::ml;

namespace {
    using namespace std::chrono_literals;
    namespace backend = ml::backend;
    using ml::tests::host_device;
    using shared_engine = backend::engine_state<host_device>;
    using outcome = std::expected<void, rei::error>;

    constexpr auto limits = backend::limits{.bound = 1U << 30U, .allocated = 1U << 30U, .under_way = 3};
    constexpr auto long_enough = 20s;
    constexpr auto until_a_thread_is_gone = 20ms;

    struct call {
        std::thread::id thread{std::this_thread::get_id()};
        std::uint64_t ticket{};
        outcome ended{};
        std::vector<float> values{};
    };

    class listener {
      private:
        std::mutex m_mutex{};
        std::vector<call> m_calls{};
        std::counting_semaphore<> m_new{0};

      public:
        auto add(call each) -> void {
            {
                const auto lock = std::scoped_lock{m_mutex};
                m_calls.push_back(std::move(each));
            }
            m_new.release();
        }

        [[nodiscard]] auto calls() const -> const std::vector<call>& { return m_calls; }
        [[nodiscard]] auto hears(std::size_t count) -> bool {
            auto heard = 0uz;
            while (heard < count && m_new.try_acquire_for(long_enough)) {
                heard++;
            }

            return heard == count;
        }
    };

    auto threads_of_this_process() -> std::optional<std::size_t> {
#if defined(__APPLE__)
        auto info = proc_taskinfo{};
        EXPECT_GT(proc_pidinfo(getpid(), PROC_PIDTASKINFO, 0, &info, sizeof(info)), 0);
        return static_cast<std::size_t>(info.pti_threadnum);
#elif defined(__linux__)
        return std::ranges::distance(std::filesystem::directory_iterator{"/proc/self/task"});
#else
        return std::nullopt;
#endif
    }

    struct engine_that_answers_at_once {
        static auto done([[maybe_unused]] std::uint64_t ticket) -> bool { return false; }
        static auto wait([[maybe_unused]] std::uint64_t ticket) -> outcome { return {}; }
        static auto wait([[maybe_unused]] std::uint64_t ticket, ml::wait_handler then) -> void {
            std::jthread{std::move(then), outcome{}}.join();
        }
    };

    template <typename EngineType>
    auto tell_once_over(std::shared_ptr<EngineType> engine, std::uint64_t ticket, listener& heard)
        -> ml::tests::background {
        auto ended = co_await backend::awaited(std::move(engine), ticket);
        heard.add({.ticket = ticket, .ended = std::move(ended)});
    }

    class ml_waiting : public ml::tests::checks {
      private:
        listener m_heard{};
        std::shared_ptr<ml::tests::host> m_host;
        std::shared_ptr<shared_engine> m_engine;

      protected:
        auto SetUp() -> void override { make_engine(); }
        auto TearDown() -> void override { m_host->finish_until(std::numeric_limits<std::uint64_t>::max()); }

        auto make_engine() -> void {
            m_host = std::make_shared<ml::tests::host>();
            m_engine =
                std::make_shared<shared_engine>(host_device{m_host, limits}, ml::tests::engine_options{});
        }

        [[nodiscard]] auto heard() -> listener& { return m_heard; }
        [[nodiscard]] auto host() const -> ml::tests::host& { return *m_host; }
        [[nodiscard]] auto engine() const -> shared_engine& { return *m_engine; }
        [[nodiscard]] auto copy() const -> std::shared_ptr<shared_engine> { return m_engine; }
        [[nodiscard]] auto last_copy() -> std::shared_ptr<shared_engine> { return std::move(m_engine); }

        [[nodiscard]] auto hand_over() const -> std::uint64_t {
            const auto sum = floats({2}, {1, 2}) + 1.0F;
            const auto ticket = engine().evaluate({&sum, 1}, {});
            EXPECT_TRUE(ticket) << ticket.error();
            return ticket.value_or(0);
        }

        [[nodiscard]] auto telling(std::uint64_t ticket) -> ml::wait_handler {
            return [this, ticket](outcome ended) -> void {
                m_heard.add({.ticket = ticket, .ended = std::move(ended)});
            };
        }
    };

    TEST_F(ml_waiting, handlers_are_called_one_after_the_other_in_the_order_asked) {
        const auto over = hand_over();
        ASSERT_TRUE(engine().wait(over));
        {
            auto asking = std::vector<std::jthread>{};
            for (auto i = 0; i < 4; i++) {
                asking.emplace_back([&] -> void { engine().wait(over, telling(over)); });
            }
        }
        ASSERT_TRUE(heard().hears(4));

        host().finish_until(over);
        const auto runs = hand_over();
        const auto fails = hand_over();
        host().fails = fails;
        engine().wait(fails, [&](outcome ended) -> void {
            engine().wait(runs, telling(runs));
            telling(fails)(std::move(ended));
        });
        engine().wait(runs, telling(runs));
        engine().wait(over, telling(over));
        EXPECT_EQ(heard().calls().size(), 4U);

        host().finish_until(fails);
        ASSERT_TRUE(heard().hears(4));
        EXPECT_TRUE(std::ranges::equal(heard().calls() | std::views::drop(4),
                                       std::vector{fails, runs, over, runs}, {}, &call::ticket));
        for (const auto& [thread, ticket, ended, values] : heard().calls()) {
            EXPECT_NE(thread, std::this_thread::get_id());
            EXPECT_EQ(thread, heard().calls().front().thread);
            EXPECT_EQ(ended.has_value(), ticket != fails);
        }
        EXPECT_TRUE(has_error(heard().calls()[4].ended, std::make_error_code(std::errc::io_error)));
    }

    TEST_F(ml_waiting, a_handler_gets_a_value_as_its_own_step_left_it) {
        const auto read = [&](const ml::array& array) -> void {
            engine().read(array, [&](const std::expected<ml::tensor, rei::error>& value) -> void {
                heard().add({
                    .ended = value.transform([](const ml::tensor&) -> void {}),
                    .values =
                        value ? std::ranges::to<std::vector>(*value->values<float>()) : std::vector<float>{},
                });
            });
        };

        constexpr auto written_over_in_place = std::uint64_t{64 * 1024};
        host().finish_until(0);
        const auto given = floats({2, 2}, {1, 2, 3, 4});
        read(given);
        read(ml::matmul(given, floats({3, 1}, {1, 2, 3})));
        ASSERT_TRUE(heard().hears(2));
        EXPECT_EQ(heard().calls()[0].values, (std::vector<float>{1, 2, 3, 4}));
        EXPECT_TRUE(has_error(heard().calls()[1].ended, ml::error_code::shape_mismatch));

        const auto sum = given + 1.0F;
        const auto turned = ml::transpose(sum, {1, 0});
        const auto evaluated = engine().evaluate(std::array{sum, turned}, {});
        ASSERT_TRUE(evaluated) << evaluated.error();
        engine().wait(*evaluated, telling(*evaluated));
        read(turned);
        const auto handed_over = hand_over();
        EXPECT_EQ(heard().calls().size(), 2U);

        host().finish_until(handed_over - 1);
        ASSERT_TRUE(heard().hears(2));
        EXPECT_EQ(heard().calls().back().values, (std::vector<float>{2, 4, 3, 5}));
        EXPECT_LT(host().finished, handed_over);

        make_engine();
        host().finish_until(0);
        auto ones = std::optional{ml::full({written_over_in_place}, 0.5F) + 0.5F};
        const auto made = engine().evaluate({&*ones, 1}, {});
        ASSERT_TRUE(made) << made.error();
        auto is_made = std::binary_semaphore{0};
        auto may_be_read = std::binary_semaphore{0};
        engine().wait(*made, [&](const outcome&) -> void {
            is_made.release();
            may_be_read.acquire();
        });
        read(*ones);
        const auto twos = *ones + 1.0F;
        ones.reset();
        const auto written = engine().evaluate({&twos, 1}, {});
        ASSERT_TRUE(written) << written.error();
        host().finish_until(*written);
        is_made.acquire();
        EXPECT_TRUE(engine().wait(*written));
        may_be_read.release();
        ASSERT_TRUE(heard().hears(1));
        EXPECT_EQ(heard().calls().back().values, std::vector<float>(written_over_in_place, 1.0F));
    }

    TEST_F(ml_waiting, whoever_lets_go_of_an_engine_waits_for_its_handlers) {
        constexpr auto gone = std::uint64_t{0};
        constexpr auto first = std::uint64_t{1};
        const auto let_go = [&](std::shared_ptr<shared_engine> last) -> void {
            last.reset();
            telling(gone)({});
        };

        host().finish_until(0);
        engine().read(floats({2}, {1, 2}) + 1.0F,
                      [&](const std::expected<ml::tensor, rei::error>& value) -> void {
                          telling(first)(value.transform([](const ml::tensor&) -> void {}));
                      });
        auto later = std::jthread{[&] -> void {
            std::this_thread::sleep_for(50ms);
            host().finish_until(first);
        }};
        let_go(last_copy());
        later.join();
        ASSERT_TRUE(heard().hears(2));

        for (const auto in_its_body : {true, false}) {
            make_engine();
            host().finish_until(0);
            ASSERT_EQ(hand_over(), first);
            auto& ends_in_a_handler = engine();
            ends_in_a_handler.wait(first,
                                   [&, held = last_copy(), in_its_body](const outcome&) mutable -> void {
                                       if (in_its_body) {
                                           let_go(std::move(held));
                                       }
                                   });
            ends_in_a_handler.wait(first, telling(first));
            host().finish_until(first);
            ASSERT_TRUE(heard().hears(in_its_body ? 2 : 1));
        }

        auto both = std::latch{2};
        const auto let_go_in = [&](shared_engine& engine, std::shared_ptr<shared_engine> other) -> void {
            engine.wait(first, [&, held = std::move(other)](const outcome&) mutable -> void {
                both.arrive_and_wait();
                let_go(std::move(held));
            });
        };
        make_engine();
        ASSERT_EQ(hand_over(), first);
        auto one = last_copy();
        make_engine();
        host().finish_until(0);
        ASSERT_EQ(hand_over(), first);
        auto other = last_copy();
        auto& held_by_other = *one;
        auto& held_by_one = *other;
        let_go_in(held_by_other, std::move(other));
        let_go_in(held_by_one, std::move(one));
        held_by_other.wait(first, telling(first));
        held_by_one.wait(first, telling(first));
        host().finish_until(first);
        ASSERT_TRUE(heard().hears(4));

        EXPECT_TRUE(std::ranges::equal(heard().calls(),
                                       std::vector{first, gone, first, gone, first, first, gone, first, gone},
                                       {}, &call::ticket));
        EXPECT_TRUE(std::ranges::all_of(heard().calls(),
                                        [](const call& each) -> bool { return each.ended.has_value(); }));
    }

    TEST_F(ml_waiting, a_coroutine_goes_on_at_once_or_where_handlers_are_called) {
        last_copy().reset();
        std::this_thread::sleep_for(until_a_thread_is_gone);
        const auto threads = threads_of_this_process();
        make_engine();
        const auto over = hand_over();
        const auto failed = hand_over();
        host().fails = failed;
        EXPECT_FALSE(engine().wait(failed));
        tell_once_over(copy(), over, heard());
        tell_once_over(copy(), failed, heard());
        EXPECT_LE(threads_of_this_process(), threads);
        tell_once_over(std::make_shared<engine_that_answers_at_once>(), over, heard());
        ASSERT_TRUE(heard().hears(3));

        make_engine();
        host().finish_until(0);
        const auto runs = hand_over();
        const auto fails = hand_over();
        host().fails = fails;
        tell_once_over(copy(), runs, heard());
        tell_once_over(copy(), fails, heard());
        engine().wait(fails, telling(fails));
        EXPECT_EQ(heard().calls().size(), 3U);

        host().finish_until(fails);
        ASSERT_TRUE(heard().hears(3));
        const auto handlers = heard().calls().back().thread;
        const auto here = std::this_thread::get_id();
        EXPECT_NE(handlers, here);
        EXPECT_TRUE(std::ranges::equal(
            heard().calls(), std::vector{here, here, here, handlers, handlers, handlers}, {}, &call::thread));
        EXPECT_TRUE(std::ranges::equal(heard().calls(), std::vector{true, false, true, true, false, false},
                                       {}, [](const call& each) -> bool { return each.ended.has_value(); }));
        EXPECT_TRUE(has_error(heard().calls()[1].ended, std::make_error_code(std::errc::io_error)));
        EXPECT_TRUE(has_error(heard().calls()[4].ended, std::make_error_code(std::errc::io_error)));
    }

    TEST_F(ml_waiting, a_coroutine_that_is_destroyed_while_it_waits_is_forgotten) {
        host().finish_until(0);
        const auto ticket = hand_over();
        auto waits = std::optional<ml::tests::background>{};
        engine().wait(ticket, [&](const outcome&) -> void { waits->destroy(); });
        waits = tell_once_over(copy(), ticket, heard());
        tell_once_over(copy(), ticket, heard()).destroy();
        engine().wait(ticket, telling(ticket));

        host().finish_until(ticket);
        ASSERT_TRUE(heard().hears(1));
        EXPECT_EQ(heard().calls().size(), 1U);
    }
} // namespace
