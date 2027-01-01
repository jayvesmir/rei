#include <atomic>
#include <csignal>
#include <cstdint>
#include <latch>
#include <optional>
#include <stop_token>
#include <system_error>
#include <thread>
#include <utility>

#include "gtest/gtest.h"

#include "rei/core/stop_signals.hpp"

namespace rei::core::tests {
    TEST(stop_signals, one_at_a_time_handles_the_signals) {
        auto first = core::stop_signals::make();
        ASSERT_TRUE(first) << first.error().detail();
        EXPECT_TRUE(first->token().stop_possible());

        const auto second = core::stop_signals::make();
        ASSERT_FALSE(second);
        EXPECT_EQ(second.error().code(), std::errc::device_or_resource_busy);

        std::optional moved{std::move(*first)};
        EXPECT_FALSE(core::stop_signals::make());
        moved.reset();
        EXPECT_TRUE(core::stop_signals::make());
    }

#if !defined(_WIN32)
    TEST(stop_signals, a_signal_requests_the_stop_on_another_thread_and_earlier_handlers_come_back) {
        static std::atomic<std::int32_t> handled_before{};

        for (const auto signal : {SIGINT, SIGTERM}) {
            handled_before = 0;
            struct sigaction before{};
            struct sigaction original{};
            before.sa_handler = [](int) -> void { handled_before++; };
            ASSERT_EQ(::sigaction(signal, &before, &original), 0);

            {
                const auto signals = core::stop_signals::make();
                ASSERT_TRUE(signals) << signals.error().detail();
                EXPECT_FALSE(signals->token().stop_requested());

                std::latch stopped{1};
                std::thread::id stopping_thread;
                const std::stop_callback callback{signals->token(), [&] -> void {
                                                      stopping_thread = std::this_thread::get_id();
                                                      stopped.count_down();
                                                  }};

                ASSERT_EQ(std::raise(signal), 0);
                stopped.wait();
                EXPECT_NE(stopping_thread, std::this_thread::get_id());

                ASSERT_EQ(std::raise(signal), 0);
                EXPECT_EQ(handled_before, 0);
            }

            ASSERT_EQ(std::raise(signal), 0);
            EXPECT_EQ(handled_before, 1);
            ASSERT_EQ(::sigaction(signal, &original, nullptr), 0);
        }
    }
#endif
} // namespace rei::core::tests
