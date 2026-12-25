#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/backend/cpu/threads.hpp"

namespace cpu = rei::ml::backend::cpu;

namespace {
    class tally {
      private:
        std::vector<std::atomic<std::uint32_t>> m_runs;

      public:
        explicit tally(std::size_t parts) : m_runs(parts) {}

        auto count(std::uint64_t part) -> void { m_runs[part].fetch_add(1, std::memory_order_relaxed); }

        [[nodiscard]] auto each_ran(std::uint32_t times) const -> bool {
            return std::ranges::all_of(m_runs, [=](const std::atomic<std::uint32_t>& runs) -> bool {
                return runs.load(std::memory_order_relaxed) == times;
            });
        }
    };

    TEST(ml_cpu_threads, every_part_runs_once_however_a_pool_is_shared_and_ended) {
        constexpr auto parts = 97uz;

        for (const auto threads : {1uz, 2uz, 7uz}) {
            auto pool = cpu::thread_pool{threads};
            EXPECT_EQ(pool.threads(), threads);
            for (const auto spins : {false, true}) {
                SCOPED_TRACE(testing::Message()
                             << threads << " threads, " << (spins ? "spinning" : "asleep"));
                auto guard = std::optional<cpu::spinning>{};
                if (spins) {
                    guard.emplace(pool);
                }

                auto alone = tally{parts};
                for (auto turn = 0; turn < 200; turn++) {
                    pool.run(parts, [&](std::uint64_t part) -> void { alone.count(part); });
                }
                EXPECT_TRUE(alone.each_ran(200));

                auto nested = tally{parts};
                pool.run(5, [&](std::uint64_t /*part*/) -> void {
                    pool.run(parts, [&](std::uint64_t part) -> void { nested.count(part); });
                });
                EXPECT_TRUE(nested.each_ran(5));

                auto shared = tally{parts};
                auto callers = std::vector<std::thread>{};
                for (auto caller = 0; caller < 4; caller++) {
                    callers.emplace_back([&] -> void {
                        for (auto turn = 0; turn < 50; turn++) {
                            pool.run(parts, [&](std::uint64_t part) -> void { shared.count(part); });
                        }
                    });
                }
                std::ranges::for_each(callers, &std::thread::join);
                EXPECT_TRUE(shared.each_ran(200));
            }
        }

        for (auto turn = 0; turn < 300; turn++) {
            auto counted = tally{parts};
            {
                auto pool = cpu::thread_pool{4};
                auto guard = std::optional<cpu::spinning>{};
                if (turn % 2 == 1) {
                    guard.emplace(pool);
                }
                for (auto run = 0; run < turn % 3; run++) {
                    pool.run(parts, [&](std::uint64_t part) -> void { counted.count(part); });
                }
            }
            ASSERT_TRUE(counted.each_ran(turn % 3)) << turn;
        }

        EXPECT_GE(cpu::fast_cores(), 1U);
        EXPECT_LE(cpu::fast_cores(), std::thread::hardware_concurrency());
    }
} // namespace
