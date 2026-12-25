#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <thread>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include "hwy/cache_control.h"
#include "hwy/x86_cpuid.h"

#include "rei/ml/backend/cpu/threads.hpp"

namespace rei::ml::backend::cpu {
    namespace {
        constexpr auto one_turn = std::uint64_t{1} << 32U;
        constexpr auto parts_left = one_turn - 1;
        constexpr auto looks_before_a_helper_yields = 4096U;
        constexpr auto wait_before_the_caller_yields = std::chrono::microseconds{200};
        constexpr auto times_a_loss_is_earned_back = 32;

        auto threads_of_a_core() -> std::size_t {
#if HWY_ARCH_X86
            constexpr auto of_the_cores = 0xBU;
            auto found = std::array<std::uint32_t, 4>{};
            if (hwy::x86::MaxLevel() >= of_the_cores) {
                hwy::x86::Cpuid(of_the_cores, 0, found.data());
            }

            return std::max(found[1] & 0xFFFFU, 1U);
#else
            return 1;
#endif
        }
    } // namespace

    auto fast_cores() -> std::size_t {
        const auto threads = std::size_t{std::max(std::thread::hardware_concurrency(), 1U)};
#if defined(__APPLE__)
        auto count = std::int32_t{};
        auto size = sizeof(count);
        if (sysctlbyname("hw.perflevel0.physicalcpu", &count, &size, nullptr, 0) == 0 && count > 0) {
            return std::min(threads, static_cast<std::size_t>(count));
        }
#endif

        return std::max(threads / threads_of_a_core(), 1uz);
    }

    thread_pool::thread_pool(std::size_t threads) {
        for (auto i = 1uz; i < threads; i++) {
            m_helpers.emplace_back([this] -> void { _help(); });
        }
    }

    thread_pool::~thread_pool() {
        m_ends.store(true, std::memory_order_relaxed);
        m_tickets.fetch_add(one_turn, std::memory_order_release);
        m_tickets.notify_all();
        for (auto& helper : m_helpers) {
            helper.join();
        }
    }

    auto thread_pool::_take_parts() -> std::uint64_t {
        auto taken = std::uint64_t{};
        auto tickets = m_tickets.load(std::memory_order_acquire);
        while ((tickets & parts_left) != 0) {
            if (m_tickets.compare_exchange_weak(tickets, tickets - 1, std::memory_order_acquire)) {
                m_work(m_parts - (tickets & parts_left));
                m_done.fetch_add(1, std::memory_order_release);
                taken++;
                tickets = m_tickets.load(std::memory_order_acquire);
            }
        }

        return taken;
    }

    auto thread_pool::_help() -> void {
        for (auto look = 1U;; look++) {
            _take_parts();

            const auto tickets = m_tickets.load(std::memory_order_acquire);
            if (m_ends.load(std::memory_order_relaxed)) {
                return;
            }
            if (!m_stays_awake.load(std::memory_order_relaxed)) {
                if ((tickets & parts_left) == 0) {
                    m_tickets.wait(tickets, std::memory_order_acquire);
                }
            } else if (look % looks_before_a_helper_yields == 0) {
                std::this_thread::yield();
            } else {
                hwy::Pause();
            }
        }
    }

    auto thread_pool::_share(std::uint64_t parts, const thread_pool::work& work) -> void {
        const auto begun = clock::now();
        m_work = work;
        m_parts = parts;
        m_done.store(0, std::memory_order_relaxed);
        const auto are_awake =
            m_stays_awake.exchange(m_guards.load(std::memory_order_relaxed) > 0, std::memory_order_relaxed);
        m_tickets.fetch_add(one_turn + parts, std::memory_order_release);
        if (!are_awake) {
            m_tickets.notify_all();
        }

        const auto taken = std::max(_take_parts(), std::uint64_t{1});
        const auto worked = clock::now() - begun;
        auto passed = worked;
        while (m_done.load(std::memory_order_acquire) != parts) {
            if (passed - worked < wait_before_the_caller_yields) {
                hwy::Pause();
            } else {
                std::this_thread::yield();
            }
            passed = clock::now() - begun;
        }

        const auto alone = worked / static_cast<std::int64_t>(taken) * static_cast<std::int64_t>(parts);
        m_credit = std::min<clock::duration>(m_credit + alone - passed, m_most_credit);
        if (m_credit < clock::duration::zero()) {
            m_alone_for = (m_most_credit - m_credit) * times_a_loss_is_earned_back;
            m_credit = m_most_credit;
            m_stays_awake.store(false, std::memory_order_relaxed);
        }
    }

    auto thread_pool::_run(std::uint64_t parts, const thread_pool::work& work) -> void {
        const auto run_alone = [&] -> void {
            for (auto part = std::uint64_t{}; part < parts; part++) {
                work(part);
            }
        };
        if (parts < 2 || parts > parts_left || m_helpers.empty() ||
            m_is_taken.test_and_set(std::memory_order_acquire)) {
            run_alone();
            return;
        }

        if (m_alone_for > clock::duration::zero()) {
            const auto begun = clock::now();
            run_alone();
            m_alone_for -= clock::now() - begun;
        } else {
            _share(parts, work);
        }
        m_is_taken.clear(std::memory_order_release);
    }

    spinning::spinning(cpu::thread_pool& pool) : m_pool(pool) {
        m_pool.m_guards.fetch_add(1, std::memory_order_relaxed);
    }

    spinning::~spinning() {
        if (m_pool.m_guards.fetch_sub(1, std::memory_order_relaxed) == 1) {
            m_pool.m_stays_awake.store(false, std::memory_order_relaxed);
        }
    }
} // namespace rei::ml::backend::cpu
