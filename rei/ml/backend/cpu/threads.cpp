#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <system_error>
#include <thread>

#if defined(__APPLE__)
#include <csignal>
#include <sys/sysctl.h>
#endif

#include "hwy/cache_control.h"
#include "hwy/x86_cpuid.h"

#include "rei/ml/backend/cpu/threads.hpp"

namespace rei::ml::backend::cpu {
    namespace {
        constexpr auto one_turn = std::uint64_t{1} << 32U;
        constexpr auto parts_left = one_turn - 1;
        constexpr auto longest_wait_awake = std::chrono::milliseconds{1};
        constexpr auto wait_before_the_caller_yields = std::chrono::microseconds{200};
        constexpr auto largest_loss_at_once = std::chrono::milliseconds{10};
        constexpr auto times_a_loss_is_earned_back = 32;

        auto pause_until_changed([[maybe_unused]] std::atomic<std::uint64_t>& word,
                                 [[maybe_unused]] std::uint64_t seen) -> void {
#if defined(__APPLE__) && defined(__aarch64__) && defined(__clang__)
            if (__builtin_arm_ldaex(reinterpret_cast<std::uint64_t*>(&word)) == seen) {
                __builtin_arm_wfe();
            }
#else
            hwy::Pause();
#endif
        }

#if defined(__APPLE__) && defined(__aarch64__)
        thread_local auto are_blocked = false;

        auto signals_from_outside() -> sigset_t {
            auto signals = sigset_t{};
            sigfillset(&signals);
            for (const auto own : {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP, SIGABRT, SIGSYS, SIGEMT}) {
                sigdelset(&signals, own);
            }

            return signals;
        }
#endif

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
        const auto guard = cpu::blocking_signals{};
#if defined(__cpp_exceptions)
        try {
#endif
            while (m_helpers.size() + 1 < threads) {
                m_helpers.emplace_back([this] -> void { _help(); });
            }
#if defined(__cpp_exceptions)
        } catch (const std::system_error&) {
            return;
        }
#endif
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
        const auto guard = cpu::blocking_signals{};
        while (true) {
            _take_parts();

            const auto tickets = m_tickets.load(std::memory_order_acquire);
            if (m_ends.load(std::memory_order_relaxed)) {
                return;
            }
            if ((tickets & parts_left) == 0) {
                _wait_for_tickets_after(tickets);
            }
        }
    }

    auto thread_pool::_wait_for_tickets_after(std::uint64_t tickets) -> void {
        const auto until = clock::now() + longest_wait_awake;
        while (m_tickets.load(std::memory_order_relaxed) == tickets &&
               m_guards.load(std::memory_order_relaxed) > 0 && clock::now() < until) {
            pause_until_changed(m_tickets, tickets);
        }
        m_tickets.wait(tickets, std::memory_order_acquire);
    }

    auto thread_pool::_share(std::uint64_t parts, const thread_pool::work& work) -> void {
        const auto begun = clock::now();
        m_work = work;
        m_parts = parts;
        m_done.store(0, std::memory_order_relaxed);
        const auto shared = parts - 1;
        m_tickets.fetch_add(one_turn + shared, std::memory_order_release);
        m_tickets.notify_all();

        work(0);
        const auto taken = _take_parts() + 1;
        const auto worked = clock::now() - begun;
        auto passed = worked;
        for (auto done = m_done.load(std::memory_order_acquire); done != shared;
             done = m_done.load(std::memory_order_acquire)) {
            if (passed - worked < wait_before_the_caller_yields) {
                pause_until_changed(m_done, done);
            } else {
                std::this_thread::yield();
            }
            passed = clock::now() - begun;
        }

        const auto alone = worked / static_cast<std::int64_t>(taken) * static_cast<std::int64_t>(parts);
        const auto lost = std::min<clock::duration>(passed - alone, largest_loss_at_once);
        m_credit = std::min<clock::duration>(m_credit - lost, m_most_credit);
        if (m_credit < clock::duration::zero()) {
            m_alone_for = (m_most_credit - m_credit) * times_a_loss_is_earned_back;
            m_credit = m_most_credit;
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
        m_pool.m_guards.fetch_sub(1, std::memory_order_relaxed);
    }

#if defined(__APPLE__) && defined(__aarch64__)
    blocking_signals::blocking_signals() {
        if (!are_blocked) {
            static const auto signals = signals_from_outside();
            pthread_sigmask(SIG_BLOCK, &signals, &m_before.emplace());
            are_blocked = true;
        }
    }

    blocking_signals::~blocking_signals() {
        if (m_before) {
            are_blocked = false;
            pthread_sigmask(SIG_SETMASK, &*m_before, nullptr);
        }
    }
#else
    blocking_signals::blocking_signals() = default;
    blocking_signals::~blocking_signals() = default;
#endif
} // namespace rei::ml::backend::cpu
