#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <thread>
#include <vector>

#if defined(__APPLE__) && defined(__aarch64__)
#include <csignal>
#endif

namespace rei::ml::backend::cpu {
    [[nodiscard]] auto fast_cores() -> std::size_t;

    class thread_pool {
      private:
        friend class spinning;

        using work = std::function<auto(std::uint64_t part)->void>;
        using clock = std::chrono::steady_clock;

        static constexpr auto m_cache_line = 128uz;
        static constexpr auto m_most_credit = std::chrono::microseconds{100};

        alignas(m_cache_line) std::atomic<std::uint64_t> m_tickets{};
        std::atomic<std::uint32_t> m_guards{};
        alignas(m_cache_line) std::atomic<std::uint64_t> m_done{};
        alignas(m_cache_line) std::uint64_t m_parts{};
        thread_pool::work m_work{};
        std::atomic<bool> m_ends{false};
        std::atomic_flag m_is_taken{};
        clock::duration m_credit{m_most_credit};
        clock::duration m_alone_for{};
        std::vector<std::thread> m_helpers{};

        auto _help() -> void;
        auto _wait_for_tickets_after(std::uint64_t tickets) -> void;
        auto _take_parts() -> std::uint64_t;
        auto _share(std::uint64_t parts, const thread_pool::work& work) -> void;
        auto _run(std::uint64_t parts, const thread_pool::work& work) -> void;

      public:
        explicit thread_pool(std::size_t threads);
        thread_pool(const thread_pool&) = delete;
        auto operator=(const thread_pool&) -> thread_pool& = delete;
        ~thread_pool();

        template <typename WorkType> auto run(std::uint64_t parts, const WorkType& work) -> void {
            _run(parts, std::cref(work));
        }

        [[nodiscard]] auto threads() const noexcept -> std::size_t { return m_helpers.size() + 1; }
    };

    class spinning {
      private:
        cpu::thread_pool& m_pool;

      public:
        explicit spinning(cpu::thread_pool& pool);
        spinning(const spinning&) = delete;
        auto operator=(const spinning&) -> spinning& = delete;
        ~spinning();
    };

    // A signal handler costs a thread on macOS (27.3) all but the low 128 bits of its streaming vectors.
    class blocking_signals {
      private:
#if defined(__APPLE__) && defined(__aarch64__)
        std::optional<sigset_t> m_before{};
#endif

      public:
        blocking_signals();
        blocking_signals(const blocking_signals&) = delete;
        auto operator=(const blocking_signals&) -> blocking_signals& = delete;
        ~blocking_signals();
    };

    template <typename WorkType>
    auto in_parts(cpu::thread_pool& pool, std::uint64_t count, std::uint64_t of_a_part, const WorkType& work)
        -> void {
        pool.run((count + of_a_part - 1) / of_a_part, [&](std::uint64_t part) -> void {
            const auto begin = part * of_a_part;
            work(begin, std::min(of_a_part, count - begin));
        });
    }
} // namespace rei::ml::backend::cpu
