#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace rei::ml::backend::cpu {
    [[nodiscard]] auto fast_cores() -> std::size_t;

    class thread_pool {
      private:
        friend class spinning;

        using work = std::function<auto(std::uint64_t part)->void>;

        static constexpr auto m_cache_line = 128uz;

        alignas(m_cache_line) std::atomic<std::uint64_t> m_tickets{};
        alignas(m_cache_line) std::atomic<std::uint64_t> m_done{};
        alignas(m_cache_line) std::uint64_t m_parts{};
        thread_pool::work m_work{};
        std::atomic<std::uint32_t> m_guards{};
        std::atomic<bool> m_ends{false};
        std::atomic_flag m_is_taken{};
        std::vector<std::thread> m_helpers{};

        auto _help() -> void;
        auto _take_parts() -> void;
        auto _wake() -> void;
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

    template <typename WorkType>
    auto in_parts(cpu::thread_pool& pool, std::uint64_t count, std::uint64_t of_a_part, const WorkType& work)
        -> void {
        pool.run((count + of_a_part - 1) / of_a_part, [&](std::uint64_t part) -> void {
            const auto begin = part * of_a_part;
            work(begin, std::min(of_a_part, count - begin));
        });
    }
} // namespace rei::ml::backend::cpu
