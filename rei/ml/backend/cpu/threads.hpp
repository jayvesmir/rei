#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "hwy/contrib/thread_pool/thread_pool.h"

namespace rei::ml::backend::cpu {
    [[nodiscard]] auto fast_cores() -> std::size_t;

    class spinning {
      private:
        hwy::ThreadPool& m_pool;

      public:
        explicit spinning(hwy::ThreadPool& pool) : m_pool(pool) {
            m_pool.SetWaitMode(hwy::PoolWaitMode::kSpin);
        }
        spinning(const spinning&) = delete;
        auto operator=(const spinning&) -> spinning& = delete;
        ~spinning() { m_pool.SetWaitMode(hwy::PoolWaitMode::kBlock); }
    };

    template <typename WorkType>
    auto in_parts(hwy::ThreadPool& pool, std::uint64_t count, std::uint64_t of_a_part, const WorkType& work)
        -> void {
        pool.Run(0, (count + of_a_part - 1) / of_a_part,
                 [&](std::uint64_t part, [[maybe_unused]] std::size_t worker) -> void {
                     const auto begin = part * of_a_part;
                     work(begin, std::min(of_a_part, count - begin));
                 });
    }
} // namespace rei::ml::backend::cpu
