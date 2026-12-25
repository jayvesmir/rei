#include "rei/ml/backend/engine.hpp"

#include <atomic>
#include <cstdint>

namespace rei::ml::backend {
    namespace {
        constinit auto last_engine = std::atomic<std::uint64_t>{};
    } // namespace

    auto next_engine() noexcept -> std::uint64_t {
        return last_engine.fetch_add(1, std::memory_order_relaxed) + 1;
    }
} // namespace rei::ml::backend
