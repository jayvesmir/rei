#include "rei/ml/backend/awaiter.hpp"

#include <atomic>
#include <coroutine>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend {
    namespace {
        enum class stage : std::uint8_t { nobody_waits, waited_for, given };
    } // namespace

    struct awaiter::answer {
        std::atomic<stage> reached{stage::nobody_waits};
        std::expected<void, rei::error> result{};
    };

    awaiter::awaiter(std::expected<void, rei::error> ended)
        : m_answer(std::make_shared<awaiter::answer>(stage::given, std::move(ended))) {}

    awaiter::awaiter(std::function<auto(ml::wait_handler then)->void> ask)
        : m_answer(std::make_shared<awaiter::answer>()), m_ask(std::move(ask)) {}

    awaiter::~awaiter() {
        m_answer->reached = stage::nobody_waits;
    }

    auto awaiter::await_ready() const noexcept -> bool {
        return m_answer->reached == stage::given;
    }

    auto awaiter::await_suspend(std::coroutine_handle<> coroutine) -> bool {
        m_ask([answer = m_answer, coroutine](std::expected<void, rei::error> result) -> void {
            answer->result = std::move(result);
            if (answer->reached.exchange(stage::given) == stage::waited_for) {
                coroutine.resume();
            }
        });

        return m_answer->reached.exchange(stage::waited_for) != stage::given;
    }

    auto awaiter::await_resume() -> std::expected<void, rei::error> {
        return std::move(m_answer->result);
    }
} // namespace rei::ml::backend
