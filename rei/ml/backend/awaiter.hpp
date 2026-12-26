#pragma once

#include <coroutine>
#include <expected>
#include <functional>
#include <memory>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend {
    class awaiter {
      private:
        struct answer;

        std::shared_ptr<awaiter::answer> m_answer;
        std::function<auto(ml::wait_handler then)->void> m_ask{};

      public:
        explicit awaiter(std::expected<void, rei::error> ended);
        explicit awaiter(std::function<auto(ml::wait_handler then)->void> ask);
        awaiter(const awaiter&) = delete;
        auto operator=(const awaiter&) -> awaiter& = delete;
        ~awaiter();

        [[nodiscard]] auto await_ready() const noexcept -> bool;
        auto await_suspend(std::coroutine_handle<> coroutine) -> bool;
        [[nodiscard]] auto await_resume() -> std::expected<void, rei::error>;
    };

    template <typename EngineType, typename TicketType>
    auto awaited(std::shared_ptr<EngineType> engine, TicketType ticket) -> backend::awaiter {
        if (engine->done(ticket)) {
            return backend::awaiter{engine->wait(ticket)};
        }

        return backend::awaiter{
            [engine = std::move(engine), ticket](ml::wait_handler then) -> void {
                engine->wait(ticket, std::move(then));
            },
        };
    }
} // namespace rei::ml::backend
