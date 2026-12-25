#pragma once

#include <coroutine>
#include <exception>

namespace rei::ml::tests {
    class background {
      private:
        std::coroutine_handle<> m_coroutine;

        explicit background(std::coroutine_handle<> coroutine) noexcept : m_coroutine(coroutine) {}

      public:
        struct promise_type {
            auto get_return_object() -> background {
                return background{std::coroutine_handle<promise_type>::from_promise(*this)};
            }
            auto initial_suspend() noexcept -> std::suspend_never { return {}; }
            auto final_suspend() noexcept -> std::suspend_never { return {}; }
            auto return_void() noexcept -> void {}
            [[noreturn]] auto unhandled_exception() noexcept -> void { std::terminate(); }
        };

        auto destroy() const -> void { m_coroutine.destroy(); }
    };
} // namespace rei::ml::tests
