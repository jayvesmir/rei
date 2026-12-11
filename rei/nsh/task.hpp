#pragma once

#include <chrono>
#include <concepts>
#include <coroutine>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>

#include "rei/core/error.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/error_code.hpp"
#include "rei/nsh/signal.hpp"

namespace rei::nsh {
    class spawned {
      private:
        std::optional<rei_nsh_node> m_node;

      public:
        explicit spawned(rei_nsh_node node) : m_node(node) {}

        spawned(const spawned&) = delete;
        auto operator=(const spawned&) -> spawned& = delete;

        spawned(spawned&& other) noexcept : m_node(std::exchange(other.m_node, std::nullopt)) {}

        auto operator=(spawned&& other) noexcept -> spawned& {
            std::swap(m_node, other.m_node);
            return *this;
        }

        ~spawned() {
            if (m_node) {
                static_cast<void>(detail::call(rei_nsh_spawned_cancel, *m_node));
            }
        }

        [[nodiscard]] auto cancel() -> std::expected<void, rei::error> {
            if (!m_node) {
                return {};
            }

            return detail::call(rei_nsh_spawned_cancel, *m_node).transform([this] -> void {
                m_node.reset();
            });
        }

        auto detach() -> void {
            if (m_node) {
                static_cast<void>(detail::call(rei_nsh_spawned_detach, *std::exchange(m_node, std::nullopt)));
            }
        }
    };

    class task;

    namespace detail {
        template <typename Make> class running;

        inline auto milliseconds_of(std::chrono::milliseconds time, std::string_view what)
            -> std::expected<std::uint64_t, rei::error> {
            if (time < std::chrono::milliseconds::zero()) {
                return std::unexpected(rei::error{std::make_error_code(std::errc::invalid_argument),
                                                  std::string{what} + " is not negative"});
            }

            return static_cast<std::uint64_t>(time.count());
        }

        template <typename... Args>
        auto spawning(detail::operation<rei_nsh_node*, Args...> run, std::type_identity_t<Args>... args)
            -> std::expected<nsh::spawned, rei::error> {
            auto made = rei_nsh_node{};
            return detail::call(run, &made, args...).transform([&] -> nsh::spawned {
                return nsh::spawned{made};
            });
        }

        template <typename Run> auto timer_callback(Run run) -> rei_nsh_fn {
            return detail::closure([run = std::move(run)](void*) mutable -> std::expected<void, rei::error> {
                return detail::attempt(run);
            });
        }
    } // namespace detail

    template <yields<void> Run>
    [[nodiscard]] auto set_timeout(std::chrono::milliseconds delay, Run run)
        -> std::expected<nsh::spawned, rei::error> {
        return detail::milliseconds_of(delay, "a timeout's delay")
            .and_then([&](std::uint64_t count) -> std::expected<nsh::spawned, rei::error> {
                return detail::spawning(rei_nsh_set_timeout, count, detail::timer_callback(std::move(run)));
            });
    }

    template <yields<void> Run>
    [[nodiscard]] auto set_interval(std::chrono::milliseconds period, Run run)
        -> std::expected<nsh::spawned, rei::error> {
        if (period == std::chrono::milliseconds::zero()) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::invalid_argument),
                                              "an interval's period is longer than zero"});
        }

        return detail::milliseconds_of(period, "an interval's period")
            .and_then([&](std::uint64_t count) -> std::expected<nsh::spawned, rei::error> {
                return detail::spawning(rei_nsh_set_interval, count, detail::timer_callback(std::move(run)));
            });
    }

    namespace detail {
        enum class wait_kind : std::int8_t {
            delay,
            frame,
        };

        template <detail::wait_kind kind> class wait;

        template <typename T> class checked;

        template <typename Result, typename Start> class answered;

        template <typename Task> class promise {
          private:
            rei_nsh_task_step* m_step = nullptr;
            std::optional<rei::error> m_failure;

          public:
            auto get_return_object() -> Task {
                return Task{std::coroutine_handle<promise>::from_promise(*this)};
            }

            auto initial_suspend() noexcept -> std::suspend_always { return {}; }

            auto final_suspend() noexcept -> std::suspend_always { return {}; }

            auto return_void() noexcept -> void {}

            auto unhandled_exception() noexcept -> void {
#if defined(__cpp_exceptions)
                auto rethrow = [] -> void { throw; };
                m_failure = detail::attempt(rethrow).error();
#endif
            }

            template <detail::wait_kind kind>
            auto await_transform(detail::wait<kind> waited) noexcept -> detail::wait<kind> {
                return waited;
            }

            template <typename T>
            auto await_transform(std::expected<T, rei::error> result) -> detail::checked<T> {
                return detail::checked<T>{std::move(result)};
            }

            template <typename Result, typename Start>
            auto await_transform(detail::answered<Result, Start> waited) -> detail::answered<Result, Start> {
                return waited;
            }

            auto enter(rei_nsh_task_step* step) noexcept -> void { m_step = step; }

            [[nodiscard]] auto step() const noexcept -> rei_nsh_task_step* { return m_step; }

            auto fail(rei::error failure) -> void {
                if (!m_failure) {
                    m_failure = std::move(failure);
                }
            }

            [[nodiscard]] auto take_failure() -> std::optional<rei::error> {
                return std::exchange(m_failure, std::nullopt);
            }
        };
    } // namespace detail

    class task {
      public:
        using promise_type = detail::promise<nsh::task>;

      private:
        std::coroutine_handle<promise_type> m_handle;

        explicit task(std::coroutine_handle<promise_type> handle) : m_handle(handle) {}

        auto _resume(rei_nsh_task_step& step) -> std::expected<void, rei::error> {
            if (step.abandoned) {
                return std::unexpected(rei::error{nsh::error_code::disposed,
                                                  "the call it awaited was dropped before it answered"});
            }

            auto& promise = m_handle.promise();
            promise.enter(&step);
            m_handle.resume();
            promise.enter(nullptr);

            if (auto failed = promise.take_failure()) {
                return std::unexpected(std::move(*failed));
            }

            step.done = m_handle.done();
            return {};
        }

        friend class detail::promise<nsh::task>;

        template <typename Make> friend class detail::running;

      public:
        task(const task&) = delete;
        auto operator=(const task&) -> task& = delete;

        task(task&& other) noexcept : m_handle(std::exchange(other.m_handle, nullptr)) {}

        auto operator=(task&& other) noexcept -> task& {
            std::swap(m_handle, other.m_handle);
            return *this;
        }

        ~task() {
            if (m_handle) {
                m_handle.destroy();
            }
        }
    };

    namespace detail {
        template <detail::wait_kind kind> class wait {
          private:
            std::chrono::milliseconds m_delay;

          public:
            explicit wait(std::chrono::milliseconds delay) : m_delay(delay) {}

            [[nodiscard]] auto await_ready() const noexcept -> bool { return false; }

            auto await_suspend(std::coroutine_handle<nsh::task::promise_type> handle) const -> void {
                auto& promise = handle.promise();
                auto registered = [&] -> std::expected<void, rei::error> {
                    if constexpr (kind == detail::wait_kind::frame) {
                        return detail::call(rei_nsh_await_frame, promise.step());
                    } else {
                        return detail::milliseconds_of(m_delay, "a timer's delay")
                            .and_then([&](std::uint64_t count) -> std::expected<void, rei::error> {
                                return detail::call(rei_nsh_await_delay, promise.step(), count);
                            });
                    }
                }();

                if (!registered) {
                    promise.fail(std::move(registered.error()));
                }
            }

            auto await_resume() const noexcept -> void {}
        };

        template <typename T> class checked {
          private:
            std::expected<T, rei::error> m_result;

          public:
            explicit checked(std::expected<T, rei::error> result) : m_result(std::move(result)) {}

            [[nodiscard]] auto await_ready() const noexcept -> bool { return m_result.has_value(); }

            auto await_suspend(std::coroutine_handle<nsh::task::promise_type> handle) -> void {
                handle.promise().fail(std::move(m_result.error()));
            }

            auto await_resume() -> T {
                if constexpr (!std::is_void_v<T>) {
                    return std::move(*m_result);
                }
            }
        };

        template <typename Make> class running {
          private:
            Make m_make;
            std::optional<nsh::task> m_task;

          public:
            explicit running(Make make) : m_make(std::move(make)) {}

            auto operator()(void* step) -> std::expected<void, rei::error> {
                if (!m_task) {
                    auto made = detail::attempt(m_make);
                    if (!made) {
                        return std::unexpected(std::move(made.error()));
                    }

                    m_task.emplace(std::move(*made));
                }

                return m_task->_resume(*static_cast<rei_nsh_task_step*>(step));
            }
        };
    } // namespace detail

    [[nodiscard]] inline auto timer(std::chrono::milliseconds delay)
        -> detail::wait<detail::wait_kind::delay> {
        return detail::wait<detail::wait_kind::delay>{delay};
    }

    [[nodiscard]] inline auto next_frame() -> detail::wait<detail::wait_kind::frame> {
        return detail::wait<detail::wait_kind::frame>{std::chrono::milliseconds::zero()};
    }

    namespace detail {
        class pending_call {
          private:
            rei_nsh_node m_call;

          public:
            explicit pending_call(rei_nsh_node call) : m_call(call) {}

            pending_call(const pending_call&) = delete;
            auto operator=(const pending_call&) -> pending_call& = delete;
            pending_call(pending_call&&) = delete;
            auto operator=(pending_call&&) -> pending_call& = delete;

            ~pending_call() { rei_nsh_call_free(m_call); }

            [[nodiscard]] auto node() const -> rei_nsh_node { return m_call; }
        };
    } // namespace detail

    template <typename Result> class answering {
      public:
        using stored = std::conditional_t<std::is_void_v<Result>, std::monostate, Result>;

      private:
        std::shared_ptr<std::optional<stored>> m_answer;
        std::shared_ptr<detail::pending_call> m_call;

        answering(std::shared_ptr<std::optional<stored>> answer, std::shared_ptr<detail::pending_call> call)
            : m_answer(std::move(answer)), m_call(std::move(call)) {}

        auto _answer(stored given) const -> std::expected<void, rei::error> {
            auto delivered = detail::call(rei_nsh_call_answer, m_call->node());
            if (!delivered && delivered.error().code() != nsh::error_code::disposed) {
                return delivered;
            }
            if (m_answer->has_value()) {
                return std::unexpected(rei::error{nsh::error_code::disposed, "it was answered already"});
            }

            m_answer->emplace(std::move(given));
            return {};
        }

        template <typename, typename> friend class detail::answered;

      public:
        [[nodiscard]] auto operator()() const -> std::expected<void, rei::error>
            requires std::is_void_v<Result>
        {
            return _answer(std::monostate{});
        }

        template <std::convertible_to<stored> Given>
            requires(!std::is_void_v<Result>)
        [[nodiscard]] auto operator()(Given&& given) const -> std::expected<void, rei::error> {
            return _answer(stored(std::forward<Given>(given)));
        }
    };

    namespace detail {
        template <typename Result, typename Start> class answered {
          private:
            Start m_start;
            std::shared_ptr<std::optional<typename nsh::answering<Result>::stored>> m_answer;

          public:
            explicit answered(Start start)
                : m_start(std::move(start)),
                  m_answer(std::make_shared<std::optional<typename nsh::answering<Result>::stored>>()) {}

            [[nodiscard]] auto await_ready() const noexcept -> bool { return false; }

            auto await_suspend(std::coroutine_handle<nsh::task::promise_type> handle) -> void {
                auto& promise = handle.promise();
                auto made = rei_nsh_node{};
                auto registered = detail::call(rei_nsh_await_call, promise.step(), &made);
                if (!registered) {
                    promise.fail(std::move(registered.error()));
                    return;
                }

                auto done = nsh::answering<Result>{m_answer, std::make_shared<detail::pending_call>(made)};
                auto started = detail::attempt(m_start, std::move(done));
                if (!started) {
                    promise.fail(std::move(started.error()));
                }
            }

            auto await_resume() -> Result {
                if constexpr (!std::is_void_v<Result>) {
                    return std::move(**m_answer);
                }
            }
        };
    } // namespace detail

    template <typename Result, typename Start>
        requires std::is_nothrow_move_constructible_v<typename nsh::answering<Result>::stored> &&
                 std::invocable<Start&, nsh::answering<Result>> &&
                 (std::is_void_v<std::invoke_result_t<Start&, nsh::answering<Result>>> ||
                  std::convertible_to<std::invoke_result_t<Start&, nsh::answering<Result>>,
                                      std::expected<void, rei::error>>)
    [[nodiscard]] auto answer(Start start) -> detail::answered<Result, Start> {
        return detail::answered<Result, Start>{std::move(start)};
    }

    template <std::invocable Make>
        requires std::same_as<std::invoke_result_t<Make&>, nsh::task>
    [[nodiscard]] auto spawn(Make make) -> std::expected<nsh::spawned, rei::error> {
        return detail::spawning(rei_nsh_spawn, detail::closure(detail::running<Make>{std::move(make)}));
    }
} // namespace rei::nsh
