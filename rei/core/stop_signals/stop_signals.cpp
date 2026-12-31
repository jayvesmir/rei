#include <array>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <stop_token>
#include <system_error>
#include <thread>
#include <utility>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include "rei/core/error.hpp"
#include "rei/core/stop_signals.hpp"

namespace rei::core {
    namespace {
        std::atomic<bool> taken{false};
    } // namespace

#if defined(_WIN32)
    namespace {
        struct console_events {
            std::mutex mutex;
            std::stop_source source{std::nostopstate};
            bool handled{};
        };

        auto shared_events() -> console_events& {
            static console_events events;
            return events;
        }

        auto WINAPI on_console_event(DWORD event) -> BOOL {
            auto source = [] -> std::stop_source {
                auto& events = shared_events();
                const std::scoped_lock lock{events.mutex};
                return events.source;
            }();
            if (!source.stop_possible()) {
                return FALSE;
            }

            source.request_stop();

            const auto process_ends_on_return = event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT;
            if (process_ends_on_return) {
                Sleep(INFINITE);
            }

            return TRUE;
        }
    } // namespace

    struct stop_signals::state {
        std::stop_source source;

        state() = default;
        state(const state&) = delete;
        auto operator=(const state&) -> state& = delete;

        ~state() {
            auto& events = shared_events();
            const std::scoped_lock lock{events.mutex};
            events.source = std::stop_source{std::nostopstate};
            taken = false;
        }

        [[nodiscard]] auto start() -> std::expected<void, rei::error> {
            auto& events = shared_events();
            const std::scoped_lock lock{events.mutex};
            if (!events.handled && SetConsoleCtrlHandler(on_console_event, TRUE) == 0) {
                return std::unexpected(
                    rei::error{{static_cast<std::int32_t>(GetLastError()), std::system_category()},
                               "failed to handle console events"});
            }

            events.handled = true;
            events.source = source;

            return {};
        }
    };
#else
    namespace {
        enum class note : std::uint8_t {
            signal,
            end,
        };

        constexpr std::array handled_signals{SIGINT, SIGTERM};

        std::atomic<int> notes_in{-1};
        std::atomic<int> notes_out{-1};
        static_assert(std::atomic<int>::is_always_lock_free);

        auto on_signal(int /*signal*/) -> void {
            const auto interrupted_errno = errno;
            const auto sent = note::signal;
            [[maybe_unused]] const auto written = ::write(notes_in, &sent, sizeof(sent));
            errno = interrupted_errno;
        }

        auto open_notes() -> std::expected<void, rei::error> {
            if (notes_in != -1) {
                return {};
            }

            std::array<int, 2> ends{};
            if (::pipe(ends.data()) == -1) {
                return std::unexpected(
                    rei::error{{errno, std::generic_category()}, "failed to open a pipe for signals"});
            }

            if (::fcntl(ends[0], F_SETFD, FD_CLOEXEC) == -1 || ::fcntl(ends[1], F_SETFD, FD_CLOEXEC) == -1 ||
                ::fcntl(ends[1], F_SETFL, O_NONBLOCK) == -1) {
                const std::error_code code{errno, std::generic_category()};
                ::close(ends[0]);
                ::close(ends[1]);

                return std::unexpected(rei::error{code, "failed to configure the pipe for signals"});
            }

            notes_out = ends[0];
            notes_in = ends[1];

            return {};
        }
    } // namespace

    struct stop_signals::state {
        std::stop_source source;
        std::array<struct sigaction, handled_signals.size()> previous{};
        std::thread watcher;

        state() = default;
        state(const state&) = delete;
        auto operator=(const state&) -> state& = delete;

        ~state() {
            if (watcher.joinable()) {
                for (auto i = 0uz; i < handled_signals.size(); i++) {
                    ::sigaction(handled_signals[i], &previous[i], nullptr);
                }

                const auto sent = note::end;
                while (::write(notes_in, &sent, sizeof(sent)) == -1) {
                    std::this_thread::yield();
                }
                watcher.join();
            }

            taken = false;
        }

        auto watch() -> void {
            while (true) {
                auto received = note::end;
                if (::read(notes_out, &received, sizeof(received)) == -1 && errno == EINTR) {
                    continue;
                }
                if (received == note::end) {
                    return;
                }

                source.request_stop();
            }
        }

        [[nodiscard]] auto start() -> std::expected<void, rei::error> {
            if (auto opened = open_notes(); !opened) {
                return opened;
            }

#if defined(__cpp_exceptions)
            try {
#endif
                watcher = std::thread{[this] -> void { watch(); }};
#if defined(__cpp_exceptions)
            } catch (const std::system_error& error) {
                return std::unexpected(rei::error{error.code(), "failed to start the thread for signals"});
            }
#endif

            struct sigaction action{};
            action.sa_handler = on_signal;
            action.sa_flags = SA_RESTART;
            sigemptyset(&action.sa_mask);
            for (auto i = 0uz; i < handled_signals.size(); i++) {
                ::sigaction(handled_signals[i], &action, &previous[i]);
            }

            return {};
        }
    };
#endif

    stop_signals::stop_signals(std::unique_ptr<stop_signals::state> state) noexcept
        : m_state(std::move(state)) {}

    stop_signals::stop_signals(stop_signals&& other) noexcept = default;

    auto stop_signals::operator=(stop_signals&& other) noexcept -> stop_signals& = default;

    stop_signals::~stop_signals() = default;

    auto stop_signals::make() -> std::expected<core::stop_signals, rei::error> {
        if (taken.exchange(true)) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::device_or_resource_busy),
                                              "another stop_signals already handles the signals"});
        }

        auto state = std::make_unique<stop_signals::state>();
        if (auto started = state->start(); !started) {
            return std::unexpected(started.error());
        }

        return core::stop_signals{std::move(state)};
    }

    auto stop_signals::token() const noexcept -> std::stop_token {
        return m_state->source.get_token();
    }
} // namespace rei::core
