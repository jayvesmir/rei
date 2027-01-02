#pragma once

#include <atomic>
#include <concepts>
#include <cstdlib>
#include <exception>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/element.hpp"
#include "rei/nsh/error_code.hpp"
#include "rei/nsh/signal.hpp"
#include "rei/nsh/window.hpp"

namespace rei::nsh {
    class root;

    using message_level = rei_nsh_message_level;

    struct message {
        nsh::message_level level;
        std::string_view text;
    };

    class failure_handler {
      private:
        std::function<std::expected<void, rei::error>(const rei::error&)> m_handle;

      public:
        template <nsh::listener_of<rei::error> Handle>
            requires std::copy_constructible<Handle> &&
                     (!std::same_as<std::remove_cvref_t<Handle>, failure_handler>)
        failure_handler(Handle handle)
            : m_handle([handle = std::move(handle)](
                           const rei::error& failure) mutable -> std::expected<void, rei::error> {
                  if constexpr (std::invocable<Handle&, const rei::error&>) {
                      return detail::attempt(handle, failure);
                  } else {
                      return detail::attempt(handle);
                  }
              }) {}

        [[nodiscard]] auto operator()(const rei::error& failure) const -> std::expected<void, rei::error> {
            return m_handle(failure);
        }
    };

    struct app_options {
        std::optional<std::filesystem::path> log_file = std::nullopt;
        std::function<void(const nsh::message&)> on_message = {};
        std::optional<std::string> title = std::nullopt;
        std::optional<std::string> app_id = std::nullopt;
        std::optional<nsh::size> size = std::nullopt;
        std::optional<nsh::failure_handler> on_error = std::nullopt;
        bool quit_on_error = false;
    };

    namespace detail {
        template <> inline auto arrived<nsh::message>(void* event) -> nsh::message {
            const auto& given = *static_cast<rei_nsh_message*>(event);
            return nsh::message{.level = given.level, .text = {given.text.data, given.text.size}};
        }

        struct taken_root {
            rei_nsh_fn closure;
            bool windows;
        };

        [[nodiscard]] inline auto take(nsh::root& given) -> std::expected<detail::taken_root, rei::error>;

        inline auto text_option(const std::optional<std::string>& given) -> rei_nsh_text_option {
            if (!given) {
                return rei_nsh_text_option{.kind = rei_nsh_option_kind::absent, .text = {}};
            }

            return rei_nsh_text_option{
                .kind = rei_nsh_option_kind::given,
                .text = {.data = given->data(), .size = given->size()},
            };
        }

        [[nodiscard]] inline auto options(const nsh::app_options& given, std::string& log_file)
            -> std::expected<rei_nsh_app_options, rei::error> {
            auto crossing = rei_nsh_app_options{
                .log_kind = rei_nsh_log_kind::temporary,
                .log_file = {},
                .on_message = {.kind = rei_nsh_option_kind::absent, .handler = {}},
                .title = detail::text_option(given.title),
                .app_id = detail::text_option(given.app_id),
                .size = {.kind = rei_nsh_option_kind::absent, .size = {}},
                .on_error = {.kind = rei_nsh_option_kind::absent, .handler = {}},
                .windows = false,
            };

            if (given.size) {
                auto checked = detail::window_size(*given.size);
                if (!checked) {
                    return std::unexpected(std::move(checked.error()));
                }

                crossing.size = {.kind = rei_nsh_option_kind::given, .size = *checked};
            }

            if (given.log_file) {
                auto utf8 = given.log_file->u8string();
                log_file.assign(utf8.begin(), utf8.end());

                crossing.log_kind = rei_nsh_log_kind::file;
                crossing.log_file = {.data = log_file.data(), .size = log_file.size()};
            }

            return crossing;
        }
    } // namespace detail

    class root {
      private:
        std::optional<rei_nsh_fn> m_closure;
        bool m_windows = false;

        friend auto detail::take(nsh::root& given) -> std::expected<detail::taken_root, rei::error>;

      public:
        template <yields<nsh::element> Make>
        root(Make make)
            : m_closure(detail::root(std::move(make), std::make_shared<detail::kept_errors>())),
              m_windows(detail::declares_windows<Make>) {}

        root(const root&) = delete;
        auto operator=(const root&) -> root& = delete;

        root(root&& other) noexcept
            : m_closure(std::exchange(other.m_closure, std::nullopt)), m_windows(other.m_windows) {}

        auto operator=(root&& other) noexcept -> root& {
            std::swap(m_closure, other.m_closure);
            std::swap(m_windows, other.m_windows);
            return *this;
        }

        ~root() {
            if (m_closure) {
                m_closure->drop(m_closure->data);
            }
        }
    };

    struct app {
        nsh::root root;
        nsh::app_options options = {};
    };

    inline auto detail::take(nsh::root& given) -> std::expected<detail::taken_root, rei::error> {
        auto taken = std::exchange(given.m_closure, std::nullopt);
        if (!taken) {
            return std::unexpected(rei::error{nsh::error_code::failed, "the root was given away"});
        }

        return detail::taken_root{.closure = *taken, .windows = given.m_windows};
    }

    [[nodiscard]] inline auto quit() -> std::expected<void, rei::error> {
        return detail::call(rei_nsh_quit);
    }

    namespace detail {
        class first_failure {
          private:
            std::mutex m_lock;
            std::optional<rei::error> m_first;

          public:
            auto keep(const rei::error& failure) -> void {
                auto lock = std::scoped_lock{m_lock};
                if (!m_first) {
                    m_first = failure;
                }
            }

            [[nodiscard]] auto take() -> std::optional<rei::error> {
                auto lock = std::scoped_lock{m_lock};
                return std::exchange(m_first, std::nullopt);
            }
        };

        inline auto on_error(const nsh::app_options& options, std::shared_ptr<detail::first_failure> closing)
            -> rei_nsh_handler_option {
            if (!options.on_error && !options.quit_on_error) {
                return rei_nsh_handler_option{.kind = rei_nsh_option_kind::absent, .handler = {}};
            }

            auto handler = detail::closure(
                [handler = options.on_error, closes = options.quit_on_error,
                 closing = std::move(closing)](void* text) mutable -> std::expected<void, rei::error> {
                    auto message = detail::arrived<std::string_view>(text);
                    auto taken = detail::kept != nullptr ? detail::kept->take(message) : std::nullopt;
                    auto caught =
                        std::move(taken).value_or(rei::error{nsh::error_code::failed, std::string{message}});

                    auto handled = handler ? (*handler)(caught) : std::expected<void, rei::error>{};
                    if (!closes) {
                        return handled;
                    }

                    closing->keep(caught);
                    return nsh::quit().and_then([&] -> std::expected<void, rei::error> { return handled; });
                });

            return rei_nsh_handler_option{.kind = rei_nsh_option_kind::given, .handler = handler};
        }

        template <typename... Args>
        [[nodiscard]] auto launch(detail::operation<rei_nsh_fn, rei_nsh_app_options, Args...> run,
                                  nsh::root& made, const nsh::app_options& options,
                                  std::type_identity_t<Args>... args) -> std::expected<void, rei::error> {
            auto log_file = std::string{};
            auto closing = std::make_shared<detail::first_failure>();
            return detail::options(options, log_file)
                .and_then([&](rei_nsh_app_options crossing) -> std::expected<void, rei::error> {
                    return detail::take(made).and_then(
                        [&](detail::taken_root taken) -> std::expected<void, rei::error> {
                            crossing.on_error = detail::on_error(options, closing);
                            if (options.on_message) {
                                crossing.on_message = {
                                    .kind = rei_nsh_option_kind::given,
                                    .handler = detail::hearing<nsh::message>(options.on_message),
                                };
                            }
                            crossing.windows = taken.windows;
                            return detail::call(run, taken.closure, crossing, args...);
                        });
                })
                .and_then([&] -> std::expected<void, rei::error> {
                    if (auto first = closing->take()) {
                        return std::unexpected(std::move(*first));
                    }

                    return {};
                });
        }

        class terminate_guard {
          private:
            static inline std::atomic<std::terminate_handler> m_previous = nullptr;
            static inline std::recursive_mutex m_ending;
            bool m_installed = std::get_terminate() != _restore_terminal;

            static auto _restore_terminal() -> void {
                auto ending = std::scoped_lock{m_ending};
                rei_nsh_restore_terminal();
                if (auto previous = m_previous.exchange(nullptr)) {
                    previous();
                }

                std::abort();
            }

          public:
            terminate_guard() {
                if (m_installed) {
                    m_previous = std::get_terminate();
                    std::set_terminate(_restore_terminal);
                }
            }

            terminate_guard(const terminate_guard&) = delete;
            auto operator=(const terminate_guard&) -> terminate_guard& = delete;

            ~terminate_guard() {
                auto ended = std::scoped_lock{m_ending};
                if (m_installed && std::get_terminate() == _restore_terminal) {
                    std::set_terminate(m_previous);
                }
            }
        };
    } // namespace detail

    [[nodiscard]] inline auto run_app(nsh::root made, const nsh::app_options& options = {})
        -> std::expected<void, rei::error> {
        auto guard = detail::terminate_guard{};
        return detail::launch(rei_nsh_run_app, made, options);
    }

    class dispatcher {
      private:
        std::expected<std::shared_ptr<rei_nsh_queue>, rei::error> m_queue;

      public:
        dispatcher()
            : m_queue(detail::make<detail::queue_box>(rei_nsh_dispatcher)
                          .transform([](detail::queue_box made) -> std::shared_ptr<rei_nsh_queue> {
                              return made;
                          })) {}

        template <yields<void> Run>
        [[nodiscard]] auto post(Run run) const -> std::expected<void, rei::error> {
            if (!m_queue) {
                return std::unexpected(rei::error{m_queue.error().code(), "when it was made"});
            }

            return detail::call(
                rei_nsh_post, m_queue->get(),
                detail::closure([run = std::move(run)](void*) mutable -> std::expected<void, rei::error> {
                    return detail::attempt(run);
                }));
        }
    };
} // namespace rei::nsh
