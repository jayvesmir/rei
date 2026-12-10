#pragma once

#include <cmath>
#include <concepts>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/element.hpp"
#include "rei/nsh/error_code.hpp"
#include "rei/nsh/signal.hpp"

namespace rei::nsh {
    class root;

    struct app_options {
        std::optional<std::filesystem::path> log_file = std::nullopt;
        std::optional<std::string> title = std::nullopt;
        std::optional<std::string> app_id = std::nullopt;
        std::optional<nsh::size> size = std::nullopt;
    };

    namespace detail {
        inline auto take(nsh::root& given) -> std::expected<rei_nsh_fn, rei::error>;

        inline auto text_option(const std::optional<std::string>& given) -> rei_nsh_text_option {
            if (!given) {
                return rei_nsh_text_option{.kind = rei_nsh_option_kind::absent, .text = {}};
            }

            return rei_nsh_text_option{
                .kind = rei_nsh_option_kind::given,
                .text = {.data = given->data(), .size = given->size()},
            };
        }

        inline auto options(const nsh::app_options& given, std::string& log_file)
            -> std::expected<rei_nsh_app_options, rei::error> {
            auto crossing = rei_nsh_app_options{
                .log_kind = rei_nsh_log_kind::temporary,
                .log_file = {},
                .title = detail::text_option(given.title),
                .app_id = detail::text_option(given.app_id),
                .size = {.kind = rei_nsh_option_kind::absent, .size = {}},
            };

            if (given.size) {
                const auto& [width, height] = *given.size;
                if (!std::isfinite(width) || !std::isfinite(height) || width < 1.0F || height < 1.0F) {
                    return std::unexpected(rei::error{std::make_error_code(std::errc::invalid_argument),
                                                      "a window size is finite and at least 1 by 1 point"});
                }

                crossing.size = {.kind = rei_nsh_option_kind::given, .size = *given.size};
            }

            if (given.log_file) {
                if constexpr (std::same_as<std::filesystem::path::value_type, char>) {
                    log_file = given.log_file->native();
                } else {
                    auto utf8 = given.log_file->u8string();
                    log_file.assign(utf8.begin(), utf8.end());
                }

                crossing.log_kind = rei_nsh_log_kind::file;
                crossing.log_file = {.data = log_file.data(), .size = log_file.size()};
            }

            return crossing;
        }
    } // namespace detail

    class root {
      private:
        std::optional<rei_nsh_fn> m_closure;

        friend auto detail::take(nsh::root& given) -> std::expected<rei_nsh_fn, rei::error>;

      public:
        template <yields<nsh::element> Make>
        root(Make make) : m_closure(detail::root(std::move(make), std::make_shared<detail::kept_errors>())) {}

        root(const root&) = delete;
        auto operator=(const root&) -> root& = delete;

        root(root&& other) noexcept : m_closure(std::exchange(other.m_closure, std::nullopt)) {}

        auto operator=(root&& other) noexcept -> root& {
            std::swap(m_closure, other.m_closure);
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

    inline auto detail::take(nsh::root& given) -> std::expected<rei_nsh_fn, rei::error> {
        auto taken = std::exchange(given.m_closure, std::nullopt);
        if (!taken) {
            return std::unexpected(rei::error{nsh::error_code::failed, "the root was given away"});
        }

        return *taken;
    }

    namespace detail {
        template <typename... Args>
        auto launch(detail::operation<rei_nsh_fn, rei_nsh_app_options, Args...> run, nsh::root& made,
                    const nsh::app_options& options, std::type_identity_t<Args>... args)
            -> std::expected<void, rei::error> {
            auto log_file = std::string{};
            return detail::options(options, log_file)
                .and_then([&](rei_nsh_app_options crossing) -> std::expected<void, rei::error> {
                    return detail::take(made).and_then(
                        [&](rei_nsh_fn closure) -> std::expected<void, rei::error> {
                            return detail::call(run, closure, crossing, args...);
                        });
                });
        }
    } // namespace detail

    [[nodiscard]] inline auto run_app(nsh::root made, const nsh::app_options& options = {})
        -> std::expected<void, rei::error> {
        return detail::launch(rei_nsh_run_app, made, options);
    }

    [[nodiscard]] inline auto quit() -> std::expected<void, rei::error> {
        return detail::call(rei_nsh_quit);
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
