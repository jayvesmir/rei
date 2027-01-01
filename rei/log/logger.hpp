#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/log/detail/compose.hpp"
#include "rei/log/detail/deliver.hpp"
#include "rei/log/format_string.hpp"
#include "rei/log/record.hpp"
#include "rei/log/sink.hpp"

namespace rei::log {
    namespace detail {
        struct limit_state {
            std::atomic<std::chrono::steady_clock::time_point> next{
                std::chrono::steady_clock::time_point::min()};
            std::atomic<std::uint64_t> skipped{};
        };

        struct logger_state {
            std::atomic<log::level> level;
            log::when_full when_full;
            detail::error_handler on_error;
            std::vector<log::any_sink> sinks;
        };
    } // namespace detail

    struct limit {
        std::chrono::nanoseconds every;
        detail::limit_state state{};
    };

    class logger;

    class call_options {
      private:
        std::optional<std::reference_wrapper<log::limit>> m_limit{};
        std::optional<log::when_full> m_when_full{};

        friend class log::logger;

        call_options() = default;

      public:
        call_options(log::limit& limit) noexcept : m_limit(limit) {}
        call_options(log::when_full choice) noexcept : m_when_full(choice) {}
        call_options(log::limit& limit, log::when_full choice) noexcept
            : m_limit(limit), m_when_full(choice) {}
    };

    struct logger_options {
        log::level level{log::level::info};
        log::when_full when_full{log::when_full::wait};
        std::function<auto(const rei::error&)->void> on_error{};
    };

    class logger {
      private:
        std::shared_ptr<detail::logger_state> m_state;
        std::string m_name;
        std::shared_ptr<const detail::kept_fields> m_fields{std::make_shared<const detail::kept_fields>()};

        [[nodiscard]] auto _enabled(log::level level) const noexcept -> bool {
            return level >= m_state->level.load(std::memory_order_relaxed);
        }

        [[nodiscard]] auto _open(log::level level, const log::call_options& options) const noexcept
            -> std::optional<detail::draft>;

        template <typename... Args>
        auto _log(log::level level, const log::call_options& options, const detail::site& site,
                  std::span<const detail::hole> holes, Args&... args) const noexcept -> void {
            if (const auto draft = _open(level, options)) {
                detail::build(*draft, site, holes, args...);
            }
        }

      public:
        explicit logger(std::string name, log::logger_options options, std::vector<log::any_sink> sinks);

        template <log::sink... Sinks>
        explicit logger(std::string name, log::logger_options options, Sinks... sinks)
            : logger(std::move(name), std::move(options),
                     std::vector<log::any_sink>{log::any_sink{std::move(sinks)}...}) {}

        template <log::sink First, log::sink... Rest>
        explicit logger(std::string name, First first, Rest... rest)
            : logger(std::move(name), log::logger_options{}, std::move(first), std::move(rest)...) {}

        logger(const logger&) noexcept = default;
        auto operator=(const logger&) noexcept -> logger& = default;

        [[nodiscard]] auto level() const noexcept -> log::level;
        auto level(log::level level) const noexcept -> void;

        template <typename... Values>
        [[nodiscard]] auto with(const detail::field_argument<Values>&... fields) const -> log::logger {
            auto made = *this;
            detail::erase_types(
                [&](const detail::arguments& arguments) -> void {
                    made.m_fields = detail::keep(m_fields->fields, arguments);
                },
                fields...);
            return made;
        }

        [[nodiscard]] auto flush() const -> std::expected<void, rei::error>;

        template <typename... Args>
        auto trace(log::format_string<std::type_identity_t<Args>...> text, Args&&... args) const noexcept
            -> void {
            if (_enabled(log::level::trace)) {
                _log(log::level::trace, {}, text.site(), text.holes(), args...);
            }
        }

        template <typename... Args>
        auto trace(log::call_options options, log::format_string<std::type_identity_t<Args>...> text,
                   Args&&... args) const noexcept -> void {
            if (_enabled(log::level::trace)) {
                _log(log::level::trace, options, text.site(), text.holes(), args...);
            }
        }

        template <typename... Args>
        auto debug(log::format_string<std::type_identity_t<Args>...> text, Args&&... args) const noexcept
            -> void {
            if (_enabled(log::level::debug)) {
                _log(log::level::debug, {}, text.site(), text.holes(), args...);
            }
        }

        template <typename... Args>
        auto debug(log::call_options options, log::format_string<std::type_identity_t<Args>...> text,
                   Args&&... args) const noexcept -> void {
            if (_enabled(log::level::debug)) {
                _log(log::level::debug, options, text.site(), text.holes(), args...);
            }
        }

        template <typename... Args>
        auto info(log::format_string<std::type_identity_t<Args>...> text, Args&&... args) const noexcept
            -> void {
            if (_enabled(log::level::info)) {
                _log(log::level::info, {}, text.site(), text.holes(), args...);
            }
        }

        template <typename... Args>
        auto info(log::call_options options, log::format_string<std::type_identity_t<Args>...> text,
                  Args&&... args) const noexcept -> void {
            if (_enabled(log::level::info)) {
                _log(log::level::info, options, text.site(), text.holes(), args...);
            }
        }

        template <typename... Args>
        auto warning(log::format_string<std::type_identity_t<Args>...> text, Args&&... args) const noexcept
            -> void {
            if (_enabled(log::level::warning)) {
                _log(log::level::warning, {}, text.site(), text.holes(), args...);
            }
        }

        template <typename... Args>
        auto warning(log::call_options options, log::format_string<std::type_identity_t<Args>...> text,
                     Args&&... args) const noexcept -> void {
            if (_enabled(log::level::warning)) {
                _log(log::level::warning, options, text.site(), text.holes(), args...);
            }
        }

        template <typename... Args>
        auto error(log::format_string<std::type_identity_t<Args>...> text, Args&&... args) const noexcept
            -> void {
            if (_enabled(log::level::error)) {
                _log(log::level::error, {}, text.site(), text.holes(), args...);
            }
        }

        template <typename... Args>
        auto error(log::call_options options, log::format_string<std::type_identity_t<Args>...> text,
                   Args&&... args) const noexcept -> void {
            if (_enabled(log::level::error)) {
                _log(log::level::error, options, text.site(), text.holes(), args...);
            }
        }

        template <typename... Args>
        auto critical(log::format_string<std::type_identity_t<Args>...> text, Args&&... args) const noexcept
            -> void {
            if (_enabled(log::level::critical)) {
                _log(log::level::critical, {}, text.site(), text.holes(), args...);
            }
        }

        template <typename... Args>
        auto critical(log::call_options options, log::format_string<std::type_identity_t<Args>...> text,
                      Args&&... args) const noexcept -> void {
            if (_enabled(log::level::critical)) {
                _log(log::level::critical, options, text.site(), text.holes(), args...);
            }
        }

        template <typename... Args>
        auto write(log::level level, log::format_string<std::type_identity_t<Args>...> text,
                   Args&&... args) const noexcept -> void {
            if (_enabled(level)) {
                _log(level, {}, text.site(), text.holes(), args...);
            }
        }

        template <typename... Args>
        auto write(log::level level, log::call_options options,
                   log::format_string<std::type_identity_t<Args>...> text, Args&&... args) const noexcept
            -> void {
            if (_enabled(level)) {
                _log(level, options, text.site(), text.holes(), args...);
            }
        }
    };
} // namespace rei::log
