#pragma once

#include <array>
#include <concepts>
#include <expected>
#include <functional>
#include <span>
#include <type_traits>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/log/detail/compose.hpp"
#include "rei/log/detail/deliver.hpp"
#include "rei/log/format.hpp"
#include "rei/log/format_string.hpp"
#include "rei/log/record.hpp"
#include "rei/log/sink.hpp"

namespace rei::log {
    class print_options;

    namespace detail {
        template <typename Sink> class borrowed_sink {
          private:
            std::reference_wrapper<Sink> m_sink;

          public:
            explicit borrowed_sink(Sink& sink) noexcept : m_sink(sink) {}

            [[nodiscard]] auto write(const log::record& record) const -> std::expected<void, rei::error> {
                return m_sink.get().write(record);
            }

            [[nodiscard]] auto flush() const -> std::expected<void, rei::error> {
                return m_sink.get().flush();
            }
        };

        [[nodiscard]] auto console_with(log::any_format format) -> log::any_sink;

        template <typename... Args>
        auto print(log::level level, const log::print_options& options, const detail::site& site,
                   std::span<const detail::hole> holes, Args&... args) noexcept -> void;
    } // namespace detail

    class print_options {
      private:
        std::array<log::any_sink, 1> m_sinks;

        template <typename... Args>
        friend auto detail::print(log::level level, const log::print_options& options,
                                  const detail::site& site, std::span<const detail::hole> holes,
                                  Args&... args) noexcept -> void;

      public:
        template <typename Sink>
            requires(!std::same_as<std::remove_cvref_t<Sink>, print_options>) &&
                    log::sink<std::remove_cvref_t<Sink>> && requires(Sink& sink, const log::record& record) {
                        sink.write(record);
                        sink.flush();
                    }
        print_options(Sink&& sink)
            : m_sinks{
                  std::conditional_t<std::is_lvalue_reference_v<Sink>,
                                     detail::borrowed_sink<std::remove_reference_t<Sink>>,
                                     std::remove_const_t<Sink>>{std::forward<Sink>(sink)},
              } {}

        template <typename Format>
            requires(!std::same_as<Format, print_options>) && log::format<Format>
        print_options(const Format& format) : m_sinks{detail::console_with(format)} {}
    };

    namespace detail {
        template <typename... Args>
        auto print(log::level level, const log::print_options& options, const detail::site& site,
                   std::span<const detail::hole> holes, Args&... args) noexcept -> void {
            const auto on_error = detail::error_handler{};
            detail::build({.record = {.level = level}, .sinks = options.m_sinks, .on_error = on_error}, site,
                          holes, args...);
        }
    } // namespace detail

    template <typename... Args>
    auto trace(log::format_string<std::type_identity_t<Args>...> text, Args&&... args) noexcept -> void {
        detail::print(log::level::trace, log::text{}, text.site(), text.holes(), args...);
    }

    template <typename... Args>
    auto trace(const log::print_options& options, log::format_string<std::type_identity_t<Args>...> text,
               Args&&... args) noexcept -> void {
        detail::print(log::level::trace, options, text.site(), text.holes(), args...);
    }

    template <typename... Args>
    auto debug(log::format_string<std::type_identity_t<Args>...> text, Args&&... args) noexcept -> void {
        detail::print(log::level::debug, log::text{}, text.site(), text.holes(), args...);
    }

    template <typename... Args>
    auto debug(const log::print_options& options, log::format_string<std::type_identity_t<Args>...> text,
               Args&&... args) noexcept -> void {
        detail::print(log::level::debug, options, text.site(), text.holes(), args...);
    }

    template <typename... Args>
    auto info(log::format_string<std::type_identity_t<Args>...> text, Args&&... args) noexcept -> void {
        detail::print(log::level::info, log::text{}, text.site(), text.holes(), args...);
    }

    template <typename... Args>
    auto info(const log::print_options& options, log::format_string<std::type_identity_t<Args>...> text,
              Args&&... args) noexcept -> void {
        detail::print(log::level::info, options, text.site(), text.holes(), args...);
    }

    template <typename... Args>
    auto warning(log::format_string<std::type_identity_t<Args>...> text, Args&&... args) noexcept -> void {
        detail::print(log::level::warning, log::text{}, text.site(), text.holes(), args...);
    }

    template <typename... Args>
    auto warning(const log::print_options& options, log::format_string<std::type_identity_t<Args>...> text,
                 Args&&... args) noexcept -> void {
        detail::print(log::level::warning, options, text.site(), text.holes(), args...);
    }

    template <typename... Args>
    auto error(log::format_string<std::type_identity_t<Args>...> text, Args&&... args) noexcept -> void {
        detail::print(log::level::error, log::text{}, text.site(), text.holes(), args...);
    }

    template <typename... Args>
    auto error(const log::print_options& options, log::format_string<std::type_identity_t<Args>...> text,
               Args&&... args) noexcept -> void {
        detail::print(log::level::error, options, text.site(), text.holes(), args...);
    }

    template <typename... Args>
    auto critical(log::format_string<std::type_identity_t<Args>...> text, Args&&... args) noexcept -> void {
        detail::print(log::level::critical, log::text{}, text.site(), text.holes(), args...);
    }

    template <typename... Args>
    auto critical(const log::print_options& options, log::format_string<std::type_identity_t<Args>...> text,
                  Args&&... args) noexcept -> void {
        detail::print(log::level::critical, options, text.site(), text.holes(), args...);
    }

    template <typename... Args>
    auto write(log::level level, log::format_string<std::type_identity_t<Args>...> text,
               Args&&... args) noexcept -> void {
        detail::print(level, log::text{}, text.site(), text.holes(), args...);
    }

    template <typename... Args>
    auto write(log::level level, const log::print_options& options,
               log::format_string<std::type_identity_t<Args>...> text, Args&&... args) noexcept -> void {
        detail::print(level, options, text.site(), text.holes(), args...);
    }
} // namespace rei::log
