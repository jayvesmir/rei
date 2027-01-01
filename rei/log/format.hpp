#pragma once

#include <concepts>
#include <expected>
#include <functional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/log/detail/pattern_parser.hpp"
#include "rei/log/record.hpp"

namespace rei::log {
    template <typename Format>
    concept format = std::copy_constructible<Format> &&
                     std::is_invocable_r_v<std::string, const Format&, const log::record&>;

    class text {
      private:
      public:
        auto operator()(const log::record& record) const -> std::string;
    };

    class json {
      private:
      public:
        auto operator()(const log::record& record) const -> std::string;
    };

    class pattern;
    class any_format;

    namespace detail {
        auto render_pattern(const log::pattern& pattern, const log::record& record, bool color,
                            std::string& out) -> void;
        auto render(const log::any_format& format, const log::record& record, bool color, std::string& out)
            -> void;
    } // namespace detail

    class pattern {
      private:
        std::string m_text;
        std::vector<detail::pattern_part> m_parts;

        friend auto detail::render_pattern(const log::pattern& pattern, const log::record& record, bool color,
                                           std::string& out) -> void;

        explicit pattern(std::string_view text, std::vector<detail::pattern_part> parts);

      public:
        pattern(detail::checked_pattern text);

        [[nodiscard]] static auto parse(std::string_view text) -> std::expected<log::pattern, rei::error>;

        auto operator()(const log::record& record) const -> std::string;
    };

    class any_format {
      private:
        std::variant<log::text, log::json, log::pattern, std::function<auto(const log::record&)->std::string>>
            m_format;

        friend auto detail::render(const log::any_format& format, const log::record& record, bool color,
                                   std::string& out) -> void;

      public:
        template <typename Format>
            requires(!std::same_as<Format, any_format>) && log::format<Format>
        any_format(Format format) : m_format(std::move(format)) {}

        auto operator()(const log::record& record) const -> std::string;
    };
} // namespace rei::log
