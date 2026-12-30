#pragma once

#if (defined(_MSVC_LANG) ? _MSVC_LANG : __cplusplus) <= 202002L
#error "Rei requires C++23: load CXXOPTS from @rei//rei:copts.bzl and set cxxopts = CXXOPTS in your target"
#endif

#include <format>
#include <source_location>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace rei {
    class error {
      private:
        std::error_code m_code;
        std::string m_detail;
        std::source_location m_location;

      public:
        explicit error(std::error_code code, std::string detail = {},
                       std::source_location location = std::source_location::current()) noexcept
            : m_code(code), m_detail(std::move(detail)), m_location(location) {}

        [[nodiscard]] auto code() const noexcept -> std::error_code { return m_code; }
        [[nodiscard]] auto detail() const noexcept -> const std::string& { return m_detail; }
        [[nodiscard]] auto location() const noexcept -> std::source_location { return m_location; }

        [[nodiscard]] auto message() const -> std::string {
            auto text = m_code.message();
            if (!m_detail.empty()) {
                text += ": ";
                text += m_detail;
            }

            return text;
        }

        auto operator==(const error& other) const noexcept -> bool { return m_code == other.m_code; }
    };
} // namespace rei

template <> struct std::formatter<rei::error> : std::formatter<std::string_view> {
    template <typename Context>
    auto format(const rei::error& error, Context& context) const -> typename Context::iterator {
        return std::formatter<std::string_view>::format(error.message(), context);
    }
};
