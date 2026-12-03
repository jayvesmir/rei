#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace rei::core::utf8 {
    [[nodiscard]] auto is_valid(std::string_view text) noexcept -> bool;
    [[nodiscard]] auto valid_prefix(std::string_view text) noexcept -> std::string_view;
    [[nodiscard]] auto append(std::string& out, char32_t code_point) -> bool;

    class validator {
      private:
        std::uint8_t m_needed{};
        std::uint8_t m_lower{0x80};
        std::uint8_t m_upper{0xBF};
        bool m_failed{};

      public:
        auto feed(std::string_view text) noexcept -> bool;
        [[nodiscard]] auto complete() const noexcept -> bool { return !m_failed && m_needed == 0; }
    };
} // namespace rei::core::utf8
