#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <string_view>

namespace rei::core {
    constexpr auto to_hex(std::span<const std::byte> bytes) -> std::string {
        constexpr std::string_view digits = "0123456789abcdef";

        std::string text;
        text.reserve(bytes.size() * 2);
        for (const auto byte : bytes) {
            text += digits[std::to_integer<std::size_t>(byte >> 4u)];
            text += digits[std::to_integer<std::size_t>(byte & std::byte{0x0F})];
        }

        return text;
    }

    inline auto as_text(std::span<const std::byte> bytes) noexcept -> std::string_view {
        return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
    }
} // namespace rei::core
