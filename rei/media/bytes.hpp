#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace rei::media::detail {
    [[nodiscard]] constexpr auto big_endian(std::span<const std::byte> bytes) noexcept -> std::uint64_t {
        auto value = std::uint64_t{};
        for (const auto byte : bytes) {
            value = (value << 8) | std::to_integer<std::uint64_t>(byte);
        }

        return value;
    }

    template <typename ValueType>
    [[nodiscard]] constexpr auto big_endian(std::span<const std::byte> bytes, std::size_t offset) noexcept
        -> ValueType {
        return static_cast<ValueType>(detail::big_endian(bytes.subspan(offset, sizeof(ValueType))));
    }

    [[nodiscard]] constexpr auto little_endian(std::span<const std::byte> bytes) noexcept -> std::uint64_t {
        auto value = std::uint64_t{};
        for (auto i = bytes.size(); i > 0; i--) {
            value = (value << 8) | std::to_integer<std::uint64_t>(bytes[i - 1]);
        }

        return value;
    }

    constexpr auto append_big_endian(std::vector<std::byte>& into, std::uint64_t value, std::size_t width)
        -> void {
        for (auto i = width; i > 0; i--) {
            into.push_back(static_cast<std::byte>((value >> (8 * (i - 1))) & 0xff));
        }
    }

    constexpr auto append_little_endian(std::vector<std::byte>& into, std::uint64_t value, std::size_t width)
        -> void {
        for (auto i = 0uz; i < width; i++) {
            into.push_back(static_cast<std::byte>((value >> (8 * i)) & 0xff));
        }
    }

    [[nodiscard]] inline auto begins_with(std::span<const std::byte> bytes, std::string_view text) noexcept
        -> bool {
        return bytes.size() >= text.size() &&
               std::ranges::equal(bytes.first(text.size()), std::as_bytes(std::span{text}));
    }
} // namespace rei::media::detail
