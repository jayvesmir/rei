#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string_view>
#include <utility>

#include <sys/socket.h>
#include <sys/un.h>

#include "rei/core/error.hpp"

namespace rei::log::detail {
    inline constexpr auto syslog_severities = std::array<std::uint8_t, 6>{7, 7, 6, 4, 3, 2};

    class owned_descriptor {
      private:
        std::optional<std::int32_t> m_number;

      public:
        explicit owned_descriptor(std::int32_t number) noexcept
            : m_number(number == -1 ? std::nullopt : std::optional{number}) {}
        owned_descriptor(const owned_descriptor&) = delete;
        owned_descriptor(owned_descriptor&& other) noexcept
            : m_number(std::exchange(other.m_number, std::nullopt)) {}
        auto operator=(const owned_descriptor&) -> owned_descriptor& = delete;
        auto operator=(owned_descriptor&&) -> owned_descriptor& = delete;
        ~owned_descriptor();

        [[nodiscard]] auto number() const noexcept -> std::optional<std::int32_t> { return m_number; }
    };

    class datagram_socket {
      private:
        detail::owned_descriptor m_descriptor;
        sockaddr_un m_address;

        explicit datagram_socket(detail::owned_descriptor descriptor, const sockaddr_un& address) noexcept
            : m_descriptor(std::move(descriptor)), m_address(address) {}

        [[nodiscard]] auto _send(msghdr message) const -> std::expected<void, rei::error>;

      public:
        [[nodiscard]] static auto open(const std::filesystem::path& path)
            -> std::expected<detail::datagram_socket, rei::error>;

        [[nodiscard]] auto send(std::string_view bytes) const -> std::expected<void, rei::error>;
#if defined(__linux__)
        [[nodiscard]] auto send_in_sealed_file(std::string_view bytes) const
            -> std::expected<void, rei::error>;
#endif
    };
} // namespace rei::log::detail
