#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>

#include "rei/core/bytes.hpp"
#include "rei/core/detail/formatters.hpp"
#include "rei/core/error.hpp"
#include "rei/net/websocket/error_code.hpp"

namespace rei::net::websocket {
    enum class role : std::uint8_t {
        client,
        server,
    };

    enum class kind : std::uint8_t {
        text,
        binary,
    };

    enum class close_code : std::uint16_t {
        normal = 1000,
        going_away = 1001,
        protocol_error = 1002,
        unsupported_data = 1003,
        invalid_payload = 1007,
        policy_violation = 1008,
        message_too_big = 1009,
        mandatory_extension = 1010,
        internal_error = 1011,
        service_restart = 1012,
        try_again_later = 1013,
        bad_gateway = 1014,
    };

    struct close_status {
        std::optional<websocket::close_code> code{};
        std::string reason{};
    };

    struct message {
        websocket::kind kind{websocket::kind::binary};
        std::span<const std::byte> bytes;

        [[nodiscard]] auto text() const noexcept -> std::string_view { return core::as_text(bytes); }
    };

    struct chunk {
        websocket::kind kind{websocket::kind::binary};
        std::size_t size{};
        bool last{};
    };

    struct compression {
        std::optional<std::int32_t> level{};
        std::uint8_t send_window_bits{12};
        std::uint8_t receive_window_bits{15};
        bool send_context_takeover{true};
        bool receive_context_takeover{true};
        std::size_t threshold{128};

        auto operator==(const compression& other) const -> bool = default;
    };

    using reader = std::function<auto(std::span<std::byte> out)->std::expected<std::size_t, rei::error>>;

    struct connection_options {
        std::optional<std::size_t> max_message_size{16uz * 1024 * 1024};
        std::optional<std::chrono::milliseconds> ping_interval{std::chrono::seconds{20}};
        std::optional<std::chrono::milliseconds> ping_timeout{std::chrono::seconds{20}};
        std::optional<std::chrono::milliseconds> close_timeout{std::chrono::seconds{10}};
        std::optional<std::chrono::milliseconds> io_timeout{std::chrono::seconds{60}};
        std::stop_token stop{};
    };
} // namespace rei::net::websocket

template <> struct std::formatter<rei::net::websocket::role> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei::net::websocket::kind> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei::net::websocket::close_code> : rei::core::detail::enum_formatter {};
