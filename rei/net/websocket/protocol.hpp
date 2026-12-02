#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/core/utf8.hpp"
#include "rei/net/http.hpp"
#include "rei/net/websocket.hpp"
#include "rei/net/websocket/error_code.hpp"

namespace rei::net::websocket {
    struct data {
        websocket::kind kind{websocket::kind::binary};
        std::span<const std::byte> bytes;
        bool last{};
    };

    using event = std::variant<websocket::data, websocket::close_status>;

    struct read_result {
        std::size_t consumed{};
        std::optional<websocket::event> event;
    };

    class protocol {
      private:
        enum class opcode : std::uint8_t {
            continuation = 0x0,
            text = 0x1,
            binary = 0x2,
            close = 0x8,
            ping = 0x9,
            pong = 0xA,
        };

        websocket::role m_role;
        std::optional<std::size_t> m_max_message_size;

        std::array<std::byte, 14> m_header{};
        std::size_t m_header_size{};
        bool m_in_frame{};
        protocol::opcode m_opcode{protocol::opcode::continuation};
        bool m_fin{};
        std::optional<std::array<std::byte, 4>> m_mask;
        std::size_t m_mask_offset{};
        std::uint64_t m_payload_left{};
        std::vector<std::byte> m_control;

        std::optional<websocket::kind> m_receiving;
        std::uint64_t m_received_size{};
        core::utf8::validator m_received_text;

        std::optional<websocket::kind> m_sending;
        core::utf8::validator m_sent_text;

        bool m_close_sent{};
        bool m_close_received{};
        std::optional<rei::error> m_failure;

        [[nodiscard]] auto _header_size() const noexcept -> std::size_t;
        auto _read_header(std::span<const std::byte> input, std::vector<std::byte>& output)
            -> std::expected<std::size_t, rei::error>;
        auto _check_start(std::vector<std::byte>& output) -> std::expected<void, rei::error>;
        auto _check_header(std::vector<std::byte>& output) -> std::expected<void, rei::error>;
        auto _control(std::vector<std::byte>& output)
            -> std::expected<std::optional<websocket::event>, rei::error>;
        auto _fail(websocket::error_code code, websocket::close_code close, std::string detail,
                   std::vector<std::byte>& output) -> std::unexpected<rei::error>;
        auto _append_frame(protocol::opcode code, bool fin, std::span<const std::byte> payload,
                           std::vector<std::byte>& output) const -> void;

      public:
        protocol(websocket::role role, std::optional<std::size_t> max_message_size) noexcept;

        auto read(std::span<std::byte> input, std::vector<std::byte>& output)
            -> std::expected<websocket::read_result, rei::error>;

        auto write(websocket::kind kind, std::span<const std::byte> bytes, bool last,
                   std::vector<std::byte>& output) -> std::expected<void, rei::error>;
        auto write_ping(std::span<const std::byte> payload, std::vector<std::byte>& output)
            -> std::expected<void, rei::error>;
        auto write_close(const websocket::close_status& status, std::vector<std::byte>& output)
            -> std::expected<void, rei::error>;

        [[nodiscard]] auto close_sent() const noexcept -> bool { return m_close_sent; }
        [[nodiscard]] auto close_received() const noexcept -> bool { return m_close_received; }
    };

    auto make_key() -> std::string;
    auto accept_value(std::string_view key) -> std::expected<std::string, rei::error>;

    struct offer {
        std::string_view key;
        std::vector<std::string_view> protocols;
        std::optional<std::string_view> origin;
    };

    auto check_request(const http::request_head& head) -> std::expected<websocket::offer, rei::error>;
    auto check_response(const http::response_head& head, std::string_view key,
                        std::span<const std::string> protocols)
        -> std::expected<std::optional<std::string>, rei::error>;
} // namespace rei::net::websocket
