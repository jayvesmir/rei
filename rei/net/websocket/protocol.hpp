#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/core/utf8.hpp"
#include "rei/crypto/compression.hpp"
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
        std::optional<websocket::compression> m_compression;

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
        bool m_receiving_compressed{};
        std::size_t m_inflated_size{};
        std::optional<crypto::decompressor<crypto::compression_format::deflate>> m_inflater;
        std::vector<std::byte> m_inflated;

        std::optional<websocket::kind> m_sending;
        core::utf8::validator m_sent_text;
        bool m_sending_compressed{};
        std::optional<crypto::compressor<crypto::compression_format::deflate>> m_deflater;
        std::vector<std::byte> m_deflated;

        bool m_close_sent{};
        bool m_close_received{};
        std::optional<rei::error> m_failure;

        [[nodiscard]] auto _header_size() const noexcept -> std::size_t;
        [[nodiscard]] auto _read_header(std::span<const std::byte> input, std::vector<std::byte>& output)
            -> std::expected<std::size_t, rei::error>;
        [[nodiscard]] auto _check_start(std::vector<std::byte>& output) -> std::expected<void, rei::error>;
        [[nodiscard]] auto _check_header(std::vector<std::byte>& output) -> std::expected<void, rei::error>;
        [[nodiscard]] auto _control(std::vector<std::byte>& output)
            -> std::expected<std::optional<websocket::event>, rei::error>;
        [[nodiscard]] auto _inflate(std::span<const std::byte> payload, bool last,
                                    std::vector<std::byte>& output) -> std::expected<void, rei::error>;
        [[nodiscard]] auto _deflate(std::span<const std::byte> bytes, bool last)
            -> std::expected<void, rei::error>;
        auto _fail(std::error_code code, websocket::close_code close, std::string detail,
                   std::vector<std::byte>& output) -> std::unexpected<rei::error>;
        auto _append_frame(protocol::opcode code, bool fin, bool compressed,
                           std::span<const std::byte> payload, std::vector<std::byte>& output) const -> void;

      public:
        protocol(websocket::role role, std::optional<std::size_t> max_message_size,
                 std::optional<websocket::compression> compression = std::nullopt) noexcept;

        [[nodiscard]] auto read(std::span<std::byte> input, std::vector<std::byte>& output)
            -> std::expected<websocket::read_result, rei::error>;

        [[nodiscard]] auto write(websocket::kind kind, std::span<const std::byte> bytes, bool last,
                                 std::vector<std::byte>& output, bool compress = false)
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto write_ping(std::span<const std::byte> payload, std::vector<std::byte>& output)
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto write_close(const websocket::close_status& status, std::vector<std::byte>& output)
            -> std::expected<void, rei::error>;

        [[nodiscard]] auto close_sent() const noexcept -> bool { return m_close_sent; }
        [[nodiscard]] auto close_received() const noexcept -> bool { return m_close_received; }
        [[nodiscard]] auto compression() const noexcept -> const std::optional<websocket::compression>& {
            return m_compression;
        }
    };

    auto make_key() -> std::string;
    [[nodiscard]] auto accept_value(std::string_view key) -> std::expected<std::string, rei::error>;

    struct offer {
        std::string_view key;
        std::vector<std::string_view> protocols;
        std::vector<std::string_view> extensions;
        std::optional<std::string_view> origin;
    };

    struct accepted_compression {
        websocket::compression compression;
        std::string extension;
    };

    struct agreement {
        std::optional<std::string> subprotocol;
        std::optional<websocket::compression> compression;
    };

    [[nodiscard]] auto check_compression(const websocket::compression& compression)
        -> std::expected<void, rei::error>;
    auto offer_compression(const websocket::compression& wanted) -> std::string;
    auto accept_compression(std::span<const std::string_view> extensions,
                            const websocket::compression& wanted)
        -> std::optional<websocket::accepted_compression>;

    [[nodiscard]] auto check_request(const http::request_head& head)
        -> std::expected<websocket::offer, rei::error>;
    [[nodiscard]] auto check_response(const http::response_head& head, std::string_view key,
                                      std::span<const std::string> protocols,
                                      const std::optional<websocket::compression>& offered = std::nullopt)
        -> std::expected<websocket::agreement, rei::error>;
} // namespace rei::net::websocket
