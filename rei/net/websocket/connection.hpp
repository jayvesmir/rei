#pragma once

#include <chrono>
#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/net/any_stream.hpp"
#include "rei/net/websocket.hpp"

namespace rei::net::websocket {
    class connection {
      private:
        struct state;

        std::unique_ptr<connection::state> m_state;

        explicit connection(std::unique_ptr<connection::state> state) noexcept;

      public:
        [[nodiscard]] static auto make(net::any_stream stream, std::vector<std::byte> buffered,
                                       websocket::role role,
                                       const websocket::connection_options& options = {},
                                       std::optional<std::string> subprotocol = std::nullopt,
                                       std::optional<websocket::compression> compression = std::nullopt)
            -> std::expected<websocket::connection, rei::error>;
        connection(connection&& other) noexcept;
        auto operator=(connection&& other) noexcept -> connection&;
        ~connection();

        [[nodiscard]] auto receive() -> std::expected<websocket::message, rei::error>;

        [[nodiscard]] auto send(std::string_view text,
                                std::optional<std::chrono::milliseconds> timeout = std::nullopt)
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto send(std::span<const std::byte> bytes,
                                std::optional<std::chrono::milliseconds> timeout = std::nullopt)
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto send(websocket::kind kind, const websocket::reader& reader)
            -> std::expected<void, rei::error>;

        [[nodiscard]] auto receive_chunk(std::span<std::byte> out)
            -> std::expected<websocket::chunk, rei::error>;
        [[nodiscard]] auto send_chunk(websocket::kind kind, std::span<const std::byte> bytes, bool last)
            -> std::expected<void, rei::error>;

        [[nodiscard]] auto close(websocket::close_code code = websocket::close_code::normal,
                                 std::string_view reason = {}) -> std::expected<void, rei::error>;

        [[nodiscard]] auto close_status() const -> std::optional<websocket::close_status>;
        [[nodiscard]] auto subprotocol() const noexcept -> std::optional<std::string_view>;
        [[nodiscard]] auto compression() const noexcept -> std::optional<websocket::compression>;

        [[nodiscard]] auto timeout() const noexcept -> std::optional<std::chrono::milliseconds>;
        auto timeout(std::optional<std::chrono::milliseconds> timeout) noexcept -> void;
        [[nodiscard]] auto deadline() const noexcept -> std::optional<std::chrono::steady_clock::time_point>;
        auto deadline(std::optional<std::chrono::steady_clock::time_point> deadline) noexcept -> void;
    };
} // namespace rei::net::websocket
