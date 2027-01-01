#pragma once

#include <chrono>
#include <cstddef>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/net/http.hpp"
#include "rei/net/tls.hpp"
#include "rei/net/websocket.hpp"
#include "rei/net/websocket/connection.hpp"

namespace rei::net::websocket {
    struct client_options {
        std::vector<std::string> protocols{};
        std::optional<websocket::compression> compression{};
        http::headers headers{};
        std::optional<std::chrono::milliseconds> open_timeout{std::chrono::seconds{30}};
        std::optional<std::size_t> max_head_size{128uz * 1024};
        std::optional<std::size_t> max_headers{100};
        std::optional<tls::connector> tls{};
        websocket::connection_options connection{};
    };

    [[nodiscard]] auto connect(std::string_view url, const websocket::client_options& options = {})
        -> std::expected<websocket::connection, rei::error>;
} // namespace rei::net::websocket
