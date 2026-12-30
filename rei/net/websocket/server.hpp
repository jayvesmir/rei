#pragma once

#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/net/http.hpp"
#include "rei/net/http/server.hpp"
#include "rei/net/websocket.hpp"
#include "rei/net/websocket/connection.hpp"

namespace rei::net::websocket {
    struct server_options {
        std::vector<std::string> protocols{};
        std::optional<websocket::compression> compression{};
        std::optional<std::vector<std::string>> origins{std::vector<std::string>{}};
        websocket::connection_options connection{};
    };

    using handler = std::function<auto(websocket::connection& connection)->std::expected<void, rei::error>>;

    auto accept(http::request& request, const websocket::server_options& options, websocket::handler handler)
        -> http::response;
    auto accept(http::request& request, websocket::handler handler) -> http::response;
} // namespace rei::net::websocket
