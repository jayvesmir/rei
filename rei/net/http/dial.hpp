#pragma once

#include <chrono>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>

#include "rei/core/error.hpp"
#include "rei/core/url.hpp"
#include "rei/net/any_stream.hpp"
#include "rei/net/tls.hpp"

namespace rei::net::http::detail {
    struct destination {
        core::url url;
        std::string origin; // the pool's key
        std::string host; // the Host field
        std::string target;
        std::string address;
        std::uint16_t port{};
        bool ipv6{}; // a bracketed address in the URL
        bool secure{};
    };

    [[nodiscard]] auto locate(std::string_view text, bool websocket = false)
        -> std::expected<detail::destination, rei::error>;

    [[nodiscard]] auto default_connector() -> std::expected<tls::connector, rei::error>;

    [[nodiscard]] auto
    open_stream(const detail::destination& where,
                std::optional<std::chrono::steady_clock::time_point> deadline, const std::stop_token& stop,
                const std::function<auto()->std::expected<tls::connector, rei::error>>& connector)
        -> std::expected<net::any_stream, rei::error>;
} // namespace rei::net::http::detail
