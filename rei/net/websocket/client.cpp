#include <algorithm>
#include <array>
#include <expected>
#include <string>
#include <string_view>
#include <utility>

#include "rei/core/ascii.hpp"
#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/net/any_stream.hpp"
#include "rei/net/http.hpp"
#include "rei/net/http/connection.hpp"
#include "rei/net/http/detail.hpp"
#include "rei/net/http/dial.hpp"
#include "rei/net/http/h1.hpp"
#include "rei/net/tls.hpp"
#include "rei/net/websocket.hpp"
#include "rei/net/websocket/client.hpp"
#include "rei/net/websocket/connection.hpp"
#include "rei/net/websocket/protocol.hpp"

namespace rei::net::websocket {
    auto connect(std::string_view url, const websocket::client_options& options)
        -> std::expected<websocket::connection, rei::error> {
        std::string offered;
        for (const auto& protocol : options.protocols) {
            if (protocol.empty() || !http::detail::consists_of(protocol, http::detail::char_class::token) ||
                std::ranges::count(options.protocols, protocol) != 1) {
                return std::unexpected(
                    rei::error{core::error_code::invalid_argument, "subprotocols must be unique tokens"});
            }

            offered += offered.empty() ? "" : ", ";
            offered += protocol;
        }

        if (options.compression) {
            if (auto checked = websocket::check_compression(*options.compression); !checked) {
                return std::unexpected(checked.error());
            }
        }

        const auto extensions = options.compression.transform(websocket::offer_compression);

        constexpr std::array<std::string_view, 7> handshake_fields{
            "host",
            "upgrade",
            "connection",
            "sec-websocket-key",
            "sec-websocket-version",
            "sec-websocket-protocol",
            "sec-websocket-extensions",
        };
        for (const auto& [name, value] : options.headers) {
            if (std::ranges::any_of(handshake_fields, [&](std::string_view field) -> bool {
                    return core::ascii_iequals(name, field);
                })) {
                return std::unexpected(rei::error{core::error_code::invalid_argument,
                                                  "a header that the handshake sets itself"});
            }
        }

        auto where = http::detail::locate(url, true);
        if (!where) {
            return std::unexpected(where.error());
        }

        const auto deadline = options.open_timeout.transform(http::deadline_after);
        auto stream =
            http::detail::open_stream(*where, deadline, {}, [&] -> std::expected<tls::connector, rei::error> {
                if (options.tls) {
                    return *options.tls;
                }

                return http::detail::default_connector();
            });
        if (!stream) {
            return std::unexpected(stream.error());
        }

        http::connection connection{
            std::move(*stream),
            http::h1::parse_limits{
                .max_head_size = options.max_head_size,
                .max_headers = options.max_headers,
            },
        };
        connection.deadline(deadline);

        const auto key = websocket::make_key();
        http::request_head head{
            .method = "GET",
            .target = where->target,
            .headers =
                {
                    {.name = "Host", .value = where->host},
                    {.name = "Upgrade", .value = "websocket"},
                    {.name = "Connection", .value = "Upgrade"},
                    {.name = "Sec-WebSocket-Key", .value = key},
                    {.name = "Sec-WebSocket-Version", .value = "13"},
                },
        };
        if (!offered.empty()) {
            head.headers.push_back({.name = "Sec-WebSocket-Protocol", .value = offered});
        }
        if (extensions) {
            head.headers.push_back({.name = "Sec-WebSocket-Extensions", .value = *extensions});
        }
        for (const auto& [name, value] : options.headers) {
            head.headers.push_back({.name = name, .value = value});
        }

        auto sent = connection.write_head(head).and_then(
            [&] -> std::expected<void, rei::error> { return connection.finish(); });
        if (!sent) {
            return std::unexpected(sent.error());
        }

        http::response_head response;
        if (auto received = connection.read_head(response, "GET"); !received) {
            return std::unexpected(received.error());
        }

        auto agreed = websocket::check_response(response, key, options.protocols, options.compression);
        if (!agreed) {
            return std::unexpected(agreed.error());
        }

        auto released = std::move(connection).release();
        return websocket::connection::make(std::move(released.stream), std::move(released.buffered),
                                           websocket::role::client, options.connection,
                                           std::move(agreed->subprotocol), agreed->compression);
    }
} // namespace rei::net::websocket
