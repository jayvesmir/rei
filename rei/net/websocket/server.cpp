#include <algorithm>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "rei/core/ascii.hpp"
#include "rei/core/error.hpp"
#include "rei/net/error_code.hpp"
#include "rei/net/http.hpp"
#include "rei/net/http/detail.hpp"
#include "rei/net/http/server.hpp"
#include "rei/net/tls/error_code.hpp"
#include "rei/net/websocket.hpp"
#include "rei/net/websocket/connection.hpp"
#include "rei/net/websocket/error_code.hpp"
#include "rei/net/websocket/protocol.hpp"
#include "rei/net/websocket/server.hpp"

namespace rei::net::websocket {
    auto accept(http::request& request, const websocket::server_options& options, websocket::handler handler)
        -> http::response {
        const auto offer = websocket::check_request(request.head());
        if (!offer && offer.error().code() == error_code::unsupported_version) {
            return {
                .status = http::status::upgrade_required,
                .headers =
                    {
                        {.name = "Upgrade", .value = "websocket"},
                        {.name = "Sec-WebSocket-Version", .value = "13"},
                    },
            };
        }
        if (!offer) {
            return {.status = http::status::bad_request};
        }

        if (options.origins && offer->origin) {
            const auto origin = *offer->origin;
            const auto scheme_end = origin.find("://");
            const auto same_host =
                scheme_end != std::string_view::npos &&
                core::ascii_iequals(origin.substr(scheme_end + 3), request.header("host").value_or(""));
            const auto listed =
                std::ranges::any_of(*options.origins, [origin](const std::string& allowed) -> bool {
                    return core::ascii_iequals(allowed, origin);
                });

            if (!same_host && !listed) {
                return {.status = http::status::forbidden};
            }
        }

        const auto accepted = websocket::accept_value(offer->key);
        if (!accepted || (options.compression && !websocket::check_compression(*options.compression))) {
            return {.status = http::status::internal_server_error};
        }

        http::response response{
            .status = http::status::switching_protocols,
            .headers =
                {
                    {.name = "Upgrade", .value = "websocket"},
                    {.name = "Connection", .value = "Upgrade"},
                    {.name = "Sec-WebSocket-Accept", .value = *accepted},
                },
        };

        std::optional<std::string> subprotocol;
        const auto chosen = std::ranges::find_if(options.protocols, [&](const std::string& protocol) -> bool {
            return std::ranges::contains(offer->protocols, protocol);
        });
        if (chosen != options.protocols.end()) {
            subprotocol = *chosen;
            response.headers.add("Sec-WebSocket-Protocol", *chosen);
        }

        std::optional<websocket::compression> compression;
        if (options.compression) {
            if (auto accepted = websocket::accept_compression(offer->extensions, *options.compression)) {
                compression = accepted->compression;
                response.headers.add("Sec-WebSocket-Extensions", accepted->extension);
            }
        }

        request.on_upgrade([options, handler = std::move(handler), subprotocol,
                            compression](http::upgrade upgrade) -> std::expected<void, rei::error> {
            auto connection_options = options.connection;
            connection_options.stop = upgrade.stop;

            auto connection = websocket::connection::make(
                std::move(upgrade.stream), std::move(upgrade.buffered), websocket::role::server,
                connection_options, subprotocol, compression);
            if (!connection) {
                return std::unexpected(connection.error());
            }

            auto ran = http::detail::guarded(
                [&] -> std::expected<void, rei::error> { return handler(*connection); });
            (void)connection->close(ran ? close_code::normal : close_code::internal_error);
            if (ran) {
                return {};
            }

            const auto code = ran.error().code();
            if (code == error_code::closed || code == error_code::ping_timeout ||
                code == net::error_code::connection_closed || code == tls::error_code::truncated ||
                code == net::error_code::timed_out) {
                return {};
            }

            return ran;
        });

        return response;
    }

    auto accept(http::request& request, websocket::handler handler) -> http::response {
        return websocket::accept(request, {}, std::move(handler));
    }
} // namespace rei::net::websocket
