#include <chrono>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/core/url.hpp"
#include "rei/net/any_stream.hpp"
#include "rei/net/error_code.hpp"
#include "rei/net/http/dial.hpp"
#include "rei/net/socket.hpp"
#include "rei/net/tls.hpp"
#include "rei/net/transport.hpp"

namespace rei::net::http::detail {
    namespace {
        auto connect(const detail::destination& where,
                     std::optional<std::chrono::steady_clock::time_point> deadline,
                     const std::stop_token& stop) -> std::expected<net::socket, rei::error> {
            // Names try IPv4 first, then IPv6. A failed connect is reported over a failed lookup.
            std::optional<rei::error> error;
            const auto ends_the_attempt = [](const rei::error& failed) -> bool {
                return failed.code() == net::error_code::timed_out ||
                       failed.code() == std::errc::operation_canceled;
            };

            for (const auto domain : {net::communication_domain::ipv4, net::communication_domain::ipv6}) {
                if (where.ipv6 && domain == net::communication_domain::ipv4) {
                    continue;
                }

                auto endpoint = net::resolve({.address = where.address, .port = where.port}, domain,
                                             net::transport_protocol::tcp, deadline, stop);
                if (!endpoint) {
                    if (ends_the_attempt(endpoint.error())) {
                        return std::unexpected(endpoint.error());
                    }

                    error = error.value_or(endpoint.error());
                    continue;
                }

                auto socket = net::socket::make(domain, net::transport_protocol::tcp);
                if (!socket) {
                    return std::unexpected(socket.error());
                }

                socket->set_deadline(deadline);
                socket->set_stop(stop);
                auto connected = socket->connect(*endpoint);
                if (connected) {
                    return std::move(*socket);
                }

                // A timeout used up the time there was to connect.
                if (ends_the_attempt(connected.error())) {
                    return std::unexpected(connected.error());
                }

                error = connected.error();
            }

            return std::unexpected(*error);
        }
    } // namespace

    auto locate(std::string_view text, bool websocket) -> std::expected<detail::destination, rei::error> {
        auto url = core::url::make(text);
        if (!url) {
            return std::unexpected(url.error());
        }

        const auto scheme = url->scheme();
        const auto secure = scheme == (websocket ? "wss" : "https");
        if (!secure && scheme != (websocket ? "ws" : "http")) {
            return std::unexpected(rei::error{core::make_error_code(core::error_code::not_supported),
                                              websocket ? "only ws and wss URLs are supported"
                                                        : "only http and https URLs are supported"});
        }
        if (!url->username().empty() || !url->password().empty()) {
            return std::unexpected(rei::error{core::make_error_code(core::error_code::invalid_argument),
                                              "credentials in URLs aren't supported"});
        }

        const auto host = url->host().value_or("");
        if (host.empty()) {
            return std::unexpected(
                rei::error{core::make_error_code(core::error_code::invalid_argument), "the URL has no host"});
        }

        const auto port = *url->effective_port();
        auto origin = std::string{scheme} + "://" + std::string{host} + ':' + std::to_string(port);
        auto host_field = std::string{host};
        if (url->port()) {
            host_field += ':' + std::to_string(port);
        }

        auto target = std::string{url->path()};
        if (const auto query = url->query()) {
            target += '?';
            target += *query;
        }

        const auto ipv6 = host.starts_with('[');
        auto address = std::string{ipv6 ? host.substr(1, host.size() - 2) : host};

        return detail::destination{
            .url = std::move(*url),
            .origin = std::move(origin),
            .host = std::move(host_field),
            .target = std::move(target),
            .address = std::move(address),
            .port = port,
            .ipv6 = ipv6,
            .secure = secure,
        };
    }

    auto default_connector() -> std::expected<tls::connector, rei::error> {
        return tls::roots::system().and_then(
            [](const tls::roots& roots) -> std::expected<tls::connector, rei::error> {
                return tls::connector::make({.roots = roots, .application_protocols = {"http/1.1"}});
            });
    }

    auto open_stream(const detail::destination& where,
                     std::optional<std::chrono::steady_clock::time_point> deadline,
                     const std::stop_token& stop,
                     const std::function<auto()->std::expected<tls::connector, rei::error>>& connector)
        -> std::expected<net::any_stream, rei::error> {
        if (!where.secure) {
            return connect(where, deadline, stop).transform([](net::socket socket) -> net::any_stream {
                return net::any_stream{std::move(socket)};
            });
        }

        auto made = connector();
        if (!made) {
            return std::unexpected(made.error());
        }

        auto socket = connect(where, deadline, stop);
        if (!socket) {
            return std::unexpected(socket.error());
        }

        auto stream = made->connect(std::move(*socket), where.address);
        if (!stream) {
            return std::unexpected(stream.error());
        }

        const auto protocol = stream->application_protocol();
        if (!protocol.empty() && protocol != "http/1.1") {
            return std::unexpected(
                rei::error{core::make_error_code(core::error_code::not_supported),
                           "the server chose an application protocol other than http/1.1"});
        }

        return net::any_stream{std::move(*stream)};
    }
} // namespace rei::net::http::detail
