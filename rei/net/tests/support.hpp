#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <future>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/net/endpoint.hpp"
#include "rei/net/http.hpp"
#include "rei/net/http/server.hpp"
#include "rei/net/socket.hpp"
#include "rei/net/stream.hpp"
#include "rei/net/tests/certificates.hpp"
#include "rei/net/tls.hpp"

namespace rei::net {
    inline auto operator<<(std::ostream& out, const net::ip_endpoint& endpoint) -> std::ostream& {
        return out << '[' << endpoint.address << "]:" << endpoint.port;
    }
} // namespace rei::net

namespace rei::net::tests {
    struct tcp_pair {
        net::socket listener;
        net::socket client;
        net::socket accepted;
    };

    struct tls_pair {
        tls::stream client;
        tls::stream server;
    };

    struct websocket_frame {
        std::uint8_t first{};
        std::string payload;
    };

    // Passes when `result` failed with `expected`, which is either a std::errc condition or a
    // net::error_code value.
    template <typename Value, typename Expected>
    auto has_error(const std::expected<Value, rei::error>& result, Expected expected)
        -> testing::AssertionResult {
        if (result) {
            return testing::AssertionFailure() << "operation succeeded";
        }
        if (result.error().code() != expected) {
            return testing::AssertionFailure() << "unexpected error " << result.error();
        }

        return testing::AssertionSuccess();
    }

    inline auto as_bytes(std::string_view text) -> std::span<const std::byte> {
        return std::as_bytes(std::span(text));
    }

    inline auto as_text(std::span<const std::byte> bytes) -> std::string_view {
        return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
    }

    inline auto loopback(net::communication_domain domain) -> net::ip_endpoint {
        return {.address = domain == net::communication_domain::ipv4 ? "127.0.0.1" : "::1", .port = 0};
    }

    // Reads until `size` bytes arrived so tests don't depend on how TCP segments the stream.
    template <net::stream Stream>
    auto receive_exactly(Stream& stream, std::size_t size) -> std::expected<std::string, rei::error> {
        std::string data(size, '\0');
        std::size_t received = 0;

        while (received < size) {
            auto chunk = stream.receive(std::as_writable_bytes(std::span(data)).subspan(received));
            if (!chunk) {
                return std::unexpected(chunk.error());
            }

            received += *chunk;
        }

        return data;
    }

    inline auto make_tcp_pair(net::communication_domain domain = net::communication_domain::ipv4)
        -> std::expected<tcp_pair, rei::error> {
        auto server = net::socket::make(domain, net::transport_protocol::tcp);
        auto client = net::socket::make(domain, net::transport_protocol::tcp);
        if (!server || !client) {
            return std::unexpected(server ? client.error() : server.error());
        }

        if (auto bound = server->bind(loopback(domain)); !bound) {
            return std::unexpected(bound.error());
        }

        if (auto listening = server->listen(); !listening) {
            return std::unexpected(listening.error());
        }

        auto local = server->local_endpoint();
        if (!local) {
            return std::unexpected(local.error());
        }

        if (auto connected = client->connect(*local); !connected) {
            return std::unexpected(connected.error());
        }

        auto accepted = server->accept();
        if (!accepted) {
            return std::unexpected(accepted.error());
        }

        return tests::tcp_pair{
            .listener = std::move(*server),
            .client = std::move(*client),
            .accepted = std::move(*accepted),
        };
    }

    class test_server {
      private:
        bool m_secure;
        http::server m_server;
        net::ip_endpoint m_local;
        std::jthread m_thread;

      public:
        explicit test_server(http::handler handler, http::server_options options = {})
            : m_secure(options.tls.has_value()), m_server(std::move(handler), std::move(options)),
              m_local(m_server.listen({.address = "127.0.0.1", .port = 0}).value()),
              m_thread([this] -> void { (void)m_server.run(); }) {}

        test_server(const test_server&) = delete;
        auto operator=(const test_server&) -> test_server& = delete;

        ~test_server() { m_server.stop(); }

        [[nodiscard]] auto port() const -> std::uint16_t { return m_local.port; }
        [[nodiscard]] auto url(std::string_view path) const -> std::string {
            return std::format("{}://127.0.0.1:{}{}", m_secure ? "https" : "http", m_local.port, path);
        }
    };

    inline auto test_acceptor() -> tls::acceptor {
        auto identity = tls::identity::make(tests::localhost_certificate, tests::localhost_key);
        return tls::acceptor::make({.identity = identity.value()}).value();
    }

    inline auto test_connector() -> tls::connector {
        return tls::connector::make({.roots = tls::roots::make(tests::test_ca_certificate).value()}).value();
    }

    inline auto connect_to(std::uint16_t port) -> std::expected<net::socket, rei::error> {
        auto socket = net::socket::make(net::communication_domain::ipv4, net::transport_protocol::tcp);
        if (!socket) {
            return socket;
        }

        return socket->set_timeout(std::chrono::seconds{5})
            .and_then([&] -> std::expected<void, rei::error> {
                return socket->connect({.address = "127.0.0.1", .port = port});
            })
            .transform([&] -> net::socket { return std::move(*socket); });
    }

    inline auto listen_locally() -> std::expected<net::socket, rei::error> {
        auto listener = net::socket::make(net::communication_domain::ipv4, net::transport_protocol::tcp);
        if (!listener) {
            return listener;
        }

        return listener->set_timeout(std::chrono::seconds{5})
            .and_then([&] -> std::expected<void, rei::error> {
                return listener->bind(tests::loopback(net::communication_domain::ipv4));
            })
            .and_then([&] -> std::expected<void, rei::error> { return listener->listen(); })
            .transform([&] -> net::socket { return std::move(*listener); });
    }

    inline auto make_tls_pair(const tls::connector& connector, const tls::acceptor& acceptor,
                              std::string_view server_name = "localhost")
        -> std::expected<tests::tls_pair, rei::error> {
        auto sockets = tests::make_tcp_pair();
        if (!sockets) {
            return std::unexpected(sockets.error());
        }

        auto accepting = std::async(std::launch::async, [&] -> std::expected<tls::stream, rei::error> {
            return acceptor.accept(std::move(sockets->accepted));
        });
        auto client = connector.connect(std::move(sockets->client), server_name);
        auto server = accepting.get();
        if (!client || !server) {
            return std::unexpected(client ? server.error() : client.error());
        }

        return tests::tls_pair{.client = std::move(*client), .server = std::move(*server)};
    }

    inline auto encode_frame(std::uint8_t first, std::span<const std::byte> payload,
                             std::optional<std::array<std::uint8_t, 4>> mask = std::nullopt)
        -> std::vector<std::byte> {
        std::vector<std::byte> out{static_cast<std::byte>(first)};
        const auto mask_bit = mask ? 0x80u : 0x00u;

        if (payload.size() < 126) {
            out.push_back(static_cast<std::byte>(mask_bit | payload.size()));
        } else if (payload.size() <= 0xFFFF) {
            out.push_back(static_cast<std::byte>(mask_bit | 126u));
            out.push_back(static_cast<std::byte>(payload.size() >> 8u));
            out.push_back(static_cast<std::byte>(payload.size() & 0xFFu));
        } else {
            out.push_back(static_cast<std::byte>(mask_bit | 127u));
            for (auto shift = 56; shift >= 0; shift -= 8) {
                out.push_back(
                    static_cast<std::byte>((static_cast<std::uint64_t>(payload.size()) >> shift) & 0xFFu));
            }
        }

        if (mask) {
            for (const auto key : *mask) {
                out.push_back(static_cast<std::byte>(key));
            }
        }
        for (auto i = 0uz; i < payload.size(); i++) {
            out.push_back(mask ? payload[i] ^ static_cast<std::byte>((*mask)[i % 4]) : payload[i]);
        }

        return out;
    }

    template <net::stream Stream>
    auto read_frame(Stream& stream) -> std::expected<tests::websocket_frame, rei::error> {
        auto head = tests::receive_exactly(stream, 2);
        if (!head) {
            return std::unexpected(head.error());
        }

        const auto second = static_cast<std::uint8_t>((*head)[1]);
        auto size = std::uint64_t{second & 0x7Fu};
        auto extended = 0uz;
        if (size == 126) {
            extended = 2;
        } else if (size == 127) {
            extended = 8;
        }

        if (extended > 0) {
            auto length = tests::receive_exactly(stream, extended);
            if (!length) {
                return std::unexpected(length.error());
            }

            size = 0;
            for (const auto unit : *length) {
                size = (size << 8u) | static_cast<std::uint8_t>(unit);
            }
        }

        std::string key;
        if ((second & 0x80u) != 0) {
            auto read = tests::receive_exactly(stream, 4);
            if (!read) {
                return std::unexpected(read.error());
            }

            key = std::move(*read);
        }

        auto payload = tests::receive_exactly(stream, static_cast<std::size_t>(size));
        if (!payload) {
            return std::unexpected(payload.error());
        }
        for (auto i = 0uz; i < payload->size() && !key.empty(); i++) {
            (*payload)[i] = static_cast<char>((*payload)[i] ^ key[i % 4]);
        }

        return tests::websocket_frame{
            .first = static_cast<std::uint8_t>((*head)[0]),
            .payload = std::move(*payload),
        };
    }
} // namespace rei::net::tests
