#pragma once

#include <cstdint>
#include <expected>
#include <format>
#include <future>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/net/endpoint.hpp"
#include "rei/net/http.hpp"
#include "rei/net/http/server.hpp"
#include "rei/net/tests/certificates.hpp"
#include "rei/net/tests/support.hpp"
#include "rei/net/tls.hpp"

namespace rei::net::tests {
    struct tls_pair {
        tls::stream client;
        tls::stream server;
    };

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

    [[nodiscard]] inline auto make_tls_pair(const tls::connector& connector, const tls::acceptor& acceptor,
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
} // namespace rei::net::tests
