#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/net/any_stream.hpp"
#include "rei/net/error_code.hpp"
#include "rei/net/http.hpp"
#include "rei/net/http/connection.hpp"
#include "rei/net/http/server.hpp"
#include "rei/net/socket.hpp"
#include "rei/net/tests/support.hpp"
#include "rei/net/tests/tls_support.hpp"
#include "rei/net/websocket.hpp"
#include "rei/net/websocket/client.hpp"
#include "rei/net/websocket/connection.hpp"
#include "rei/net/websocket/error_code.hpp"
#include "rei/net/websocket/protocol.hpp"
#include "rei/net/websocket/server.hpp"

namespace rei::net::tests {
    using namespace std::chrono_literals;

    namespace {
        namespace websocket = rei::net::websocket;

        const websocket::connection_options quiet{
            .ping_interval = std::nullopt,
            .ping_timeout = std::nullopt,
            .close_timeout = 2s,
            .io_timeout = 5s,
        };

        struct answer {
            http::status status{};
            http::headers headers;
        };

        auto ws_url(std::uint16_t port, std::string_view path, bool secure = false) -> std::string {
            return std::format("{}://127.0.0.1:{}{}", secure ? "wss" : "ws", port, path);
        }

        auto echo(websocket::connection& connection) -> std::expected<void, rei::error> {
            while (true) {
                const auto message = connection.receive();
                if (!message) {
                    return std::unexpected(message.error());
                }

                const auto sent = message->kind == websocket::kind::text ? connection.send(message->text())
                                                                         : connection.send(message->bytes);
                if (!sent) {
                    return sent;
                }
            }
        }

        auto upgrade_text(std::uint16_t port, std::string_view target, std::string_view extra,
                          std::string_view method = "GET", std::string_view version = "13") -> std::string {
            return std::format("{} {} HTTP/1.1\r\n"
                               "Host: 127.0.0.1:{}\r\n"
                               "Upgrade: websocket\r\n"
                               "Connection: Upgrade\r\n"
                               "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                               "Sec-WebSocket-Version: {}\r\n"
                               "{}\r\n",
                               method, target, port, version, extra);
        }

        auto ask(std::uint16_t port, std::string_view request, std::string_view method = "GET")
            -> std::expected<tests::answer, rei::error> {
            auto socket = tests::connect_to(port);
            if (!socket) {
                return std::unexpected(socket.error());
            }

            for (auto rest = tests::as_bytes(request); !rest.empty();) {
                const auto sent = socket->send(rest);
                if (!sent) {
                    return std::unexpected(sent.error());
                }

                rest = rest.subspan(*sent);
            }

            http::connection connection{std::move(*socket)};
            http::response_head head;
            if (auto read = connection.read_head(head, method); !read) {
                return std::unexpected(read.error());
            }

            tests::answer out{.status = head.status};
            for (const auto& field : head.headers) {
                out.headers.add(field.name, field.value);
            }

            return out;
        }

        auto status_of(const std::expected<tests::answer, rei::error>& answered) -> std::uint16_t {
            return answered ? std::to_underlying(answered->status) : 0;
        }
    } // namespace

    TEST(websocket_client_server, ws_and_wss_connect_and_echo_H1_H4) {
        http::router router;
        ASSERT_TRUE(router.route("GET /echo", [](http::request& request) -> http::response {
            return websocket::accept(request, {.connection = quiet}, echo);
        }));

        const tests::test_server plain{router};
        const tests::test_server secure{router, {.tls = tests::test_acceptor()}};

        for (const auto& [url, options] : {
                 std::pair{ws_url(plain.port(), "/echo"), websocket::client_options{.connection = quiet}},
                 std::pair{ws_url(secure.port(), "/echo", true),
                           websocket::client_options{.tls = tests::test_connector(), .connection = quiet}},
             }) {
            auto connection = websocket::connect(url, options);
            ASSERT_TRUE(connection) << connection.error();
            EXPECT_FALSE(connection->subprotocol());

            ASSERT_TRUE(connection->send("hello"));
            const auto text = connection->receive();
            ASSERT_TRUE(text) << text.error();
            EXPECT_EQ(text->kind, websocket::kind::text);
            EXPECT_EQ(text->text(), "hello");

            const std::vector<std::byte> payload(100uz * 1024, std::byte{3});
            ASSERT_TRUE(connection->send(payload));
            const auto binary = connection->receive();
            ASSERT_TRUE(binary) << binary.error();
            EXPECT_EQ(binary->bytes.size(), payload.size());

            EXPECT_TRUE(connection->close(websocket::close_code::normal, "bye"));
            EXPECT_EQ(connection->close_status()->code, websocket::close_code::normal);
        }
    }

    TEST(websocket_client_server, the_server_chooses_its_first_subprotocol_the_client_offered_H2_H12) {
        http::router router;
        ASSERT_TRUE(router.route("GET /chat", [](http::request& request) -> http::response {
            return websocket::accept(
                request, {.protocols = {"chat.v2", "chat.v1"}, .connection = quiet},
                [](websocket::connection& connection) -> std::expected<void, rei::error> {
                    return connection.send(connection.subprotocol().value_or("none"));
                });
        }));
        const tests::test_server server{router};
        const auto url = ws_url(server.port(), "/chat");

        const auto chosen = [&](std::vector<std::string> protocols) -> std::string {
            auto connection =
                websocket::connect(url, {.protocols = std::move(protocols), .connection = quiet});
            if (!connection) {
                return "failed";
            }

            const auto told = connection->receive();
            return std::format("{}/{}", connection->subprotocol().value_or("none"),
                               told ? told->text() : "failed");
        };

        EXPECT_EQ(chosen({"chat.v1", "chat.v2"}), "chat.v2/chat.v2");
        EXPECT_EQ(chosen({"chat.v1"}), "chat.v1/chat.v1");
        EXPECT_EQ(chosen({"other"}), "none/none");
        EXPECT_EQ(chosen({}), "none/none");

        for (const auto& protocols : {
                 std::vector<std::string>{"chat.v1", "chat.v1"},
                 std::vector<std::string>{""},
                 std::vector<std::string>{"a b"},
             }) {
            EXPECT_TRUE(tests::has_error(websocket::connect(url, {.protocols = protocols}),
                                         std::errc::invalid_argument));
        }
    }

    TEST(websocket_client_server, origins_are_checked_against_the_host_and_the_allowlist_H11) {
        http::router router;
        const auto route = [&](std::string_view pattern,
                               const std::optional<std::vector<std::string>>& origins) -> void {
            ASSERT_TRUE(router.route(pattern, [origins](http::request& request) -> http::response {
                return websocket::accept(request, {.origins = origins, .connection = quiet}, echo);
            }));
        };
        route("GET /same", std::vector<std::string>{});
        route("GET /listed", std::vector<std::string>{"https://example.com"});
        route("GET /any", std::nullopt);

        const tests::test_server server{router};
        const auto port = server.port();
        const auto origin = [&](std::string_view target, std::string_view value) -> std::uint16_t {
            return status_of(ask(port, upgrade_text(port, target, std::format("Origin: {}\r\n", value))));
        };

        EXPECT_EQ(origin("/same", std::format("http://127.0.0.1:{}", port)), 101);
        EXPECT_EQ(status_of(ask(port, upgrade_text(port, "/same", ""))), 101);
        EXPECT_EQ(origin("/same", "http://evil.example"), 403);
        EXPECT_EQ(origin("/same", "null"), 403);
        EXPECT_EQ(origin("/listed", "https://example.com"), 101);
        EXPECT_EQ(origin("/listed", "https://other.example"), 403);
        EXPECT_EQ(origin("/any", "http://evil.example"), 101);
    }

    TEST(websocket_client_server, requests_are_answered_400_426_or_a_bare_101_H9_H10_H12_H13) {
        http::router router;
        ASSERT_TRUE(router.route("GET /echo", [](http::request& request) -> http::response {
            return websocket::accept(request, {.connection = quiet}, echo);
        }));
        const tests::test_server server{router};
        const auto port = server.port();

        const auto upgraded =
            ask(port, upgrade_text(port, "/echo", "Sec-WebSocket-Extensions: permessage-deflate\r\n"));
        ASSERT_TRUE(upgraded) << upgraded.error();
        EXPECT_EQ(upgraded->status, http::status::switching_protocols);
        EXPECT_EQ(upgraded->headers.find("Upgrade"), "websocket");
        EXPECT_EQ(upgraded->headers.find("Connection"), "Upgrade");
        EXPECT_EQ(upgraded->headers.find("Sec-WebSocket-Accept"), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
        for (const std::string_view name : {
                 "Content-Length",
                 "Transfer-Encoding",
                 "Date",
                 "Sec-WebSocket-Extensions",
                 "Sec-WebSocket-Protocol",
             }) {
            EXPECT_FALSE(upgraded->headers.find(name)) << name;
        }

        const auto old_version = ask(port, upgrade_text(port, "/echo", "", "GET", "8"));
        ASSERT_TRUE(old_version) << old_version.error();
        EXPECT_EQ(old_version->status, http::status::upgrade_required);
        EXPECT_EQ(old_version->headers.find("Sec-WebSocket-Version"), "13");

        const auto plain = std::format("GET /echo HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", port);
        EXPECT_EQ(status_of(ask(port, plain)), 400);
        EXPECT_EQ(status_of(ask(port, upgrade_text(port, "/echo", "Sec-WebSocket-Extensions: ;\r\n"))), 400);
        EXPECT_EQ(status_of(ask(port, upgrade_text(port, "/echo", "", "HEAD"), "HEAD")), 400);
    }

    TEST(websocket_client_server, frames_right_behind_the_request_and_the_101_are_delivered_H3_H8) {
        http::router router;
        ASSERT_TRUE(router.route("GET /echo", [](http::request& request) -> http::response {
            return websocket::accept(request, {.connection = quiet}, echo);
        }));
        const tests::test_server server{router};
        const auto port = server.port();

        auto socket = tests::connect_to(port);
        ASSERT_TRUE(socket) << socket.error();
        const auto head_text = upgrade_text(port, "/echo", "");
        const auto early = tests::as_bytes(head_text);
        std::vector<std::byte> request{early.begin(), early.end()};
        const auto frame =
            tests::encode_frame(0x81, tests::as_bytes("early"), std::array<std::uint8_t, 4>{9, 8, 7, 6});
        request.insert(request.end(), frame.begin(), frame.end());
        for (auto rest = std::span<const std::byte>{request}; !rest.empty();) {
            const auto sent = socket->send(rest);
            ASSERT_TRUE(sent) << sent.error();
            rest = rest.subspan(*sent);
        }

        http::connection handshake{net::any_stream{std::move(*socket)}};
        http::response_head head;
        ASSERT_TRUE(handshake.read_head(head, "GET"));
        EXPECT_EQ(head.status, http::status::switching_protocols);
        auto released = std::move(handshake).release();
        auto client = websocket::connection::make(std::move(released.stream), std::move(released.buffered),
                                                  websocket::role::client, quiet);
        ASSERT_TRUE(client) << client.error();
        const auto echoed = client->receive();
        ASSERT_TRUE(echoed) << echoed.error();
        EXPECT_EQ(echoed->text(), "early");

        auto listener = tests::listen_locally();
        ASSERT_TRUE(listener) << listener.error();
        const auto local = listener->local_endpoint();
        ASSERT_TRUE(local) << local.error();

        std::jthread raw_server{[&] -> void {
            auto accepted = listener->accept();
            ASSERT_TRUE(accepted) << accepted.error();

            http::connection serving{std::move(*accepted)};
            http::request_head request_head;
            ASSERT_TRUE(serving.read_head(request_head));
            EXPECT_FALSE(serving.stale());

            const auto key = http::find_header(request_head.headers, "sec-websocket-key").value_or("");
            auto answer = std::format("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                                      "Connection: Upgrade\r\nSec-WebSocket-Accept: {}\r\n\r\n",
                                      websocket::accept_value(key).value_or(""));
            const auto behind = tests::encode_frame(0x81, tests::as_bytes("behind"));
            answer += tests::as_text(behind);

            auto& stream = serving.stream();
            for (auto rest = tests::as_bytes(answer); !rest.empty();) {
                const auto sent = stream.send(rest);
                ASSERT_TRUE(sent) << sent.error();
                rest = rest.subspan(*sent);
            }

            std::array<std::byte, 64> sink{};
            while (stream.receive(sink)) {
            }
        }};

        auto connected = websocket::connect(ws_url(local->port, "/"), {.connection = quiet});
        ASSERT_TRUE(connected) << connected.error();
        const auto behind = connected->receive();
        ASSERT_TRUE(behind) << behind.error();
        EXPECT_EQ(behind->text(), "behind");
    }

    TEST(websocket_client_server, a_refusal_is_handshake_rejected_with_its_status_H5) {
        http::router router;
        ASSERT_TRUE(router.route("GET /private", [](http::request&) -> http::response {
            return {.status = http::status::unauthorized};
        }));
        ASSERT_TRUE(
            router.route("GET /page", [](http::request&) -> http::response { return {.body = "page"}; }));
        const tests::test_server server{router};

        const auto refused = websocket::connect(ws_url(server.port(), "/private"));
        ASSERT_TRUE(tests::has_error(refused, websocket::error_code::handshake_rejected));
        EXPECT_EQ(refused.error().detail(), "server answered 401 Unauthorized");

        const auto page = websocket::connect(ws_url(server.port(), "/page"));
        ASSERT_TRUE(tests::has_error(page, websocket::error_code::handshake_rejected));
        EXPECT_EQ(page.error().detail(), "server answered 200 OK");

        EXPECT_TRUE(
            tests::has_error(websocket::connect(std::format("http://127.0.0.1:{}/page", server.port())),
                             std::errc::not_supported));
        EXPECT_TRUE(tests::has_error(
            websocket::connect(ws_url(server.port(), "/page"), {.headers = {{.name = "Host", .value = "x"}}}),
            std::errc::invalid_argument));
    }

    TEST(websocket_client_server, stop_closes_upgraded_connections_with_1001_and_run_returns) {
        http::router router;
        ASSERT_TRUE(router.route("GET /echo", [](http::request& request) -> http::response {
            return websocket::accept(request, {.connection = quiet}, echo);
        }));

        http::server server{router};
        const auto local = server.listen({.address = "127.0.0.1", .port = 0});
        ASSERT_TRUE(local) << local.error();
        std::jthread running{[&] -> void { EXPECT_TRUE(server.run()); }};

        std::vector<websocket::connection> clients;
        for (auto i = 0; i < 2; i++) {
            auto connection = websocket::connect(ws_url(local->port, "/echo"), {.connection = quiet});
            ASSERT_TRUE(connection) << connection.error();
            ASSERT_TRUE(connection->send("ready"));
            ASSERT_TRUE(connection->receive());
            clients.push_back(std::move(*connection));
        }

        std::vector<std::jthread> readers;
        readers.reserve(clients.size());
        for (auto& client : clients) {
            readers.emplace_back([&client] -> void {
                EXPECT_TRUE(tests::has_error(client.receive(), websocket::error_code::closed));
            });
        }

        const auto started = std::chrono::steady_clock::now();
        server.stop();
        running.join();
        EXPECT_LT(std::chrono::steady_clock::now() - started, 2s);

        readers.clear();
        for (const auto& client : clients) {
            EXPECT_EQ(client.close_status()->code, websocket::close_code::going_away);
        }
    }

    TEST(websocket_client_server, handler_errors_reach_on_error_and_the_peers_doing_does_not) {
        std::mutex mutex;
        std::vector<std::string> errors;

        {
            http::router router;
            ASSERT_TRUE(router.route("GET /fail", [](http::request& request) -> http::response {
                return websocket::accept(request, {.connection = quiet},
                                         [](websocket::connection&) -> std::expected<void, rei::error> {
                                             return std::unexpected(rei::error{
                                                 std::make_error_code(std::errc::invalid_argument), "boom"});
                                         });
            }));
            ASSERT_TRUE(router.route("GET /echo", [](http::request& request) -> http::response {
                return websocket::accept(request, {.connection = quiet}, echo);
            }));

            const tests::test_server server{router,
                                            {
                                                .on_error = [&](const rei::error& error) -> void {
                                                    const std::scoped_lock lock{mutex};
                                                    errors.push_back(error.detail());
                                                },
                                            }};

            auto failing = websocket::connect(ws_url(server.port(), "/fail"), {.connection = quiet});
            ASSERT_TRUE(failing) << failing.error();
            EXPECT_TRUE(tests::has_error(failing->receive(), websocket::error_code::closed));
            EXPECT_EQ(failing->close_status()->code, websocket::close_code::internal_error);

            auto closing = websocket::connect(ws_url(server.port(), "/echo"), {.connection = quiet});
            ASSERT_TRUE(closing) << closing.error();
            EXPECT_TRUE(closing->close());

            auto dropped = websocket::connect(ws_url(server.port(), "/echo"), {.connection = quiet});
            ASSERT_TRUE(dropped) << dropped.error();
            ASSERT_TRUE(dropped->send("x"));
            ASSERT_TRUE(dropped->receive());
        }

        const std::scoped_lock lock{mutex};
        EXPECT_EQ(errors, std::vector<std::string>{"boom"});
    }
} // namespace rei::net::tests
