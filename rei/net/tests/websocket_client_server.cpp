#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <latch>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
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

        auto chunk_echo(websocket::connection& connection) -> std::expected<void, rei::error> {
            std::array<std::byte, 1000> buffer{};
            while (true) {
                const auto chunk = connection.receive_chunk(buffer);
                if (!chunk) {
                    return std::unexpected(chunk.error());
                }

                if (auto sent =
                        connection.send_chunk(chunk->kind, std::span{buffer}.first(chunk->size), chunk->last);
                    !sent) {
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

        std::mutex mutex;
        std::vector<std::string> refused;
        std::optional<tests::test_server> server{
            std::in_place,
            router,
            http::server_options{
                .on_response = [&](const http::server_response& answered) -> void {
                    if (answered.status == http::status::forbidden) {
                        const std::scoped_lock lock{mutex};
                        refused.emplace_back(answered.target.value_or(""));
                    }
                },
            },
        };
        const auto port = server->port();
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

        server.reset();
        std::ranges::sort(refused);
        EXPECT_EQ(refused, (std::vector<std::string>{"/listed", "/same", "/same"}));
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

    TEST(websocket_client_server, stop_timeout_ends_a_connection_whose_peer_never_answers_the_close) {
        std::latch opened{1};
        std::atomic<std::int32_t> reports{};

        http::router router;
        ASSERT_TRUE(router.route("GET /echo", [&](http::request& request) -> http::response {
            auto patient = quiet;
            patient.close_timeout = 20s;
            patient.io_timeout = 20s;

            return websocket::accept(
                request, {.connection = patient},
                [&](websocket::connection& connection) -> std::expected<void, rei::error> {
                    opened.count_down();
                    return echo(connection);
                });
        }));

        std::optional<test_server> server{
            std::in_place, router,
            http::server_options{
                .stop_timeout = 500ms,
                .on_error = [&](const http::server_error&) -> void { reports++; },
            }};
        auto silent = connect_to(server->port());
        ASSERT_TRUE(silent) << silent.error();
        ASSERT_TRUE(silent->send(tests::as_bytes(upgrade_text(server->port(), "/echo", ""))));
        opened.wait();

        const auto started = std::chrono::steady_clock::now();
        server.reset();
        EXPECT_LT(std::chrono::steady_clock::now() - started, 10s);
        EXPECT_EQ(reports, 0);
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
                                                .on_error = [&](const http::server_error& failed) -> void {
                                                    const std::scoped_lock lock{mutex};
                                                    errors.push_back(failed.error.detail());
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

    TEST(websocket_client_server, a_throwing_handler_closes_with_1011_and_the_server_goes_on) {
        std::mutex mutex;
        std::vector<std::string> errors;

        {
            http::router router;
            ASSERT_TRUE(router.route("GET /throw", [](http::request& request) -> http::response {
                return websocket::accept(request, {.connection = quiet},
                                         [](websocket::connection&) -> std::expected<void, rei::error> {
                                             throw std::runtime_error{"boom"};
                                         });
            }));
            ASSERT_TRUE(router.route("GET /echo", [](http::request& request) -> http::response {
                return websocket::accept(request, {.connection = quiet}, echo);
            }));

            const tests::test_server server{router,
                                            {
                                                .on_error = [&](const http::server_error& failed) -> void {
                                                    const std::scoped_lock lock{mutex};
                                                    errors.push_back(failed.error.detail());
                                                },
                                            }};

            auto failing = websocket::connect(ws_url(server.port(), "/throw"), {.connection = quiet});
            ASSERT_TRUE(failing) << failing.error();
            EXPECT_TRUE(tests::has_error(failing->receive(), websocket::error_code::closed));
            ASSERT_TRUE(failing->close_status());
            EXPECT_EQ(failing->close_status()->code, websocket::close_code::internal_error);

            auto echoing = websocket::connect(ws_url(server.port(), "/echo"), {.connection = quiet});
            ASSERT_TRUE(echoing) << echoing.error();
            ASSERT_TRUE(echoing->send("hello"));
            EXPECT_EQ(echoing->receive().transform(&websocket::message::text), "hello");
            EXPECT_TRUE(echoing->close());
        }

        const std::scoped_lock lock{mutex};
        EXPECT_EQ(errors, std::vector<std::string>{"boom"});
    }

    TEST(websocket_client_server,
         compressed_messages_echo_through_every_send_and_receive_call_over_ws_and_wss) {
        http::router router;
        ASSERT_TRUE(router.route("GET /echo", [](http::request& request) -> http::response {
            return websocket::accept(request, {.compression = websocket::compression{}, .connection = quiet},
                                     echo);
        }));
        ASSERT_TRUE(router.route("GET /chunks", [](http::request& request) -> http::response {
            return websocket::accept(request, {.compression = websocket::compression{}, .connection = quiet},
                                     chunk_echo);
        }));

        const tests::test_server plain{router};
        const tests::test_server secure{router, {.tls = tests::test_acceptor()}};

        std::string text;
        for (auto i = 0; i < 300; i++) {
            text += std::format("message {} of a compressed conversation; ", i);
        }
        std::vector<std::byte> binary(150uz * 1024);
        for (auto i = 0uz; i < binary.size(); i++) {
            binary[i] = static_cast<std::byte>((i * i) % 251);
        }

        for (const auto& [url, tls] : {
                 std::pair{ws_url(plain.port(), "/echo"), std::optional<tls::connector>{}},
                 std::pair{ws_url(plain.port(), "/chunks"), std::optional<tls::connector>{}},
                 std::pair{ws_url(secure.port(), "/echo", true), std::optional{tests::test_connector()}},
                 std::pair{ws_url(secure.port(), "/chunks", true), std::optional{tests::test_connector()}},
             }) {
            auto connection = websocket::connect(
                url, {.compression = websocket::compression{}, .tls = tls, .connection = quiet});
            ASSERT_TRUE(connection) << connection.error();
            EXPECT_EQ(connection->compression(), websocket::compression{}) << url;

            ASSERT_TRUE(connection->send(text));
            EXPECT_EQ(connection->receive().transform(&websocket::message::text), text) << url;

            ASSERT_TRUE(connection->send("hi"));
            EXPECT_EQ(connection->receive().transform(&websocket::message::text), "hi") << url;

            ASSERT_TRUE(connection->send(binary));
            const auto whole = connection->receive();
            ASSERT_TRUE(whole) << whole.error();
            EXPECT_TRUE(std::ranges::equal(whole->bytes, binary)) << url;

            auto offset = 0uz;
            ASSERT_TRUE(
                connection->send(websocket::kind::binary,
                                 [&](std::span<std::byte> out) -> std::expected<std::size_t, rei::error> {
                                     const auto count = std::min(out.size(), binary.size() - offset);
                                     std::ranges::copy(std::span{binary}.subspan(offset, count), out.begin());
                                     offset += count;
                                     return count;
                                 }));
            std::vector<std::byte> pieces;
            std::array<std::byte, 4096> buffer{};
            for (auto last = false; !last;) {
                const auto chunk = connection->receive_chunk(buffer);
                ASSERT_TRUE(chunk) << chunk.error();
                const auto received = std::span{buffer}.first(chunk->size);
                pieces.insert(pieces.end(), received.begin(), received.end());
                last = chunk->last;
            }
            EXPECT_EQ(pieces, binary) << url;

            const auto half = text.size() / 2;
            ASSERT_TRUE(
                connection->send_chunk(websocket::kind::text, tests::as_bytes(text).first(half), false));
            ASSERT_TRUE(
                connection->send_chunk(websocket::kind::text, tests::as_bytes(text).subspan(half), false));
            ASSERT_TRUE(connection->send_chunk(websocket::kind::text, {}, true));
            EXPECT_EQ(connection->receive().transform(&websocket::message::text), text) << url;

            EXPECT_TRUE(connection->close());
        }
    }

    TEST(websocket_client_server, compression_is_agreed_only_when_both_sides_want_it_rfc_7692_5) {
        http::router router;
        ASSERT_TRUE(router.route("GET /compressing", [](http::request& request) -> http::response {
            return websocket::accept(request, {.compression = websocket::compression{}, .connection = quiet},
                                     echo);
        }));
        ASSERT_TRUE(router.route("GET /plain", [](http::request& request) -> http::response {
            return websocket::accept(request, {.connection = quiet}, echo);
        }));
        ASSERT_TRUE(router.route("GET /misconfigured", [](http::request& request) -> http::response {
            return websocket::accept(
                request, {.compression = websocket::compression{.send_window_bits = 20}, .connection = quiet},
                echo);
        }));
        const tests::test_server server{router};
        const auto port = server.port();

        const auto chrome = ask(
            port, upgrade_text(port, "/compressing",
                               "Sec-WebSocket-Extensions: permessage-deflate; client_max_window_bits\r\n"));
        ASSERT_TRUE(chrome) << chrome.error();
        EXPECT_EQ(chrome->status, http::status::switching_protocols);
        EXPECT_EQ(chrome->headers.find("Sec-WebSocket-Extensions"), "permessage-deflate");

        const auto declined =
            ask(port, upgrade_text(port, "/compressing", "Sec-WebSocket-Extensions: foo\r\n"));
        ASSERT_TRUE(declined) << declined.error();
        EXPECT_EQ(declined->status, http::status::switching_protocols);
        EXPECT_FALSE(declined->headers.find("Sec-WebSocket-Extensions"));

        auto uncompressed = websocket::connect(
            ws_url(port, "/plain"), {.compression = websocket::compression{}, .connection = quiet});
        ASSERT_TRUE(uncompressed) << uncompressed.error();
        EXPECT_FALSE(uncompressed->compression());
        ASSERT_TRUE(uncompressed->send(std::string(1000, 'x')));
        EXPECT_EQ(uncompressed->receive().transform(&websocket::message::text), std::string(1000, 'x'));

        auto unasked = websocket::connect(ws_url(port, "/compressing"), {.connection = quiet});
        ASSERT_TRUE(unasked) << unasked.error();
        EXPECT_FALSE(unasked->compression());

        const websocket::compression narrow_receive{
            .receive_window_bits = 9,
            .receive_context_takeover = false,
        };
        auto narrow = websocket::connect(ws_url(port, "/compressing"),
                                         {.compression = narrow_receive, .connection = quiet});
        ASSERT_TRUE(narrow) << narrow.error();
        EXPECT_EQ(narrow->compression(), narrow_receive);
        ASSERT_TRUE(narrow->send(std::string(1000, 'y')));
        EXPECT_EQ(narrow->receive().transform(&websocket::message::text), std::string(1000, 'y'));

        const auto misconfigured = ask(port, upgrade_text(port, "/misconfigured", ""));
        ASSERT_TRUE(misconfigured) << misconfigured.error();
        EXPECT_EQ(misconfigured->status, http::status::internal_server_error);

        for (const auto& wanted : {
                 websocket::compression{.level = 10},
                 websocket::compression{.send_window_bits = 16},
                 websocket::compression{.receive_window_bits = 3},
             }) {
            EXPECT_TRUE(
                tests::has_error(websocket::connect("ws://127.0.0.1:1/nobody", {.compression = wanted}),
                                 std::errc::invalid_argument));
        }
    }
} // namespace rei::net::tests
