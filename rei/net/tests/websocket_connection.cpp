#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <future>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/crypto/compression.hpp"
#include "rei/net/any_stream.hpp"
#include "rei/net/error_code.hpp"
#include "rei/net/socket.hpp"
#include "rei/net/tests/support.hpp"
#include "rei/net/tests/tls_support.hpp"
#include "rei/net/tls.hpp"
#include "rei/net/websocket.hpp"
#include "rei/net/websocket/connection.hpp"
#include "rei/net/websocket/error_code.hpp"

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

        struct connection_pair {
            websocket::connection client;
            websocket::connection server;
        };

        struct raw_peer {
            websocket::connection connection;
            net::socket peer;
        };

        auto make_pair(const websocket::connection_options& client_options = quiet,
                       const websocket::connection_options& server_options = quiet)
            -> std::expected<connection_pair, rei::error> {
            auto sockets = tests::make_tcp_pair();
            if (!sockets) {
                return std::unexpected(sockets.error());
            }

            auto client = websocket::connection::make(net::any_stream{std::move(sockets->client)}, {},
                                                      websocket::role::client, client_options);
            auto server = websocket::connection::make(net::any_stream{std::move(sockets->accepted)}, {},
                                                      websocket::role::server, server_options);
            if (!client || !server) {
                return std::unexpected(client ? server.error() : client.error());
            }

            return connection_pair{.client = std::move(*client), .server = std::move(*server)};
        }

        auto make_tls_connections(const websocket::connection_options& client_options = quiet)
            -> std::expected<connection_pair, rei::error> {
            auto streams = tests::make_tls_pair(tests::test_connector(), tests::test_acceptor());
            if (!streams) {
                return std::unexpected(streams.error());
            }

            auto client = websocket::connection::make(net::any_stream{std::move(streams->client)}, {},
                                                      websocket::role::client, client_options);
            auto server = websocket::connection::make(net::any_stream{std::move(streams->server)}, {},
                                                      websocket::role::server, quiet);
            if (!client || !server) {
                return std::unexpected(client ? server.error() : client.error());
            }

            return connection_pair{.client = std::move(*client), .server = std::move(*server)};
        }

        auto make_raw(websocket::role role, const websocket::connection_options& options = quiet)
            -> std::expected<raw_peer, rei::error> {
            auto sockets = tests::make_tcp_pair();
            if (!sockets) {
                return std::unexpected(sockets.error());
            }
            if (auto limited = sockets->accepted.set_timeout(5s); !limited) {
                return std::unexpected(limited.error());
            }

            auto made =
                websocket::connection::make(net::any_stream{std::move(sockets->client)}, {}, role, options);
            if (!made) {
                return std::unexpected(made.error());
            }

            return raw_peer{.connection = std::move(*made), .peer = std::move(sockets->accepted)};
        }

        auto write_raw(net::socket& socket, std::span<const std::byte> bytes)
            -> std::expected<void, rei::error> {
            while (!bytes.empty()) {
                const auto sent = socket.send(bytes);
                if (!sent) {
                    return std::unexpected(sent.error());
                }

                bytes = bytes.subspan(*sent);
            }

            return {};
        }

        auto close_payload(std::uint16_t code) -> std::string {
            return {static_cast<char>(code >> 8u), static_cast<char>(code & 0xFFu)};
        }

        auto close_code_of(const tests::websocket_frame& frame) -> std::uint16_t {
            if (frame.payload.size() < 2) {
                return 0;
            }

            return static_cast<std::uint16_t>((static_cast<std::uint8_t>(frame.payload[0]) << 8u) |
                                              static_cast<std::uint8_t>(frame.payload[1]));
        }

        auto text_of(const std::expected<websocket::message, rei::error>& message) -> std::string {
            return message ? std::string{message->text()} : std::string{"<failed>"};
        }

        auto uniform_payload(std::size_t size, std::uint8_t value) -> std::vector<std::byte> {
            return std::vector<std::byte>(size, static_cast<std::byte>(value));
        }
    } // namespace

    TEST(websocket_connection, echoes_text_and_binary_over_tcp_and_tls) {
        auto plain = make_pair();
        ASSERT_TRUE(plain) << plain.error();
        auto secure = make_tls_connections();
        ASSERT_TRUE(secure) << secure.error();

        const auto exercise = [](connection_pair& pair) -> void {
            ASSERT_TRUE(pair.client.send("hello"));
            const auto text = pair.server.receive();
            ASSERT_TRUE(text) << text.error();
            EXPECT_EQ(text->kind, websocket::kind::text);
            EXPECT_EQ(text->text(), "hello");

            const auto large = uniform_payload(200uz * 1024, 7);
            ASSERT_TRUE(pair.server.send(large));
            const auto binary = pair.client.receive();
            ASSERT_TRUE(binary) << binary.error();
            EXPECT_EQ(binary->kind, websocket::kind::binary);
            EXPECT_TRUE(std::ranges::equal(binary->bytes, large));

            std::jthread reader{[&] -> void {
                EXPECT_TRUE(tests::has_error(pair.server.receive(), websocket::error_code::closed));
            }};
            EXPECT_TRUE(pair.client.close(websocket::close_code::normal, "done"));
            reader.join();

            EXPECT_EQ(pair.server.close_status()->code, websocket::close_code::normal);
            EXPECT_EQ(pair.server.close_status()->reason, "done");
            EXPECT_EQ(pair.client.close_status()->code, websocket::close_code::normal);
            EXPECT_TRUE(tests::has_error(pair.client.send("late"), websocket::error_code::closed));
            EXPECT_TRUE(tests::has_error(pair.client.receive(), websocket::error_code::closed));
        };

        exercise(*plain);
        exercise(*secure);
    }

    TEST(websocket_connection, a_message_in_fragments_with_pings_between_arrives_whole_F9_P1_P3) {
        auto raw = make_raw(websocket::role::client);
        ASSERT_TRUE(raw) << raw.error();

        for (const auto& frame : {
                 tests::encode_frame(0x01, tests::as_bytes("Hel")),
                 tests::encode_frame(0x89, tests::as_bytes("1")),
                 tests::encode_frame(0x00, tests::as_bytes("lo, ")),
                 tests::encode_frame(0x89, tests::as_bytes("2")),
                 tests::encode_frame(0x80, tests::as_bytes("world")),
             }) {
            ASSERT_TRUE(write_raw(raw->peer, frame));
        }

        EXPECT_EQ(text_of(raw->connection.receive()), "Hello, world");

        for (const std::string_view payload : {"1", "2"}) {
            const auto pong = tests::read_frame(raw->peer);
            ASSERT_TRUE(pong) << pong.error();
            EXPECT_EQ(pong->first, 0x8A);
            EXPECT_EQ(pong->payload, payload);
        }
    }

    TEST(websocket_connection, a_ping_is_answered_while_the_application_waits_in_receive_P1) {
        auto raw = make_raw(websocket::role::client);
        ASSERT_TRUE(raw) << raw.error();

        std::atomic<bool> returned{false};
        std::jthread reader{[&] -> void {
            EXPECT_EQ(text_of(raw->connection.receive()), "done");
            returned = true;
        }};

        std::this_thread::sleep_for(20ms);
        ASSERT_TRUE(write_raw(raw->peer, tests::encode_frame(0x89, tests::as_bytes("x"))));
        const auto pong = tests::read_frame(raw->peer);
        ASSERT_TRUE(pong) << pong.error();
        EXPECT_EQ(pong->first, 0x8A);
        EXPECT_EQ(pong->payload, "x");
        EXPECT_FALSE(returned);

        ASSERT_TRUE(write_raw(raw->peer, tests::encode_frame(0x81, tests::as_bytes("done"))));
    }

    TEST(websocket_connection, a_pong_gets_between_the_frames_of_a_sender_in_a_loop) {
        auto raw = make_raw(websocket::role::client);
        ASSERT_TRUE(raw) << raw.error();
        auto& connection = raw->connection;

        std::jthread reader{[&] -> void { (void)connection.receive(); }};
        std::jthread flooding{[&](const std::stop_token& stopping) -> void {
            const auto payload = uniform_payload(64uz * 1024, 9);
            while (!stopping.stop_requested() && connection.send(payload)) {
            }
        }};

        for (auto frames = 0; frames < 8; frames++) {
            ASSERT_TRUE(tests::read_frame(raw->peer));
        }
        ASSERT_TRUE(write_raw(raw->peer, tests::encode_frame(0x89, tests::as_bytes("p"))));

        auto ponged = false;
        for (auto frames = 0; frames < 1000 && !ponged; frames++) {
            const auto frame = tests::read_frame(raw->peer);
            ASSERT_TRUE(frame) << frame.error();
            ponged = frame->first == 0x8A && frame->payload == "p";
        }
        EXPECT_TRUE(ponged);

        flooding.request_stop();
        ASSERT_TRUE(raw->peer.close());
    }

    TEST(websocket_connection, one_thread_sends_while_another_waits_in_receive) {
        auto plain = make_pair();
        ASSERT_TRUE(plain) << plain.error();
        auto secure = make_tls_connections();
        ASSERT_TRUE(secure) << secure.error();

        const auto exercise = [](connection_pair& pair) -> void {
            std::jthread reader{[&] -> void { EXPECT_EQ(text_of(pair.client.receive()), "to a"); }};

            std::this_thread::sleep_for(20ms);
            ASSERT_TRUE(pair.client.send("from b"));
            EXPECT_EQ(text_of(pair.server.receive()), "from b");
            ASSERT_TRUE(pair.server.send("to a"));
        };

        exercise(*plain);
        exercise(*secure);
    }

    TEST(websocket_connection, messages_from_eight_senders_arrive_whole_F11) {
        constexpr auto senders = 8;
        constexpr auto messages = 4;
        constexpr auto size = 150uz * 1024;

        auto pair = make_pair();
        ASSERT_TRUE(pair) << pair.error();

        {
            std::vector<std::jthread> threads;
            threads.reserve(senders);
            for (auto i = 0; i < senders; i++) {
                threads.emplace_back([&pair, i] -> void {
                    const auto payload = uniform_payload(size, static_cast<std::uint8_t>(i));
                    for (auto j = 0; j < messages; j++) {
                        if (i % 3 == 0) {
                            EXPECT_TRUE(pair->client.send(payload));
                        } else if (i % 3 == 1) {
                            auto sent = 0uz;
                            EXPECT_TRUE(pair->client.send(
                                websocket::kind::binary,
                                [&](std::span<std::byte> out) -> std::expected<std::size_t, rei::error> {
                                    const auto count = std::min(out.size(), size - sent);
                                    std::ranges::fill(out.first(count), static_cast<std::byte>(i));
                                    sent += count;
                                    return count;
                                }));
                        } else {
                            const auto third = std::span{payload}.first(size / 3);
                            EXPECT_TRUE(pair->client.send_chunk(websocket::kind::binary, third, false));
                            EXPECT_TRUE(pair->client.send_chunk(websocket::kind::binary, third, false));
                            EXPECT_TRUE(pair->client.send_chunk(
                                websocket::kind::binary, std::span{payload}.subspan(2 * (size / 3)), true));
                        }
                    }
                });
            }

            std::array<std::int32_t, senders> counts{};
            for (auto received = 0; received < senders * messages; received++) {
                const auto message = pair->server.receive();
                ASSERT_TRUE(message) << message.error();
                ASSERT_EQ(message->bytes.size(), size);

                const auto first = message->bytes.front();
                EXPECT_TRUE(std::ranges::all_of(message->bytes,
                                                [first](std::byte value) -> bool { return value == first; }));
                counts.at(std::to_integer<std::size_t>(first))++;
            }

            EXPECT_TRUE(
                std::ranges::all_of(counts, [](std::int32_t count) -> bool { return count == messages; }));
        }
    }

    TEST(websocket_connection, keepalive_fails_with_ping_timeout_against_a_silent_peer) {
        const auto started = std::chrono::steady_clock::now();
        auto raw =
            make_raw(websocket::role::client,
                     {.ping_interval = 50ms, .ping_timeout = 100ms, .close_timeout = 2s, .io_timeout = 5s});
        ASSERT_TRUE(raw) << raw.error();

        EXPECT_TRUE(tests::has_error(raw->connection.receive(), websocket::error_code::ping_timeout));
        const auto elapsed = std::chrono::steady_clock::now() - started;
        EXPECT_GE(elapsed, 150ms);
        EXPECT_LT(elapsed, 2s);
        EXPECT_FALSE(raw->connection.close_status());

        const auto ping = tests::read_frame(raw->peer);
        ASSERT_TRUE(ping) << ping.error();
        EXPECT_EQ(ping->first, 0x89);
        EXPECT_EQ(ping->payload.size(), 4u);

        const auto close = tests::read_frame(raw->peer);
        ASSERT_TRUE(close) << close.error();
        EXPECT_EQ(close->first, 0x88);
        EXPECT_EQ(close_code_of(*close), 1011);
        EXPECT_TRUE(tests::has_error(raw->connection.receive(), websocket::error_code::closed));
    }

    TEST(websocket_connection, keepalive_reads_a_waiting_answer_before_judging_the_pong_deadline) {
        auto raw =
            make_raw(websocket::role::client,
                     {.ping_interval = 50ms, .ping_timeout = 100ms, .close_timeout = 2s, .io_timeout = 5s});
        ASSERT_TRUE(raw) << raw.error();

        raw->connection.timeout(80ms);
        EXPECT_TRUE(tests::has_error(raw->connection.receive(), net::error_code::timed_out));

        const auto ping = tests::read_frame(raw->peer);
        ASSERT_TRUE(ping) << ping.error();
        ASSERT_EQ(ping->first, 0x89);
        ASSERT_TRUE(write_raw(raw->peer, tests::encode_frame(0x8A, tests::as_bytes(ping->payload))));

        std::this_thread::sleep_for(150ms);
        EXPECT_TRUE(tests::has_error(raw->connection.receive(), net::error_code::timed_out));
    }

    TEST(websocket_connection, the_drain_after_a_close_or_a_failure_stops_at_close_timeout) {
        for (const auto invalid : {false, true}) {
            auto raw = make_raw(websocket::role::server,
                                {.ping_interval = std::nullopt, .close_timeout = 200ms, .io_timeout = 5s});
            ASSERT_TRUE(raw) << raw.error();
            ASSERT_TRUE(raw->peer.set_timeout(100ms));

            const auto first = invalid ? tests::encode_frame(0x81, tests::as_bytes("unmasked"))
                                       : tests::encode_frame(0x88, tests::as_bytes(close_payload(1000)),
                                                             std::array<std::uint8_t, 4>{1, 2, 3, 4});
            ASSERT_TRUE(write_raw(raw->peer, first));

            std::jthread flooding{[&](const std::stop_token& stopping) -> void {
                const std::vector<std::byte> noise(4096, std::byte{0x42});
                while (!stopping.stop_requested()) {
                    (void)raw->peer.send(noise);
                }
            }};

            const auto started = std::chrono::steady_clock::now();
            EXPECT_TRUE(
                tests::has_error(raw->connection.receive(), invalid ? websocket::error_code::protocol_error
                                                                    : websocket::error_code::closed));
            EXPECT_LT(std::chrono::steady_clock::now() - started, 1s);
        }
    }

    TEST(websocket_connection, close_discards_a_message_partly_read_in_chunks) {
        auto pair = make_pair();
        ASSERT_TRUE(pair) << pair.error();

        ASSERT_TRUE(pair->client.send(uniform_payload(100, 5)));
        std::array<std::byte, 10> buffer{};
        const auto chunk = pair->server.receive_chunk(buffer);
        ASSERT_TRUE(chunk) << chunk.error();
        EXPECT_FALSE(chunk->last);

        std::jthread reader{[&] -> void {
            EXPECT_TRUE(tests::has_error(pair->client.receive(), websocket::error_code::closed));
        }};
        EXPECT_TRUE(pair->server.close());
        reader.join();

        EXPECT_TRUE(tests::has_error(pair->server.receive_chunk(buffer), websocket::error_code::closed));
        EXPECT_TRUE(tests::has_error(pair->server.receive_chunk({}), websocket::error_code::closed));
        EXPECT_TRUE(tests::has_error(pair->server.receive(), websocket::error_code::closed));
    }

    TEST(websocket_connection, keepalive_pings_answered_by_the_peer_keep_the_connection_open) {
        auto pair =
            make_pair({.ping_interval = 30ms, .ping_timeout = 150ms, .close_timeout = 2s, .io_timeout = 5s});
        ASSERT_TRUE(pair) << pair.error();

        std::jthread answering{[&] -> void { EXPECT_EQ(text_of(pair->server.receive()), "still here"); }};

        pair->client.timeout(300ms);
        EXPECT_TRUE(tests::has_error(pair->client.receive(), net::error_code::timed_out));
        EXPECT_TRUE(pair->client.send("still here"));
    }

    TEST(websocket_connection, close_from_another_thread_ends_a_waiting_reader_C2_C8) {
        auto pair = make_pair();
        ASSERT_TRUE(pair) << pair.error();

        std::jthread client_reader{[&] -> void {
            EXPECT_TRUE(tests::has_error(pair->client.receive(), websocket::error_code::closed));
        }};
        std::jthread server_reader{[&] -> void {
            EXPECT_TRUE(tests::has_error(pair->server.receive(), websocket::error_code::closed));
        }};

        std::this_thread::sleep_for(20ms);
        EXPECT_TRUE(pair->client.close(websocket::close_code::going_away, "bye"));
        client_reader.join();
        server_reader.join();

        EXPECT_EQ(pair->server.close_status()->code, websocket::close_code::going_away);
        EXPECT_EQ(pair->server.close_status()->reason, "bye");
        EXPECT_EQ(pair->client.close_status()->code, websocket::close_code::going_away);
        EXPECT_EQ(pair->client.close_status()->reason, "");
    }

    TEST(websocket_connection, close_gives_up_after_close_timeout_without_a_reply) {
        for (const auto with_reader : {true, false}) {
            auto raw = make_raw(websocket::role::client,
                                {.ping_interval = std::nullopt, .close_timeout = 100ms, .io_timeout = 5s});
            ASSERT_TRUE(raw) << raw.error();

            std::jthread reader;
            if (with_reader) {
                reader = std::jthread{[&] -> void {
                    EXPECT_TRUE(tests::has_error(raw->connection.receive(), websocket::error_code::closed));
                }};
                std::this_thread::sleep_for(20ms);
            }

            const auto started = std::chrono::steady_clock::now();
            EXPECT_TRUE(tests::has_error(raw->connection.close(), net::error_code::timed_out));
            const auto elapsed = std::chrono::steady_clock::now() - started;
            EXPECT_GE(elapsed, 100ms);
            EXPECT_LT(elapsed, 2s);
            if (reader.joinable()) {
                reader.join();
            }

            const auto close = tests::read_frame(raw->peer);
            ASSERT_TRUE(close) << close.error();
            EXPECT_EQ(close_code_of(*close), 1000);
            EXPECT_FALSE(raw->connection.close_status());
        }
    }

    TEST(websocket_connection, both_sides_closing_at_once_see_each_others_code_C9) {
        auto pair = make_pair();
        ASSERT_TRUE(pair) << pair.error();

        {
            std::jthread client_closing{[&] -> void {
                EXPECT_TRUE(pair->client.close(static_cast<websocket::close_code>(4001), "client"));
            }};
            std::jthread server_closing{[&] -> void {
                EXPECT_TRUE(pair->server.close(static_cast<websocket::close_code>(4002), "server"));
            }};
        }

        EXPECT_EQ(pair->client.close_status()->code, static_cast<websocket::close_code>(4002));
        EXPECT_EQ(pair->client.close_status()->reason, "server");
        EXPECT_EQ(pair->server.close_status()->code, static_cast<websocket::close_code>(4001));
        EXPECT_EQ(pair->server.close_status()->reason, "client");
    }

    TEST(websocket_connection, a_server_closes_tcp_at_once_and_a_client_waits_for_it_C6) {
        auto server = make_raw(websocket::role::server);
        ASSERT_TRUE(server) << server.error();

        auto close = tests::encode_frame(0x88, tests::as_bytes(close_payload(1000)),
                                         std::array<std::uint8_t, 4>{1, 2, 3, 4});
        ASSERT_TRUE(write_raw(server->peer, close));
        auto started = std::chrono::steady_clock::now();
        std::array<std::byte, 16> buffer{};
        {
            std::jthread receiving{[&] -> void {
                EXPECT_TRUE(tests::has_error(server->connection.receive(), websocket::error_code::closed));
            }};

            const auto echoed = tests::read_frame(server->peer);
            ASSERT_TRUE(echoed) << echoed.error();
            EXPECT_EQ(close_code_of(*echoed), 1000);
            EXPECT_TRUE(tests::has_error(server->peer.receive(buffer), net::error_code::connection_closed));
            EXPECT_LT(std::chrono::steady_clock::now() - started, 1s);
            ASSERT_TRUE(server->peer.close());
        }

        auto client = make_raw(websocket::role::client,
                               {.ping_interval = std::nullopt, .close_timeout = 200ms, .io_timeout = 5s});
        ASSERT_TRUE(client) << client.error();
        std::jthread replying{[&] -> void {
            const auto closing = tests::read_frame(client->peer);
            ASSERT_TRUE(closing) << closing.error();
            EXPECT_EQ(closing->first, 0x88);
            EXPECT_TRUE(
                write_raw(client->peer, tests::encode_frame(0x88, tests::as_bytes(close_payload(1000)))));
        }};

        started = std::chrono::steady_clock::now();
        EXPECT_TRUE(client->connection.close());
        EXPECT_GE(std::chrono::steady_clock::now() - started, 200ms);
        replying.join();
        EXPECT_TRUE(tests::has_error(client->peer.receive(buffer), net::error_code::connection_closed));
    }

    TEST(websocket_connection, a_message_over_the_limit_is_answered_with_1009_F12) {
        auto limits = quiet;
        limits.max_message_size = 1000;

        for (const auto chunked : {false, true}) {
            auto pair = make_pair(quiet, limits);
            ASSERT_TRUE(pair) << pair.error();

            std::jthread reader{[&] -> void {
                EXPECT_TRUE(tests::has_error(pair->client.receive(), websocket::error_code::closed));
            }};
            ASSERT_TRUE(pair->client.send(uniform_payload(2000, 1)));

            if (chunked) {
                std::array<std::byte, 100> buffer{};
                EXPECT_TRUE(tests::has_error(pair->server.receive_chunk(buffer),
                                             websocket::error_code::message_too_large));
            } else {
                EXPECT_TRUE(
                    tests::has_error(pair->server.receive(), websocket::error_code::message_too_large));
            }

            reader.join();
            EXPECT_EQ(pair->client.close_status()->code, websocket::close_code::message_too_big);
        }
    }

    TEST(websocket_connection, a_receive_timeout_leaves_the_connection_usable) {
        auto pair = make_pair();
        ASSERT_TRUE(pair) << pair.error();

        pair->server.timeout(50ms);
        EXPECT_EQ(pair->server.timeout(), 50ms);
        auto started = std::chrono::steady_clock::now();
        EXPECT_TRUE(tests::has_error(pair->server.receive(), net::error_code::timed_out));
        EXPECT_GE(std::chrono::steady_clock::now() - started, 50ms);

        ASSERT_TRUE(pair->client.send_chunk(websocket::kind::text, tests::as_bytes("half "), false));
        EXPECT_TRUE(tests::has_error(pair->server.receive(), net::error_code::timed_out));
        ASSERT_TRUE(pair->client.send_chunk(websocket::kind::text, tests::as_bytes("and half"), true));
        EXPECT_EQ(text_of(pair->server.receive()), "half and half");

        pair->server.timeout(std::nullopt);
        pair->server.deadline(std::chrono::steady_clock::now() + 50ms);
        started = std::chrono::steady_clock::now();
        EXPECT_TRUE(tests::has_error(pair->server.receive(), net::error_code::timed_out));
        EXPECT_GE(std::chrono::steady_clock::now() - started, 50ms);

        pair->server.deadline(std::nullopt);
        ASSERT_TRUE(pair->client.send("late"));
        EXPECT_EQ(text_of(pair->server.receive()), "late");
    }

    TEST(websocket_connection, a_send_with_a_timeout_skips_a_peer_that_is_behind_and_works_again_later) {
        auto pair = make_pair();
        ASSERT_TRUE(pair) << pair.error();

        const std::string text(1000, 'x');
        auto sent = 0uz;
        auto last = pair->client.send(text, 0ms);
        while (last && sent < 1'000'000) {
            sent++;
            last = pair->client.send(text, 0ms);
        }
        ASSERT_TRUE(tests::has_error(last, std::errc::resource_unavailable_try_again));

        std::jthread reader{[&] -> void {
            for (auto i = 0uz; i < sent; i++) {
                ASSERT_EQ(text_of(pair->server.receive()), text);
            }
            EXPECT_EQ(text_of(pair->server.receive()), "after");
        }};
        EXPECT_TRUE(pair->client.send("after", 1min));
    }

    TEST(websocket_connection, a_message_cut_by_its_timeout_ends_the_connection) {
        auto options = quiet;
        options.io_timeout = std::nullopt;
        auto plain = make_pair(options);
        ASSERT_TRUE(plain) << plain.error();
        auto secure = make_tls_connections(options);
        ASSERT_TRUE(secure) << secure.error();

        const auto large = uniform_payload(64uz * 1024 * 1024, 7);
        for (auto* const pair : {&*plain, &*secure}) {
            EXPECT_TRUE(tests::has_error(pair->client.send(large, 50ms), net::error_code::timed_out));
            EXPECT_TRUE(tests::has_error(pair->client.send("next"), websocket::error_code::closed));
        }
    }

    TEST(websocket_connection, a_send_with_a_timeout_does_not_wait_for_another_threads_message) {
        auto unlimited = quiet;
        unlimited.max_message_size = std::nullopt;
        auto pair = make_pair(quiet, unlimited);
        ASSERT_TRUE(pair) << pair.error();

        const auto large = uniform_payload(64uz * 1024 * 1024, 7);
        std::jthread sender{[&] -> void { EXPECT_TRUE(pair->client.send(large)); }};

        std::vector<std::byte> buffer(64uz * 1024);
        auto chunk = pair->server.receive_chunk(buffer);
        ASSERT_TRUE(chunk) << chunk.error();
        EXPECT_TRUE(
            tests::has_error(pair->client.send("skipped", 20ms), std::errc::resource_unavailable_try_again));

        auto received = chunk->size;
        while (chunk && !chunk->last) {
            chunk = pair->server.receive_chunk(buffer);
            received += chunk ? chunk->size : 0;
        }
        EXPECT_EQ(received, large.size());

        sender.join();
        ASSERT_TRUE(pair->client.send("next", 1min));
        EXPECT_EQ(text_of(pair->server.receive()), "next");
    }

    TEST(websocket_connection, a_stop_token_stops_a_waiting_reader_within_a_slice) {
        std::stop_source stopping;
        auto stoppable = quiet;
        stoppable.stop = stopping.get_token();

        auto pair = make_pair(quiet, stoppable);
        ASSERT_TRUE(pair) << pair.error();

        std::jthread client_reader{[&] -> void {
            EXPECT_TRUE(tests::has_error(pair->client.receive(), websocket::error_code::closed));
        }};
        std::chrono::steady_clock::time_point stopped;
        std::jthread server_reader{[&] -> void {
            EXPECT_TRUE(tests::has_error(pair->server.receive(), websocket::error_code::closed));
            stopped = std::chrono::steady_clock::now();
        }};

        std::this_thread::sleep_for(50ms);
        const auto requested = std::chrono::steady_clock::now();
        stopping.request_stop();
        server_reader.join();
        client_reader.join();

        EXPECT_LT(stopped - requested, 1s);
        EXPECT_EQ(pair->client.close_status()->code, websocket::close_code::going_away);
        EXPECT_TRUE(tests::has_error(pair->server.send("after"), websocket::error_code::closed));
    }

    TEST(websocket_connection, losing_tcp_without_a_close_frame_is_connection_closed_C10) {
        auto raw = make_raw(websocket::role::client);
        ASSERT_TRUE(raw) << raw.error();

        ASSERT_TRUE(raw->peer.close());
        EXPECT_TRUE(tests::has_error(raw->connection.receive(), net::error_code::connection_closed));
        EXPECT_FALSE(raw->connection.close_status());
        EXPECT_TRUE(tests::has_error(raw->connection.receive(), websocket::error_code::closed));
    }

    TEST(websocket_connection, a_close_frame_without_a_code_has_no_code_C8) {
        auto raw = make_raw(websocket::role::client);
        ASSERT_TRUE(raw) << raw.error();

        ASSERT_TRUE(write_raw(raw->peer, tests::encode_frame(0x88, {})));
        ASSERT_TRUE(raw->peer.shutdown(net::shutdown_mode::send));
        EXPECT_TRUE(tests::has_error(raw->connection.receive(), websocket::error_code::closed));
        ASSERT_TRUE(raw->connection.close_status());
        EXPECT_FALSE(raw->connection.close_status()->code);

        const auto reply = tests::read_frame(raw->peer);
        ASSERT_TRUE(reply) << reply.error();
        EXPECT_EQ(reply->first, 0x88);
        EXPECT_TRUE(reply->payload.empty());
    }

    TEST(websocket_connection, a_message_sent_whole_reads_in_chunks_and_chunks_read_whole) {
        auto pair = make_pair();
        ASSERT_TRUE(pair) << pair.error();

        std::vector<std::byte> payload(10000);
        for (auto i = 0uz; i < payload.size(); i++) {
            payload[i] = static_cast<std::byte>(i % 251);
        }

        ASSERT_TRUE(pair->client.send(payload));
        std::vector<std::byte> assembled;
        std::array<std::byte, 1000> buffer{};
        while (true) {
            const auto chunk = pair->server.receive_chunk(buffer);
            ASSERT_TRUE(chunk) << chunk.error();
            EXPECT_EQ(chunk->kind, websocket::kind::binary);
            EXPECT_TRUE(chunk->size > 0 || chunk->last);

            assembled.insert(assembled.end(), buffer.begin(),
                             buffer.begin() + static_cast<std::ptrdiff_t>(chunk->size));
            if (chunk->last) {
                break;
            }
        }
        EXPECT_EQ(assembled, payload);

        const auto whole = std::span{payload};
        ASSERT_TRUE(pair->client.send_chunk(websocket::kind::binary, whole.first(3000), false));
        ASSERT_TRUE(pair->client.send_chunk(websocket::kind::binary, whole.subspan(3000, 3000), false));
        ASSERT_TRUE(pair->client.send_chunk(websocket::kind::binary, whole.subspan(6000), true));
        const auto message = pair->server.receive();
        ASSERT_TRUE(message) << message.error();
        EXPECT_TRUE(std::ranges::equal(message->bytes, payload));
    }

    TEST(websocket_connection,
         text_chunks_may_end_inside_a_code_point_and_an_empty_message_is_one_last_chunk) {
        auto pair = make_pair();
        ASSERT_TRUE(pair) << pair.error();

        constexpr std::string_view text = "\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80";
        ASSERT_TRUE(pair->client.send(text));
        std::string received;
        std::array<std::byte, 1> single{};
        for (auto i = 0uz; i < text.size(); i++) {
            const auto chunk = pair->server.receive_chunk(single);
            ASSERT_TRUE(chunk) << chunk.error();
            EXPECT_EQ(chunk->kind, websocket::kind::text);
            EXPECT_EQ(chunk->size, 1u);
            EXPECT_EQ(chunk->last, i + 1 == text.size());
            received += tests::as_text(std::span{single}.first(chunk->size));
        }
        EXPECT_EQ(received, text);

        ASSERT_TRUE(pair->client.send(""));
        const auto empty = pair->server.receive_chunk(single);
        ASSERT_TRUE(empty) << empty.error();
        EXPECT_EQ(empty->kind, websocket::kind::text);
        EXPECT_EQ(empty->size, 0u);
        EXPECT_TRUE(empty->last);

        ASSERT_TRUE(pair->client.send_chunk(websocket::kind::text, tests::as_bytes("caf\xC3"), false));
        ASSERT_TRUE(pair->client.send_chunk(websocket::kind::text, tests::as_bytes("\xA9"), true));
        EXPECT_EQ(text_of(pair->server.receive()), "caf\xC3\xA9");
    }

    TEST(websocket_connection, receive_is_refused_while_a_message_is_partly_read_in_chunks) {
        auto pair = make_pair();
        ASSERT_TRUE(pair) << pair.error();

        std::array<std::byte, 10> buffer{};
        EXPECT_TRUE(tests::has_error(pair->server.receive_chunk({}), std::errc::invalid_argument));

        ASSERT_TRUE(pair->client.send(uniform_payload(25, 3)));
        ASSERT_TRUE(pair->client.send("next"));

        auto chunk = pair->server.receive_chunk(buffer);
        ASSERT_TRUE(chunk) << chunk.error();
        EXPECT_FALSE(chunk->last);
        EXPECT_TRUE(tests::has_error(pair->server.receive(), std::errc::invalid_argument));

        auto total = chunk->size;
        while (!chunk->last) {
            chunk = pair->server.receive_chunk(buffer);
            ASSERT_TRUE(chunk) << chunk.error();
            total += chunk->size;
        }
        EXPECT_EQ(total, 25u);
        EXPECT_EQ(text_of(pair->server.receive()), "next");
    }

    TEST(websocket_connection, readers_send_one_frame_per_fill_and_end_on_a_short_one) {
        auto raw = make_raw(websocket::role::client);
        ASSERT_TRUE(raw) << raw.error();
        auto& connection = raw->connection;

        auto calls = 0;
        ASSERT_TRUE(connection.send(websocket::kind::binary,
                                    [&](std::span<std::byte> out) -> std::expected<std::size_t, rei::error> {
                                        calls++;
                                        std::ranges::fill(out, std::byte{1});
                                        return calls <= 2 ? out.size() : 0;
                                    }));
        EXPECT_EQ(calls, 3);
        for (const auto first : {0x02, 0x00, 0x80}) {
            const auto frame = tests::read_frame(raw->peer);
            ASSERT_TRUE(frame) << frame.error();
            EXPECT_EQ(frame->first, first);
            EXPECT_EQ(frame->payload.size(), first == 0x80 ? 0u : 64uz * 1024);
        }

        calls = 0;
        ASSERT_TRUE(connection.send(websocket::kind::text,
                                    [&](std::span<std::byte> out) -> std::expected<std::size_t, rei::error> {
                                        calls++;
                                        std::ranges::copy(tests::as_bytes("short"), out.begin());
                                        return 5;
                                    }));
        EXPECT_EQ(calls, 1);
        auto frame = tests::read_frame(raw->peer);
        ASSERT_TRUE(frame) << frame.error();
        EXPECT_EQ(frame->first, 0x81);
        EXPECT_EQ(frame->payload, "short");

        EXPECT_TRUE(tests::has_error(
            connection.send(websocket::kind::binary,
                            [](std::span<std::byte>) -> std::expected<std::size_t, rei::error> {
                                return std::unexpected(
                                    rei::error{std::make_error_code(std::errc::io_error), "first"});
                            }),
            std::errc::io_error));
        ASSERT_TRUE(connection.send("still open"));
        frame = tests::read_frame(raw->peer);
        ASSERT_TRUE(frame) << frame.error();
        EXPECT_EQ(frame->payload, "still open");

        calls = 0;
        EXPECT_TRUE(tests::has_error(
            connection.send(websocket::kind::binary,
                            [&](std::span<std::byte> out) -> std::expected<std::size_t, rei::error> {
                                if (calls++ == 0) {
                                    return out.size();
                                }

                                return std::unexpected(
                                    rei::error{std::make_error_code(std::errc::io_error), "later"});
                            }),
            std::errc::io_error));
        frame = tests::read_frame(raw->peer);
        ASSERT_TRUE(frame) << frame.error();
        EXPECT_EQ(frame->first, 0x02);
        frame = tests::read_frame(raw->peer);
        ASSERT_TRUE(frame) << frame.error();
        EXPECT_EQ(frame->first, 0x88);
        EXPECT_EQ(close_code_of(*frame), 1011);
        EXPECT_TRUE(tests::has_error(connection.send("after"), websocket::error_code::closed));
    }

    TEST(websocket_connection, a_chunked_message_belongs_to_its_thread_until_the_last_chunk) {
        auto pair = make_pair();
        ASSERT_TRUE(pair) << pair.error();
        auto& client = pair->client;

        ASSERT_TRUE(client.send_chunk(websocket::kind::binary, tests::as_bytes("a"), false));

        std::atomic<bool> sent{false};
        std::jthread other{[&] -> void {
            EXPECT_TRUE(client.send("whole"));
            sent = true;
        }};

        std::this_thread::sleep_for(50ms);
        EXPECT_FALSE(sent);
        EXPECT_TRUE(tests::has_error(client.send("own"), std::errc::invalid_argument));
        EXPECT_TRUE(tests::has_error(client.send_chunk(websocket::kind::text, tests::as_bytes("b"), true),
                                     std::errc::invalid_argument));
        ASSERT_TRUE(client.send_chunk(websocket::kind::binary, tests::as_bytes("b"), true));
        other.join();
        EXPECT_TRUE(sent);

        const auto first = pair->server.receive();
        ASSERT_TRUE(first) << first.error();
        EXPECT_EQ(first->kind, websocket::kind::binary);
        EXPECT_EQ(first->text(), "ab");
        EXPECT_EQ(text_of(pair->server.receive()), "whole");
    }

    TEST(websocket_connection,
         invalid_text_in_a_first_chunk_is_refused_and_in_a_later_one_fails_the_connection) {
        auto raw = make_raw(websocket::role::client);
        ASSERT_TRUE(raw) << raw.error();
        auto& connection = raw->connection;

        EXPECT_TRUE(
            tests::has_error(connection.send_chunk(websocket::kind::text, tests::as_bytes("\xFF"), false),
                             std::errc::invalid_argument));
        EXPECT_TRUE(tests::has_error(connection.send("\xFF"), std::errc::invalid_argument));
        ASSERT_TRUE(connection.send("ok"));
        auto frame = tests::read_frame(raw->peer);
        ASSERT_TRUE(frame) << frame.error();
        EXPECT_EQ(frame->first, 0x81);
        EXPECT_EQ(frame->payload, "ok");

        ASSERT_TRUE(connection.send_chunk(websocket::kind::text, tests::as_bytes("fine"), false));
        EXPECT_TRUE(
            tests::has_error(connection.send_chunk(websocket::kind::text, tests::as_bytes("\xFF"), true),
                             std::errc::invalid_argument));
        frame = tests::read_frame(raw->peer);
        ASSERT_TRUE(frame) << frame.error();
        EXPECT_EQ(frame->first, 0x01);
        frame = tests::read_frame(raw->peer);
        ASSERT_TRUE(frame) << frame.error();
        EXPECT_EQ(close_code_of(*frame), 1011);
        EXPECT_TRUE(tests::has_error(connection.send("after"), websocket::error_code::closed));
    }

    TEST(websocket_connection, close_while_a_chunked_message_is_open_wakes_waiting_senders_with_closed) {
        auto pair = make_pair();
        ASSERT_TRUE(pair) << pair.error();
        auto& client = pair->client;

        std::jthread server_reader{[&] -> void {
            EXPECT_TRUE(tests::has_error(pair->server.receive(), websocket::error_code::closed));
        }};

        std::promise<void> opened;
        std::promise<void> closed;
        std::jthread chunking{[&] -> void {
            EXPECT_TRUE(client.send_chunk(websocket::kind::binary, tests::as_bytes("open"), false));
            opened.set_value();
            closed.get_future().wait();
            EXPECT_TRUE(
                tests::has_error(client.send_chunk(websocket::kind::binary, tests::as_bytes("end"), true),
                                 websocket::error_code::closed));
        }};

        opened.get_future().wait();
        std::jthread waiting{[&] -> void {
            EXPECT_TRUE(tests::has_error(client.send("never"), websocket::error_code::closed));
        }};

        std::this_thread::sleep_for(50ms);
        EXPECT_TRUE(client.close());
        closed.set_value();
        waiting.join();
        server_reader.join();
        EXPECT_EQ(pair->server.close_status()->code, websocket::close_code::normal);
    }

    TEST(websocket_connection, compressed_sends_keep_the_threshold_and_cut_chunks_into_64_kib_frames) {
        auto sockets = tests::make_tcp_pair();
        ASSERT_TRUE(sockets) << sockets.error();
        ASSERT_TRUE(sockets->accepted.set_timeout(5s));
        auto connection = websocket::connection::make(net::any_stream{std::move(sockets->client)}, {},
                                                      websocket::role::server, quiet, std::nullopt,
                                                      websocket::compression{});
        ASSERT_TRUE(connection) << connection.error();
        EXPECT_EQ(connection->compression(), websocket::compression{});
        auto& peer = sockets->accepted;

        auto unused = net::socket::make(net::communication_domain::ipv4, net::transport_protocol::tcp);
        ASSERT_TRUE(unused) << unused.error();
        EXPECT_TRUE(
            tests::has_error(websocket::connection::make(net::any_stream{std::move(*unused)}, {},
                                                         websocket::role::server, quiet, std::nullopt,
                                                         websocket::compression{.receive_window_bits = 7}),
                             std::errc::invalid_argument));

        ASSERT_TRUE(connection->send("short"));
        const auto plain = tests::read_frame(peer);
        ASSERT_TRUE(plain) << plain.error();
        EXPECT_EQ(plain->first, 0x81);
        EXPECT_EQ(plain->payload, "short");

        std::vector<std::byte> noise(200uz * 1024);
        auto seed = std::uint32_t{7};
        for (auto& unit : noise) {
            seed = (seed * 1664525u) + 1013904223u;
            unit = static_cast<std::byte>(seed >> 24u);
        }
        ASSERT_TRUE(connection->send_chunk(websocket::kind::binary, noise, true));

        auto inflater = crypto::decompressor<crypto::compression_format::deflate>::make();
        ASSERT_TRUE(inflater) << inflater.error();
        std::vector<std::byte> inflated;
        std::vector<std::uint8_t> firsts;
        while (firsts.empty() || (firsts.back() & 0x80u) == 0) {
            const auto frame = tests::read_frame(peer);
            ASSERT_TRUE(frame) << frame.error();
            firsts.push_back(frame->first);
            EXPECT_LE(frame->payload.size(), 65uz * 1024);
            ASSERT_TRUE(inflater->decompress_chunk(tests::as_bytes(frame->payload), inflated, std::nullopt));
        }
        ASSERT_TRUE(inflater->decompress_chunk(
            std::array{std::byte{0x00}, std::byte{0x00}, std::byte{0xFF}, std::byte{0xFF}}, inflated,
            std::nullopt));

        EXPECT_EQ(firsts.size(), 4u);
        EXPECT_EQ(firsts.front(), 0x42);
        EXPECT_TRUE(std::ranges::all_of(std::span{firsts}.subspan(1, firsts.size() - 2),
                                        [](std::uint8_t first) -> bool { return first == 0x00; }));
        EXPECT_EQ(firsts.back(), 0x80);
        EXPECT_EQ(inflated, noise);
    }
} // namespace rei::net::tests
