#include <array>
#include <chrono>
#include <cstddef>
#include <expected>
#include <format>
#include <system_error>
#include <thread>

#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>

#include "gtest/gtest.h"

#include "rei/net/error_code.hpp"
#include "rei/net/socket.hpp"
#include "rei/net/tests/support.hpp"

namespace rei::net::tests {
    using namespace std::chrono_literals;

    namespace {
        auto no_delay(const net::socket& socket) -> bool {
            int value{};
            socklen_t size = sizeof(value);

            return ::getsockopt(socket.native_handle(), IPPROTO_TCP, TCP_NODELAY, &value, &size) == 0 &&
                   value != 0;
        }
    } // namespace

    TEST(socket_tcp, accepted_pair_has_matching_endpoints_and_exchanges_data) {
        auto pair = tests::make_tcp_pair();
        ASSERT_TRUE(pair) << pair.error();
        EXPECT_EQ(pair->accepted.domain(), net::communication_domain::ipv4);
        EXPECT_EQ(pair->accepted.protocol(), net::transport_protocol::tcp);
        EXPECT_TRUE(no_delay(pair->client));
        EXPECT_TRUE(no_delay(pair->accepted));

        auto client_local = pair->client.local_endpoint();
        auto client_peer = pair->client.peer_endpoint();
        auto accepted_local = pair->accepted.local_endpoint();
        auto accepted_peer = pair->accepted.peer_endpoint();
        ASSERT_TRUE(client_local && client_peer && accepted_local && accepted_peer);
        EXPECT_EQ(*client_local, *accepted_peer);
        EXPECT_EQ(*client_peer, *accepted_local);
        EXPECT_EQ(*client_peer, pair->listener.local_endpoint().value());
        EXPECT_NE(client_local->port, 0);

        EXPECT_FALSE(pair->accepted.readable());

        auto sent = pair->client.send(tests::as_bytes("hello"));
        ASSERT_TRUE(sent) << sent.error();
        EXPECT_EQ(*sent, 5u);

        // What is left of a segment stays readable until it has been received.
        auto first = tests::receive_exactly(pair->accepted, 1);
        ASSERT_TRUE(first) << first.error();
        EXPECT_TRUE(pair->accepted.readable());

        auto received = tests::receive_exactly(pair->accepted, 4);
        ASSERT_TRUE(received) << received.error();
        EXPECT_EQ(*first + *received, "hello");
        EXPECT_FALSE(pair->accepted.readable());

        // An empty read must return 0 without blocking and without looking like a closed peer.
        auto empty = pair->accepted.receive({});
        ASSERT_TRUE(empty) << empty.error();
        EXPECT_EQ(*empty, 0u);
    }

    TEST(socket_tcp, ipv6_loopback_pair_exchanges_data) {
        auto pair = tests::make_tcp_pair(net::communication_domain::ipv6);
        if (!pair && (pair.error().code() == std::errc::address_family_not_supported ||
                      pair.error().code() == std::errc::address_not_available)) {
            GTEST_SKIP() << "host has no IPv6 loopback support: " << pair.error();
        }
        ASSERT_TRUE(pair) << pair.error();

        auto local = pair->accepted.local_endpoint();
        ASSERT_TRUE(local) << local.error();
        EXPECT_EQ(local->address, "::1");
        EXPECT_EQ(pair->accepted.domain(), net::communication_domain::ipv6);

        ASSERT_TRUE(pair->client.send(tests::as_bytes("hello")));
        auto received = tests::receive_exactly(pair->accepted, 5);
        ASSERT_TRUE(received) << received.error();
        EXPECT_EQ(*received, "hello");
    }

    TEST(socket_tcp, peer_close_reports_connection_closed) {
        auto pair = tests::make_tcp_pair();
        ASSERT_TRUE(pair) << pair.error();
        ASSERT_TRUE(pair->client.close());

        std::array<std::byte, 16> buffer{};
        auto received = pair->accepted.receive(buffer);
        ASSERT_TRUE(tests::has_error(received, net::error_code::connection_closed));
        EXPECT_EQ(received.error().code(), std::errc::not_connected);
        EXPECT_TRUE(pair->accepted.readable());

        // The reset answering the first send may arrive after that send returned, so allow a few
        // attempts. Without MSG_NOSIGNAL this would kill the process instead of failing.
        std::expected<std::size_t, rei::error> sent;
        for (auto _ = 0; _ < 50 && (sent = pair->accepted.send(tests::as_bytes("late"))); _++) {
            std::this_thread::sleep_for(1ms);
        }
        EXPECT_TRUE(tests::has_error(sent, net::error_code::connection_closed));
    }

    TEST(socket_tcp, shutdown_send_half_closes_without_closing_the_socket) {
        auto pair = tests::make_tcp_pair();
        ASSERT_TRUE(pair) << pair.error();
        ASSERT_TRUE(pair->client.shutdown(net::shutdown_mode::send));
        EXPECT_TRUE(pair->client.is_open());

        std::array<std::byte, 16> buffer{};
        EXPECT_TRUE(tests::has_error(pair->accepted.receive(buffer), net::error_code::connection_closed));

        ASSERT_TRUE(pair->accepted.send(tests::as_bytes("reply")));
        auto reply = tests::receive_exactly(pair->client, 5);
        ASSERT_TRUE(reply) << reply.error();
        EXPECT_EQ(*reply, "reply");

        EXPECT_TRUE(pair->client.close());
        EXPECT_FALSE(pair->client.is_open());
    }

    TEST(socket_tcp, shutdown_of_both_sides_after_the_peers_end_of_stream_still_ends_ours) {
        auto pair = tests::make_tcp_pair();
        ASSERT_TRUE(pair) << pair.error();
        ASSERT_TRUE(pair->client.set_timeout(5s));
        ASSERT_TRUE(pair->accepted.set_timeout(5s));

        std::array<std::byte, 16> buffer{};
        ASSERT_TRUE(pair->accepted.shutdown(net::shutdown_mode::send));
        ASSERT_TRUE(tests::has_error(pair->client.receive(buffer), net::error_code::connection_closed));

        EXPECT_TRUE(pair->client.shutdown(net::shutdown_mode::both));

        const auto started = std::chrono::steady_clock::now();
        EXPECT_TRUE(tests::has_error(pair->accepted.receive(buffer), net::error_code::connection_closed));
        EXPECT_LT(std::chrono::steady_clock::now() - started, 1s);
    }

    TEST(socket_tcp, connect_to_a_port_without_listener_is_refused) {
        // Closing a bound socket frees its port, so a connect there is reset. A bound socket that
        // never listens isn't enough: macOS silently drops the SYN instead of refusing it.
        auto closed = net::socket::make(net::communication_domain::ipv4, net::transport_protocol::tcp);
        ASSERT_TRUE(closed) << closed.error();
        ASSERT_TRUE(closed->bind(tests::loopback(net::communication_domain::ipv4)));
        auto target = closed->local_endpoint();
        ASSERT_TRUE(target) << target.error();
        ASSERT_TRUE(closed->close());

        auto blocking = net::socket::make(net::communication_domain::ipv4, net::transport_protocol::tcp);
        ASSERT_TRUE(blocking) << blocking.error();
        EXPECT_TRUE(tests::has_error(blocking->connect(*target), std::errc::connection_refused));

        auto timed = net::socket::make(net::communication_domain::ipv4, net::transport_protocol::tcp);
        ASSERT_TRUE(timed) << timed.error();
        ASSERT_TRUE(timed->set_timeout(1s));
        const auto refused = timed->connect(*target);
        ASSERT_TRUE(tests::has_error(refused, std::errc::connection_refused));
        EXPECT_EQ(refused.error().detail(),
                  std::format("failed to connect socket to [127.0.0.1]:{}", target->port));

        // A timed connect to a live listener leaves a usable blocking connection behind.
        auto listener = net::socket::make(net::communication_domain::ipv4, net::transport_protocol::tcp);
        ASSERT_TRUE(listener) << listener.error();
        ASSERT_TRUE(listener->bind(tests::loopback(net::communication_domain::ipv4)));
        ASSERT_TRUE(listener->listen());

        auto client = net::socket::make(net::communication_domain::ipv4, net::transport_protocol::tcp);
        ASSERT_TRUE(client) << client.error();
        ASSERT_TRUE(client->set_timeout(1s));
        ASSERT_TRUE(client->connect(listener->local_endpoint().value()));

        auto accepted = listener->accept();
        ASSERT_TRUE(accepted) << accepted.error();
        ASSERT_TRUE(client->send(tests::as_bytes("ping")));

        auto received = tests::receive_exactly(*accepted, 4);
        ASSERT_TRUE(received) << received.error();
        EXPECT_EQ(*received, "ping");

        // Non-blocking sockets ignore timeouts, so timing out here shows connect restored blocking mode.
        std::array<std::byte, 4> buffer{};
        ASSERT_TRUE(client->set_timeout(20ms));
        EXPECT_TRUE(tests::has_error(client->receive(buffer), net::error_code::timed_out));
    }
} // namespace rei::net::tests
