#include <array>
#include <chrono>
#include <cstddef>
#include <optional>
#include <system_error>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

#include "rei/net/error_code.hpp"
#include "rei/net/socket.hpp"
#include "rei/net/tests/support.hpp"

namespace rei::net::tests {
    using namespace std::chrono_literals;

    TEST(socket_timeout, blocking_operations_time_out_after_the_configured_delay) {
        auto listener = net::socket::make(net::communication_domain::ipv4, net::transport_protocol::tcp);
        ASSERT_TRUE(listener) << listener.error();
        ASSERT_TRUE(listener->bind(loopback(net::communication_domain::ipv4)));
        ASSERT_TRUE(listener->listen());

        EXPECT_TRUE(has_error(listener->set_timeout(-1ms), std::errc::invalid_argument));
        ASSERT_TRUE(listener->set_timeout(50ms));
        EXPECT_EQ(listener->timeout(), 50ms);

        auto started = std::chrono::steady_clock::now();
        auto nobody = listener->accept();
        ASSERT_TRUE(has_error(nobody, net::error_code::timed_out));
        EXPECT_EQ(nobody.error().code(), std::errc::timed_out);
        EXPECT_GE(std::chrono::steady_clock::now() - started, 50ms);

        auto client = net::socket::make(net::communication_domain::ipv4, net::transport_protocol::tcp);
        ASSERT_TRUE(client) << client.error();
        ASSERT_TRUE(client->connect(listener->local_endpoint().value()));

        auto accepted = listener->accept();
        ASSERT_TRUE(accepted) << accepted.error();
        EXPECT_FALSE(accepted->timeout().has_value());

        ASSERT_TRUE(accepted->set_timeout(50ms));
        std::array<std::byte, 16> buffer{};
        started = std::chrono::steady_clock::now();
        EXPECT_TRUE(has_error(accepted->receive(buffer), net::error_code::timed_out));
        EXPECT_GE(std::chrono::steady_clock::now() - started, 50ms);

        ASSERT_TRUE(accepted->set_timeout(std::nullopt));
        EXPECT_FALSE(accepted->timeout().has_value());
    }

    TEST(socket_timeout, a_deadline_ends_a_receive_whose_peer_keeps_sending) {
        auto pair = make_tcp_pair();
        ASSERT_TRUE(pair) << pair.error();

        std::jthread peer{[&](const std::stop_token& stopping) -> void {
            while (!stopping.stop_requested() && pair->client.send(as_bytes("x"))) {
                std::this_thread::sleep_for(5ms);
            }
        }};

        ASSERT_TRUE(pair->accepted.set_timeout(std::chrono::milliseconds::max()));
        const auto started = std::chrono::steady_clock::now();
        pair->accepted.set_deadline(started + 100ms);
        EXPECT_EQ(pair->accepted.deadline(), started + 100ms);

        EXPECT_TRUE(has_error(receive_exactly(pair->accepted, 1000), net::error_code::timed_out));
        const auto elapsed = std::chrono::steady_clock::now() - started;
        EXPECT_GE(elapsed, 100ms);
        EXPECT_LT(elapsed, 2s);

        std::array<std::byte, 16> buffer{};
        std::this_thread::sleep_for(20ms);
        EXPECT_TRUE(has_error(pair->accepted.receive(buffer), net::error_code::timed_out));

        pair->accepted.set_deadline(std::nullopt);
        EXPECT_TRUE(pair->accepted.receive(buffer));
    }

    TEST(socket_timeout, a_passed_deadline_fails_a_receive_even_with_bytes_waiting) {
        auto pair = make_tcp_pair();
        ASSERT_TRUE(pair) << pair.error();

        ASSERT_TRUE(pair->client.send(as_bytes("late")));
        ASSERT_TRUE(pair->accepted.wait_readable(std::nullopt));

        std::array<std::byte, 16> buffer{};
        pair->accepted.set_deadline(std::chrono::steady_clock::now() - 1ms);
        EXPECT_TRUE(has_error(pair->accepted.receive(buffer), net::error_code::timed_out));
        EXPECT_TRUE(has_error(pair->accepted.send(as_bytes("x")), net::error_code::timed_out));

        pair->accepted.set_deadline(std::nullopt);
        auto received = receive_exactly(pair->accepted, 4);
        ASSERT_TRUE(received) << received.error();
        EXPECT_EQ(*received, "late");
    }

    TEST(socket_timeout, a_connect_past_its_deadline_names_the_address) {
        auto socket = net::socket::make(net::communication_domain::ipv4, net::transport_protocol::tcp);
        ASSERT_TRUE(socket) << socket.error();

        socket->set_deadline(std::chrono::steady_clock::now() - 1ms);
        const auto late = socket->connect({.address = "127.0.0.1", .port = 80});
        ASSERT_TRUE(has_error(late, net::error_code::timed_out));
        EXPECT_EQ(late.error().detail(), "failed to connect socket to [127.0.0.1]:80");
    }

    TEST(socket_timeout, waits_for_readiness_end_at_their_deadline_or_when_bytes_arrive) {
        auto pair = make_tcp_pair();
        ASSERT_TRUE(pair) << pair.error();

        auto started = std::chrono::steady_clock::now();
        EXPECT_TRUE(has_error(pair->accepted.wait_readable(started + 50ms), net::error_code::timed_out));
        EXPECT_GE(std::chrono::steady_clock::now() - started, 50ms);

        started = std::chrono::steady_clock::now();
        EXPECT_TRUE(pair->accepted.wait_writable(started + 5s));
        EXPECT_LT(std::chrono::steady_clock::now() - started, 1s);

        ASSERT_TRUE(pair->client.send(as_bytes("x")));
        ASSERT_TRUE(pair->accepted.wait_readable(std::nullopt));
        EXPECT_TRUE(pair->accepted.wait_readable(std::chrono::steady_clock::now() - 1ms));

        auto received = receive_exactly(pair->accepted, 1);
        ASSERT_TRUE(received) << received.error();
        EXPECT_EQ(*received, "x");

        ASSERT_TRUE(pair->client.close());
        EXPECT_TRUE(has_error(pair->client.wait_readable(std::nullopt), std::errc::bad_file_descriptor));
        EXPECT_TRUE(has_error(pair->client.wait_writable(std::nullopt), std::errc::bad_file_descriptor));
    }

    TEST(socket_timeout, a_wait_without_a_deadline_ends_for_a_later_send_or_a_shutdown) {
        auto pair = make_tcp_pair();
        ASSERT_TRUE(pair) << pair.error();

        std::jthread sender{[&] -> void {
            std::this_thread::sleep_for(50ms);
            (void)pair->client.send(as_bytes("x"));
        }};
        auto started = std::chrono::steady_clock::now();
        ASSERT_TRUE(pair->accepted.wait_readable(std::nullopt));
        EXPECT_GE(std::chrono::steady_clock::now() - started, 50ms);
        sender.join();

        auto received = receive_exactly(pair->accepted, 1);
        ASSERT_TRUE(received) << received.error();

        std::jthread closer{[&] -> void {
            std::this_thread::sleep_for(50ms);
            (void)pair->accepted.shutdown(net::shutdown_mode::both);
        }};
        started = std::chrono::steady_clock::now();
        ASSERT_TRUE(pair->accepted.wait_readable(std::nullopt));
        EXPECT_LT(std::chrono::steady_clock::now() - started, 2s);
        closer.join();

        std::array<std::byte, 16> buffer{};
        EXPECT_TRUE(has_error(pair->accepted.receive(buffer), net::error_code::connection_closed));
    }

    TEST(socket_timeout, wait_writable_times_out_while_the_peer_reads_nothing) {
        auto pair = make_tcp_pair();
        ASSERT_TRUE(pair) << pair.error();
        ASSERT_TRUE(pair->client.set_non_blocking(true));

        const std::vector<std::byte> chunk(64uz * 1024);
        const auto give_up = std::chrono::steady_clock::now() + 10s;
        auto queued = 0uz;
        auto started = std::chrono::steady_clock::now();
        auto writable = pair->client.wait_writable(started + 50ms);
        while (writable && started < give_up) {
            while (true) {
                const auto sent = pair->client.send(chunk);
                if (!sent) {
                    ASSERT_TRUE(has_error(sent, std::errc::resource_unavailable_try_again));
                    break;
                }

                queued += *sent;
            }

            started = std::chrono::steady_clock::now();
            writable = pair->client.wait_writable(started + 50ms);
        }

        EXPECT_TRUE(has_error(writable, net::error_code::timed_out));
        EXPECT_GE(std::chrono::steady_clock::now() - started, 50ms);

        std::jthread reader{[&] -> void { (void)receive_exactly(pair->accepted, queued); }};
        EXPECT_TRUE(pair->client.wait_writable(std::nullopt));
    }

    TEST(socket_timeout, a_send_times_out_while_the_peer_reads_nothing) {
        auto pair = make_tcp_pair();
        ASSERT_TRUE(pair) << pair.error();
        ASSERT_TRUE(pair->client.set_timeout(50ms));

        const std::vector<std::byte> chunk(1024uz * 1024);
        auto queued = 0uz;
        auto sent = pair->client.send(chunk);
        while (sent) {
            queued += *sent;
            sent = pair->client.send(chunk);
        }
        EXPECT_TRUE(has_error(sent, net::error_code::timed_out));

        ASSERT_TRUE(pair->client.set_timeout(std::nullopt));
        std::jthread reader{[&] -> void { (void)receive_exactly(pair->accepted, queued + 1); }};
        EXPECT_TRUE(pair->client.send(as_bytes("x")));
    }

    TEST(socket_timeout, non_blocking_sockets_ignore_the_timeout) {
        auto pair = make_tcp_pair();
        ASSERT_TRUE(pair) << pair.error();
        ASSERT_TRUE(pair->accepted.set_timeout(5s));
        ASSERT_TRUE(pair->accepted.set_non_blocking(true));
        ASSERT_TRUE(pair->listener.set_timeout(5s));
        ASSERT_TRUE(pair->listener.set_non_blocking(true));

        std::array<std::byte, 16> buffer{};
        auto started = std::chrono::steady_clock::now();
        EXPECT_TRUE(has_error(pair->accepted.receive(buffer), std::errc::resource_unavailable_try_again));
        EXPECT_TRUE(has_error(pair->listener.accept(), std::errc::resource_unavailable_try_again));
        EXPECT_LT(std::chrono::steady_clock::now() - started, 1s);
    }
} // namespace rei::net::tests
