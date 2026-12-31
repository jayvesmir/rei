#include <chrono>
#include <expected>
#include <latch>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <system_error>
#include <thread>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/net/backend/lookup.hpp"
#include "rei/net/endpoint.hpp"
#include "rei/net/error_code.hpp"
#include "rei/net/socket.hpp"
#include "rei/net/tests/support.hpp"

namespace rei::net::tests {
    TEST(resolve, numeric_and_loopback_names_resolve_per_domain) {
        auto numeric4 = net::resolve({.address = "127.0.0.1", .port = 6767}, net::communication_domain::ipv4,
                                     net::transport_protocol::tcp);
        ASSERT_TRUE(numeric4) << numeric4.error();
        EXPECT_EQ(*numeric4, (net::ip_endpoint{.address = "127.0.0.1", .port = 6767}));

        auto numeric6 = net::resolve({.address = "::1", .port = 443}, net::communication_domain::ipv6,
                                     net::transport_protocol::udp);
        ASSERT_TRUE(numeric6) << numeric6.error();
        EXPECT_EQ(*numeric6, (net::ip_endpoint{.address = "::1", .port = 443}));

        // Only IPv4 is checked for localhost, since mapping it to ::1 depends on the host configuration.
        auto localhost4 = net::resolve({.address = "localhost", .port = 80}, net::communication_domain::ipv4,
                                       net::transport_protocol::tcp);
        ASSERT_TRUE(localhost4) << localhost4.error();
        EXPECT_EQ(*localhost4, (net::ip_endpoint{.address = "127.0.0.1", .port = 80}));

        EXPECT_FALSE(net::resolve({.address = "127.0.0.1", .port = 80}, net::communication_domain::ipv6,
                                  net::transport_protocol::tcp));
    }

    TEST(resolve, invalid_addresses_are_rejected) {
        EXPECT_TRUE(has_error(net::resolve({.address = "", .port = 80}, net::communication_domain::ipv4,
                                           net::transport_protocol::tcp),
                              std::errc::invalid_argument));
        EXPECT_TRUE(has_error(net::resolve({.address = std::string("127.0.0.1\0", 10), .port = 80},
                                           net::communication_domain::ipv4, net::transport_protocol::tcp),
                              std::errc::invalid_argument));

        auto socket = net::socket::make(net::communication_domain::ipv4, net::transport_protocol::tcp);
        ASSERT_TRUE(socket) << socket.error();
        EXPECT_TRUE(has_error(socket->connect({.address = "", .port = 80}), std::errc::invalid_argument));

        EXPECT_EQ(net::make_error_code(net::error_code::host_not_found), std::errc::address_not_available);
    }

    TEST(resolve, a_lookup_that_hangs_ends_at_its_deadline_or_a_stop) {
        const auto released = std::make_shared<std::latch>(1);
        const auto hang = [released](const net::ip_endpoint& name) -> std::expected<std::string, rei::error> {
            released->wait();
            return name.address;
        };
        const net::ip_endpoint endpoint{.address = "silent.example", .port = 80};

        const auto late = backend::detail::look_up_until(
            endpoint, hang, std::chrono::steady_clock::now() + std::chrono::milliseconds{20}, {});
        ASSERT_TRUE(has_error(late, net::error_code::timed_out));
        EXPECT_EQ(late.error().detail(), "failed to resolve [silent.example]:80");

        std::stop_source source;
        const std::jthread stopper{[&source] -> void { source.request_stop(); }};
        EXPECT_TRUE(
            has_error(backend::detail::look_up_until(endpoint, hang, std::nullopt, source.get_token()),
                      std::errc::operation_canceled));

        released->count_down();
        const auto found = backend::detail::look_up_until(endpoint, hang, std::nullopt, {});
        ASSERT_TRUE(found) << found.error();
        EXPECT_EQ(*found, "silent.example");
    }

    TEST(resolve, names_and_numbers_give_the_same_with_a_deadline) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::minutes{1};
        for (const auto* const address : {"127.0.0.1", "localhost"}) {
            const auto resolved =
                net::resolve({.address = address, .port = 80}, net::communication_domain::ipv4,
                             net::transport_protocol::tcp, until);
            ASSERT_TRUE(resolved) << resolved.error();
            EXPECT_EQ(*resolved, (net::ip_endpoint{.address = "127.0.0.1", .port = 80}));
        }

        const auto plain = net::resolve({.address = "127.0.0.1", .port = 80}, net::communication_domain::ipv6,
                                        net::transport_protocol::tcp);
        const auto limited =
            net::resolve({.address = "127.0.0.1", .port = 80}, net::communication_domain::ipv6,
                         net::transport_protocol::tcp, until);
        ASSERT_FALSE(plain || limited);
        EXPECT_EQ(limited.error().code(), plain.error().code());

        auto listener = listen_locally();
        ASSERT_TRUE(listener) << listener.error();
        auto socket = net::socket::make(net::communication_domain::ipv4, net::transport_protocol::tcp);
        ASSERT_TRUE(socket) << socket.error();
        socket->set_deadline(until);
        const auto connected =
            socket->connect({.address = "localhost", .port = listener->local_endpoint().value().port});
        EXPECT_TRUE(connected) << connected.error();
    }
} // namespace rei::net::tests
