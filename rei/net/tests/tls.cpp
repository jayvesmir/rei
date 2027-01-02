#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <openssl/bio.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/ssl.h>
#include <openssl/x509.h>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/net/error_code.hpp"
#include "rei/net/socket.hpp"
#include "rei/net/tests/certificates.hpp"
#include "rei/net/tests/support.hpp"
#include "rei/net/tests/tls_support.hpp"
#include "rei/net/tls.hpp"
#include "rei/net/tls/error_code.hpp"

namespace rei::net::tests {
    using namespace std::chrono_literals;
    using namespace std::string_view_literals;

    namespace {
        struct handshake_options {
            std::vector<std::string_view> trusted{tests::test_ca_certificate};
            std::string_view server_name{"localhost"};
            std::vector<std::string> client_protocols;
            std::vector<std::string> server_protocols;
        };

        auto handshake(const handshake_options& options = {}) -> std::expected<tests::tls_pair, rei::error> {
            auto roots = tls::roots::make(options.trusted.front());
            if (!roots) {
                return std::unexpected(roots.error());
            }

            for (auto further : options.trusted | std::views::drop(1)) {
                auto more = tls::roots::make(further);
                if (!more) {
                    return std::unexpected(more.error());
                }

                roots->add(*more);
            }

            auto identity = tls::identity::make(tests::localhost_certificate, tests::localhost_key);
            if (!identity) {
                return std::unexpected(identity.error());
            }

            auto connector =
                tls::connector::make({.roots = *roots, .application_protocols = options.client_protocols});
            auto acceptor = tls::acceptor::make(
                {.identity = *identity, .application_protocols = options.server_protocols});
            if (!connector || !acceptor) {
                return std::unexpected(connector ? acceptor.error() : connector.error());
            }

            return tests::make_tls_pair(*connector, *acceptor, options.server_name);
        }

        auto make_connector(std::size_t max_cached_sessions) -> std::expected<tls::connector, rei::error> {
            return tls::roots::make(tests::test_ca_certificate)
                .and_then([&](const tls::roots& roots) -> std::expected<tls::connector, rei::error> {
                    return tls::connector::make({.roots = roots, .max_cached_sessions = max_cached_sessions});
                });
        }

        auto make_acceptor() -> std::expected<tls::acceptor, rei::error> {
            return tls::identity::make(tests::localhost_certificate, tests::localhost_key)
                .and_then([](const tls::identity& identity) -> std::expected<tls::acceptor, rei::error> {
                    return tls::acceptor::make({.identity = identity});
                });
        }

        auto receive_tickets(tests::tls_pair& pair) -> std::expected<std::string, rei::error> {
            if (auto sent = pair.server.send(tests::as_bytes("x")); !sent) {
                return std::unexpected(sent.error());
            }

            return tests::receive_exactly(pair.client, 1);
        }

        class farewell {
          private:
            std::function<auto()->std::string> m_words;

          public:
            farewell() = default;
            farewell(const farewell&) = delete;
            auto operator=(const farewell&) -> farewell& = delete;
            ~farewell() {
                if (m_words) {
                    std::cerr << m_words() << '\n';
                }
            }

            auto words(std::function<auto()->std::string> words) -> void { m_words = std::move(words); }
        };

        farewell last;

        auto exit_with_a_connection() -> void {
            last.words([pair = std::make_shared<tests::tls_pair>(handshake().value())] -> std::string {
                const auto received =
                    pair->client.send(tests::as_bytes("x"))
                        .and_then([&](std::size_t sent) -> std::expected<std::string, rei::error> {
                            return tests::receive_exactly(pair->server, sent);
                        });
                return received ? "received at the end" : received.error().detail();
            });
            std::exit(0);
        }

        auto exit_before_a_handshake() -> void {
            last.words([loaded = tls::roots::system().has_value()] -> std::string {
                const auto pair = handshake();
                if (!pair && pair.error().code() != tls::error_code::handshake_failed) {
                    return pair.error().detail();
                }

                if (tls::connector::make().has_value() != loaded) {
                    return "other roots";
                }

                return pair ? "connected at the end" : "refused at the end";
            });
            std::exit(0);
        }

        constexpr auto duplex_size = 8uz * 1024 * 1024;
        constexpr auto raw_chunk_size = 16uz * 1024;

        auto make_payload(std::size_t size, std::uint8_t seed) -> std::vector<std::byte> {
            std::vector<std::byte> payload(size);
            for (auto i = 0uz; i < size; i++) {
                payload[i] = static_cast<std::byte>(((i * 7) + seed) % 251);
            }

            return payload;
        }

        auto send_all(tls::stream& stream, std::span<const std::byte> data)
            -> std::expected<void, rei::error> {
            while (!data.empty()) {
                const auto sent = stream.send(data.first(std::min(data.size(), 64uz * 1024)));
                if (!sent) {
                    return std::unexpected(sent.error());
                }

                data = data.subspan(*sent);
            }

            return {};
        }

        auto receive_all(tls::stream& stream, std::span<const std::byte> expected)
            -> std::expected<bool, rei::error> {
            std::vector<std::byte> buffer(64uz * 1024);
            auto matches = true;

            for (auto received = 0uz; received < expected.size();) {
                const auto read = stream.receive(buffer);
                if (!read) {
                    return std::unexpected(read.error());
                }

                matches =
                    matches && *read <= expected.size() - received &&
                    std::ranges::equal(std::span{buffer}.first(*read), expected.subspan(received, *read));
                received += *read;
            }

            return matches;
        }

        struct duplex_result {
            std::expected<void, rei::error> sent;
            std::expected<bool, rei::error> received;
        };

        auto exchange_from_two_threads(tls::stream& stream, std::span<const std::byte> outgoing,
                                       std::span<const std::byte> incoming) -> duplex_result {
            duplex_result result{.sent = {}, .received = false};

            {
                std::jthread sender{[&] -> void { result.sent = send_all(stream, outgoing); }};
                std::jthread receiver{[&] -> void { result.received = receive_all(stream, incoming); }};
            }

            return result;
        }

        auto read_pem(std::string_view pem) -> bssl::UniquePtr<BIO> {
            return bssl::UniquePtr<BIO>{BIO_new_mem_buf(pem.data(), static_cast<ossl_ssize_t>(pem.size()))};
        }

        auto raw_server_context(std::uint16_t max_version) -> bssl::UniquePtr<SSL_CTX> {
            bssl::UniquePtr<SSL_CTX> context{SSL_CTX_new(TLS_method())};
            const bssl::UniquePtr<X509> certificate{
                PEM_read_bio_X509(read_pem(tests::localhost_certificate).get(), nullptr, nullptr, nullptr)};
            const bssl::UniquePtr<EVP_PKEY> key{
                PEM_read_bio_PrivateKey(read_pem(tests::localhost_key).get(), nullptr, nullptr, nullptr)};

            if (!context || !certificate || !key ||
                SSL_CTX_use_certificate(context.get(), certificate.get()) != 1 ||
                SSL_CTX_use_PrivateKey(context.get(), key.get()) != 1 ||
                SSL_CTX_set_max_proto_version(context.get(), max_version) != 1) {
                return nullptr;
            }

            return context;
        }

        struct raw_options {
            std::uint16_t max_version{TLS1_3_VERSION};
            bool key_updates{};
        };

        auto serve_raw(net::socket socket, const raw_options& options, std::span<const std::byte> outgoing,
                       std::span<const std::byte> incoming) -> testing::AssertionResult {
            const auto deadline = std::chrono::steady_clock::now() + 30s;
            const auto context = raw_server_context(options.max_version);
            const bssl::UniquePtr<SSL> ssl{context ? SSL_new(context.get()) : nullptr};
            if (!ssl || !socket.set_non_blocking(true) ||
                SSL_set_fd(ssl.get(), static_cast<int>(socket.native_handle())) != 1) {
                return testing::AssertionFailure() << "failed to set up the raw server";
            }

            SSL_set_accept_state(ssl.get());

            const auto wait_for = [&](int result) -> bool {
                const auto kind = SSL_get_error(ssl.get(), result);
                const auto until = std::min(deadline, std::chrono::steady_clock::now() + 1ms);
                if (kind == SSL_ERROR_WANT_READ) {
                    (void)socket.wait_readable(until);
                } else if (kind == SSL_ERROR_WANT_WRITE) {
                    (void)socket.wait_writable(until);
                }

                return (kind == SSL_ERROR_WANT_READ || kind == SSL_ERROR_WANT_WRITE) &&
                       std::chrono::steady_clock::now() < deadline;
            };

            for (auto result = SSL_do_handshake(ssl.get()); result != 1;
                 result = SSL_do_handshake(ssl.get())) {
                if (!wait_for(result)) {
                    return testing::AssertionFailure() << "the raw handshake failed";
                }
            }

            std::vector<std::byte> buffer(raw_chunk_size);
            auto sent = 0uz;
            auto received = 0uz;
            auto writes = 0uz;
            while (sent < outgoing.size() || received < incoming.size()) {
                auto progressed = false;

                if (sent < outgoing.size()) {
                    const auto size = static_cast<int>(std::min(raw_chunk_size, outgoing.size() - sent));
                    const auto written = SSL_write(ssl.get(), outgoing.subspan(sent).data(), size);
                    if (written > 0) {
                        sent += static_cast<std::size_t>(written);
                        progressed = true;
                        writes++;

                        if (options.key_updates && writes % 4 == 0 &&
                            SSL_key_update(ssl.get(), SSL_KEY_UPDATE_REQUESTED) != 1) {
                            return testing::AssertionFailure() << "SSL_key_update failed";
                        }
                    } else if (!wait_for(written)) {
                        return testing::AssertionFailure()
                               << "the raw write failed after " << sent << " bytes";
                    }
                }

                if (received < incoming.size()) {
                    const auto read = SSL_read(ssl.get(), buffer.data(), static_cast<int>(buffer.size()));
                    if (read > 0) {
                        const auto size = static_cast<std::size_t>(read);
                        if (size > incoming.size() - received ||
                            !std::ranges::equal(std::span{buffer}.first(size),
                                                incoming.subspan(received, size))) {
                            return testing::AssertionFailure() << "the raw server read other bytes";
                        }

                        received += size;
                        progressed = true;
                    } else if (!wait_for(read)) {
                        return testing::AssertionFailure()
                               << "the raw read failed after " << received << " bytes";
                    }
                }

                if (!progressed && std::chrono::steady_clock::now() >= deadline) {
                    return testing::AssertionFailure() << "the raw exchange stalled";
                }
            }

            return testing::AssertionSuccess();
        }

        auto exchange_with_raw_server(const raw_options& options) -> void {
            const auto to_server = make_payload(duplex_size, 1);
            const auto to_client = make_payload(duplex_size, 2);

            auto sockets = tests::make_tcp_pair();
            ASSERT_TRUE(sockets) << sockets.error();
            auto connector = make_connector(0);
            ASSERT_TRUE(connector) << connector.error();

            auto served = std::async(std::launch::async, [&] -> testing::AssertionResult {
                return serve_raw(std::move(sockets->accepted), options, to_client, to_server);
            });

            auto client = connector->connect(std::move(sockets->client), "localhost");
            if (!client) {
                (void)sockets->listener.close();
                ADD_FAILURE() << client.error();
                return;
            }
            EXPECT_EQ(client->version(),
                      options.max_version == TLS1_3_VERSION ? tls::version::tls_1_3 : tls::version::tls_1_2);

            const auto result = exchange_from_two_threads(*client, to_server, to_client);
            EXPECT_TRUE(result.sent) << result.sent.error();
            ASSERT_TRUE(result.received) << result.received.error();
            EXPECT_TRUE(*result.received);
            EXPECT_TRUE(served.get());
        }
    } // namespace

    TEST(tls, one_thread_sends_while_another_receives_on_both_ends_of_tls_1_3) {
        auto pair = handshake();
        ASSERT_TRUE(pair) << pair.error();
        ASSERT_EQ(pair->client.version(), tls::version::tls_1_3);

        const auto to_server = make_payload(duplex_size, 1);
        const auto to_client = make_payload(duplex_size, 2);

        duplex_result client;
        duplex_result server;
        {
            std::jthread client_side{
                [&] -> void { client = exchange_from_two_threads(pair->client, to_server, to_client); }};
            std::jthread server_side{
                [&] -> void { server = exchange_from_two_threads(pair->server, to_client, to_server); }};
        }

        EXPECT_TRUE(client.sent) << client.sent.error();
        EXPECT_TRUE(server.sent) << server.sent.error();
        ASSERT_TRUE(client.received) << client.received.error();
        ASSERT_TRUE(server.received) << server.received.error();
        EXPECT_TRUE(*client.received);
        EXPECT_TRUE(*server.received);
    }

    TEST(tls, one_thread_sends_while_another_receives_over_tls_1_2) {
        exchange_with_raw_server({.max_version = TLS1_2_VERSION});
    }

    TEST(tls, a_peer_requesting_key_updates_between_writes_meets_a_concurrent_sender) {
        exchange_with_raw_server({.max_version = TLS1_3_VERSION, .key_updates = true});
    }

    TEST(tls, wait_readable_skips_records_that_carry_no_application_data) {
        auto pair = handshake();
        ASSERT_TRUE(pair) << pair.error();

        auto started = std::chrono::steady_clock::now();
        EXPECT_TRUE(
            tests::has_error(pair->client.wait_readable(started + 100ms), net::error_code::timed_out));
        EXPECT_GE(std::chrono::steady_clock::now() - started, 100ms);

        ASSERT_TRUE(pair->server.send(tests::as_bytes("data")));
        ASSERT_TRUE(pair->client.wait_readable(std::nullopt));
        auto received = tests::receive_exactly(pair->client, 4);
        ASSERT_TRUE(received) << received.error();
        EXPECT_EQ(*received, "data");

        ASSERT_TRUE(pair->server.shutdown(net::shutdown_mode::send));
        ASSERT_TRUE(pair->client.wait_readable(std::nullopt));
        std::array<std::byte, 16> buffer{};
        EXPECT_TRUE(tests::has_error(pair->client.receive(buffer), net::error_code::connection_closed));
    }

    TEST(tls, a_handshake_settles_tls_1_3_and_the_servers_preferred_protocol) {
        auto pair =
            handshake({.client_protocols = {"h2", "http/1.1"}, .server_protocols = {"http/1.1", "h2"}});
        ASSERT_TRUE(pair) << pair.error();
        EXPECT_EQ(pair->client.version(), tls::version::tls_1_3);
        EXPECT_EQ(pair->server.version(), tls::version::tls_1_3);
        EXPECT_EQ(pair->client.application_protocol(), "http/1.1");
        EXPECT_EQ(pair->server.application_protocol(), "http/1.1");

        auto unnamed = handshake({.server_protocols = {"http/1.1"}});
        ASSERT_TRUE(unnamed) << unnamed.error();
        EXPECT_EQ(unnamed->server.application_protocol(), "");
        EXPECT_TRUE(
            tests::has_error(handshake({.client_protocols = {"h2"}, .server_protocols = {"http/1.1"}}),
                             tls::error_code::handshake_failed));
    }

    TEST(tls, readable_counts_data_that_is_already_decrypted) {
        auto pair = handshake();
        ASSERT_TRUE(pair) << pair.error();

        ASSERT_TRUE(pair->client.send(tests::as_bytes("ping pong")));
        auto start = tests::receive_exactly(pair->server, 4);
        ASSERT_TRUE(start) << start.error();
        EXPECT_EQ(*start, "ping");
        EXPECT_TRUE(pair->server.readable());

        auto rest = tests::receive_exactly(pair->server, 5);
        ASSERT_TRUE(rest) << rest.error();
        EXPECT_EQ(*rest, " pong");
        EXPECT_FALSE(pair->server.readable());
    }

    TEST(tls, a_certificate_for_another_name_or_from_an_unknown_issuer_is_rejected) {
        EXPECT_TRUE(handshake({.server_name = "127.0.0.1"}));
        EXPECT_TRUE(handshake({.server_name = "::1"}));
        EXPECT_TRUE(tests::has_error(handshake({.server_name = "example.com"}),
                                     tls::error_code::certificate_rejected));
        EXPECT_TRUE(
            tests::has_error(handshake({.server_name = "127.0.0.2"}), tls::error_code::certificate_rejected));

        EXPECT_TRUE(tests::has_error(handshake({.trusted = {tests::stranger_certificate}}),
                                     tls::error_code::certificate_rejected));
        EXPECT_TRUE(handshake({.trusted = {tests::stranger_certificate, tests::test_ca_certificate}}));
    }

    TEST(tls, close_notify_ends_the_stream_and_a_dropped_socket_truncates_it) {
        std::array<std::byte, 16> buffer{};

        auto closed = handshake();
        ASSERT_TRUE(closed) << closed.error();
        ASSERT_TRUE(closed->server.send(tests::as_bytes("bye")));
        ASSERT_TRUE(closed->server.shutdown(net::shutdown_mode::send));
        auto last = tests::receive_exactly(closed->client, 3);
        ASSERT_TRUE(last) << last.error();
        EXPECT_EQ(*last, "bye");
        EXPECT_TRUE(tests::has_error(closed->client.receive(buffer), net::error_code::connection_closed));

        ASSERT_TRUE(closed->client.send(tests::as_bytes("ack")));
        auto after = tests::receive_exactly(closed->server, 3);
        ASSERT_TRUE(after) << after.error();
        EXPECT_EQ(*after, "ack");

        auto dropped = handshake();
        ASSERT_TRUE(dropped) << dropped.error();
        ASSERT_TRUE(dropped->server.socket().close());
        EXPECT_TRUE(tests::has_error(dropped->client.receive(buffer), tls::error_code::truncated));
    }

    TEST(tls, a_static_uses_it_in_its_destructor) {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        EXPECT_EXIT(exit_with_a_connection(), ::testing::ExitedWithCode(0), "received at the end");
#if defined(__linux__)
        EXPECT_EXIT(exit_before_a_handshake(), ::testing::ExitedWithCode(0), "connected at the end");
#else
        EXPECT_EXIT(exit_before_a_handshake(), ::testing::ExitedWithCode(0), "ed at the end");
#endif
    }

    TEST(tls, a_handshake_fed_byte_by_byte_fails_at_the_deadline) {
        auto sockets = tests::make_tcp_pair();
        ASSERT_TRUE(sockets) << sockets.error();
        auto roots = tls::roots::make(tests::test_ca_certificate);
        ASSERT_TRUE(roots) << roots.error();
        auto connector = tls::connector::make({.roots = *roots});
        ASSERT_TRUE(connector) << connector.error();

        std::jthread peer{[&](const std::stop_token& stopping) -> void {
            constexpr std::array full_size_handshake_record{
                std::byte{0x16}, std::byte{0x03}, std::byte{0x03}, std::byte{0x40}, std::byte{0x00},
            };
            (void)sockets->accepted.send(full_size_handshake_record);

            while (!stopping.stop_requested() && sockets->accepted.send(tests::as_bytes("x"))) {
                std::this_thread::sleep_for(5ms);
            }
        }};

        ASSERT_TRUE(sockets->client.set_timeout(1s));
        const auto started = std::chrono::steady_clock::now();
        sockets->client.set_deadline(started + 100ms);

        EXPECT_TRUE(tests::has_error(connector->connect(std::move(sockets->client), "localhost"),
                                     net::error_code::timed_out));
        const auto elapsed = std::chrono::steady_clock::now() - started;
        EXPECT_GE(elapsed, 100ms);
        EXPECT_LT(elapsed, 2s);
    }

    TEST(tls, a_socket_timeout_comes_back_unchanged_and_the_stream_stays_usable) {
        auto pair = handshake();
        ASSERT_TRUE(pair) << pair.error();
        ASSERT_TRUE(pair->server.set_timeout(50ms));

        std::array<std::byte, 16> buffer{};
        const auto started = std::chrono::steady_clock::now();
        EXPECT_TRUE(tests::has_error(pair->server.receive(buffer), net::error_code::timed_out));
        EXPECT_GE(std::chrono::steady_clock::now() - started, 50ms);

        ASSERT_TRUE(pair->client.send(tests::as_bytes("late")));
        auto received = tests::receive_exactly(pair->server, 4);
        ASSERT_TRUE(received) << received.error();
        EXPECT_EQ(*received, "late");
    }

    TEST(tls, a_passed_deadline_fails_a_receive_even_with_bytes_waiting) {
        auto pair = handshake();
        ASSERT_TRUE(pair) << pair.error();

        ASSERT_TRUE(pair->client.send(tests::as_bytes("late")));
        ASSERT_TRUE(pair->server.wait_readable(std::nullopt));

        std::array<std::byte, 16> buffer{};
        pair->server.set_deadline(std::chrono::steady_clock::now() - 1ms);
        EXPECT_TRUE(tests::has_error(pair->server.receive(buffer), net::error_code::timed_out));
        EXPECT_TRUE(tests::has_error(pair->server.send(tests::as_bytes("x")), net::error_code::timed_out));

        pair->server.set_deadline(std::nullopt);
        auto received = tests::receive_exactly(pair->server, 4);
        ASSERT_TRUE(received) << received.error();
        EXPECT_EQ(*received, "late");
    }

    TEST(tls, credentials_are_checked_when_they_are_made) {
        EXPECT_TRUE(tls::identity::make(tests::localhost_certificate, tests::localhost_key));
        EXPECT_TRUE(tests::has_error(tls::identity::make(tests::localhost_certificate, tests::stranger_key),
                                     std::errc::invalid_argument));
        EXPECT_TRUE(tests::has_error(tls::identity::make(tests::localhost_key, tests::localhost_key),
                                     std::errc::bad_message));

        std::string damaged{tests::test_ca_certificate};
        damaged.erase(100, 40);
        EXPECT_TRUE(
            tests::has_error(tls::identity::make(damaged, tests::localhost_key), std::errc::bad_message));
        EXPECT_TRUE(tests::has_error(tls::identity::make(tests::localhost_certificate, damaged),
                                     std::errc::bad_message));
        EXPECT_TRUE(tests::has_error(tls::roots::make(std::string{tests::stranger_certificate} + damaged),
                                     std::errc::bad_message));
        EXPECT_TRUE(tests::has_error(tls::roots::make("no certificate in here"), std::errc::bad_message));
        EXPECT_TRUE(
            tests::has_error(tls::roots::load("no/such/bundle.pem"), std::errc::no_such_file_or_directory));
    }

    TEST(tls, a_second_connection_resumes_unless_the_cache_is_off) {
        auto acceptor = make_acceptor();
        ASSERT_TRUE(acceptor) << acceptor.error();

        for (auto max_cached_sessions : {256uz, 0uz}) {
            auto connector = make_connector(max_cached_sessions);
            ASSERT_TRUE(connector) << connector.error();

            auto first = tests::make_tls_pair(*connector, *acceptor);
            ASSERT_TRUE(first) << first.error();
            EXPECT_FALSE(first->client.resumed());
            ASSERT_TRUE(receive_tickets(*first));

            auto second = tests::make_tls_pair(*connector, *acceptor);
            ASSERT_TRUE(second) << second.error();
            EXPECT_EQ(second->client.resumed(), max_cached_sessions > 0);
            EXPECT_EQ(second->server.resumed(), max_cached_sessions > 0);
        }
    }

    TEST(tls, a_session_resumes_one_connection_to_its_own_name_and_the_oldest_is_dropped_first) {
        auto acceptor = make_acceptor();
        ASSERT_TRUE(acceptor) << acceptor.error();
        auto connector = make_connector(256);
        ASSERT_TRUE(connector) << connector.error();
        auto bounded = make_connector(1);
        ASSERT_TRUE(bounded) << bounded.error();

        auto resumes = [&](const tls::connector& with, std::string_view server_name) -> bool {
            auto pair = tests::make_tls_pair(with, *acceptor, server_name);
            EXPECT_TRUE(pair) << pair.error();
            return pair && pair->client.resumed();
        };

        auto first = tests::make_tls_pair(*connector, *acceptor, "localhost");
        ASSERT_TRUE(first) << first.error();
        ASSERT_TRUE(receive_tickets(*first));
        EXPECT_FALSE(resumes(*connector, "127.0.0.1"));
        EXPECT_TRUE(resumes(*connector, "localhost"));
        EXPECT_TRUE(resumes(*connector, "localhost"));
        EXPECT_FALSE(resumes(*connector, "localhost"));

        for (auto server_name : {"localhost"sv, "127.0.0.1"sv}) {
            auto pair = tests::make_tls_pair(*bounded, *acceptor, server_name);
            ASSERT_TRUE(pair) << pair.error();
            ASSERT_TRUE(receive_tickets(*pair));
        }
        EXPECT_FALSE(resumes(*bounded, "localhost"));
        EXPECT_TRUE(resumes(*bounded, "127.0.0.1"));
    }
} // namespace rei::net::tests
