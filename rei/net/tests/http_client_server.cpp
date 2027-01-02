#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <future>
#include <initializer_list>
#include <ios>
#include <latch>
#include <mutex>
#include <optional>
#include <semaphore>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/crypto/compression.hpp"
#include "rei/crypto/error_code.hpp"
#include "rei/net/any_stream.hpp"
#include "rei/net/endpoint.hpp"
#include "rei/net/error_code.hpp"
#include "rei/net/http.hpp"
#include "rei/net/http/client.hpp"
#include "rei/net/http/compressed.hpp"
#include "rei/net/http/error_code.hpp"
#include "rei/net/http/folder.hpp"
#include "rei/net/http/server.hpp"
#include "rei/net/socket.hpp"
#include "rei/net/stream.hpp"
#include "rei/net/tests/certificates.hpp"
#include "rei/net/tests/support.hpp"
#include "rei/net/tests/tls_support.hpp"
#include "rei/net/tls.hpp"
#include "rei/net/tls/error_code.hpp"

namespace rei::net::tests {
    using namespace std::chrono_literals;

    namespace {
        template <net::stream Stream>
        auto send_text(Stream& stream, std::string_view text) -> std::expected<void, rei::error> {
            while (!text.empty()) {
                const auto sent = stream.send(tests::as_bytes(text));
                if (!sent) {
                    return std::unexpected(sent.error());
                }

                text.remove_prefix(*sent);
            }

            return {};
        }

        // Everything until the server closes, or until the text ends with `end`.
        template <net::stream Stream>
        auto receive_text(Stream& stream, std::string_view end = {})
            -> std::expected<std::string, rei::error> {
            std::string received;
            std::array<std::byte, 4096> buffer{};

            while (end.empty() || !received.ends_with(end)) {
                const auto read = stream.receive(buffer);
                if (!read) {
                    if (read.error().code() == net::error_code::connection_closed) {
                        return received;
                    }

                    return std::unexpected(read.error());
                }

                received += tests::as_text(std::span{buffer}.first(*read));
            }

            return received;
        }

        auto exchange_raw(std::uint16_t port, std::string_view request)
            -> std::expected<std::string, rei::error> {
            auto socket = connect_to(port);
            if (!socket) {
                return std::unexpected(socket.error());
            }

            return send_text(*socket, request).and_then([&] -> std::expected<std::string, rei::error> {
                return receive_text(*socket);
            });
        }

        auto read_all(http::body& body) -> std::expected<std::string, rei::error> {
            std::array<std::byte, 2> buffer{};
            std::string text;

            while (true) {
                const auto read = body.read(buffer);
                if (!read) {
                    return std::unexpected(read.error());
                }

                text += tests::as_text(std::span{buffer}.first(*read));
                if (*read < buffer.size()) {
                    return text;
                }
            }
        }

        auto text_reader(std::string text, std::atomic<std::int32_t>& calls) -> http::body_reader {
            return [text = std::move(text), sent = 0uz,
                    &calls](std::span<std::byte> out) mutable -> std::expected<std::size_t, rei::error> {
                calls++;

                const auto size = std::min(out.size(), text.size() - sent);
                std::ranges::copy(tests::as_bytes(text).subspan(sent, size), out.begin());
                sent += size;

                return size;
            };
        }

        constexpr auto events = std::to_array<std::string_view>({
            "data: first\n\n",
            "data: second\n\n",
            "data: third\n\n",
        });

        auto awaited_events(std::counting_semaphore<>& turns) -> http::body {
            return http::body::live(
                [&turns,
                 sent = 0uz](std::span<std::byte> out) mutable -> std::expected<std::size_t, rei::error> {
                    if (!turns.try_acquire_for(5s)) {
                        return std::unexpected(
                            rei::error{std::errc::timed_out, "the peer hasn't read what was sent"});
                    }
                    if (sent == events.size()) {
                        return 0;
                    }

                    const auto event = tests::as_bytes(events[sent++]);
                    std::ranges::copy(event, out.begin());
                    return event.size();
                });
        }

        struct hook_log {
            std::mutex mutex;
            std::vector<std::string> answers;
            std::vector<std::string> errors;
            std::vector<net::ip_endpoint> peers;
        };

        auto logging_options(hook_log& log, http::server_options options = {}) -> http::server_options {
            options.on_error = [&log](const http::server_error& failed) -> void {
                const auto status = failed.status.transform(
                    [](http::status sent) -> std::string { return std::format("{}", sent); });

                const std::scoped_lock lock{log.mutex};
                log.errors.push_back(std::format("{}, {}", status.value_or("no status"), failed.error));
                log.peers.push_back(failed.peer.value_or(net::ip_endpoint{}));
            };
            options.on_response = [&log](const http::server_response& answered) -> void {
                const std::scoped_lock lock{log.mutex};
                log.answers.push_back(std::format("{}, {} {}", answered.status, answered.method.value_or("-"),
                                                  answered.target.value_or("-")));
                log.peers.push_back(answered.peer.value_or(net::ip_endpoint{}));
            };

            return options;
        }

        auto patterned_text(std::size_t size) -> std::string {
            std::string text(size, '\0');
            for (auto i = 0uz; i < size; i++) {
                text[i] = static_cast<char>('a' + (i * 7 % 26));
            }

            return text;
        }

        auto gzip(std::string_view text) -> std::vector<std::byte> {
            return crypto::compress<crypto::compression_format::gzip>(tests::as_bytes(text)).value();
        }

        auto make_folder(std::string_view name,
                         std::initializer_list<std::pair<std::string_view, std::string_view>> files)
            -> std::filesystem::path {
            const auto folder = std::filesystem::path{::testing::TempDir()} / name;
            std::filesystem::remove_all(folder);

            for (const auto& [file, text] : files) {
                const auto path = folder / file;
                std::filesystem::create_directories(path.parent_path());
                std::ofstream{path, std::ios::binary} << text;
            }

            return folder;
        }

        auto folder_router(std::string_view pattern, const std::filesystem::path& folder) -> http::router {
            http::router router;
            EXPECT_TRUE(router.route(pattern, http::serve_folder(folder, "path").value()));

            return router;
        }
    } // namespace

    TEST(http_client_server, router_prefers_the_first_literal_from_the_left) {
        http::router router;
        ASSERT_TRUE(router.route("/{lang}/docs", [](http::request& request) -> http::response {
            return {.body = std::format("docs in {}", request.param("lang"))};
        }));
        ASSERT_TRUE(router.route("/api/{rest...}", [](http::request& request) -> http::response {
            return {.body = std::format("api {}", request.param("rest"))};
        }));
        ASSERT_TRUE(
            router.route("GET /users/me", [](http::request&) -> http::response { return {.body = "me"}; }));
        ASSERT_TRUE(router.route("GET /users/{id}", [](http::request& request) -> http::response {
            return {.body = std::format("user {}", request.param("id"))};
        }));

        EXPECT_TRUE(tests::has_error(router.route("GET /users/{key}", {}), std::errc::invalid_argument));
        EXPECT_TRUE(tests::has_error(router.route("/files/{path...}/more", {}), std::errc::invalid_argument));
        EXPECT_TRUE(tests::has_error(router.route("/a{b}", {}), std::errc::invalid_argument));
        EXPECT_TRUE(tests::has_error(router.route("users", {}), std::errc::invalid_argument));

        const test_server server{router};
        http::client client;
        const auto body_of = [&](std::string_view path) -> std::string {
            auto response = client.send({.url = server.url(path)});
            return response ? std::string{response->body.text()} : "failed";
        };

        EXPECT_EQ(body_of("/api/docs"), "api docs");
        EXPECT_EQ(body_of("/en/docs"), "docs in en");
        EXPECT_EQ(body_of("/api/v1/items/"), "api v1/items/");
        EXPECT_EQ(body_of("/users/me"), "me");
        EXPECT_EQ(body_of("/users/caf%C3%A9"), "user café");
    }

    TEST(http_client_server, router_answers_unknown_paths_wrong_methods_and_head) {
        http::router router;
        ASSERT_TRUE(
            router.route("GET /items", [](http::request&) -> http::response { return {.body = "items"}; }));
        ASSERT_TRUE(router.route("POST /items", [](http::request&) -> http::response {
            return {.status = http::status::created};
        }));
        ASSERT_TRUE(router.route("/", [](http::request&) -> http::response { return {.body = "root"}; }));

        const test_server server{router};
        http::client client;

        const auto missing = client.send({.url = server.url("/nothing")});
        ASSERT_TRUE(missing) << missing.error();
        EXPECT_EQ(missing->status, http::status::not_found);

        // The `*` target is not a path, so not even "/" matches it.
        const auto asterisk =
            exchange_raw(server.port(), "OPTIONS * HTTP/1.1\r\nHost: a\r\nConnection: close\r\n\r\n");
        ASSERT_TRUE(asterisk) << asterisk.error();
        EXPECT_TRUE(asterisk->starts_with("HTTP/1.1 404 Not Found\r\n"));

        const auto wrong = client.send({.method = "DELETE", .url = server.url("/items")});
        ASSERT_TRUE(wrong) << wrong.error();
        EXPECT_EQ(wrong->status, http::status::method_not_allowed);
        EXPECT_EQ(wrong->headers.find("allow"), "GET, HEAD, POST");

        const auto head = client.send({.method = "HEAD", .url = server.url("/items")});
        ASSERT_TRUE(head) << head.error();
        EXPECT_EQ(head->status, http::status::ok);
        EXPECT_EQ(head->headers.find("Content-Length"), "5");
        EXPECT_TRUE(head->body.text().empty());

        const auto created = client.send({.method = "POST", .url = server.url("/items")});
        ASSERT_TRUE(created) << created.error();
        EXPECT_EQ(created->status, http::status::created);
        EXPECT_EQ(created->headers.find("Content-Length"), "0");
        EXPECT_TRUE(created->headers.find("Date"));
    }

    TEST(http_client_server, router_prefers_a_route_for_the_method_over_one_for_any_method) {
        http::router router;
        ASSERT_TRUE(router.route("GET /items", [](http::request&) -> http::response {
            return {.headers = {{.name = "X-Route", .value = "GET"}}};
        }));
        ASSERT_TRUE(router.route("/items", [](http::request&) -> http::response {
            return {.headers = {{.name = "X-Route", .value = "any"}}};
        }));

        const test_server server{router};
        http::client client;
        const auto route_for = [&](std::string method) -> std::string {
            auto response = client.send({.method = std::move(method), .url = server.url("/items")});
            return response ? std::string{response->headers.find("X-Route").value_or("none")} : "failed";
        };

        EXPECT_EQ(route_for("GET"), "GET");
        EXPECT_EQ(route_for("HEAD"), "GET");
        EXPECT_EQ(route_for("POST"), "any");
    }

    TEST(http_client_server, a_head_answer_keeps_a_valid_length_the_handler_set) {
        const test_server server{[](http::request& request) -> http::response {
            if (request.path() == "/differing") {
                return {.headers = {{"Content-Length", "11"}, {"Content-Length", "12"}}};
            }
            if (request.path() == "/invalid") {
                return {.headers = {{"Content-Length", "+11"}}};
            }

            return {
                .headers = {{"Content-Length", "11"}},
                .body = request.path() == "/text" ? "text" : "",
            };
        }};
        http::client client;
        const auto length_of = [&](std::string_view method, std::string_view path) -> std::string {
            const auto response = client.send({.method = std::string{method}, .url = server.url(path)});
            return response ? std::string{response->headers.find("Content-Length").value_or("none")}
                            : "failed";
        };

        EXPECT_EQ(length_of("HEAD", "/empty"), "11");
        EXPECT_EQ(length_of("GET", "/empty"), "0");
        EXPECT_EQ(length_of("HEAD", "/text"), "4");
        EXPECT_EQ(length_of("HEAD", "/differing"), "0");
        EXPECT_EQ(length_of("HEAD", "/invalid"), "0");
    }

    TEST(http_client_server, connections_are_reused_and_bodies_stream) {
        http::router router;
        ASSERT_TRUE(router.route("GET /port", [](http::request& request) -> http::response {
            return {.body = std::to_string(request.peer().port)};
        }));
        std::atomic<std::int32_t> calls{};
        ASSERT_TRUE(router.route("GET /stream", [&calls](http::request&) -> http::response {
            return {.body = http::body{text_reader("xxx", calls)}};
        }));

        const test_server server{router};
        http::client client;

        const auto first = client.send({.url = server.url("/port")});
        const auto second = client.send({.url = server.url("/port")});
        ASSERT_TRUE(first && second);
        EXPECT_EQ(first->body.text(), second->body.text());

        auto streamed = client.stream({.url = server.url("/stream")});
        ASSERT_TRUE(streamed) << streamed.error();
        EXPECT_TRUE(streamed->body.streamed());
        EXPECT_FALSE(streamed->body.size());
        EXPECT_EQ(streamed->headers.find("Transfer-Encoding"), "chunked");

        const auto text = read_all(streamed->body);
        ASSERT_TRUE(text) << text.error();
        EXPECT_EQ(*text, "xxx");
        EXPECT_EQ(calls, 1);

        const auto third = client.send({.url = server.url("/port")});
        ASSERT_TRUE(third) << third.error();
        EXPECT_EQ(third->body.text(), first->body.text());
    }

    TEST(http_client_server, a_streamed_body_ends_on_a_short_fill) {
        constexpr auto copy_size = 16uz * 1024;

        std::atomic<std::int32_t> exact_calls{};
        std::atomic<std::int32_t> short_calls{};
        http::router router;
        ASSERT_TRUE(router.route("GET /exact", [&](http::request&) -> http::response {
            return {.body = http::body{text_reader(patterned_text(2 * copy_size), exact_calls)}};
        }));
        ASSERT_TRUE(router.route("GET /short", [&](http::request&) -> http::response {
            return {.body = http::body{text_reader("short", short_calls)}};
        }));
        ASSERT_TRUE(router.route(
            "POST /size", [](http::request& request) -> std::expected<http::response, rei::error> {
                return request.body().transform([](std::span<const std::byte> body) -> http::response {
                    return {.body = std::to_string(body.size())};
                });
            }));

        const test_server server{router};
        http::client client;

        const auto exact = client.send({.url = server.url("/exact")});
        ASSERT_TRUE(exact) << exact.error();
        EXPECT_EQ(exact->body.text(), patterned_text(2 * copy_size));
        EXPECT_EQ(exact_calls, 3);

        const auto ended = client.send({.url = server.url("/short")});
        ASSERT_TRUE(ended) << ended.error();
        EXPECT_EQ(ended->body.text(), "short");
        EXPECT_EQ(short_calls, 1);

        std::atomic<std::int32_t> request_calls{};
        const auto uploaded = client.send({
            .method = "POST",
            .url = server.url("/size"),
            .body = http::body{text_reader(patterned_text(2 * copy_size), request_calls)},
        });
        ASSERT_TRUE(uploaded) << uploaded.error();
        EXPECT_EQ(uploaded->body.text(), std::to_string(2 * copy_size));
        EXPECT_EQ(request_calls, 3);
    }

    TEST(http_client_server, a_live_answer_arrives_event_by_event_also_forwarded_and_compressed) {
        std::counting_semaphore<> turns{0};
        std::string forward_from;
        http::client upstream;
        http::router router;
        ASSERT_TRUE(router.route("GET /events", [&](http::request&) -> http::response {
            return {
                .headers = {{.name = "Content-Type", .value = "text/event-stream"}},
                .body = awaited_events(turns),
            };
        }));
        ASSERT_TRUE(
            router.route("GET /forward", [&](http::request&) -> std::expected<http::response, rei::error> {
                return upstream.stream({.url = forward_from});
            }));

        const test_server server{http::compressed(router)};
        forward_from = server.url("/events");

        for (const auto compressed : {false, true}) {
            http::client client{{.accept_compressed = compressed}};
            for (const auto* const path : {"/events", "/forward"}) {
                auto response = client.stream({.url = server.url(path)});
                ASSERT_TRUE(response) << response.error();
                turns.release();

                std::array<std::byte, 4096> buffer{};
                for (const auto event : events) {
                    std::string received;
                    while (received.size() < event.size()) {
                        const auto read = response->body.read_some(buffer);
                        ASSERT_TRUE(read) << read.error();
                        ASSERT_GT(*read, 0u);
                        received += tests::as_text(std::span{buffer}.first(*read));
                    }

                    EXPECT_EQ(received, event);
                    turns.release();
                }

                EXPECT_EQ(response->body.read_some(buffer), 0u);
            }
        }
    }

    TEST(http_client_server, a_live_request_reaches_the_handler_event_by_event) {
        std::counting_semaphore<> turns{0};
        const test_server server{[&](http::request& request) -> std::expected<http::response, rei::error> {
            turns.release();

            std::string received;
            std::array<std::byte, 4096> buffer{};
            while (true) {
                const auto read = request.read_some(buffer);
                if (!read) {
                    return std::unexpected(read.error());
                }
                if (*read == 0) {
                    return http::response{.body = received};
                }

                received += tests::as_text(std::span{buffer}.first(*read));
                turns.release();
            }
        }};

        const auto response = http::client{}.send({
            .method = "POST",
            .url = server.url("/"),
            .body = awaited_events(turns),
        });
        ASSERT_TRUE(response) << response.error();
        EXPECT_EQ(response->body.text(), "data: first\n\ndata: second\n\ndata: third\n\n");
    }

    TEST(http_client_server, a_request_fills_the_buffer_until_its_body_ends) {
        constexpr auto buffer_size = 64uz * 1024;
        const test_server server{[](http::request& request) -> std::expected<http::response, rei::error> {
            std::vector<std::byte> buffer(buffer_size);
            std::string sizes;
            while (true) {
                const auto read = request.read(buffer);
                if (!read) {
                    return std::unexpected(read.error());
                }

                sizes += std::format("{} ", *read);
                if (*read < buffer.size()) {
                    return http::response{.body = sizes};
                }
            }
        }};

        http::client client;
        std::atomic<std::int32_t> calls{};
        for (const auto& [size, sizes] : std::to_array<std::pair<std::size_t, std::string_view>>({
                 {100'000, "65536 34464 "},
                 {2 * buffer_size, "65536 65536 0 "},
             })) {
            const auto sized =
                client.send({.method = "POST", .url = server.url("/"), .body = patterned_text(size)});
            ASSERT_TRUE(sized) << sized.error();
            EXPECT_EQ(sized->body.text(), sizes);

            const auto chunked = client.send({
                .method = "POST",
                .url = server.url("/"),
                .body = http::body{text_reader(patterned_text(size), calls)},
            });
            ASSERT_TRUE(chunked) << chunked.error();
            EXPECT_EQ(chunked->body.text(), sizes);
        }
    }

    TEST(http_client_server, client_asks_for_gzip_and_decompresses_the_answer_when_enabled) {
        const auto text = patterned_text(100'000);
        const test_server server{[&](http::request& request) -> http::response {
            const auto accepted = request.header("Accept-Encoding").value_or("nothing");
            const auto coding = request.path() == "/unasked" ? "br" : "gzip";

            return {
                .headers = {{.name = "Content-Encoding", .value = coding},
                            {.name = "X-Accepted", .value = accepted},
                            {.name = "X-Port", .value = std::to_string(request.peer().port)}},
                .body = gzip(text),
            };
        }};
        http::client client{{.accept_compressed = true}};

        const auto sent = client.send({.url = server.url("/")});
        ASSERT_TRUE(sent) << sent.error();
        EXPECT_EQ(sent->headers.find("X-Accepted"), "gzip");
        EXPECT_EQ(sent->body.text(), text);
        EXPECT_FALSE(sent->headers.find("Content-Encoding"));
        EXPECT_FALSE(sent->headers.find("Content-Length"));

        auto streamed = client.stream({.url = server.url("/")});
        ASSERT_TRUE(streamed) << streamed.error();
        EXPECT_FALSE(streamed->body.size());
        EXPECT_EQ(read_all(streamed->body).value(), text);

        const auto unasked = client.send({.url = server.url("/unasked")});
        ASSERT_TRUE(unasked) << unasked.error();
        EXPECT_EQ(unasked->headers.find("Content-Encoding"), "br");
        EXPECT_TRUE(std::ranges::equal(unasked->body.bytes(), gzip(text)));
        EXPECT_EQ(unasked->headers.find("X-Port"), sent->headers.find("X-Port"));

        const auto expect_untouched = [&](const std::expected<http::response, rei::error>& response,
                                          std::string_view accepted) -> void {
            ASSERT_TRUE(response) << response.error();
            EXPECT_EQ(response->headers.find("X-Accepted"), accepted);
            EXPECT_EQ(response->headers.find("Content-Encoding"), "gzip");
            EXPECT_EQ(response->headers.find("Content-Length"), std::to_string(gzip(text).size()));
        };
        expect_untouched(client.send({
                             .url = server.url("/"),
                             .headers = {{.name = "Accept-Encoding", .value = "gzip;q=0.5"}},
                         }),
                         "gzip;q=0.5");
        expect_untouched(client.send({
                             .url = server.url("/"),
                             .headers = {{.name = "Range", .value = "bytes=0-9"}},
                         }),
                         "nothing");
        expect_untouched(client.send({.method = "HEAD", .url = server.url("/")}), "nothing");
        expect_untouched(http::client{}.send({.url = server.url("/")}), "nothing");
    }

    TEST(http_client_server, client_limits_a_decompressed_body_and_reports_a_broken_one) {
        const auto zeros = gzip(std::string(1024uz * 1024, '\0'));
        const test_server server{[&](http::request& request) -> http::response {
            auto body = zeros;
            if (request.path() == "/cut") {
                body.resize(body.size() - 1);
            } else if (request.path() == "/corrupt") {
                body.front() = std::byte{};
            } else if (request.path() == "/nothing") {
                return {
                    .headers = {{.name = "Content-Encoding", .value = "gzip"}},
                    .body = http::body{[](std::span<std::byte>) -> std::expected<std::size_t, rei::error> {
                        return 0;
                    }},
                };
            }

            return {.headers = {{.name = "Content-Encoding", .value = "gzip"}}, .body = std::move(body)};
        }};

        http::client client{{.max_body_size = 1024uz * 1024, .accept_compressed = true}};
        const auto whole = client.send({.url = server.url("/")});
        ASSERT_TRUE(whole) << whole.error();
        EXPECT_EQ(whole->body.size(), 1024uz * 1024);

        EXPECT_TRUE(tests::has_error(client.send({.url = server.url("/cut")}),
                                     crypto::make_error_code(crypto::error_code::truncated_data)));
        EXPECT_TRUE(tests::has_error(client.send({.url = server.url("/corrupt")}),
                                     crypto::make_error_code(crypto::error_code::corrupt_data)));

        const auto nothing = client.send({.url = server.url("/nothing")});
        ASSERT_TRUE(nothing) << nothing.error();
        EXPECT_TRUE(nothing->body.text().empty());

        http::client smaller{{.max_body_size = (1024uz * 1024) - 1, .accept_compressed = true}};
        EXPECT_TRUE(tests::has_error(smaller.send({.url = server.url("/")}),
                                     http::make_error_code(http::error_code::body_too_large)));
    }

    TEST(http_client_server, a_compressed_handler_answers_text_as_gzip_to_a_client_that_accepts_it) {
        const auto text = patterned_text(200'000);
        std::atomic<std::int32_t> calls{};
        const test_server server{http::compressed([&](http::request& request) -> http::response {
            http::response response{
                .headers = {{.name = "Content-Type", .value = "Application/JSON; charset=utf-8"},
                            {.name = "ETag", .value = "\"1\""}},
                .body = text,
            };
            if (request.path() == "/streamed") {
                response.body = http::body{text_reader(text, calls), text.size()};
            } else if (request.path() == "/live") {
                response.body = http::body::live(text_reader(text, calls));
            }

            return response;
        })};

        http::client asking{{.accept_compressed = true}};
        http::client raw{{.headers = {{.name = "Accept-Encoding", .value = "br, gzip;q=0.5"}}}};
        std::vector<std::size_t> sizes;
        for (const auto* const path : {"/whole", "/streamed", "/live"}) {
            const auto plain = asking.send({.url = server.url(path)});
            ASSERT_TRUE(plain) << plain.error();
            EXPECT_EQ(plain->body.text(), text);

            const auto packed = raw.send({.url = server.url(path)});
            ASSERT_TRUE(packed) << packed.error();
            EXPECT_EQ(packed->headers.find("Content-Encoding"), "gzip");
            EXPECT_EQ(packed->headers.find("Vary"), "Accept-Encoding");
            EXPECT_EQ(packed->headers.find("ETag"), "W/\"1\"");
            EXPECT_LT(packed->body.bytes().size(), text.size() / 10);
            sizes.push_back(packed->body.bytes().size());
        }
        EXPECT_LT(sizes[1], sizes[2]);

        const auto head = raw.send({.method = "HEAD", .url = server.url("/whole")});
        ASSERT_TRUE(head) << head.error();
        EXPECT_EQ(head->headers.find("Vary"), "Accept-Encoding");
        EXPECT_EQ(head->headers.find("Content-Length"), std::to_string(text.size()));
        EXPECT_FALSE(head->headers.find("Content-Encoding"));
    }

    TEST(http_client_server, a_compressed_handler_leaves_other_answers_and_clients_alone) {
        const auto text = patterned_text(2048);
        const test_server server{http::compressed([&](http::request& request) -> http::response {
            http::headers headers{{.name = "Content-Type", .value = "text/plain"}};
            if (request.path() == "/image") {
                headers.set("Content-Type", "image/png");
            } else if (request.path() == "/encoded") {
                headers.add("Content-Encoding", "br");
            } else if (request.path() == "/part") {
                headers.add("Content-Range", "bytes 0-2047/4096");
            } else if (request.path() == "/no-transform") {
                headers.add("Cache-Control", "public, no-transform");
            }

            return {.headers = headers, .body = request.path() == "/small" ? "small" : text};
        })};

        http::client client;
        const auto coding_of = [&](std::string_view path, std::string_view accepted) -> std::string {
            const auto response = client.send({
                .url = server.url(path),
                .headers = {{.name = "Accept-Encoding", .value = accepted}},
            });
            return response ? std::string{response->headers.find("Content-Encoding").value_or("none")}
                            : "failed";
        };

        EXPECT_EQ(coding_of("/image", "gzip"), "none");
        EXPECT_EQ(coding_of("/encoded", "gzip"), "br");
        EXPECT_EQ(coding_of("/part", "gzip"), "none");
        EXPECT_EQ(coding_of("/no-transform", "gzip"), "none");
        EXPECT_EQ(coding_of("/small", "gzip"), "none");

        EXPECT_EQ(coding_of("/", "deflate, GZIP ; q=0.001"), "gzip");
        EXPECT_EQ(coding_of("/", "*"), "gzip");
        EXPECT_EQ(coding_of("/", "gzip;q=0.0"), "none");
        EXPECT_EQ(coding_of("/", "gzip;q=0, *"), "none");
        EXPECT_EQ(coding_of("/", "*;q=0"), "none");
        EXPECT_EQ(coding_of("/", "br, deflate"), "none");
        EXPECT_EQ(coding_of("/", ""), "none");
    }

    TEST(http_client_server, a_served_folder_answers_files_with_their_type_length_and_date) {
        const auto text = patterned_text(32uz * 1024);
        const auto folder = make_folder("net_folder_files", {
                                                                {"style sheets/Main.CSS", "body {}"},
                                                                {"empty.unknown", ""},
                                                                {"large.txt", text},
                                                            });

        const test_server server{folder_router("/static/{path...}", folder)};
        http::client client;

        const auto style = client.send({.url = server.url("/static/style%20sheets/Main.CSS")});
        ASSERT_TRUE(style) << style.error();
        EXPECT_EQ(style->status, http::status::ok);
        EXPECT_EQ(style->headers.find("Content-Type"), "text/css; charset=utf-8");
        EXPECT_EQ(style->body.text(), "body {}");

        const auto empty = client.send({.url = server.url("/static/empty.unknown")});
        ASSERT_TRUE(empty) << empty.error();
        EXPECT_EQ(empty->status, http::status::ok);
        EXPECT_EQ(empty->headers.find("Content-Type"), "application/octet-stream");
        EXPECT_EQ(empty->headers.find("Content-Length"), "0");

        const auto large = client.send({.url = server.url("/static/large.txt")});
        ASSERT_TRUE(large) << large.error();
        EXPECT_EQ(large->body.text(), text);

        const auto head = client.send({.method = "HEAD", .url = server.url("/static/large.txt")});
        ASSERT_TRUE(head) << head.error();
        EXPECT_EQ(head->headers.find("Content-Length"), "32768");
        EXPECT_TRUE(head->body.text().empty());

        const auto date = large->headers.find("Last-Modified");
        ASSERT_TRUE(date);
        const auto unchanged = client.send({
            .url = server.url("/static/large.txt"),
            .headers = {{.name = "If-Modified-Since", .value = *date}},
        });
        ASSERT_TRUE(unchanged) << unchanged.error();
        EXPECT_EQ(unchanged->status, http::status::not_modified);

        const auto changed = std::filesystem::last_write_time(folder / "large.txt");
        std::filesystem::last_write_time(folder / "large.txt", changed - 24h);
        const auto older = client.send({
            .url = server.url("/static/large.txt"),
            .headers = {{.name = "If-Modified-Since", .value = *date}},
        });
        ASSERT_TRUE(older) << older.error();
        EXPECT_EQ(older->status, http::status::ok);

        const auto deleted = client.send({.method = "DELETE", .url = server.url("/static/large.txt")});
        ASSERT_TRUE(deleted) << deleted.error();
        EXPECT_EQ(deleted->status, http::status::method_not_allowed);
        EXPECT_EQ(deleted->headers.find("Allow"), "GET, HEAD");
    }

    TEST(http_client_server, a_served_folder_answers_an_index_under_a_final_slash) {
        const auto folder = make_folder("net_folder_index", {
                                                                {"index.html", "home"},
                                                                {"docs/index.html", "docs"},
                                                                {"images/a.png", "png"},
                                                            });

        const test_server server{folder_router("GET /{path...}", folder)};
        http::client client;
        const auto answer_to = [&](std::string_view path) -> std::string {
            const auto response = client.send({.url = server.url(path)});
            return response
                       ? std::format("{} {}{}", std::to_underlying(response->status),
                                     response->headers.find("Location").value_or(""), response->body.text())
                       : "failed";
        };

        EXPECT_EQ(answer_to("/"), "200 home");
        EXPECT_EQ(answer_to("/docs/"), "200 docs");
        EXPECT_EQ(answer_to("/docs?page=2"), "301 ./docs/?page=2");
        EXPECT_EQ(answer_to("/images/"), "404 ");
        EXPECT_EQ(answer_to("/images"), "404 ");
        EXPECT_EQ(answer_to("/index.html/"), "404 ");

        http::client following{{.max_redirects = 1}};
        const auto followed = following.send({.url = server.url("/docs")});
        ASSERT_TRUE(followed) << followed.error();
        EXPECT_EQ(followed->body.text(), "docs");

        EXPECT_TRUE(tests::has_error(http::serve_folder(folder / "missing", "path"),
                                     std::errc::no_such_file_or_directory));
        EXPECT_TRUE(
            tests::has_error(http::serve_folder(folder / "index.html", "path"), std::errc::not_a_directory));
    }

    TEST(http_client_server, a_served_folder_answers_nothing_outside_it) {
        const auto outside = make_folder("net_folder_outside", {
                                                                   {"secret.txt", "secret"},
                                                                   {"public/open.txt", "open"},
                                                                   {"public-too/secret.txt", "secret"},
                                                               });
        const auto folder = outside / "public";
        const auto secret = std::filesystem::absolute(outside / "secret.txt").generic_string();

        std::error_code unlinked;
        std::filesystem::create_symlink("open.txt", folder / "inner.txt", unlinked);
        std::filesystem::create_symlink("../secret.txt", folder / "outer.txt", unlinked);
        std::filesystem::create_directory_symlink("../public-too", folder / "outer", unlinked);

        const test_server server{folder_router("GET /static/{path...}", folder)};
        const auto status_of = [&](std::string_view path) -> std::string {
            const auto answer = exchange_raw(
                server.port(),
                std::format("GET /static/{} HTTP/1.1\r\nHost: a\r\nConnection: close\r\n\r\n", path));
            return answer ? answer->substr(9, 3) : "failed";
        };

        EXPECT_EQ(status_of("open.txt"), "200");
        if (!unlinked) {
            EXPECT_EQ(status_of("inner.txt"), "200");
        }

        EXPECT_EQ(status_of("../secret.txt"), "400");
        for (const auto& path : std::to_array<std::string>({
                 "..%2fsecret.txt",
                 "%2e%2E%2Fsecret.txt",
                 "..%5csecret.txt",
                 "..%5Copen.txt%2f..%5c..%2fsecret.txt",
                 "open.txt%2f..%2f..%2fsecret.txt",
                 "..%2fpublic-too%2fsecret.txt",
                 "..%20%2fsecret.txt",
                 "%2fetc%2fhostname",
                 "/etc/hostname",
                 secret,
                 std::format("/{}", secret),
                 "C:/Windows/win.ini",
                 "C%3a%5cWindows%5cwin.ini",
                 "%5c%5c%3f%5cC:%5cWindows%5cwin.ini",
                 "open.txt%00",
                 "open.txt%00.html",
                 "open.txt::$DATA",
                 "open.txt%20",
                 "open.txt.",
                 "open.txt/",
                 "open.txt%2f",
                 ".%2fopen.txt",
                 "nul",
                 "NUL.txt",
                 "con%20.txt",
                 "com1",
                 "%ff%fe",
                 "%252e%252e%252fsecret.txt",
                 "outer.txt",
                 "outer/secret.txt",
             })) {
            EXPECT_EQ(status_of(path), "404") << path;
        }
    }

    TEST(http_client_server, a_streamed_response_reads_in_full_buffers_and_forwards_as_a_body) {
        constexpr auto size = 40000uz;

        std::atomic<std::int32_t> calls{};
        std::string forward_from;
        http::client upstream;
        http::router router;
        ASSERT_TRUE(router.route("GET /source", [&](http::request&) -> http::response {
            return {.body = http::body{text_reader(patterned_text(size), calls), size}};
        }));
        ASSERT_TRUE(
            router.route("GET /forward", [&](http::request&) -> std::expected<http::response, rei::error> {
                return upstream.stream({.url = forward_from})
                    .transform([](http::response response) -> http::response {
                        return {.body = std::move(response.body)};
                    });
            }));

        const test_server server{router};
        forward_from = server.url("/source");
        http::client client;

        auto streamed = client.stream({.url = server.url("/source")});
        ASSERT_TRUE(streamed) << streamed.error();
        ASSERT_EQ(streamed->body.size(), size);

        std::array<std::byte, 7000> buffer{};
        std::string text;
        while (true) {
            const auto read = streamed->body.read(buffer);
            ASSERT_TRUE(read) << read.error();

            text += tests::as_text(std::span{buffer}.first(*read));
            if (*read < buffer.size()) {
                EXPECT_EQ(*read, size % buffer.size());
                break;
            }
        }
        EXPECT_EQ(text, patterned_text(size));

        const auto forwarded = client.send({.url = server.url("/forward")});
        ASSERT_TRUE(forwarded) << forwarded.error();
        EXPECT_EQ(forwarded->headers.find("Content-Length"), std::to_string(size));
        EXPECT_EQ(forwarded->body.text(), patterned_text(size));
    }

    TEST(http_client_server, request_bodies_are_read_on_demand_and_limited) {
        std::mutex mutex;
        std::vector<std::string> errors;

        http::router router;
        ASSERT_TRUE(router.route(
            "POST /echo", [](http::request& request) -> std::expected<http::response, rei::error> {
                return request.text().transform(
                    [](std::string_view text) -> http::response { return {.body = text}; });
            }));
        ASSERT_TRUE(
            router.route("POST /fail", [](http::request&) -> std::expected<http::response, rei::error> {
                // The code of a failed body read, but from elsewhere, such as a request to another server.
                return std::unexpected(rei::error{net::make_error_code(net::error_code::timed_out), "boom"});
            }));
        ASSERT_TRUE(router.route("POST /inject", [](http::request&) -> http::response {
            return {.headers = {{.name = "X-Echo", .value = "a\r\nX-Injected: b"}}};
        }));

        std::optional<test_server> server{std::in_place, router,
                                          http::server_options{
                                              .max_body_size = 8,
                                              .on_error = [&](const http::server_error& failed) -> void {
                                                  const std::scoped_lock lock{mutex};
                                                  errors.push_back(failed.error.detail());
                                              },
                                          }};
        http::client client;

        const auto echoed = client.send({.method = "POST", .url = server->url("/echo"), .body = "hello"});
        ASSERT_TRUE(echoed) << echoed.error();
        EXPECT_EQ(echoed->body.text(), "hello");

        std::atomic<std::int32_t> calls{};
        const auto chunked = client.send({
            .method = "POST",
            .url = server->url("/echo"),
            .body = http::body{text_reader("ab", calls)},
        });
        ASSERT_TRUE(chunked) << chunked.error();
        EXPECT_EQ(chunked->body.text(), "ab");
        EXPECT_EQ(calls, 1);

        const auto too_large =
            client.send({.method = "POST", .url = server->url("/echo"), .body = "longer than eight"});
        ASSERT_TRUE(too_large) << too_large.error();
        EXPECT_EQ(too_large->status, http::status::content_too_large);

        const auto failed = client.send({.method = "POST", .url = server->url("/fail")});
        ASSERT_TRUE(failed) << failed.error();
        EXPECT_EQ(failed->status, http::status::internal_server_error);

        // A response that can't be written is the handler's failure as well.
        const auto refused = client.send({.method = "POST", .url = server->url("/inject")});
        ASSERT_TRUE(refused) << refused.error();
        EXPECT_EQ(refused->status, http::status::internal_server_error);
        EXPECT_FALSE(refused->headers.find("x-injected"));

        server.reset();
        EXPECT_EQ(errors, (std::vector<std::string>{
                              "request body exceeds max_body_size",
                              "boom",
                              "invalid header value",
                          }));
    }

    TEST(http_client_server, a_refused_request_reaches_both_hooks_with_its_status_and_peer) {
        hook_log heard;
        const test_server server{
            [](http::request& request) -> std::expected<http::response, rei::error> {
                return request.text().transform(
                    [](std::string_view text) -> http::response { return {.body = text}; });
            },
            logging_options(heard, {.max_head_size = 256, .max_body_size = 8}),
        };

        struct refused_request {
            std::string text;
            std::vector<std::string> answers;
            std::string error;
        };
        const auto cases = std::to_array<refused_request>({
            {
                .text = "GET /fine HTTP/1.1\r\nHost: a\r\n\r\nBROKEN\r\n\r\n",
                .answers = {"200 OK, GET /fine", "400 Bad Request, - -"},
                .error = "400 Bad Request, malformed request or status line: invalid method",
            },
            {
                .text = "GET / HTTP/1.1\r\n\r\n",
                .answers = {"400 Bad Request, GET /"},
                .error = "400 Bad Request, malformed header: no Host header",
            },
            {
                .text = "GET /a/../b HTTP/1.1\r\nHost: a\r\n\r\n",
                .answers = {"400 Bad Request, GET /a/../b"},
                .error = "400 Bad Request, malformed request or status line: the request target has a dot "
                         "segment",
            },
            {
                .text = "POST /two HTTP/1.1\r\nHost: a\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nab",
                .answers = {"400 Bad Request, POST /two"},
                .error = "400 Bad Request, ambiguous or invalid message body length: repeated "
                         "Content-Length",
            },
            {
                .text = "PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n",
                .answers = {"505 HTTP Version Not Supported, - -"},
                .error = "505 HTTP Version Not Supported, unsupported HTTP version: only HTTP/1.0 and "
                         "HTTP/1.1",
            },
            {
                .text = std::format("GET /head HTTP/1.1\r\nHost: a\r\nX: {}\r\n\r\n", patterned_text(512)),
                .answers = {"431 Request Header Fields Too Large, GET /head"},
                .error = "431 Request Header Fields Too Large, message head too large: head exceeds the "
                         "size limit",
            },
            {
                .text = "POST /body HTTP/1.1\r\nHost: a\r\nContent-Length: 9\r\n\r\n123456789",
                .answers = {"413 Content Too Large, POST /body"},
                .error = "413 Content Too Large, message body too large: request body exceeds max_body_size",
            },
        });

        for (const auto& [text, answers, error] : cases) {
            auto socket = connect_to(server.port());
            ASSERT_TRUE(socket) << socket.error();
            const auto client = socket->local_endpoint();
            ASSERT_TRUE(client) << client.error();
            ASSERT_TRUE(send_text(*socket, text));
            ASSERT_TRUE(receive_text(*socket));

            const std::scoped_lock lock{heard.mutex};
            EXPECT_EQ(std::exchange(heard.answers, {}), answers);
            EXPECT_EQ(std::exchange(heard.errors, {}), std::vector{error});
            EXPECT_EQ(std::exchange(heard.peers, {}), std::vector(answers.size() + 1, *client));
        }
    }

    TEST(http_client_server, a_body_that_fails_cuts_the_answer_short_or_gives_500_when_nothing_went_out) {
        const auto failing_after = [](std::int32_t fills) -> http::body {
            return http::body{
                [fills](std::span<std::byte> out) mutable -> std::expected<std::size_t, rei::error> {
                    if (fills-- == 0) {
                        return std::unexpected(rei::error{core::error_code::unknown, "reader"});
                    }

                    std::ranges::fill(out, std::byte{'x'});
                    return out.size();
                }};
        };
        hook_log heard;

        http::router router;
        ASSERT_TRUE(router.route(
            "GET /cut", [&](http::request&) -> http::response { return {.body = failing_after(1)}; }));
        ASSERT_TRUE(router.route(
            "GET /nothing", [&](http::request&) -> http::response { return {.body = failing_after(0)}; }));
        ASSERT_TRUE(router.route("GET /fine", [&](http::request&) -> http::response { return {}; }));
        ASSERT_TRUE(router.route(
            "GET /endless", [&](http::request&) -> http::response { return {.body = failing_after(-1)}; }));

        {
            const test_server server{router, logging_options(heard)};

            const auto cut = exchange_raw(server.port(), "GET /cut HTTP/1.1\r\nHost: a\r\n\r\n");
            ASSERT_TRUE(cut) << cut.error();
            EXPECT_TRUE(cut->starts_with("HTTP/1.1 200 OK\r\n"));
            const auto nothing = exchange_raw(server.port(), "GET /fine HTTP/1.1\r\nHost: a\r\n\r\n"
                                                             "GET /nothing HTTP/1.1\r\nHost: a\r\n\r\n");
            ASSERT_TRUE(nothing) << nothing.error();
            EXPECT_TRUE(nothing->starts_with("HTTP/1.1 200 OK\r\n"));
            EXPECT_TRUE(nothing->contains("\r\n\r\nHTTP/1.1 500 Internal Server Error\r\n"));

            auto leaving = connect_to(server.port());
            ASSERT_TRUE(leaving) << leaving.error();
            ASSERT_TRUE(send_text(*leaving, "GET /endless HTTP/1.1\r\nHost: a\r\n\r\n"));
            std::array<std::byte, 16> first{};
            ASSERT_TRUE(leaving->receive(first));
        }

        EXPECT_EQ(heard.answers, (std::vector<std::string>{
                                     "200 OK, GET /cut",
                                     "200 OK, GET /fine",
                                     "500 Internal Server Error, GET /nothing",
                                     "200 OK, GET /endless",
                                 }));
        EXPECT_EQ(heard.errors, (std::vector<std::string>{
                                    "200 OK, unknown: reader",
                                    "500 Internal Server Error, unknown: reader",
                                }));
    }

    TEST(http_client_server, a_handler_that_words_errors_itself_keeps_the_status_the_server_would_send) {
        const auto silent = listen_locally();
        ASSERT_TRUE(silent) << silent.error();
        const auto silent_port = silent->local_endpoint().value().port;

        http::router router;
        ASSERT_TRUE(router.route(
            "POST /read", [](http::request& request) -> std::expected<http::response, rei::error> {
                return request.text().transform(
                    [](std::string_view text) -> http::response { return {.body = text}; });
            }));
        ASSERT_TRUE(
            router.route("POST /upstream", [&](http::request&) -> std::expected<http::response, rei::error> {
                http::client upstream{{.timeout = 20ms}};
                return upstream.send({.url = std::format("http://127.0.0.1:{}/", silent_port)});
            }));
        const auto worded = [&](http::request& request) -> std::expected<http::response, rei::error> {
            return router(request).or_else(
                [&](const rei::error& error) -> std::expected<http::response, rei::error> {
                    const auto status = request.status_of(error);
                    if (!status) {
                        return std::unexpected(error);
                    }

                    return http::response{.status = *status, .body = "worded"};
                });
        };

        const test_server plain{router, {.max_body_size = 8}};
        const test_server wrapped{worded, {.max_body_size = 8}};
        http::client client;

        for (const auto& [path, expected] : {
                 std::pair{"/read", http::status::content_too_large},
                 std::pair{"/upstream", http::status::internal_server_error},
             }) {
            const auto bare = client.send({.method = "POST", .url = plain.url(path), .body = "nine bytes"});
            ASSERT_TRUE(bare) << bare.error();
            EXPECT_EQ(bare->status, expected) << path;

            const auto answered =
                client.send({.method = "POST", .url = wrapped.url(path), .body = "nine bytes"});
            ASSERT_TRUE(answered) << answered.error();
            EXPECT_EQ(answered->status, expected) << path;
            EXPECT_EQ(answered->body.text(), "worded");
        }
    }

    TEST(http_client_server, expect_continue_is_answered_on_the_first_body_read) {
        http::router router;
        ASSERT_TRUE(router.route(
            "POST /read", [](http::request& request) -> std::expected<http::response, rei::error> {
                return request.text().transform(
                    [](std::string_view text) -> http::response { return {.body = text}; });
            }));
        ASSERT_TRUE(router.route("POST /ignore", [](http::request&) -> http::response {
            return {.status = http::status::forbidden};
        }));

        const test_server server{router};
        auto socket = connect_to(server.port());
        ASSERT_TRUE(socket) << socket.error();

        ASSERT_TRUE(send_text(*socket, "POST /read HTTP/1.1\r\nHost: a\r\nContent-Length: 5\r\n"
                                       "Expect: 100-continue\r\n\r\n"));
        const auto interim = receive_text(*socket, "\r\n\r\n");
        ASSERT_TRUE(interim) << interim.error();
        EXPECT_EQ(*interim, "HTTP/1.1 100 Continue\r\n\r\n");

        ASSERT_TRUE(send_text(*socket, "hello"));
        const auto echoed = receive_text(*socket, "\r\n\r\nhello");
        ASSERT_TRUE(echoed) << echoed.error();
        EXPECT_TRUE(echoed->starts_with("HTTP/1.1 200 OK\r\n"));

        ASSERT_TRUE(send_text(*socket, "POST /ignore HTTP/1.1\r\nHost: a\r\nContent-Length: 5\r\n"
                                       "Expect: 100-continue\r\n\r\n"));
        const auto refused = receive_text(*socket);
        ASSERT_TRUE(refused) << refused.error();
        EXPECT_TRUE(refused->starts_with("HTTP/1.1 403 Forbidden\r\n"));
        EXPECT_TRUE(refused->contains("Connection: close\r\n"));
    }

    TEST(http_client_server, malformed_requests_get_an_error_and_a_closed_connection) {
        const test_server server{[](http::request& request) -> http::response {
            return {.body = std::format("{}?{}", request.path(), request.query().value_or(""))};
        }};
        const auto status_line = [&](std::string_view request) -> std::string {
            const auto response = exchange_raw(server.port(), request);
            return response ? response->substr(0, response->find('\r')) : "failed";
        };

        EXPECT_EQ(status_line("GET / HTTP/1.1\r\n\r\n"), "HTTP/1.1 400 Bad Request");
        EXPECT_EQ(status_line("GET /a/../b HTTP/1.1\r\nHost: a\r\n\r\n"), "HTTP/1.1 400 Bad Request");
        EXPECT_EQ(status_line("GET /a/%2e%2E/b HTTP/1.1\r\nHost: a\r\n\r\n"), "HTTP/1.1 400 Bad Request");
        EXPECT_EQ(status_line("BROKEN\r\n\r\n"), "HTTP/1.1 400 Bad Request");
        EXPECT_EQ(status_line("GET / HTTP/1.1\r\nHost: a\r\nExpect: magic\r\n\r\n"),
                  "HTTP/1.1 417 Expectation Failed");
        EXPECT_EQ(status_line("GET / HTTP/2.0\r\nHost: a\r\n\r\n"),
                  "HTTP/1.1 505 HTTP Version Not Supported");

        const auto absolute =
            exchange_raw(server.port(), "GET http://a/x?y HTTP/1.1\r\nHost: a\r\nConnection: close\r\n\r\n");
        ASSERT_TRUE(absolute) << absolute.error();
        EXPECT_TRUE(absolute->starts_with("HTTP/1.1 200 OK\r\n"));
        EXPECT_TRUE(absolute->ends_with("\r\n\r\n/x?y"));
    }

    TEST(http_client_server, client_drops_a_pooled_connection_the_server_closed) {
        const test_server server{
            [](http::request& request) -> http::response {
                return {.body = std::to_string(request.peer().port)};
            },
            {.head_timeout = 200ms},
        };
        http::client client;

        // A POST is never sent twice, so the closed connection has to be noticed before it is used.
        const auto first = client.send({.method = "POST", .url = server.url("/")});
        ASSERT_TRUE(first) << first.error();

        std::this_thread::sleep_for(500ms);

        const auto second = client.send({.method = "POST", .url = server.url("/")});
        ASSERT_TRUE(second) << second.error();
        EXPECT_NE(first->body.text(), second->body.text());
    }

    TEST(http_client_server, client_drops_unread_input_and_retries_a_connection_closed_mid_request) {
        auto listener = listen_locally();
        ASSERT_TRUE(listener) << listener.error();
        const auto port = listener->local_endpoint().value().port;

        // Every connection answers one request. The first adds a response nobody asked for, and the
        // second closes once the next request has arrived.
        std::jthread server{[&] -> void {
            for (const std::string_view extra :
                 {"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nextra", "", ""}) {
                auto socket = listener->accept();
                if (!socket || !socket->set_timeout(5s) || !receive_text(*socket, "\r\n\r\n")) {
                    return;
                }

                (void)send_text(*socket,
                                std::format("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok{}", extra));
                (void)receive_text(*socket, "\r\n\r\n");
            }
        }};

        http::client client;
        for (auto i = 0; i < 3; i++) {
            const auto response = client.send({.url = std::format("http://127.0.0.1:{}/", port)});
            ASSERT_TRUE(response) << response.error();
            EXPECT_EQ(response->body.text(), "ok");
        }
    }

    TEST(http_client_server, client_skips_a_few_interim_responses_and_gives_up_after_too_many) {
        auto listener = listen_locally();
        ASSERT_TRUE(listener) << listener.error();
        const auto port = listener->local_endpoint().value().port;

        std::jthread server{[&] -> void {
            auto socket = listener->accept();
            if (!socket || !socket->set_timeout(5s)) {
                return;
            }

            for (const auto count : {3uz, 1000uz}) {
                if (!receive_text(*socket, "\r\n\r\n")) {
                    return;
                }

                std::string answer;
                for (auto i = 0uz; i < count; i++) {
                    answer += "HTTP/1.1 103 Early Hints\r\n\r\n";
                }
                (void)send_text(*socket, answer + "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
            }
        }};

        http::client client{{.io_timeout = 5s}};
        const auto url = std::format("http://127.0.0.1:{}/", port);

        const auto few = client.send({.url = url});
        ASSERT_TRUE(few) << few.error();
        EXPECT_EQ(few->body.text(), "ok");

        EXPECT_TRUE(tests::has_error(client.send({.url = url}), http::error_code::head_too_large));
    }

    TEST(http_client_server, client_reports_an_answer_that_came_before_the_whole_body_was_sent) {
        const auto handler = [](http::request&) -> http::response {
            return {.status = http::status::content_too_large, .body = "too large"};
        };
        const test_server plain{handler};
        const test_server secure{handler, {.tls = test_acceptor()}};
        http::client client{{.tls = test_connector()}};

        for (const auto& url : {plain.url("/"), secure.url("/")}) {
            const auto response = client.send({
                .method = "POST",
                .url = url,
                .body = std::string(16uz * 1024 * 1024, 'a'),
            });
            ASSERT_TRUE(response) << url << ": " << response.error();
            EXPECT_EQ(response->status, http::status::content_too_large);
            EXPECT_EQ(response->body.text(), "too large");
        }
    }

    TEST(http_client_server, a_client_that_reads_only_after_its_whole_body_still_gets_an_early_answer) {
        const auto handler = [](http::request& request) -> std::expected<http::response, rei::error> {
            return request.text().transform(
                [](std::string_view text) -> http::response { return {.body = text}; });
        };
        const test_server plain{handler, {.max_body_size = 8}};
        const test_server secure{handler, {.max_body_size = 8, .tls = test_acceptor()}};

        const std::string body(16uz * 1024 * 1024, 'a');
        const auto request =
            std::format("POST / HTTP/1.1\r\nHost: a\r\nContent-Length: {}\r\n\r\n", body.size()) + body;
        const auto upload = [&](auto& stream) -> void {
            const auto sent = send_text(stream, request);
            ASSERT_TRUE(sent) << sent.error();

            const auto answer = receive_text(stream);
            ASSERT_TRUE(answer) << answer.error();
            EXPECT_TRUE(answer->starts_with("HTTP/1.1 413 Content Too Large\r\n"));
        };

        auto socket = connect_to(plain.port());
        ASSERT_TRUE(socket) << socket.error();
        upload(*socket);

        auto secured = connect_to(secure.port());
        ASSERT_TRUE(secured) << secured.error();
        auto stream = test_connector().connect(std::move(*secured), "localhost");
        ASSERT_TRUE(stream) << stream.error();
        upload(*stream);
    }

    TEST(http_client_server, client_stops_a_body_on_an_early_error_and_sends_the_rest_after_an_early_ok) {
        constexpr auto body_size = 64uz * 1024 * 1024;
        constexpr auto received_before_answer = 1024uz * 1024;

        auto listener = listen_locally();
        ASSERT_TRUE(listener) << listener.error();
        const auto port = listener->local_endpoint().value().port;

        const auto answer = [&](auto& stream, std::string_view head) -> void {
            if (receive_exactly(stream, received_before_answer) && send_text(stream, head) &&
                receive_text(stream, "\r\n0\r\n\r\n")) {
                (void)send_text(stream, "done");
            }
        };
        std::jthread server{[&] -> void {
            for (const auto secure : {false, true}) {
                for (const std::string_view head : {
                         "HTTP/1.1 103 Early Hints\r\n\r\n"
                         "HTTP/1.1 413 Content Too Large\r\nContent-Length: 4\r\n\r\nfull",
                         "HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\n",
                     }) {
                    auto socket = listener->accept();
                    if (!socket || !socket->set_timeout(5s)) {
                        return;
                    }

                    if (!secure) {
                        answer(*socket, head);
                    } else if (auto stream = test_acceptor().accept(std::move(*socket))) {
                        answer(*stream, head);
                    }
                }
            }
        }};

        http::client client{{.io_timeout = 5s, .tls = test_connector()}};
        for (const auto* const scheme : {"http", "https"}) {
            for (const auto expected : {http::status::content_too_large, http::status::ok}) {
                auto produced = 0uz;
                const auto response = client.send({
                    .method = "POST",
                    .url = std::format("{}://127.0.0.1:{}/", scheme, port),
                    .body =
                        http::body{[&](std::span<std::byte> out) -> std::expected<std::size_t, rei::error> {
                            const auto size = std::min(out.size(), body_size - produced);
                            std::ranges::fill(out.first(size), std::byte{'a'});
                            produced += size;

                            return size;
                        }},
                });

                ASSERT_TRUE(response) << scheme << ": " << response.error();
                EXPECT_EQ(response->status, expected);
                EXPECT_EQ(response->body.text(), expected == http::status::ok ? "done" : "full");
                EXPECT_EQ(produced == body_size, expected == http::status::ok);
            }
        }
    }

    TEST(http_client_server, client_closes_idle_connections_to_origins_it_stopped_using) {
        auto listener = listen_locally();
        ASSERT_TRUE(listener) << listener.error();
        const auto port = listener->local_endpoint().value().port;

        // Answers one request, then waits for the client to close the connection.
        auto closed = false;
        std::jthread unused{[&] -> void {
            auto socket = listener->accept();
            if (!socket || !socket->set_timeout(5s) || !receive_text(*socket, "\r\n\r\n")) {
                return;
            }

            (void)send_text(*socket, "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
            closed = receive_text(*socket).has_value();
        }};

        const test_server server{[](http::request&) -> http::response { return {}; }};
        http::client client{{.idle_timeout = 100ms}};

        ASSERT_TRUE(client.send({.url = std::format("http://127.0.0.1:{}/", port)}));
        std::this_thread::sleep_for(300ms);
        ASSERT_TRUE(client.send({.url = server.url("/")}));

        unused.join();
        EXPECT_TRUE(closed);
    }

    TEST(http_client_server, redirects_are_followed_only_when_enabled) {
        http::router router;
        ASSERT_TRUE(router.route("GET /old", [](http::request&) -> http::response {
            return {.status = http::status::found, .headers = {{.name = "Location", .value = "/new"}}};
        }));
        ASSERT_TRUE(router.route("POST /form", [](http::request&) -> http::response {
            return {.status = http::status::see_other, .headers = {{.name = "Location", .value = "/new"}}};
        }));
        ASSERT_TRUE(router.route("GET /loop", [](http::request&) -> http::response {
            return {.status = http::status::found, .headers = {{.name = "Location", .value = "/loop"}}};
        }));
        ASSERT_TRUE(router.route("/new", [](http::request& request) -> http::response {
            return {.body = request.head().method};
        }));

        const test_server server{router};

        http::client plain;
        const auto unfollowed = plain.send({.url = server.url("/old")});
        ASSERT_TRUE(unfollowed) << unfollowed.error();
        EXPECT_EQ(unfollowed->status, http::status::found);
        EXPECT_EQ(unfollowed->headers.find("Location"), "/new");

        http::client following{{.max_redirects = 3}};
        const auto followed = following.send({.url = server.url("/old")});
        ASSERT_TRUE(followed) << followed.error();
        EXPECT_EQ(followed->body.text(), "GET");

        const auto rewritten = following.send({.method = "POST", .url = server.url("/form"), .body = "data"});
        ASSERT_TRUE(rewritten) << rewritten.error();
        EXPECT_EQ(rewritten->body.text(), "GET");

        EXPECT_TRUE(tests::has_error(following.send({.url = server.url("/loop")}),
                                     http::error_code::too_many_redirects));
    }

    TEST(http_client_server, redirects_to_another_origin_drop_credentials_and_host) {
        const test_server target{[](http::request& request) -> http::response {
            const auto field = [&](std::string_view name) -> std::string_view {
                return request.header(name).value_or("none");
            };

            const auto seen =
                std::format("{} {} {}", field("authorization"), field("user-agent"), field("host"));
            return {.body = seen};
        }};
        const test_server origin{[&](http::request&) -> http::response {
            return {
                .status = http::status::found,
                .headers = {{.name = "Location", .value = target.url("/")}},
            };
        }};

        http::client client{{
            .max_redirects = 1,
            .headers = {{.name = "Authorization", .value = "secret"}, {.name = "User-Agent", .value = "rei"}},
        }};

        const auto response =
            client.send({.url = origin.url("/"), .headers = {{.name = "Host", .value = "virtual"}}});
        ASSERT_TRUE(response) << response.error();
        EXPECT_EQ(response->body.text(), std::format("none rei 127.0.0.1:{}", target.port()));
    }

    TEST(http_client_server, client_reports_timeouts_and_unsupported_urls) {
        const test_server server{[](http::request&) -> http::response {
            std::this_thread::sleep_for(300ms);
            return {};
        }};

        http::client impatient{{.io_timeout = 50ms}};
        EXPECT_TRUE(tests::has_error(impatient.send({.url = server.url("/")}), net::error_code::timed_out));

        http::client backwards{{.io_timeout = -1ms}};
        EXPECT_TRUE(tests::has_error(backwards.send({.url = server.url("/")}), std::errc::invalid_argument));

        http::client client;
        EXPECT_TRUE(tests::has_error(client.send({.url = "ftp://example.com/"}), std::errc::not_supported));
        EXPECT_TRUE(tests::has_error(client.send({.url = "http://user:secret@127.0.0.1/"}),
                                     std::errc::invalid_argument));
    }

    TEST(http_client_server, a_request_can_have_a_timeout_of_its_own) {
        const test_server server{[](http::request&) -> http::response { return {.body = "ok"}; }};

        http::client without;
        EXPECT_TRUE(tests::has_error(without.send({.url = server.url("/"), .timeout = 0ms}),
                                     net::error_code::timed_out));
        EXPECT_TRUE(without.send({.url = server.url("/")}));

        http::client expired{{.timeout = 0ms}};
        EXPECT_TRUE(tests::has_error(expired.send({.url = server.url("/")}), net::error_code::timed_out));
        EXPECT_TRUE(expired.send({.url = server.url("/"), .timeout = 1min}));
        EXPECT_TRUE(expired.stream({.url = server.url("/"), .timeout = 1min}));
    }

    TEST(http_client_server, a_stopped_request_fails_and_its_connection_is_not_used_again) {
        for (const auto secure : {false, true}) {
            SCOPED_TRACE(secure);

            std::latch ended{1};
            std::stop_source source;
            http::router router;
            ASSERT_TRUE(router.route("GET /port", [](http::request& request) -> http::response {
                return {.body = std::to_string(request.peer().port)};
            }));
            ASSERT_TRUE(router.route("GET /silent", [&](http::request&) -> http::response {
                source.request_stop();
                ended.wait();
                return {};
            }));

            const test_server server{
                router,
                {.tls = secure ? std::optional{test_acceptor()} : std::nullopt},
            };
            http::client client{{.io_timeout = 5s, .tls = test_connector()}};

            const auto before = client.send({.url = server.url("/port"), .stop = source.get_token()});
            const auto stopped = client.send({.url = server.url("/silent"), .stop = source.get_token()});
            ended.count_down();
            const auto after = client.send({.url = server.url("/port")});

            ASSERT_TRUE(before) << before.error();
            EXPECT_TRUE(tests::has_error(stopped, std::errc::operation_canceled));
            ASSERT_TRUE(after) << after.error();
            EXPECT_NE(after->body.text(), before->body.text());

            EXPECT_TRUE(
                tests::has_error(client.send({.url = server.url("/port"), .stop = source.get_token()}),
                                 std::errc::operation_canceled));
        }
    }

    TEST(http_client_server, a_stop_ends_a_handshake_and_a_streamed_body) {
        auto listener = listen_locally();
        ASSERT_TRUE(listener) << listener.error();
        const auto port = listener->local_endpoint().value().port;
        http::client client{{.io_timeout = 5s, .tls = test_connector()}};

        std::stop_source during_handshake;
        auto silent = std::async(std::launch::async, [&] -> std::expected<net::socket, rei::error> {
            auto accepted = listener->accept();
            during_handshake.request_stop();
            return accepted;
        });
        EXPECT_TRUE(tests::has_error(client.send({
                                         .url = std::format("https://127.0.0.1:{}/", port),
                                         .stop = during_handshake.get_token(),
                                     }),
                                     std::errc::operation_canceled));
        EXPECT_TRUE(silent.get());

        std::latch ended{1};
        const test_server server{[&](http::request&) -> http::response {
            return {.body = http::body{
                        [&, first = true](
                            std::span<std::byte> out) mutable -> std::expected<std::size_t, rei::error> {
                            if (!std::exchange(first, false)) {
                                ended.wait();
                                return 0;
                            }

                            std::ranges::fill(out, std::byte{'a'});
                            return out.size();
                        },
                    }};
        }};

        std::stop_source during_body;
        auto response = client.stream({.url = server.url("/"), .stop = during_body.get_token()});
        ASSERT_TRUE(response) << response.error();

        std::array<std::byte, 8> buffer{};
        EXPECT_EQ(response->body.read(buffer), buffer.size());
        during_body.request_stop();

        std::vector<std::byte> rest(1024uz * 1024);
        EXPECT_TRUE(tests::has_error(response->body.read(rest), std::errc::operation_canceled));
        ended.count_down();
    }

    TEST(http_client_server, https_verifies_the_server_offers_http_1_1_and_pools_apart_from_http) {
        const auto handler = [](http::request& request) -> http::response {
            return {.body = std::to_string(request.peer().port)};
        };
        const test_server secure{handler, {.tls = test_acceptor()}};
        const test_server plain{handler};

        auto identity = tls::identity::make(tests::localhost_certificate, tests::localhost_key);
        const test_server h2_only{
            handler,
            {.tls = tls::acceptor::make({.identity = identity.value(), .application_protocols = {"h2"}})
                        .value()},
        };

        http::client defaults;
        EXPECT_TRUE(
            tests::has_error(defaults.send({.url = secure.url("/")}), tls::error_code::certificate_rejected));
        EXPECT_TRUE(
            tests::has_error(defaults.send({.url = h2_only.url("/")}), tls::error_code::handshake_failed));

        http::client client{{.tls = test_connector()}};
        const auto first = client.send({.url = secure.url("/")});
        ASSERT_TRUE(first) << first.error();
        const auto second = client.send({.url = secure.url("/")});
        ASSERT_TRUE(second) << second.error();
        EXPECT_EQ(first->body.text(), second->body.text());

        ASSERT_TRUE(client.send({.url = plain.url("/")}));
        EXPECT_TRUE(tests::has_error(client.send({.url = std::format("https://127.0.0.1:{}/", plain.port())}),
                                     tls::error_code::handshake_failed));
    }

    TEST(http_client_server, https_server_bounds_the_handshake_and_reports_no_peer_that_left) {
        std::mutex mutex;
        std::vector<std::error_code> reported;
        std::vector<std::optional<net::ip_endpoint>> peers;
        std::optional<net::ip_endpoint> plain_client;

        {
            const test_server server{
                [](http::request&) -> http::response { return {.body = "ok"}; },
                {
                    .head_timeout = 200ms,
                    .on_error = [&](const http::server_error& failed) -> void {
                        const std::scoped_lock lock{mutex};
                        reported.push_back(failed.error.code());
                        peers.push_back(failed.peer);
                        EXPECT_FALSE(failed.status);
                    },
                    .tls = test_acceptor(),
                },
            };

            auto socket = connect_to(server.port());
            ASSERT_TRUE(socket) << socket.error();
            auto dropped = test_connector().connect(std::move(*socket), "localhost");
            ASSERT_TRUE(dropped) << dropped.error();
            ASSERT_TRUE(send_text(*dropped, "GET / HTTP/1.1\r\nHost: a\r\n\r\n"));
            const auto answered = receive_text(*dropped, "\r\n\r\nok");
            ASSERT_TRUE(answered) << answered.error();
            ASSERT_TRUE(dropped->socket().close());

            ASSERT_TRUE(connect_to(server.port()));

            const auto started = std::chrono::steady_clock::now();
            auto stalled = connect_to(server.port());
            ASSERT_TRUE(stalled) << stalled.error();
            const auto closed = receive_text(*stalled);
            EXPECT_TRUE(closed) << closed.error();
            const auto elapsed = std::chrono::steady_clock::now() - started;
            EXPECT_GE(elapsed, 200ms);
            EXPECT_LT(elapsed, 2s);

            auto plain = connect_to(server.port());
            ASSERT_TRUE(plain) << plain.error();
            plain_client = plain->local_endpoint().value();
            ASSERT_TRUE(send_text(*plain, "GET / HTTP/1.1\r\nHost: a\r\n\r\n"));
            (void)receive_text(*plain);
        }

        const std::scoped_lock lock{mutex};
        EXPECT_EQ(reported, std::vector{tls::make_error_code(tls::error_code::handshake_failed)});
        EXPECT_EQ(peers, std::vector{plain_client});
    }

    TEST(http_client_server, a_close_without_close_notify_ends_keep_alive_but_truncates_a_body) {
        auto listener = listen_locally();
        ASSERT_TRUE(listener) << listener.error();
        const auto port = listener->local_endpoint().value().port;
        const auto acceptor = test_acceptor();

        std::jthread server{[&] -> void {
            const auto accept_request = [&] -> std::optional<tls::stream> {
                auto socket = listener->accept();
                if (!socket || !socket->set_timeout(5s)) {
                    return std::nullopt;
                }

                auto stream = acceptor.accept(std::move(*socket));
                if (!stream || !receive_text(*stream, "\r\n\r\n")) {
                    return std::nullopt;
                }

                return std::move(*stream);
            };
            constexpr std::string_view until_close = "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\npartial";

            auto pooled = accept_request();
            if (!pooled || !send_text(*pooled, "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok") ||
                !receive_text(*pooled, "\r\n\r\n") || !pooled->socket().close()) {
                return;
            }

            auto announced = accept_request();
            if (!announced || !send_text(*announced, until_close) ||
                !announced->shutdown(net::shutdown_mode::send)) {
                return;
            }

            auto cut = accept_request();
            if (cut && send_text(*cut, until_close)) {
                (void)cut->socket().close();
            }
        }};

        http::client client{{.tls = test_connector()}};
        const auto url = std::format("https://localhost:{}/", port);

        const auto first = client.send({.url = url});
        ASSERT_TRUE(first) << first.error();
        EXPECT_EQ(first->body.text(), "ok");

        const auto retried = client.send({.url = url});
        ASSERT_TRUE(retried) << retried.error();
        EXPECT_EQ(retried->body.text(), "partial");

        EXPECT_TRUE(tests::has_error(client.send({.url = url}), tls::error_code::truncated));
    }

    TEST(http_client_server, limits_are_optional) {
        const test_server server{
            [](http::request& request) -> std::expected<http::response, rei::error> {
                return request.text().transform([&](std::string_view text) -> http::response {
                    http::response echoed{.body = text};
                    for (const auto& field : request.head().headers) {
                        echoed.headers.add(field.name, field.value);
                    }

                    return echoed;
                });
            },
            {.max_head_size = std::nullopt, .max_headers = std::nullopt, .max_body_size = std::nullopt},
        };
        http::client client{{
            .max_head_size = std::nullopt,
            .max_headers = std::nullopt,
            .max_body_size = std::nullopt,
        }};

        // More fields and a longer head than either side takes by default.
        http::client_request request{.method = "POST", .url = server.url("/"), .body = "hello"};
        for (auto i = 0; i < 300; i++) {
            request.headers.add(std::format("X-{}", i), std::string(500, 'x'));
        }

        const auto response = client.send(std::move(request));
        ASSERT_TRUE(response) << response.error();
        EXPECT_EQ(response->body.text(), "hello");
        EXPECT_EQ(response->headers.find("x-299"), std::string(500, 'x'));
    }

    TEST(http_client_server, timeouts_may_be_absent_or_far_off_and_a_negative_one_is_reported) {
        const auto handler = [](http::request&) -> http::response { return {.body = "ok"}; };

        const test_server patient{handler, {.head_timeout = std::nullopt, .io_timeout = std::nullopt}};
        http::client client{{
            .connect_timeout = std::nullopt,
            .io_timeout = std::nullopt,
            .timeout = std::nullopt,
            .idle_timeout = std::nullopt,
        }};

        // The second request takes the connection of the first from the pool.
        for (auto i = 0; i < 2; i++) {
            const auto response = client.send({.url = patient.url("/")});
            ASSERT_TRUE(response) << response.error();
            EXPECT_EQ(response->body.text(), "ok");
        }

        const auto year = std::chrono::hours{24 * 365};
        const test_server unhurried{
            handler,
            {.head_timeout = std::chrono::milliseconds::max(), .io_timeout = year},
        };
        http::client far{{
            .connect_timeout = year,
            .io_timeout = year,
            .timeout = std::chrono::milliseconds::max(),
        }};

        const auto answered = far.send({.url = unhurried.url("/")});
        EXPECT_TRUE(answered) << answered.error();

        std::atomic<int> reports{0};
        const test_server broken{
            handler,
            {
                .io_timeout = -1ms,
                .on_error = [&](const http::server_error& failed) -> void {
                    reports += failed.error.code() == std::errc::invalid_argument ? 1 : 0;
                },
            },
        };

        EXPECT_FALSE(client.send({.url = broken.url("/")}));
        EXPECT_EQ(reports, 1);
    }

    TEST(http_client_server, stop_closes_idle_connections_and_lets_a_running_request_announce_it) {
        http::server* stopped = nullptr;
        http::server server{[&](http::request&) -> http::response {
            stopped->stop();
            return {.body = "ok"};
        }};
        stopped = &server;

        const auto local = server.listen({.address = "127.0.0.1", .port = 0});
        ASSERT_TRUE(local) << local.error();
        std::jthread running{[&] -> void { (void)server.run(); }};

        // Idles until the stop, which would otherwise wait for its head_timeout.
        const auto idle = connect_to(local->port);
        ASSERT_TRUE(idle) << idle.error();

        const auto start = std::chrono::steady_clock::now();
        const auto response = exchange_raw(local->port, "GET / HTTP/1.1\r\nHost: a\r\n\r\n");
        ASSERT_TRUE(response) << response.error();
        EXPECT_TRUE(response->contains("Connection: close\r\n"));
        EXPECT_TRUE(response->ends_with("\r\n\r\nok"));

        running.join();
        EXPECT_LT(std::chrono::steady_clock::now() - start, 2s);
    }

    TEST(http_client_server, a_run_with_a_stop_token_ends_when_a_stop_is_requested) {
        std::stop_source stop;
        http::server server{[&](http::request&) -> http::response {
            stop.request_stop();
            return {.body = "ok"};
        }};
        const auto local = server.listen({.address = "127.0.0.1", .port = 0});
        ASSERT_TRUE(local) << local.error();
        std::jthread running{[&] -> void { EXPECT_TRUE(server.run(stop.get_token())); }};

        const auto response = exchange_raw(local->port, "GET / HTTP/1.1\r\nHost: a\r\n\r\n");
        ASSERT_TRUE(response) << response.error();
        EXPECT_TRUE(response->contains("Connection: close\r\n"));
    }

    TEST(http_client_server, stop_timeout_ends_a_slow_request_an_unread_answer_and_a_handshake) {
        for (const auto secure : {false, true}) {
            std::latch handled{2};
            std::atomic<std::int32_t> reports{};

            http::router router;
            ASSERT_TRUE(router.route(
                "POST /slow", [&](http::request& request) -> std::expected<http::response, rei::error> {
                    handled.count_down();
                    return request.text().transform(
                        [](std::string_view text) -> http::response { return {.body = text}; });
                }));
            ASSERT_TRUE(router.route("GET /endless", [&](http::request&) -> http::response {
                handled.count_down();
                return {.body = http::body{
                            [](std::span<std::byte> out) -> std::expected<std::size_t, rei::error> {
                                std::ranges::fill(out, std::byte{'a'});
                                return out.size();
                            }}};
            }));

            std::optional<test_server> server{
                std::in_place, router,
                http::server_options{
                    .head_timeout = 20s,
                    .io_timeout = 20s,
                    .stop_timeout = 200ms,
                    .on_error = [&](const http::server_error&) -> void { reports++; },
                    .tls = secure ? std::optional{test_acceptor()} : std::nullopt,
                }};

            const auto silent = connect_to(server->port());
            ASSERT_TRUE(silent) << silent.error();

            std::vector<net::any_stream> clients;
            for (const std::string_view request : {
                     "POST /slow HTTP/1.1\r\nHost: a\r\nContent-Length: 8\r\n\r\nhalf",
                     "GET /endless HTTP/1.1\r\nHost: a\r\n\r\n",
                 }) {
                auto socket = connect_to(server->port());
                ASSERT_TRUE(socket) << socket.error();

                if (secure) {
                    auto stream = test_connector().connect(std::move(*socket), "localhost");
                    ASSERT_TRUE(stream) << stream.error();
                    clients.emplace_back(std::move(*stream));
                } else {
                    clients.emplace_back(std::move(*socket));
                }
                ASSERT_TRUE(send_text(clients.back(), request));
            }
            handled.wait();

            const auto start = std::chrono::steady_clock::now();
            server.reset();
            const auto elapsed = std::chrono::steady_clock::now() - start;
            EXPECT_GE(elapsed, 200ms);
            EXPECT_LT(elapsed, 10s);
            EXPECT_EQ(reports, 0);
        }
    }

    TEST(http_client_server, a_101_with_an_upgrade_handler_hands_over_the_connection) {
        http::router router;
        ASSERT_TRUE(router.route("GET /raw", [](http::request& request) -> http::response {
            request.on_upgrade([](http::upgrade upgrade) -> std::expected<void, rei::error> {
                const auto stoppable = upgrade.stop.stop_possible();
                return send_text(upgrade.stream,
                                 std::format("{} {}", tests::as_text(upgrade.buffered), stoppable));
            });

            return {
                .status = http::status::switching_protocols,
                .headers = {{.name = "Upgrade", .value = "x-test"},
                            {.name = "Connection", .value = "Upgrade"}},
            };
        }));
        ASSERT_TRUE(router.route("GET /dropped", [](http::request& request) -> http::response {
            request.on_upgrade([](http::upgrade) -> std::expected<void, rei::error> { return {}; });
            return {.body = "not upgraded"};
        }));
        ASSERT_TRUE(router.route("GET /interim", [](http::request&) -> http::response {
            return {.status = http::status::switching_protocols};
        }));

        const test_server server{router};

        const auto upgraded = exchange_raw(server.port(), "GET /raw HTTP/1.1\r\nHost: a\r\n\r\nearly");
        ASSERT_TRUE(upgraded) << upgraded.error();
        EXPECT_EQ(*upgraded,
                  "HTTP/1.1 101 Switching Protocols\r\nUpgrade: x-test\r\nConnection: Upgrade\r\n\r\n"
                  "early true");

        const auto cleared =
            exchange_raw(server.port(), "GET /dropped HTTP/1.1\r\nHost: a\r\n\r\n"
                                        "GET /interim HTTP/1.1\r\nHost: a\r\nConnection: close\r\n\r\n");
        ASSERT_TRUE(cleared) << cleared.error();
        EXPECT_TRUE(cleared->starts_with("HTTP/1.1 200 OK\r\n"));
        EXPECT_TRUE(cleared->contains("not upgraded"));
        EXPECT_TRUE(cleared->contains("HTTP/1.1 500 Internal Server Error\r\n"));
        EXPECT_FALSE(cleared->contains("101"));
    }

    TEST(http_client_server, a_throwing_handler_is_answered_500_and_the_connection_goes_on) {
        std::mutex mutex;
        std::vector<rei::error> errors;

        http::router router;
        ASSERT_TRUE(router.route("GET /runtime",
                                 [](http::request&) -> http::response { throw std::runtime_error{"boom"}; }));
        ASSERT_TRUE(router.route("GET /system", [](http::request&) -> http::response {
            throw std::system_error{std::make_error_code(std::errc::no_such_file_or_directory)};
        }));
        ASSERT_TRUE(
            router.route("GET /other", [](http::request&) -> http::response { throw std::int32_t{7}; }));
        ASSERT_TRUE(
            router.route("GET /fine", [](http::request&) -> http::response { return {.body = "fine"}; }));

        const test_server server{router,
                                 {
                                     .on_error = [&](const http::server_error& failed) -> void {
                                         const std::scoped_lock lock{mutex};
                                         errors.push_back(failed.error);
                                         throw std::runtime_error{"on_error"};
                                     },
                                     .on_response = [](const http::server_response&) -> void {
                                         throw std::runtime_error{"on_response"};
                                     },
                                 }};

        auto socket = connect_to(server.port());
        ASSERT_TRUE(socket) << socket.error();
        for (const std::string_view path : {"/runtime", "/system", "/other"}) {
            ASSERT_TRUE(send_text(*socket, std::format("GET {} HTTP/1.1\r\nHost: a\r\n\r\n", path)));
            const auto failed = receive_text(*socket, "\r\n\r\n");
            ASSERT_TRUE(failed) << failed.error();
            EXPECT_TRUE(failed->starts_with("HTTP/1.1 500 Internal Server Error\r\n")) << path;
        }

        ASSERT_TRUE(send_text(*socket, "GET /fine HTTP/1.1\r\nHost: a\r\n\r\n"));
        const auto answered = receive_text(*socket, "\r\n\r\nfine");
        ASSERT_TRUE(answered) << answered.error();
        EXPECT_TRUE(answered->starts_with("HTTP/1.1 200 OK\r\n"));

        const std::scoped_lock lock{mutex};
        ASSERT_EQ(errors.size(), 3uz);
        EXPECT_EQ(errors[0].detail(), "boom");
        EXPECT_EQ(errors[1].code(), std::errc::no_such_file_or_directory);
        EXPECT_EQ(errors[2].code(), core::error_code::unknown);
    }

    TEST(http_client_server, a_throwing_body_reader_or_upgrade_handler_ends_only_its_connection) {
        std::mutex mutex;
        std::vector<std::string> errors;
        std::atomic<std::int32_t> reads{};

        {
            http::router router;
            ASSERT_TRUE(router.route("GET /stream", [&reads](http::request&) -> http::response {
                const auto reader =
                    [&reads](std::span<std::byte> out) -> std::expected<std::size_t, rei::error> {
                    if (reads++ > 0) {
                        throw std::runtime_error{"reader"};
                    }

                    std::ranges::fill(out, std::byte{'x'});
                    return out.size();
                };

                return {.body = http::body{reader}};
            }));
            ASSERT_TRUE(router.route("GET /raw", [](http::request& request) -> http::response {
                request.on_upgrade([](http::upgrade) -> std::expected<void, rei::error> {
                    throw std::runtime_error{"upgrade"};
                });

                return {
                    .status = http::status::switching_protocols,
                    .headers = {{.name = "Upgrade", .value = "x-test"},
                                {.name = "Connection", .value = "Upgrade"}},
                };
            }));
            ASSERT_TRUE(
                router.route("GET /fine", [](http::request&) -> http::response { return {.body = "fine"}; }));

            const test_server server{router,
                                     {
                                         .on_error = [&](const http::server_error& failed) -> void {
                                             const std::scoped_lock lock{mutex};
                                             errors.push_back(failed.error.detail());
                                         },
                                     }};
            http::client client;

            const auto cut = exchange_raw(server.port(), "GET /stream HTTP/1.1\r\nHost: a\r\n\r\n");
            ASSERT_TRUE(cut) << cut.error();
            EXPECT_TRUE(cut->starts_with("HTTP/1.1 200 OK\r\n"));
            EXPECT_TRUE(cut->ends_with("xx\r\n"));

            const auto upgraded = exchange_raw(server.port(), "GET /raw HTTP/1.1\r\nHost: a\r\n\r\n");
            ASSERT_TRUE(upgraded) << upgraded.error();
            EXPECT_TRUE(upgraded->starts_with("HTTP/1.1 101 Switching Protocols\r\n"));

            const auto answered = client.send({.url = server.url("/fine")});
            ASSERT_TRUE(answered) << answered.error();
            EXPECT_EQ(answered->body.text(), "fine");
        }

        const std::scoped_lock lock{mutex};
        EXPECT_EQ(errors, (std::vector<std::string>{"reader", "upgrade"}));
    }

    TEST(http_client_server, stop_wakes_an_idle_tls_connection_that_waits_for_readiness) {
        http::server server{[](http::request&) -> http::response { return {.body = "ok"}; },
                            {.tls = test_acceptor()}};
        const auto local = server.listen({.address = "127.0.0.1", .port = 0});
        ASSERT_TRUE(local) << local.error();
        std::jthread running{[&] -> void { (void)server.run(); }};

        auto socket = connect_to(local->port);
        ASSERT_TRUE(socket) << socket.error();
        const auto idle = test_connector().connect(std::move(*socket), "127.0.0.1");
        ASSERT_TRUE(idle) << idle.error();
        std::this_thread::sleep_for(50ms);

        const auto start = std::chrono::steady_clock::now();
        server.stop();
        running.join();
        EXPECT_LT(std::chrono::steady_clock::now() - start, 2s);
    }
} // namespace rei::net::tests
