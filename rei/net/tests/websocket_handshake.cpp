#include <cstddef>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/net/http.hpp"
#include "rei/net/tests/support.hpp"
#include "rei/net/websocket.hpp"
#include "rei/net/websocket/error_code.hpp"
#include "rei/net/websocket/protocol.hpp"

namespace rei::net::tests {
    namespace {
        namespace websocket = rei::net::websocket;

        constexpr std::string_view sample_key = "dGhlIHNhbXBsZSBub25jZQ==";
        constexpr std::string_view sample_accept = "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=";

        auto upgrade_request() -> http::request_head {
            return {
                .method = "GET",
                .target = "/chat",
                .headers =
                    {
                        {.name = "Host", .value = "server.example.com"},
                        {.name = "Upgrade", .value = "websocket"},
                        {.name = "Connection", .value = "Upgrade"},
                        {.name = "Sec-WebSocket-Key", .value = sample_key},
                        {.name = "Origin", .value = "http://example.com"},
                        {.name = "Sec-WebSocket-Protocol", .value = "chat, superchat"},
                        {.name = "Sec-WebSocket-Version", .value = "13"},
                    },
            };
        }

        auto with(http::request_head head, std::string_view name, std::optional<std::string_view> value)
            -> http::request_head {
            std::erase_if(head.headers,
                          [name](const http::header& header) -> bool { return header.name == name; });
            if (value) {
                head.headers.push_back({.name = name, .value = *value});
            }

            return head;
        }

        auto negotiated(std::string_view offer, const websocket::compression& wanted)
            -> std::optional<websocket::accepted_compression> {
            const auto head = with(upgrade_request(), "Sec-WebSocket-Extensions", offer);
            const auto checked = websocket::check_request(head);
            if (!checked) {
                return std::nullopt;
            }

            return websocket::accept_compression(checked->extensions, wanted);
        }

        auto switching_response() -> http::response_head {
            return {
                .status = http::status::switching_protocols,
                .headers =
                    {
                        {.name = "Upgrade", .value = "websocket"},
                        {.name = "Connection", .value = "Upgrade"},
                        {.name = "Sec-WebSocket-Accept", .value = sample_accept},
                    },
            };
        }
    } // namespace

    TEST(websocket_handshake, accept_value_matches_rfc_6455_and_keys_are_fresh_H1) {
        EXPECT_EQ(websocket::accept_value(sample_key), std::string{sample_accept});

        const auto first = websocket::make_key();
        const auto second = websocket::make_key();
        EXPECT_EQ(first.size(), 24u);
        EXPECT_NE(first, second);
        EXPECT_TRUE(websocket::check_request(with(upgrade_request(), "Sec-WebSocket-Key", first)));
    }

    TEST(websocket_handshake, a_valid_request_gives_its_offer) {
        const auto head = upgrade_request();
        const auto offer = websocket::check_request(head);
        ASSERT_TRUE(offer) << offer.error();
        EXPECT_EQ(offer->key, sample_key);
        EXPECT_EQ(offer->protocols, (std::vector<std::string_view>{"chat", "superchat"}));
        EXPECT_EQ(offer->origin, "http://example.com");

        auto listed = with(upgrade_request(), "Upgrade", "h2c, WebSocket");
        listed = with(listed, "Connection", "keep-alive, upgrade");
        listed = with(listed, "Origin", std::nullopt);
        listed = with(listed, "Sec-WebSocket-Protocol", std::nullopt);
        const auto lenient = websocket::check_request(listed);
        ASSERT_TRUE(lenient) << lenient.error();
        EXPECT_TRUE(lenient->protocols.empty());
        EXPECT_FALSE(lenient->origin);
    }

    TEST(websocket_handshake, a_malformed_request_is_a_bad_handshake_H9) {
        auto post = upgrade_request();
        post.method = "POST";
        EXPECT_TRUE(tests::has_error(websocket::check_request(post), websocket::error_code::bad_handshake));

        auto old = upgrade_request();
        old.version = http::version::http_1_0;
        EXPECT_TRUE(tests::has_error(websocket::check_request(old), websocket::error_code::bad_handshake));

        for (const auto& head : {
                 with(upgrade_request(), "Host", std::nullopt),
                 with(upgrade_request(), "Upgrade", std::nullopt),
                 with(upgrade_request(), "Upgrade", "h2c"),
                 with(upgrade_request(), "Connection", std::nullopt),
                 with(upgrade_request(), "Connection", "keep-alive"),
                 with(upgrade_request(), "Sec-WebSocket-Key", std::nullopt),
                 with(upgrade_request(), "Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ"),
                 with(upgrade_request(), "Sec-WebSocket-Key",
                      "dGhlIHNhbXBsZSBub25jZQ=="
                      "AAAA"),
                 with(upgrade_request(), "Sec-WebSocket-Key", "!GhlIHNhbXBsZSBub25jZQ=="),
                 with(upgrade_request(), "Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZWE="),
                 with(upgrade_request(), "Sec-WebSocket-Protocol", "chat, a b"),
             }) {
            EXPECT_TRUE(
                tests::has_error(websocket::check_request(head), websocket::error_code::bad_handshake));
        }

        auto twice = upgrade_request();
        twice.headers.push_back({.name = "Sec-WebSocket-Key", .value = sample_key});
        EXPECT_TRUE(tests::has_error(websocket::check_request(twice), websocket::error_code::bad_handshake));
    }

    TEST(websocket_handshake, a_version_other_than_13_is_unsupported_H10) {
        for (const auto version : {
                 std::optional<std::string_view>{"8"},
                 std::optional<std::string_view>{"14"},
                 std::optional<std::string_view>{},
             }) {
            EXPECT_TRUE(tests::has_error(
                websocket::check_request(with(upgrade_request(), "Sec-WebSocket-Version", version)),
                websocket::error_code::unsupported_version));
        }
    }

    TEST(websocket_handshake, extension_offers_must_parse_and_are_otherwise_ignored_H13) {
        for (const std::string_view value : {
                 "permessage-deflate",
                 "permessage-deflate; client_max_window_bits",
                 "permessage-deflate; client_max_window_bits=10, x-webkit-deflate-frame",
                 "foo; bar=\"baz\"",
                 R"(foo; bar="b\az")",
             }) {
            EXPECT_TRUE(websocket::check_request(with(upgrade_request(), "Sec-WebSocket-Extensions", value)))
                << value;
        }

        for (const std::string_view value : {
                 "",
                 "foo;",
                 "; bar",
                 "foo=1",
                 "\"foo\"",
                 "foo; bar=",
                 "foo; bar=\"\"",
                 "foo; bar=\"a b\"",
                 R"(foo; bar="a\")",
                 "foo; b@r",
             }) {
            EXPECT_TRUE(tests::has_error(
                websocket::check_request(with(upgrade_request(), "Sec-WebSocket-Extensions", value)),
                websocket::error_code::bad_handshake))
                << value;
        }
    }

    TEST(websocket_handshake, a_response_is_checked_against_the_request_H5_H6_H7) {
        const std::vector<std::string> offered{"chat", "superchat"};

        const auto plain = websocket::check_response(switching_response(), sample_key, offered);
        ASSERT_TRUE(plain) << plain.error();
        EXPECT_FALSE(plain->subprotocol);
        EXPECT_FALSE(plain->compression);

        auto chosen = switching_response();
        chosen.headers.push_back({.name = "Sec-WebSocket-Protocol", .value = "superchat"});
        const auto subprotocol = websocket::check_response(chosen, sample_key, offered);
        ASSERT_TRUE(subprotocol) << subprotocol.error();
        EXPECT_EQ(subprotocol->subprotocol, "superchat");

        auto unauthorized = switching_response();
        unauthorized.status = http::status::unauthorized;
        const auto rejected = websocket::check_response(unauthorized, sample_key, offered);
        ASSERT_TRUE(tests::has_error(rejected, websocket::error_code::handshake_rejected));
        EXPECT_EQ(rejected.error().detail(), "server answered 401 Unauthorized");

        auto unknown = switching_response();
        unknown.status = static_cast<http::status>(599);
        const auto odd = websocket::check_response(unknown, sample_key, offered);
        ASSERT_TRUE(tests::has_error(odd, websocket::error_code::handshake_rejected));
        EXPECT_EQ(odd.error().detail(), "server answered 599");

        std::vector<http::response_head> broken(6, switching_response());
        broken[0].headers.erase(broken[0].headers.begin());
        broken[1].headers[0].value = "h2c";
        broken[2].headers[1].value = "keep-alive";
        broken[3].headers[2].value = "s3pPLMBiTxaQ9kYGzzhZRbK+xOA=";
        broken[4].headers.push_back({.name = "Sec-WebSocket-Extensions", .value = "permessage-deflate"});
        broken[5].headers.push_back({.name = "Sec-WebSocket-Protocol", .value = "chat, superchat"});
        for (const auto& head : broken) {
            EXPECT_TRUE(tests::has_error(websocket::check_response(head, sample_key, offered),
                                         websocket::error_code::bad_handshake));
        }

        auto unoffered = switching_response();
        unoffered.headers.push_back({.name = "Sec-WebSocket-Protocol", .value = "other"});
        EXPECT_TRUE(tests::has_error(websocket::check_response(unoffered, sample_key, offered),
                                     websocket::error_code::bad_handshake));
        EXPECT_TRUE(tests::has_error(websocket::check_response(chosen, sample_key, {}),
                                     websocket::error_code::bad_handshake));
    }

    TEST(websocket_handshake, the_client_offers_what_chrome_does_and_asks_for_more_with_a_fallback) {
        constexpr std::string_view bare = "permessage-deflate; client_max_window_bits";

        EXPECT_EQ(websocket::offer_compression({}), bare);
        EXPECT_EQ(websocket::offer_compression({.send_window_bits = 9, .send_context_takeover = false}),
                  bare);
        EXPECT_EQ(websocket::offer_compression({.receive_window_bits = 10}),
                  std::format("{}; server_max_window_bits=10, {}", bare, bare));
        EXPECT_EQ(websocket::offer_compression({.receive_window_bits = 9, .receive_context_takeover = false}),
                  std::format("{}; server_max_window_bits=9; server_no_context_takeover, {}", bare, bare));

        const auto fallback = websocket::offer_compression({.receive_context_takeover = false});
        EXPECT_TRUE(websocket::check_request(with(upgrade_request(), "Sec-WebSocket-Extensions", fallback)));
        const auto honoured = negotiated(fallback, {});
        ASSERT_TRUE(honoured);
        EXPECT_EQ(honoured->extension, "permessage-deflate; server_no_context_takeover");
    }

    TEST(websocket_handshake, the_server_takes_the_first_offer_it_can_accept_rfc_7692_7_1) {
        const auto chrome = negotiated("permessage-deflate; client_max_window_bits", {});
        ASSERT_TRUE(chrome);
        EXPECT_EQ(chrome->extension, "permessage-deflate");
        EXPECT_EQ(chrome->compression, websocket::compression{});

        const auto firefox = negotiated("permessage-deflate", {.receive_window_bits = 10});
        ASSERT_TRUE(firefox);
        EXPECT_EQ(firefox->extension, "permessage-deflate");
        EXPECT_EQ(firefox->compression.receive_window_bits, 15);

        const auto limited =
            negotiated("permessage-deflate; client_max_window_bits", {.receive_window_bits = 10});
        ASSERT_TRUE(limited);
        EXPECT_EQ(limited->extension, "permessage-deflate; client_max_window_bits=10");
        EXPECT_EQ(limited->compression.receive_window_bits, 10);

        const auto fallback =
            negotiated("permessage-deflate; client_max_window_bits; server_max_window_bits=10, "
                       "permessage-deflate; client_max_window_bits",
                       {});
        ASSERT_TRUE(fallback);
        EXPECT_EQ(fallback->extension, "permessage-deflate; server_max_window_bits=10");
        EXPECT_EQ(fallback->compression.send_window_bits, 10);

        const auto never_raised = negotiated("permessage-deflate; server_max_window_bits=14", {});
        ASSERT_TRUE(never_raised);
        EXPECT_EQ(never_raised->extension, "permessage-deflate; server_max_window_bits=12");

        const auto autobahn =
            negotiated("permessage-deflate; client_no_context_takeover; client_max_window_bits=9", {});
        ASSERT_TRUE(autobahn);
        EXPECT_EQ(autobahn->extension,
                  "permessage-deflate; client_no_context_takeover; client_max_window_bits=9");
        EXPECT_EQ(autobahn->compression,
                  (websocket::compression{.receive_window_bits = 9, .receive_context_takeover = false}));

        const auto both_at_8 =
            negotiated(R"(permessage-deflate; server_max_window_bits="8"; client_max_window_bits=8)", {});
        ASSERT_TRUE(both_at_8);
        EXPECT_EQ(both_at_8->extension,
                  "permessage-deflate; server_max_window_bits=8; client_max_window_bits=8");
        EXPECT_EQ(both_at_8->compression,
                  (websocket::compression{.send_window_bits = 8, .receive_window_bits = 8}));

        const auto told = negotiated("x-webkit-deflate-frame, permessage-deflate; server_no_context_takeover",
                                     {.send_context_takeover = true, .receive_context_takeover = false});
        ASSERT_TRUE(told);
        EXPECT_EQ(told->extension,
                  "permessage-deflate; server_no_context_takeover; client_no_context_takeover");
        EXPECT_EQ(told->compression, (websocket::compression{.send_context_takeover = false,
                                                             .receive_context_takeover = false}));
    }

    TEST(websocket_handshake, the_server_declines_an_element_it_cant_accept_and_tries_the_next_rfc_7692_7) {
        for (const std::string_view element : {
                 "permessage-deflate; foo",
                 "permessage-deflate; server_no_context_takeover; server_no_context_takeover",
                 "permessage-deflate; client_max_window_bits=10; client_max_window_bits",
                 "permessage-deflate; server_no_context_takeover=1",
                 "permessage-deflate; client_no_context_takeover=x",
                 "permessage-deflate; server_max_window_bits",
                 "permessage-deflate; server_max_window_bits=7",
                 "permessage-deflate; server_max_window_bits=16",
                 "permessage-deflate; server_max_window_bits=08",
                 "permessage-deflate; client_max_window_bits=010",
                 "permessage-deflate; client_max_window_bits=a",
                 "x-webkit-deflate-frame",
             }) {
            EXPECT_FALSE(negotiated(element, {})) << element;

            const auto next = negotiated(std::format("{}, permessage-deflate", element), {});
            ASSERT_TRUE(next) << element;
            EXPECT_EQ(next->extension, "permessage-deflate") << element;
        }
    }

    TEST(websocket_handshake, the_client_reads_what_is_in_effect_off_the_101_rfc_7692_5) {
        const auto answered =
            [](std::string_view extension,
               const websocket::compression& offered) -> std::optional<websocket::compression> {
            auto head = switching_response();
            head.headers.push_back({.name = "Sec-WebSocket-Extensions", .value = extension});
            const auto agreed = websocket::check_response(head, sample_key, {}, offered);
            return agreed ? agreed->compression : std::nullopt;
        };

        EXPECT_EQ(answered("permessage-deflate", {}), websocket::compression{});
        EXPECT_EQ(answered("permessage-deflate; client_max_window_bits=10", {}),
                  (websocket::compression{.send_window_bits = 10}));
        EXPECT_EQ(answered("permessage-deflate; client_max_window_bits=14", {}), websocket::compression{});
        EXPECT_EQ(answered(R"(permessage-deflate; client_max_window_bits=8; server_max_window_bits="8")", {}),
                  (websocket::compression{.send_window_bits = 8, .receive_window_bits = 8}));
        EXPECT_EQ(
            answered("permessage-deflate; server_no_context_takeover; client_no_context_takeover", {}),
            (websocket::compression{.send_context_takeover = false, .receive_context_takeover = false}));
        EXPECT_EQ(
            answered("permessage-deflate", {.receive_window_bits = 10, .receive_context_takeover = false}),
            websocket::compression{});

        const auto none =
            websocket::check_response(switching_response(), sample_key, {}, websocket::compression{});
        ASSERT_TRUE(none) << none.error();
        EXPECT_FALSE(none->compression);
    }

    TEST(websocket_handshake, the_client_fails_on_an_answer_it_didnt_ask_for_or_cant_read_rfc_7692_5_7) {
        for (const std::string_view extension : {
                 "permessage-deflate, permessage-deflate",
                 "x-webkit-deflate-frame",
                 "permessage-deflate; foo",
                 "permessage-deflate; server_no_context_takeover; server_no_context_takeover",
                 "permessage-deflate; server_max_window_bits=16",
                 "permessage-deflate; server_max_window_bits",
                 "permessage-deflate; client_max_window_bits",
                 "permessage-deflate; client_max_window_bits=7",
                 "",
             }) {
            auto head = switching_response();
            head.headers.push_back({.name = "Sec-WebSocket-Extensions", .value = extension});
            EXPECT_TRUE(
                tests::has_error(websocket::check_response(head, sample_key, {}, websocket::compression{}),
                                 websocket::error_code::bad_handshake))
                << extension;
        }

        auto twice = switching_response();
        twice.headers.push_back({.name = "Sec-WebSocket-Extensions", .value = "permessage-deflate"});
        twice.headers.push_back({.name = "Sec-WebSocket-Extensions", .value = "permessage-deflate"});
        EXPECT_TRUE(
            tests::has_error(websocket::check_response(twice, sample_key, {}, websocket::compression{}),
                             websocket::error_code::bad_handshake));
    }
} // namespace rei::net::tests
