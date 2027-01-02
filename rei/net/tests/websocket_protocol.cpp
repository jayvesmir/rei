#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/crypto/compression.hpp"
#include "rei/net/tests/support.hpp"
#include "rei/net/websocket.hpp"
#include "rei/net/websocket/error_code.hpp"
#include "rei/net/websocket/protocol.hpp"

namespace rei::net::tests {
    namespace {
        namespace websocket = rei::net::websocket;

        auto bytes(std::initializer_list<std::uint8_t> values) -> std::vector<std::byte> {
            std::vector<std::byte> out;
            for (const auto value : values) {
                out.push_back(static_cast<std::byte>(value));
            }

            return out;
        }

        auto join(std::initializer_list<std::vector<std::byte>> parts) -> std::vector<std::byte> {
            std::vector<std::byte> out;
            for (const auto& part : parts) {
                out.insert(out.end(), part.begin(), part.end());
            }

            return out;
        }

        auto text_bytes(std::string_view text) -> std::vector<std::byte> {
            const auto view = tests::as_bytes(text);
            return {view.begin(), view.end()};
        }

        auto client_frame(std::uint8_t first, std::string_view payload) -> std::vector<std::byte> {
            return tests::encode_frame(first, tests::as_bytes(payload),
                                       std::array<std::uint8_t, 4>{0x37, 0xFA, 0x21, 0x3D});
        }

        struct received {
            std::vector<std::pair<websocket::kind, std::string>> messages;
            std::vector<websocket::close_status> closes;
            std::optional<rei::error> error;
            std::vector<std::byte> output;
            std::size_t runs{};
        };

        auto receive(websocket::protocol& protocol, std::vector<std::byte> input, std::size_t step)
            -> tests::received {
            tests::received out;
            std::string message;

            for (auto start = 0uz; start < input.size() && !out.error; start += step) {
                auto piece = std::span{input}.subspan(start, std::min(step, input.size() - start));
                while (!piece.empty()) {
                    const auto read = protocol.read(piece, out.output);
                    if (!read) {
                        out.error = read.error();
                        break;
                    }

                    piece = piece.subspan(read->consumed);
                    if (!read->event) {
                        continue;
                    }

                    if (std::holds_alternative<websocket::data>(*read->event)) {
                        const auto& data = std::get<websocket::data>(*read->event);
                        out.runs++;
                        message += tests::as_text(data.bytes);
                        if (data.last) {
                            out.messages.emplace_back(data.kind, std::exchange(message, {}));
                        }
                    } else {
                        out.closes.push_back(std::get<websocket::close_status>(*read->event));
                    }
                }
            }

            return out;
        }

        auto receive_all(websocket::role role, std::vector<std::byte> input,
                         std::optional<std::size_t> max_message_size = std::nullopt,
                         std::optional<websocket::compression> compression = std::nullopt)
            -> tests::received {
            websocket::protocol protocol{role, max_message_size, compression};
            const auto step = std::max(input.size(), 1uz);

            return receive(protocol, std::move(input), step);
        }

        auto deflated(std::span<const std::byte> data) -> std::vector<std::byte> {
            auto deflater = crypto::compressor<crypto::compression_format::deflate>::make();
            std::vector<std::byte> out;
            if (!deflater || !deflater->compress_chunk(data, crypto::chunk_mode::flush, out)) {
                return {};
            }

            out.resize(out.size() - 4);
            return out;
        }

        auto close_frame(std::uint16_t code) -> std::vector<std::byte> {
            return bytes(
                {0x88, 0x02, static_cast<std::uint8_t>(code >> 8u), static_cast<std::uint8_t>(code & 0xFFu)});
        }

        auto unmask(std::span<const std::byte> frame_bytes, std::size_t header_size) -> std::string {
            const auto key = frame_bytes.subspan(header_size - 4, 4);
            std::string payload;
            for (auto i = header_size; i < frame_bytes.size(); i++) {
                payload += static_cast<char>(frame_bytes[i] ^ key[(i - header_size) % 4]);
            }

            return payload;
        }

        auto close_code_in(std::span<const std::byte> output) -> std::optional<std::uint16_t> {
            const auto masked = output.size() == 8 && output[1] == std::byte{0x82};
            if ((output.size() != 4 || output[1] != std::byte{0x02}) && !masked) {
                return std::nullopt;
            }
            if (output[0] != std::byte{0x88}) {
                return std::nullopt;
            }

            const auto payload = masked ? unmask(output, 6) : std::string{tests::as_text(output.subspan(2))};
            return static_cast<std::uint16_t>((static_cast<std::uint8_t>(payload[0]) << 8u) |
                                              static_cast<std::uint8_t>(payload[1]));
        }

        auto fails_with(const tests::received& result, websocket::error_code code, std::uint16_t close)
            -> testing::AssertionResult {
            if (!result.error) {
                return testing::AssertionFailure() << "reading succeeded";
            }
            if (result.error->code() != code) {
                return testing::AssertionFailure() << "unexpected error " << *result.error;
            }
            if (close_code_in(result.output) != close) {
                return testing::AssertionFailure() << "the output isn't one close frame with " << close;
            }

            return testing::AssertionSuccess();
        }
    } // namespace

    TEST(websocket_protocol, reads_the_rfc_examples_F1_F2_F9_F10_P1_P2) {
        const auto hello =
            receive_all(websocket::role::client, bytes({0x81, 0x05, 0x48, 0x65, 0x6c, 0x6c, 0x6f}));
        ASSERT_FALSE(hello.error) << *hello.error;
        ASSERT_EQ(hello.messages.size(), 1u);
        EXPECT_EQ(hello.messages[0].first, websocket::kind::text);
        EXPECT_EQ(hello.messages[0].second, "Hello");

        const auto masked =
            receive_all(websocket::role::server,
                        bytes({0x81, 0x85, 0x37, 0xfa, 0x21, 0x3d, 0x7f, 0x9f, 0x4d, 0x51, 0x58}));
        ASSERT_FALSE(masked.error) << *masked.error;
        ASSERT_EQ(masked.messages.size(), 1u);
        EXPECT_EQ(masked.messages[0].second, "Hello");
        EXPECT_TRUE(masked.output.empty());

        const auto fragmented = receive_all(websocket::role::client,
                                            bytes({0x01, 0x03, 0x48, 0x65, 0x6c, 0x80, 0x02, 0x6c, 0x6f}));
        ASSERT_FALSE(fragmented.error) << *fragmented.error;
        ASSERT_EQ(fragmented.messages.size(), 1u);
        EXPECT_EQ(fragmented.messages[0].second, "Hello");

        const auto ping =
            receive_all(websocket::role::client, bytes({0x89, 0x05, 0x48, 0x65, 0x6c, 0x6c, 0x6f}));
        ASSERT_FALSE(ping.error) << *ping.error;
        EXPECT_TRUE(ping.messages.empty());
        ASSERT_EQ(ping.output.size(), 2u + 4 + 5);
        EXPECT_EQ(ping.output[0], std::byte{0x8A});
        EXPECT_EQ(ping.output[1], std::byte{0x85});
        EXPECT_EQ(unmask(ping.output, 6), "Hello");

        const auto pong =
            receive_all(websocket::role::server,
                        bytes({0x8a, 0x85, 0x37, 0xfa, 0x21, 0x3d, 0x7f, 0x9f, 0x4d, 0x51, 0x58}));
        ASSERT_FALSE(pong.error) << *pong.error;
        EXPECT_TRUE(pong.messages.empty());
        EXPECT_TRUE(pong.output.empty());

        const std::vector<std::byte> payload_256(256, std::byte{0x2A});
        const auto medium = receive_all(websocket::role::client, tests::encode_frame(0x82, payload_256));
        ASSERT_FALSE(medium.error) << *medium.error;
        ASSERT_EQ(medium.messages.size(), 1u);
        EXPECT_EQ(medium.messages[0].first, websocket::kind::binary);
        EXPECT_EQ(medium.messages[0].second.size(), 256u);

        const std::vector<std::byte> payload_64k(64uz * 1024, std::byte{0x2B});
        const auto large = receive_all(websocket::role::client, tests::encode_frame(0x82, payload_64k));
        ASSERT_FALSE(large.error) << *large.error;
        ASSERT_EQ(large.messages.size(), 1u);
        EXPECT_EQ(large.messages[0].second.size(), 64uz * 1024);
    }

    TEST(websocket_protocol, writes_lengths_in_their_shortest_form_and_masks_only_as_a_client_F1_F6) {
        websocket::protocol server{websocket::role::server, std::nullopt};
        std::vector<std::byte> output;
        ASSERT_TRUE(server.write(websocket::kind::text, tests::as_bytes("Hello"), true, output));
        EXPECT_EQ(output, bytes({0x81, 0x05, 0x48, 0x65, 0x6c, 0x6c, 0x6f}));

        for (const auto size : {0uz, 125uz, 126uz, 256uz, 0xFFFFuz, 0x10000uz}) {
            const std::vector<std::byte> payload(size, std::byte{0x2A});
            output.clear();
            ASSERT_TRUE(server.write(websocket::kind::binary, payload, true, output));
            EXPECT_EQ(output, tests::encode_frame(0x82, payload)) << size;
        }

        websocket::protocol client{websocket::role::client, std::nullopt};
        std::vector<std::byte> first;
        std::vector<std::byte> second;
        ASSERT_TRUE(client.write(websocket::kind::text, tests::as_bytes("Hello"), true, first));
        ASSERT_TRUE(client.write(websocket::kind::text, tests::as_bytes("Hello"), true, second));
        ASSERT_EQ(first.size(), 2u + 4 + 5);
        EXPECT_EQ(first[1], std::byte{0x85});
        EXPECT_EQ(unmask(first, 6), "Hello");
        EXPECT_EQ(unmask(second, 6), "Hello");
        EXPECT_FALSE(std::ranges::equal(std::span{first}.subspan(2, 4), std::span{second}.subspan(2, 4)));

        const auto received = receive_all(websocket::role::server, first);
        ASSERT_FALSE(received.error) << *received.error;
        ASSERT_EQ(received.messages.size(), 1u);
        EXPECT_EQ(received.messages[0].second, "Hello");
    }

    TEST(websocket_protocol, input_fed_one_byte_at_a_time_gives_the_same_events_F9_F10) {
        const std::vector<std::byte> payload_300(300, std::byte{'b'});
        const auto input = join({
            client_frame(0x01, "frag"),
            client_frame(0x89, "ping one"),
            client_frame(0x00, "men"),
            client_frame(0x8A, "pong"),
            client_frame(0x00, "ted \xC3"),
            client_frame(0x80, "\xA9"),
            tests::encode_frame(0x82, payload_300, std::array<std::uint8_t, 4>{1, 2, 3, 4}),
            client_frame(0x81, ""),
            client_frame(0x89, "ping two"),
            client_frame(0x88, "\x03\xE8"
                               "bye"),
        });

        websocket::protocol whole{websocket::role::server, std::nullopt};
        const auto at_once = receive(whole, input, input.size());
        websocket::protocol bytewise{websocket::role::server, std::nullopt};
        const auto byte_by_byte = receive(bytewise, input, 1);

        const auto expect_events = [](const tests::received& result) -> void {
            ASSERT_FALSE(result.error) << *result.error;
            ASSERT_EQ(result.messages.size(), 3u);
            EXPECT_EQ(result.messages[0].first, websocket::kind::text);
            EXPECT_EQ(result.messages[0].second, "fragmented \xC3\xA9");
            EXPECT_EQ(result.messages[1].first, websocket::kind::binary);
            EXPECT_EQ(result.messages[1].second, std::string(300, 'b'));
            EXPECT_EQ(result.messages[2].first, websocket::kind::text);
            EXPECT_EQ(result.messages[2].second, "");
            ASSERT_EQ(result.closes.size(), 1u);
            EXPECT_EQ(result.closes[0].code, websocket::close_code::normal);
            EXPECT_EQ(result.closes[0].reason, "bye");
        };

        expect_events(at_once);
        expect_events(byte_by_byte);

        EXPECT_EQ(at_once.output, byte_by_byte.output);
        EXPECT_EQ(at_once.output,
                  join({tests::encode_frame(0x8A, tests::as_bytes("ping one")),
                        tests::encode_frame(0x8A, tests::as_bytes("ping two")), close_frame(1000)}));
        EXPECT_GT(byte_by_byte.runs, at_once.runs);
    }

    TEST(websocket_protocol, frame_rule_violations_fail_with_1002_F2_F3_F4_F5_F7_F8) {
        const auto server_fails = [](std::vector<std::byte> input) -> testing::AssertionResult {
            return fails_with(receive_all(websocket::role::server, std::move(input)),
                              websocket::error_code::protocol_error, 1002);
        };
        const auto client_fails = [](std::vector<std::byte> input) -> testing::AssertionResult {
            return fails_with(receive_all(websocket::role::client, std::move(input)),
                              websocket::error_code::protocol_error, 1002);
        };

        EXPECT_TRUE(server_fails(bytes({0x81, 0x05, 0x48, 0x65, 0x6c, 0x6c, 0x6f})));
        EXPECT_TRUE(client_fails(client_frame(0x81, "Hello")));

        for (const auto first : {0xC1u, 0xA1u, 0x91u, 0xF1u}) {
            EXPECT_TRUE(server_fails(client_frame(static_cast<std::uint8_t>(first), "x"))) << first;
        }

        for (const auto code : {0x3u, 0x4u, 0x5u, 0x6u, 0x7u, 0xBu, 0xCu, 0xDu, 0xEu, 0xFu}) {
            EXPECT_TRUE(server_fails(client_frame(static_cast<std::uint8_t>(0x80u | code), "x"))) << code;
        }

        EXPECT_TRUE(client_fails(bytes({0x82, 0x7F, 0x80, 0, 0, 0, 0, 0, 0, 0x01})));
        EXPECT_TRUE(client_fails(bytes({0x82, 0x7E, 0x00, 0x7D})));
        EXPECT_TRUE(client_fails(bytes({0x82, 0x7F, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF})));

        EXPECT_TRUE(client_fails(bytes({0x89, 0x7E, 0x00, 0x7E})));
        EXPECT_TRUE(server_fails(client_frame(0x09, "x")));
        EXPECT_TRUE(server_fails(client_frame(0x08, "")));

        EXPECT_TRUE(server_fails(client_frame(0x80, "x")));
        EXPECT_TRUE(server_fails(join({client_frame(0x01, "a"), client_frame(0x81, "b")})));
        EXPECT_TRUE(server_fails(join({client_frame(0x02, "a"), client_frame(0x82, "b")})));
    }

    TEST(websocket_protocol, a_failure_sends_one_close_frame_and_sticks_C7) {
        websocket::protocol protocol{websocket::role::server, std::nullopt};
        auto input = join({client_frame(0x80, "x"), client_frame(0x81, "fine")});
        std::vector<std::byte> output;

        const auto first = protocol.read(input, output);
        EXPECT_TRUE(tests::has_error(first, websocket::error_code::protocol_error));
        EXPECT_EQ(output, close_frame(1002));
        EXPECT_TRUE(protocol.close_sent());

        auto rest = client_frame(0x81, "fine");
        EXPECT_TRUE(tests::has_error(protocol.read(rest, output), websocket::error_code::protocol_error));
        EXPECT_EQ(output, close_frame(1002));
        EXPECT_TRUE(
            tests::has_error(protocol.write(websocket::kind::text, tests::as_bytes("x"), true, output),
                             std::errc::invalid_argument));
    }

    TEST(websocket_protocol, a_header_past_the_limit_fails_with_1009_before_its_payload_F12_L1) {
        websocket::protocol protocol{websocket::role::client, 10};
        auto header = bytes({0x82, 0x0B});
        std::vector<std::byte> output;
        const auto refused = protocol.read(header, output);
        EXPECT_TRUE(tests::has_error(refused, websocket::error_code::message_too_large));
        EXPECT_TRUE(tests::has_error(refused, std::errc::value_too_large));
        EXPECT_EQ(close_code_in(output), 1009);

        const auto exact =
            receive_all(websocket::role::client, tests::encode_frame(0x82, std::vector<std::byte>(10)), 10);
        ASSERT_FALSE(exact.error) << *exact.error;
        EXPECT_EQ(exact.messages.size(), 1u);

        const auto fragments = join({
            tests::encode_frame(0x02, std::vector<std::byte>(6)),
            tests::encode_frame(0x89, tests::as_bytes("ping")),
            tests::encode_frame(0x00, std::vector<std::byte>(4)),
            tests::encode_frame(0x80, std::vector<std::byte>(1)),
        });
        const auto endless = receive_all(websocket::role::client, fragments, 10);
        ASSERT_TRUE(endless.error);
        EXPECT_EQ(endless.error->code(), websocket::error_code::message_too_large);
        EXPECT_TRUE(endless.messages.empty());

        auto huge = bytes({0x82, 0x7F, 0x7F, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF});
        websocket::protocol limited{websocket::role::client, 16uz * 1024 * 1024};
        output.clear();
        EXPECT_TRUE(tests::has_error(limited.read(huge, output), websocket::error_code::message_too_large));
        EXPECT_EQ(close_code_in(output), 1009);
    }

    TEST(websocket_protocol, text_is_checked_as_a_whole_and_fails_fast_T1_T2) {
        const auto split =
            receive_all(websocket::role::client, join({
                                                     tests::encode_frame(0x01, text_bytes("caf\xC3")),
                                                     tests::encode_frame(0x00, text_bytes("\xA9 \xF0\x9F")),
                                                     tests::encode_frame(0x80, text_bytes("\x98\x80")),
                                                 }));
        ASSERT_FALSE(split.error) << *split.error;
        ASSERT_EQ(split.messages.size(), 1u);
        EXPECT_EQ(split.messages[0].second, "caf\xC3\xA9 \xF0\x9F\x98\x80");

        websocket::protocol protocol{websocket::role::client, std::nullopt};
        auto start = bytes({0x81, 0x0A, 'o', 'k', 0xC0});
        std::vector<std::byte> output;
        EXPECT_TRUE(tests::has_error(protocol.read(start, output), websocket::error_code::invalid_utf8));
        EXPECT_EQ(close_code_in(output), 1007);

        EXPECT_TRUE(fails_with(
            receive_all(websocket::role::client, tests::encode_frame(0x81, text_bytes("cut \xE2\x82"))),
            websocket::error_code::invalid_utf8, 1007));
        EXPECT_TRUE(fails_with(
            receive_all(websocket::role::client, join({tests::encode_frame(0x01, text_bytes("cut \xE2")),
                                                       tests::encode_frame(0x80, text_bytes(""))})),
            websocket::error_code::invalid_utf8, 1007));

        const auto binary =
            receive_all(websocket::role::client, tests::encode_frame(0x82, text_bytes("\xFF\xFE")));
        ASSERT_FALSE(binary.error) << *binary.error;
        EXPECT_EQ(binary.messages.size(), 1u);
    }

    TEST(websocket_protocol, outgoing_text_is_checked_across_chunks_and_misuse_changes_nothing_T3) {
        websocket::protocol protocol{websocket::role::server, std::nullopt};
        std::vector<std::byte> output;

        EXPECT_TRUE(tests::has_error(protocol.write(websocket::kind::text, text_bytes("\xFF"), true, output),
                                     std::errc::invalid_argument));
        EXPECT_TRUE(
            tests::has_error(protocol.write(websocket::kind::text, text_bytes("cut \xE2"), true, output),
                             std::errc::invalid_argument));
        EXPECT_TRUE(output.empty());

        ASSERT_TRUE(protocol.write(websocket::kind::text, text_bytes("caf\xC3"), false, output));
        EXPECT_TRUE(tests::has_error(protocol.write(websocket::kind::binary, text_bytes("x"), true, output),
                                     std::errc::invalid_argument));
        EXPECT_TRUE(tests::has_error(protocol.write(websocket::kind::text, text_bytes("x"), true, output),
                                     std::errc::invalid_argument));
        ASSERT_TRUE(protocol.write(websocket::kind::text, text_bytes("\xA9"), true, output));
        EXPECT_EQ(output, join({tests::encode_frame(0x01, text_bytes("caf\xC3")),
                                tests::encode_frame(0x80, text_bytes("\xA9"))}));

        output.clear();
        ASSERT_TRUE(protocol.write(websocket::kind::binary, text_bytes("\xFF"), true, output));
        EXPECT_EQ(output, tests::encode_frame(0x82, text_bytes("\xFF")));

        const std::vector<std::byte> too_long(126);
        EXPECT_TRUE(tests::has_error(protocol.write_ping(too_long, output), std::errc::invalid_argument));
    }

    TEST(websocket_protocol, close_frames_are_answered_once_and_checked_C2_C3_C8_C9_T4_P1) {
        const auto answered = receive_all(websocket::role::server, client_frame(0x88, "\x0F\xA0"
                                                                                      "done"));
        ASSERT_FALSE(answered.error) << *answered.error;
        ASSERT_EQ(answered.closes.size(), 1u);
        EXPECT_EQ(answered.closes[0].code, static_cast<websocket::close_code>(4000));
        EXPECT_EQ(answered.closes[0].reason, "done");
        EXPECT_EQ(answered.output, close_frame(4000));

        const auto empty = receive_all(websocket::role::server, client_frame(0x88, ""));
        ASSERT_FALSE(empty.error) << *empty.error;
        ASSERT_EQ(empty.closes.size(), 1u);
        EXPECT_FALSE(empty.closes[0].code);
        EXPECT_EQ(empty.output, bytes({0x88, 0x00}));

        EXPECT_TRUE(fails_with(receive_all(websocket::role::server, client_frame(0x88, "\x03")),
                               websocket::error_code::protocol_error, 1002));
        EXPECT_TRUE(fails_with(receive_all(websocket::role::server, client_frame(0x88, "\x03\xE8\xFF")),
                               websocket::error_code::invalid_utf8, 1007));

        for (const auto code : {
                 1000,
                 1001,
                 1002,
                 1003,
                 1007,
                 1008,
                 1009,
                 1010,
                 1011,
                 1012,
                 1013,
                 1014,
                 3000,
                 3999,
                 4000,
                 4999,
             }) {
            const std::string payload{static_cast<char>(code >> 8), static_cast<char>(code & 0xFF)};
            const auto valid = receive_all(websocket::role::server, client_frame(0x88, payload));
            ASSERT_FALSE(valid.error) << code << ": " << *valid.error;
            EXPECT_EQ(valid.closes.at(0).code, static_cast<websocket::close_code>(code));
        }

        for (const auto code : {0, 999, 1004, 1005, 1006, 1015, 1016, 1100, 2000, 2999, 5000, 65535}) {
            const std::string payload{static_cast<char>(code >> 8), static_cast<char>(code & 0xFF)};
            EXPECT_TRUE(fails_with(receive_all(websocket::role::server, client_frame(0x88, payload)),
                                   websocket::error_code::protocol_error, 1002))
                << code;
        }

        websocket::protocol closing{websocket::role::server, std::nullopt};
        std::vector<std::byte> output;
        ASSERT_TRUE(closing.write_close({.code = websocket::close_code::going_away}, output));
        auto reply =
            join({client_frame(0x88, "\x03\xE8"), client_frame(0x89, "late"), client_frame(0x81, "late")});
        const auto after = receive(closing, reply, reply.size());
        ASSERT_FALSE(after.error) << *after.error;
        EXPECT_EQ(after.closes.size(), 1u);
        EXPECT_TRUE(after.messages.empty());
        EXPECT_TRUE(after.output.empty());
        EXPECT_TRUE(closing.close_sent());
        EXPECT_TRUE(closing.close_received());
    }

    TEST(websocket_protocol, only_sendable_close_codes_and_short_reasons_go_out_C1_C4_C5) {
        for (const auto code : {999, 1004, 1005, 1006, 1015, 1016, 2000, 2999, 5000}) {
            websocket::protocol protocol{websocket::role::server, std::nullopt};
            std::vector<std::byte> output;
            EXPECT_TRUE(tests::has_error(
                protocol.write_close({.code = static_cast<websocket::close_code>(code)}, output),
                std::errc::invalid_argument))
                << code;
            EXPECT_FALSE(protocol.close_sent());
        }

        websocket::protocol protocol{websocket::role::server, std::nullopt};
        std::vector<std::byte> output;
        EXPECT_TRUE(tests::has_error(
            protocol.write_close({.code = websocket::close_code::normal, .reason = std::string(124, 'r')},
                                 output),
            std::errc::invalid_argument));
        EXPECT_TRUE(tests::has_error(protocol.write_close({.reason = "no code"}, output),
                                     std::errc::invalid_argument));
        EXPECT_TRUE(tests::has_error(
            protocol.write_close({.code = websocket::close_code::normal, .reason = "\xFF"}, output),
            std::errc::invalid_argument));
        EXPECT_TRUE(output.empty());

        ASSERT_TRUE(protocol.write_close(
            {.code = websocket::close_code::normal, .reason = std::string(123, 'r')}, output));
        EXPECT_EQ(output.size(), 2u + 2 + 123);
        EXPECT_TRUE(tests::has_error(protocol.write(websocket::kind::binary, text_bytes("x"), true, output),
                                     std::errc::invalid_argument));
        EXPECT_TRUE(tests::has_error(protocol.write_close({.code = websocket::close_code::normal}, output),
                                     std::errc::invalid_argument));
        EXPECT_TRUE(tests::has_error(protocol.write_ping({}, output), std::errc::invalid_argument));
    }

    TEST(websocket_protocol, reads_the_rfc_7692_examples_as_frames_7_2_3) {
        const auto hello = bytes({0xf2, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00});
        const auto again = bytes({0xf2, 0x00, 0x11, 0x00, 0x00});
        const auto input = join({
            tests::encode_frame(0xC1, hello),
            bytes({0x41, 0x03, 0xf2, 0x48, 0xcd, 0x80, 0x04, 0xc9, 0xc9, 0x07, 0x00}),
            tests::encode_frame(0xC1, again),
            tests::encode_frame(0x81, text_bytes("plain")),
            tests::encode_frame(0xC1, again),
            tests::encode_frame(0xC1,
                                bytes({0x00, 0x05, 0x00, 0xfa, 0xff, 0x48, 0x65, 0x6c, 0x6c, 0x6f, 0x00})),
            tests::encode_frame(0xC1, bytes({0xf3, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00, 0x00})),
            tests::encode_frame(0xC1, again),
            tests::encode_frame(
                0xC1, bytes({0xf2, 0x48, 0x05, 0x00, 0x00, 0x00, 0xff, 0xff, 0xca, 0xc9, 0xc9, 0x07, 0x00})),
            tests::encode_frame(0x41,
                                bytes({0xf2, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00, 0x00, 0x00, 0xff, 0xff})),
            tests::encode_frame(0x80, bytes({0x00})),
        });

        for (const auto step : {input.size(), 1uz}) {
            websocket::protocol protocol{websocket::role::client, std::nullopt, websocket::compression{}};
            const auto result = receive(protocol, input, step);
            ASSERT_FALSE(result.error) << *result.error;
            ASSERT_EQ(result.messages.size(), 10u);
            for (auto i = 0uz; i < result.messages.size(); i++) {
                EXPECT_EQ(result.messages[i].first, websocket::kind::text);
                EXPECT_EQ(result.messages[i].second, i == 3 ? "plain" : "Hello") << i;
            }
        }
    }

    TEST(websocket_protocol, writes_the_rfc_7692_examples_as_frames_7_2_3) {
        websocket::protocol server{websocket::role::server, std::nullopt, websocket::compression{}};
        std::vector<std::byte> output;

        ASSERT_TRUE(server.write(websocket::kind::text, text_bytes("Hello"), true, output, true));
        EXPECT_EQ(output, tests::encode_frame(0xC1, bytes({0xf2, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00})));

        output.clear();
        ASSERT_TRUE(server.write(websocket::kind::text, text_bytes("Hello"), true, output, true));
        EXPECT_EQ(output, tests::encode_frame(0xC1, bytes({0xf2, 0x00, 0x11, 0x00, 0x00})));

        websocket::protocol between{websocket::role::server, std::nullopt, websocket::compression{}};
        output.clear();
        ASSERT_TRUE(between.write(websocket::kind::text, text_bytes("Hello"), true, output, true));
        ASSERT_TRUE(between.write(websocket::kind::text, text_bytes("Hello"), true, output, false));
        ASSERT_TRUE(between.write(websocket::kind::text, text_bytes("Hello"), true, output, true));
        EXPECT_EQ(output, join({tests::encode_frame(0xC1, bytes({0xf2, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00})),
                                tests::encode_frame(0x81, text_bytes("Hello")),
                                tests::encode_frame(0xC1, bytes({0xf2, 0x00, 0x11, 0x00, 0x00}))}));

        websocket::protocol fresh{websocket::role::server, std::nullopt, websocket::compression{}};
        output.clear();
        ASSERT_TRUE(fresh.write(websocket::kind::text, text_bytes("He"), false, output, true));
        ASSERT_TRUE(fresh.write(websocket::kind::text, text_bytes("llo"), true, output, true));
        EXPECT_EQ(output,
                  join({tests::encode_frame(0x41, bytes({0xf2, 0x48, 0x05, 0x00, 0x00, 0x00, 0xff, 0xff})),
                        tests::encode_frame(0x80, bytes({0xca, 0xc9, 0xc9, 0x07, 0x00}))}));

        output.clear();
        ASSERT_TRUE(fresh.write(websocket::kind::binary, text_bytes("Hello"), false, output, true));
        const auto before = output.size();
        ASSERT_TRUE(fresh.write(websocket::kind::binary, {}, true, output, true));
        EXPECT_EQ(std::vector<std::byte>(output.begin() + static_cast<std::ptrdiff_t>(before), output.end()),
                  bytes({0x80, 0x01, 0x00}));
    }

    TEST(websocket_protocol, rsv1_off_the_first_frame_of_a_data_message_or_without_the_extension_fails_6_1) {
        const auto compressed = [](std::vector<std::byte> input) -> testing::AssertionResult {
            return fails_with(receive_all(websocket::role::client, std::move(input), std::nullopt,
                                          websocket::compression{}),
                              websocket::error_code::protocol_error, 1002);
        };
        const auto hello = bytes({0xf2, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00});

        EXPECT_TRUE(compressed(tests::encode_frame(0xC9, text_bytes("x"))));
        EXPECT_TRUE(compressed(tests::encode_frame(0xC8, bytes({0x03, 0xE8}))));
        EXPECT_TRUE(compressed(join({tests::encode_frame(0x41, hello), tests::encode_frame(0xC0, {})})));
        EXPECT_TRUE(
            compressed(join({tests::encode_frame(0x01, text_bytes("a")), tests::encode_frame(0xC0, hello)})));
        EXPECT_TRUE(compressed(tests::encode_frame(0xE1, hello)));
        EXPECT_TRUE(fails_with(receive_all(websocket::role::client, tests::encode_frame(0xC1, hello)),
                               websocket::error_code::protocol_error, 1002));
    }

    TEST(websocket_protocol, a_compressed_message_split_into_frames_at_any_byte_inflates_the_same) {
        std::string text;
        for (auto i = 0; i < 20; i++) {
            text += std::format(R"({{"id":{},"name":"rei"}})", i);
        }
        const auto payload = deflated(tests::as_bytes(text));
        ASSERT_FALSE(payload.empty());

        for (auto cut = 0uz; cut <= payload.size(); cut++) {
            const auto input = join({
                tests::encode_frame(0x41, std::span{payload}.first(cut)),
                tests::encode_frame(0x80, std::span{payload}.subspan(cut)),
            });
            const auto result =
                receive_all(websocket::role::client, input, std::nullopt, websocket::compression{});
            ASSERT_FALSE(result.error) << cut << ": " << *result.error;
            ASSERT_EQ(result.messages.size(), 1u) << cut;
            EXPECT_EQ(result.messages[0].second, text) << cut;
        }
    }

    TEST(websocket_protocol, context_takeover_is_kept_or_dropped_per_direction_7_2_1_7_2_2) {
        const auto twice = join({
            tests::encode_frame(0xC1, bytes({0xf2, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00})),
            tests::encode_frame(0xC1, bytes({0xf2, 0x00, 0x11, 0x00, 0x00})),
        });

        const auto kept = receive_all(websocket::role::client, twice, std::nullopt, websocket::compression{});
        ASSERT_FALSE(kept.error) << *kept.error;
        EXPECT_EQ(kept.messages.size(), 2u);

        const auto dropped = receive_all(websocket::role::client, twice, std::nullopt,
                                         websocket::compression{.receive_context_takeover = false});
        EXPECT_TRUE(fails_with(dropped, websocket::error_code::invalid_compressed_data, 1007));
        EXPECT_EQ(dropped.messages.size(), 1u);

        const websocket::compression no_takeover{.send_context_takeover = false};
        websocket::protocol forgetful{websocket::role::server, std::nullopt, no_takeover};
        std::vector<std::byte> output;
        ASSERT_TRUE(forgetful.write(websocket::kind::text, text_bytes("Hello"), true, output, true));
        ASSERT_TRUE(forgetful.write(websocket::kind::text, text_bytes("Hello"), true, output, true));
        const auto alone = tests::encode_frame(0xC1, bytes({0xf2, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00}));
        EXPECT_EQ(output, join({alone, alone}));
    }

    TEST(websocket_protocol, compressed_and_inflated_sizes_are_both_held_to_the_limit_L1) {
        EXPECT_TRUE(fails_with(
            receive_all(websocket::role::client, bytes({0xC1, 0x0B}), 10, websocket::compression{}),
            websocket::error_code::message_too_large, 1009));
        EXPECT_TRUE(fails_with(
            receive_all(websocket::role::client,
                        join({tests::encode_frame(0x41, bytes({0xf2, 0x48, 0xcd, 0xc9, 0xc9, 0x07})),
                              bytes({0x80, 0x05})}),
                        10, websocket::compression{}),
            websocket::error_code::message_too_large, 1009));

        constexpr auto size = 1024uz * 1024;
        const auto bomb = tests::encode_frame(0xC2, deflated(std::vector<std::byte>(size)));
        const auto exact = receive_all(websocket::role::client, bomb, size, websocket::compression{});
        ASSERT_FALSE(exact.error) << *exact.error;
        ASSERT_EQ(exact.messages.size(), 1u);
        EXPECT_EQ(exact.messages[0].second.size(), size);
        EXPECT_TRUE(fails_with(receive_all(websocket::role::client, bomb, size - 1, websocket::compression{}),
                               websocket::error_code::message_too_large, 1009));

        const auto large = 16uz * 1024 * 1024;
        const auto pieces = receive_all(websocket::role::client,
                                        tests::encode_frame(0xC2, deflated(std::vector<std::byte>(large))),
                                        std::nullopt, websocket::compression{});
        ASSERT_FALSE(pieces.error) << *pieces.error;
        EXPECT_EQ(pieces.messages.at(0).second.size(), large);
        EXPECT_GE(pieces.runs, 4u);
    }

    TEST(websocket_protocol, the_limit_of_compressed_messages_starts_again_with_each_one_L1) {
        const auto hello = tests::encode_frame(0xC1, bytes({0xf2, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00}));

        for (const auto takeover : {true, false}) {
            const auto result =
                receive_all(websocket::role::client, join({hello, hello, hello}), hello.size() - 2,
                            websocket::compression{.receive_context_takeover = takeover});
            ASSERT_FALSE(result.error) << *result.error;
            ASSERT_EQ(result.messages.size(), 3u);
            EXPECT_EQ(result.messages[2].second, "Hello");
        }
    }

    TEST(websocket_protocol, corrupt_data_and_text_invalid_after_inflating_fail_with_1007) {
        EXPECT_TRUE(
            fails_with(receive_all(websocket::role::client, tests::encode_frame(0xC1, bytes({0xff, 0xff})),
                                   std::nullopt, websocket::compression{}),
                       websocket::error_code::invalid_compressed_data, 1007));

        const auto invalid = deflated(bytes({0x6f, 0x6b, 0xff, 0xfe}));
        EXPECT_TRUE(fails_with(receive_all(websocket::role::client, tests::encode_frame(0xC1, invalid),
                                           std::nullopt, websocket::compression{}),
                               websocket::error_code::invalid_utf8, 1007));
        const auto binary = receive_all(websocket::role::client, tests::encode_frame(0xC2, invalid),
                                        std::nullopt, websocket::compression{});
        ASSERT_FALSE(binary.error) << *binary.error;
        EXPECT_EQ(binary.messages.size(), 1u);
    }

    TEST(websocket_protocol, empty_compressed_messages_leave_the_window_alone) {
        const auto input = join({
            tests::encode_frame(0xC1, {}),
            tests::encode_frame(0xC1, bytes({0xf2, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00})),
            tests::encode_frame(0xC1, {}),
            tests::encode_frame(0x41, {}),
            tests::encode_frame(0x80, {}),
            tests::encode_frame(0xC1, bytes({0x00})),
            tests::encode_frame(0xC1, bytes({0xf2, 0x00, 0x11, 0x00, 0x00})),
        });

        const auto result =
            receive_all(websocket::role::client, input, std::nullopt, websocket::compression{});
        ASSERT_FALSE(result.error) << *result.error;
        ASSERT_EQ(result.messages.size(), 6u);
        EXPECT_EQ(result.messages[1].second, "Hello");
        EXPECT_EQ(result.messages[5].second, "Hello");
        for (const auto index : {0uz, 2uz, 3uz, 4uz}) {
            EXPECT_EQ(result.messages[index].second, "") << index;
        }
    }

    TEST(websocket_protocol,
         chunks_of_a_compressed_message_carry_rsv1_once_and_compress_counts_on_the_first) {
        const auto first_bytes = [](websocket::protocol& protocol,
                                    bool compress) -> std::vector<std::uint8_t> {
            std::vector<std::byte> output;
            std::vector<std::uint8_t> firsts;
            for (const auto& [chunk, last] : {
                     std::pair{std::string_view{"caf\xC3"}, false},
                     std::pair{std::string_view{"\xA9 au lait "}, false},
                     std::pair{std::string_view{"\xC3\xA9"}, true},
                 }) {
                const auto start = output.size();
                if (!protocol.write(websocket::kind::text, tests::as_bytes(chunk), last, output, compress)) {
                    return {};
                }

                firsts.push_back(std::to_integer<std::uint8_t>(output[start]));
            }

            const auto read =
                receive_all(websocket::role::server, output, std::nullopt, websocket::compression{});
            if (read.error || read.messages.size() != 1 ||
                read.messages[0].second != "caf\xC3\xA9 au lait \xC3\xA9") {
                return {};
            }

            return firsts;
        };

        websocket::protocol compressing{websocket::role::client, std::nullopt, websocket::compression{}};
        EXPECT_EQ(first_bytes(compressing, true), (std::vector<std::uint8_t>{0x41, 0x00, 0x80}));
        EXPECT_EQ(first_bytes(compressing, false), (std::vector<std::uint8_t>{0x01, 0x00, 0x80}));

        websocket::protocol plain{websocket::role::client, std::nullopt};
        EXPECT_EQ(first_bytes(plain, true), (std::vector<std::uint8_t>{0x01, 0x00, 0x80}));

        const websocket::compression smallest_window{.send_window_bits = 8};
        websocket::protocol narrow{websocket::role::client, std::nullopt, smallest_window};
        EXPECT_EQ(first_bytes(narrow, true), (std::vector<std::uint8_t>{0x01, 0x00, 0x80}));

        websocket::protocol mixed{websocket::role::client, std::nullopt, websocket::compression{}};
        std::vector<std::byte> output;
        ASSERT_TRUE(mixed.write(websocket::kind::binary, text_bytes("abc"), false, output, false));
        ASSERT_TRUE(mixed.write(websocket::kind::binary, text_bytes("def"), true, output, true));
        EXPECT_EQ(output[0], std::byte{0x02});
        EXPECT_EQ(unmask(std::span{output}.subspan(9), 6), "def");
    }
} // namespace rei::net::tests
