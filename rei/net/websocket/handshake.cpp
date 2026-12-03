#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <openssl/base64.h>
#include <openssl/rand.h>

#include "rei/core/ascii.hpp"
#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/crypto/hash.hpp"
#include "rei/net/http.hpp"
#include "rei/net/http/detail.hpp"
#include "rei/net/websocket.hpp"
#include "rei/net/websocket/error_code.hpp"
#include "rei/net/websocket/protocol.hpp"

namespace rei::net::websocket {
    namespace {
        constexpr std::string_view accept_suffix = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
        constexpr auto key_size = 16uz;
        constexpr auto encoded_key_size = 24uz;
        constexpr auto largest_window_bits = std::uint8_t{15};
        constexpr std::string_view bare_offer = "permessage-deflate; client_max_window_bits";

        struct deflate_parameters {
            bool server_no_context_takeover{};
            bool client_no_context_takeover{};
            std::optional<std::uint8_t> server_max_window_bits;
            std::optional<std::optional<std::uint8_t>> client_max_window_bits;
        };

        auto base64(std::span<const std::byte> bytes) -> std::string {
            std::string text((((bytes.size() + 2) / 3) * 4) + 1, '\0');
            const auto size =
                EVP_EncodeBlock(reinterpret_cast<std::uint8_t*>(text.data()),
                                reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
            text.resize(size);

            return text;
        }

        auto is_token(std::string_view text) -> bool {
            return !text.empty() && http::detail::consists_of(text, http::detail::char_class::token);
        }

        auto list_elements(std::span<const http::header> headers, std::string_view name)
            -> std::vector<std::string_view> {
            std::vector<std::string_view> elements;

            for (const auto& header : headers) {
                if (!core::ascii_iequals(header.name, name)) {
                    continue;
                }

                for (const auto element : std::views::split(header.value, ',')) {
                    if (const auto trimmed = http::detail::trim(std::string_view{element});
                        !trimmed.empty()) {
                        elements.push_back(trimmed);
                    }
                }
            }

            return elements;
        }

        auto has_token(std::span<const http::header> headers, std::string_view name, std::string_view token)
            -> bool {
            return std::ranges::any_of(
                list_elements(headers, name),
                [token](std::string_view element) -> bool { return core::ascii_iequals(element, token); });
        }

        auto window_bits(std::string_view value) -> std::optional<std::uint8_t> {
            std::string digits{value};
            if (value.size() >= 2 && value.front() == '"' && value.back() == '"') {
                digits.clear();
                for (auto i = 1uz; i + 1 < value.size(); i++) {
                    if (value[i] == '\\') {
                        i++;
                    }

                    digits += value[i];
                }
            }

            auto bits = std::uint8_t{};
            const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), bits);
            if (error != std::errc{} || end != digits.data() + digits.size() || digits.starts_with('0') ||
                bits < 8 || bits > largest_window_bits) {
                return std::nullopt;
            }

            return bits;
        }

        auto parse_deflate(std::string_view element) -> std::optional<deflate_parameters> {
            deflate_parameters parameters;
            auto named = false;

            for (const auto part : std::views::split(element, ';')) {
                const auto parameter = http::detail::trim(std::string_view{part});
                if (!named) {
                    if (parameter != "permessage-deflate") {
                        return std::nullopt;
                    }

                    named = true;
                    continue;
                }

                const auto equals = parameter.find('=');
                const auto name = http::detail::trim(parameter.substr(0, equals));
                const auto value = equals == std::string_view::npos
                                       ? std::nullopt
                                       : std::optional{http::detail::trim(parameter.substr(equals + 1))};
                const auto bits = value.and_then(window_bits);

                if (name == "server_no_context_takeover" && !value &&
                    !parameters.server_no_context_takeover) {
                    parameters.server_no_context_takeover = true;
                } else if (name == "client_no_context_takeover" && !value &&
                           !parameters.client_no_context_takeover) {
                    parameters.client_no_context_takeover = true;
                } else if (name == "server_max_window_bits" && bits && !parameters.server_max_window_bits) {
                    parameters.server_max_window_bits = bits;
                } else if (name == "client_max_window_bits" && (!value || bits) &&
                           !parameters.client_max_window_bits) {
                    parameters.client_max_window_bits = bits;
                } else {
                    return std::nullopt;
                }
            }

            return parameters;
        }
    } // namespace

    auto make_key() -> std::string {
        std::array<std::byte, key_size> bytes{};
        RAND_bytes(reinterpret_cast<std::uint8_t*>(bytes.data()), bytes.size());

        return base64(bytes);
    }

    auto accept_value(std::string_view key) -> std::expected<std::string, rei::error> {
        auto input = std::string{key};
        input += accept_suffix;

        return crypto::hash<crypto::hash_function::sha1>(std::as_bytes(std::span{input}))
            .transform([](std::span<const std::byte> digest) -> std::string { return base64(digest); });
    }

    auto check_compression(const websocket::compression& compression) -> std::expected<void, rei::error> {
        const auto window = [](std::uint8_t bits) -> bool {
            return bits >= 8 && bits <= largest_window_bits;
        };
        const auto level = compression.level.value_or(0);
        if (!window(compression.send_window_bits) || !window(compression.receive_window_bits) || level < 0 ||
            level > 9) {
            return std::unexpected(
                rei::error{core::error_code::invalid_argument,
                           "compression windows outside 8 to 15 bits or a level outside 0 to 9"});
        }

        return {};
    }

    auto offer_compression(const websocket::compression& wanted) -> std::string {
        auto offer = std::string{bare_offer};
        if (wanted.receive_window_bits < largest_window_bits) {
            offer += std::format("; server_max_window_bits={}", wanted.receive_window_bits);
        }
        if (!wanted.receive_context_takeover) {
            offer += "; server_no_context_takeover";
        }

        if (offer.size() > bare_offer.size()) {
            offer += ", ";
            offer += bare_offer;
        }

        return offer;
    }

    auto accept_compression(std::span<const std::string_view> extensions,
                            const websocket::compression& wanted)
        -> std::optional<websocket::accepted_compression> {
        for (const auto extension : extensions) {
            const auto parameters = parse_deflate(extension);
            if (!parameters) {
                continue;
            }

            auto agreed = wanted;
            auto answer = std::string{"permessage-deflate"};
            if (parameters->server_no_context_takeover || !wanted.send_context_takeover) {
                agreed.send_context_takeover = false;
                answer += "; server_no_context_takeover";
            }
            if (parameters->server_max_window_bits) {
                agreed.send_window_bits =
                    std::min(*parameters->server_max_window_bits, wanted.send_window_bits);
                answer += std::format("; server_max_window_bits={}", agreed.send_window_bits);
            }
            if (parameters->client_no_context_takeover || !wanted.receive_context_takeover) {
                agreed.receive_context_takeover = false;
                answer += "; client_no_context_takeover";
            }

            agreed.receive_window_bits = largest_window_bits;
            if (parameters->client_max_window_bits) {
                agreed.receive_window_bits =
                    std::min(parameters->client_max_window_bits->value_or(largest_window_bits),
                             wanted.receive_window_bits);
            }
            if (agreed.receive_window_bits < largest_window_bits) {
                answer += std::format("; client_max_window_bits={}", agreed.receive_window_bits);
            }

            return websocket::accepted_compression{.compression = agreed, .extension = std::move(answer)};
        }

        return std::nullopt;
    }

    auto check_request(const http::request_head& head) -> std::expected<websocket::offer, rei::error> {
        const auto& headers = head.headers;

        if (head.method != "GET") {
            return std::unexpected(
                rei::error{error_code::bad_handshake, "an upgrade request whose method isn't GET"});
        }
        if (head.version != http::version::http_1_1) {
            return std::unexpected(
                rei::error{error_code::bad_handshake, "an upgrade request before HTTP/1.1"});
        }
        if (!http::find_header(headers, "host")) {
            return std::unexpected(rei::error{error_code::bad_handshake, "an upgrade request without Host"});
        }
        if (!has_token(headers, "upgrade", "websocket")) {
            return std::unexpected(
                rei::error{error_code::bad_handshake, "a request without Upgrade: websocket"});
        }
        if (!has_token(headers, "connection", "upgrade")) {
            return std::unexpected(
                rei::error{error_code::bad_handshake, "a request without Connection: Upgrade"});
        }

        if (http::find_header(headers, "sec-websocket-version") != "13") {
            return std::unexpected(
                rei::error{error_code::unsupported_version, "a Sec-WebSocket-Version other than 13"});
        }

        const auto keys = std::ranges::count_if(headers, [](const http::header& header) -> bool {
            return core::ascii_iequals(header.name, "sec-websocket-key");
        });
        const auto key = http::find_header(headers, "sec-websocket-key").value_or("");
        std::array<std::uint8_t, key_size + 2> decoded{};
        auto decoded_size = 0uz;
        if (keys != 1 || key.size() != encoded_key_size ||
            EVP_DecodeBase64(decoded.data(), &decoded_size, decoded.size(),
                             reinterpret_cast<const std::uint8_t*>(key.data()), key.size()) != 1 ||
            decoded_size != key_size) {
            return std::unexpected(
                rei::error{error_code::bad_handshake, "a Sec-WebSocket-Key that isn't 16 bytes in base64"});
        }

        const auto extensions = list_elements(headers, "sec-websocket-extensions");
        auto well_formed = !http::find_header(headers, "sec-websocket-extensions") || !extensions.empty();
        for (const auto extension : extensions) {
            auto first = true;
            for (const auto part : std::views::split(extension, ';')) {
                const auto parameter = http::detail::trim(std::string_view{part});
                const auto equals = parameter.find('=');
                well_formed = well_formed && is_token(http::detail::trim(parameter.substr(0, equals))) &&
                              (!first || equals == std::string_view::npos);
                first = false;
                if (equals == std::string_view::npos) {
                    continue;
                }

                auto value = http::detail::trim(parameter.substr(equals + 1));
                if (value.size() < 2 || value.front() != '"' || value.back() != '"') {
                    well_formed = well_formed && is_token(value);
                    continue;
                }

                value = value.substr(1, value.size() - 2);
                well_formed = well_formed && !value.empty();
                for (auto i = 0uz; i < value.size(); i++) {
                    if (value[i] == '\\') {
                        i++;
                    }

                    well_formed = well_formed && i < value.size() &&
                                  http::detail::matches(value[i], http::detail::char_class::token);
                }
            }
        }
        if (!well_formed) {
            return std::unexpected(
                rei::error{error_code::bad_handshake, "a malformed Sec-WebSocket-Extensions"});
        }

        auto protocols = list_elements(headers, "sec-websocket-protocol");
        if (!std::ranges::all_of(protocols, is_token)) {
            return std::unexpected(rei::error{error_code::bad_handshake, "a subprotocol that isn't a token"});
        }

        return websocket::offer{
            .key = key,
            .protocols = std::move(protocols),
            .extensions = extensions,
            .origin = http::find_header(headers, "origin"),
        };
    }

    auto check_response(const http::response_head& head, std::string_view key,
                        std::span<const std::string> protocols,
                        const std::optional<websocket::compression>& offered)
        -> std::expected<websocket::agreement, rei::error> {
        const auto& headers = head.headers;

        if (head.status != http::status::switching_protocols) {
            const auto status = std::to_underlying(head.status);
            const auto phrase = http::reason_phrase(head.status);
            return std::unexpected(rei::error{
                error_code::handshake_rejected,
                phrase.empty() ? std::format("server answered {}", status)
                               : std::format("server answered {} {}", status, phrase),
            });
        }

        if (!has_token(headers, "upgrade", "websocket")) {
            return std::unexpected(rei::error{error_code::bad_handshake, "a 101 without Upgrade: websocket"});
        }
        if (!has_token(headers, "connection", "upgrade")) {
            return std::unexpected(
                rei::error{error_code::bad_handshake, "a 101 without Connection: Upgrade"});
        }
        const auto accepted = websocket::accept_value(key);
        if (!accepted) {
            return std::unexpected(accepted.error());
        }
        if (http::find_header(headers, "sec-websocket-accept") != *accepted) {
            return std::unexpected(
                rei::error{error_code::bad_handshake, "a Sec-WebSocket-Accept that doesn't match the key"});
        }

        std::optional<websocket::compression> compression;
        if (http::find_header(headers, "sec-websocket-extensions")) {
            const auto extensions = list_elements(headers, "sec-websocket-extensions");
            if (!offered) {
                return std::unexpected(
                    rei::error{error_code::bad_handshake, "an extension the client didn't offer"});
            }
            if (extensions.size() != 1) {
                return std::unexpected(
                    rei::error{error_code::bad_handshake, "a 101 that doesn't accept exactly one extension"});
            }

            const auto parameters = parse_deflate(extensions.front());
            if (!parameters) {
                return std::unexpected(rei::error{
                    error_code::bad_handshake, "an extension answer that isn't a valid permessage-deflate"});
            }

            const auto client_window = parameters->client_max_window_bits.value_or(std::nullopt);
            if (parameters->client_max_window_bits && !client_window) {
                return std::unexpected(rei::error{error_code::bad_handshake,
                                                  "a client_max_window_bits without a value in a 101"});
            }

            compression = *offered;
            if (client_window) {
                compression->send_window_bits = std::min(*client_window, offered->send_window_bits);
            }
            compression->send_context_takeover =
                offered->send_context_takeover && !parameters->client_no_context_takeover;
            compression->receive_window_bits =
                parameters->server_max_window_bits.value_or(largest_window_bits);
            compression->receive_context_takeover = !parameters->server_no_context_takeover;
        }

        const auto chosen = list_elements(headers, "sec-websocket-protocol");
        if (chosen.size() > 1 || (!chosen.empty() && !std::ranges::contains(protocols, chosen.front()))) {
            return std::unexpected(
                rei::error{error_code::bad_handshake, "a subprotocol the client didn't offer"});
        }

        return websocket::agreement{
            .subprotocol = chosen.empty() ? std::nullopt : std::optional<std::string>{chosen.front()},
            .compression = compression,
        };
    }
} // namespace rei::net::websocket
