#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <openssl/base64.h>
#include <openssl/rand.h>

#include "rei/core/ascii.hpp"
#include "rei/core/error.hpp"
#include "rei/crypto/hash.hpp"
#include "rei/net/http.hpp"
#include "rei/net/http/detail.hpp"
#include "rei/net/websocket/error_code.hpp"
#include "rei/net/websocket/protocol.hpp"

namespace rei::net::websocket {
    namespace {
        constexpr std::string_view accept_suffix = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
        constexpr auto key_size = 16uz;
        constexpr auto encoded_key_size = 24uz;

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
            .origin = http::find_header(headers, "origin"),
        };
    }

    auto check_response(const http::response_head& head, std::string_view key,
                        std::span<const std::string> protocols)
        -> std::expected<std::optional<std::string>, rei::error> {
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
        if (http::find_header(headers, "sec-websocket-extensions")) {
            return std::unexpected(
                rei::error{error_code::bad_handshake, "an extension the client didn't offer"});
        }

        const auto chosen = list_elements(headers, "sec-websocket-protocol");
        if (chosen.empty()) {
            return std::nullopt;
        }
        if (chosen.size() > 1 || !std::ranges::contains(protocols, chosen.front())) {
            return std::unexpected(
                rei::error{error_code::bad_handshake, "a subprotocol the client didn't offer"});
        }

        return std::string{chosen.front()};
    }
} // namespace rei::net::websocket
