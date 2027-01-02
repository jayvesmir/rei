#pragma once

#include <string>
#include <system_error>
#include <type_traits>

namespace rei::net::websocket {
    enum class error_code {
        closed = 1,
        protocol_error,
        invalid_utf8,
        message_too_large,
        ping_timeout,
        bad_handshake,
        unsupported_version,
        origin_rejected,
        handshake_rejected,
        invalid_compressed_data,
    };

    namespace detail {
        class error_category final : public std::error_category {
          private:
          public:
            [[nodiscard]] auto name() const noexcept -> const char* override { return "rei.net.websocket"; }

            [[nodiscard]] auto message(int code) const -> std::string override {
                switch (static_cast<websocket::error_code>(code)) {
                case error_code::closed:
                    return "WebSocket closed";
                case error_code::protocol_error:
                    return "WebSocket protocol violation";
                case error_code::invalid_utf8:
                    return "text that isn't UTF-8";
                case error_code::message_too_large:
                    return "message too large";
                case error_code::ping_timeout:
                    return "no answer to a keepalive ping";
                case error_code::bad_handshake:
                    return "malformed WebSocket handshake";
                case error_code::unsupported_version:
                    return "unsupported WebSocket version";
                case error_code::origin_rejected:
                    return "origin not allowed";
                case error_code::handshake_rejected:
                    return "the server refused the WebSocket upgrade";
                case error_code::invalid_compressed_data:
                    return "a compressed message that doesn't inflate";
                }

                return "unknown WebSocket error";
            }

            [[nodiscard]] auto default_error_condition(int code) const noexcept
                -> std::error_condition override {
                switch (static_cast<websocket::error_code>(code)) {
                case error_code::closed:
                    return std::make_error_condition(std::errc::not_connected);
                case error_code::message_too_large:
                    return std::make_error_condition(std::errc::value_too_large);
                default:
                    return std::make_error_condition(std::errc::protocol_error);
                }
            }
        };
    } // namespace detail

    inline auto make_error_code(websocket::error_code code) noexcept -> std::error_code {
        static const detail::error_category category;
        return {static_cast<int>(code), category};
    }
} // namespace rei::net::websocket

namespace std {
    template <> class is_error_code_enum<rei::net::websocket::error_code> : public true_type {};
} // namespace std
