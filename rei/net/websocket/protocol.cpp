#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <openssl/rand.h>

#include "rei/core/bytes.hpp"
#include "rei/core/detail/enum_text.hpp"
#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/core/utf8.hpp"
#include "rei/crypto/compression.hpp"
#include "rei/crypto/error_code.hpp"
#include "rei/net/websocket.hpp"
#include "rei/net/websocket/error_code.hpp"
#include "rei/net/websocket/protocol.hpp"

namespace rei::net::websocket {
    namespace {
        constexpr auto max_control_payload = 125uz;
        constexpr auto max_reason_size = 123uz;
        constexpr auto largest_short_length = 125u;
        constexpr auto two_byte_length = std::uint8_t{126};
        constexpr auto eight_byte_length = std::uint8_t{127};
        constexpr auto inflated_piece_size = 4uz * 1024;
        constexpr auto kept_inflated_capacity = 64uz * 1024;
        constexpr auto smallest_compressing_window = std::uint8_t{9};

        constexpr std::array deflate_tail{std::byte{0x00}, std::byte{0x00}, std::byte{0xFF}, std::byte{0xFF}};

        auto is_allowed(std::uint16_t code) -> bool {
            return (code >= 1000 && code <= 1003) || (code >= 1007 && code <= 1014) ||
                   (code >= 3000 && code <= 4999);
        }

        auto big_endian(std::span<const std::byte> bytes) -> std::uint64_t {
            auto value = std::uint64_t{};
            for (const auto byte : bytes) {
                value = (value << 8u) | std::to_integer<std::uint64_t>(byte);
            }

            return value;
        }

        auto apply_mask(std::span<std::byte> bytes, const std::array<std::byte, 4>& key, std::size_t offset)
            -> void {
            std::array<std::byte, sizeof(std::uint64_t)> repeated{};
            for (auto i = 0uz; i < repeated.size(); i++) {
                repeated[i] = key[(offset + i) % key.size()];
            }

            std::uint64_t pattern{};
            std::memcpy(&pattern, repeated.data(), sizeof(pattern));

            auto done = 0uz;
            for (; done + sizeof(pattern) <= bytes.size(); done += sizeof(pattern)) {
                const auto word = bytes.subspan(done, sizeof(pattern));

                std::uint64_t value{};
                std::memcpy(&value, word.data(), sizeof(value));
                value ^= pattern;
                std::memcpy(word.data(), &value, sizeof(value));
            }

            for (; done < bytes.size(); done++) {
                bytes[done] ^= repeated[done % repeated.size()];
            }
        }
    } // namespace

    protocol::protocol(websocket::role role, std::optional<std::size_t> max_message_size,
                       std::optional<websocket::compression> compression) noexcept
        : m_role(role), m_max_message_size(max_message_size), m_compression(compression) {}

    auto protocol::_header_size() const noexcept -> std::size_t {
        const auto second = std::to_integer<std::uint8_t>(m_header[1]);
        const auto length = static_cast<std::uint8_t>(second & 0x7Fu);

        auto size = 2uz;
        if (length == two_byte_length) {
            size += 2;
        } else if (length == eight_byte_length) {
            size += 8;
        }
        if ((second & 0x80u) != 0) {
            size += 4;
        }

        return size;
    }

    auto protocol::_fail(std::error_code code, websocket::close_code close, std::string detail,
                         std::vector<std::byte>& output) -> std::unexpected<rei::error> {
        if (!m_close_sent) {
            const auto value = std::to_underlying(close);
            const std::array payload{
                static_cast<std::byte>(value >> 8u),
                static_cast<std::byte>(value & 0xFFu),
            };

            _append_frame(opcode::close, true, false, payload, output);
            m_close_sent = true;
        }

        m_failure = rei::error{code, std::move(detail)};
        return std::unexpected(*m_failure);
    }

    auto protocol::_append_frame(protocol::opcode code, bool fin, bool compressed,
                                 std::span<const std::byte> payload, std::vector<std::byte>& output) const
        -> void {
        const auto masked = m_role == websocket::role::client;
        const auto mask_bit = masked ? 0x80u : 0x00u;
        const auto size = payload.size();

        output.push_back(static_cast<std::byte>((fin ? 0x80u : 0x00u) | (compressed ? 0x40u : 0x00u) |
                                                std::to_underlying(code)));
        if (size <= largest_short_length) {
            output.push_back(static_cast<std::byte>(mask_bit | size));
        } else if (size <= 0xFFFFu) {
            output.push_back(static_cast<std::byte>(mask_bit | two_byte_length));
            output.push_back(static_cast<std::byte>(size >> 8u));
            output.push_back(static_cast<std::byte>(size & 0xFFu));
        } else {
            output.push_back(static_cast<std::byte>(mask_bit | eight_byte_length));
            for (auto shift = 56; shift >= 0; shift -= 8) {
                output.push_back(static_cast<std::byte>((static_cast<std::uint64_t>(size) >> shift) & 0xFFu));
            }
        }

        if (!masked) {
            output.insert(output.end(), payload.begin(), payload.end());
            return;
        }

        std::array<std::byte, 4> key{};
        RAND_bytes(reinterpret_cast<std::uint8_t*>(key.data()), key.size());
        output.insert(output.end(), key.begin(), key.end());

        const auto start = output.size();
        output.insert(output.end(), payload.begin(), payload.end());
        apply_mask(std::span{output}.subspan(start), key, 0);
    }

    auto protocol::_check_start(std::vector<std::byte>& output) -> std::expected<void, rei::error> {
        const auto first = std::to_integer<std::uint8_t>(m_header[0]);
        const auto second = std::to_integer<std::uint8_t>(m_header[1]);
        const auto code = static_cast<protocol::opcode>(first & 0x0Fu);
        const auto control = (first & 0x08u) != 0;
        const auto compressed = (first & 0x40u) != 0;

        m_fin = (first & 0x80u) != 0;
        m_opcode = code;

        if ((first & 0x30u) != 0 || (compressed && !m_compression)) {
            return _fail(error_code::protocol_error, close_code::protocol_error,
                         "a reserved bit is set without a negotiated extension", output);
        }

        switch (code) {
        case opcode::continuation:
        case opcode::text:
        case opcode::binary:
        case opcode::close:
        case opcode::ping:
        case opcode::pong:
            break;
        default:
            return _fail(error_code::protocol_error, close_code::protocol_error,
                         "a frame with an unknown opcode", output);
        }

        if (compressed && code != opcode::text && code != opcode::binary) {
            return _fail(error_code::protocol_error, close_code::protocol_error,
                         "RSV1 on a frame that doesn't start a data message", output);
        }

        if ((second & 0x80u) == 0 && m_role == websocket::role::server) {
            return _fail(error_code::protocol_error, close_code::protocol_error,
                         "an unmasked frame from a client", output);
        }
        if ((second & 0x80u) != 0 && m_role == websocket::role::client) {
            return _fail(error_code::protocol_error, close_code::protocol_error,
                         "a masked frame from a server", output);
        }

        if (control && !m_fin) {
            return _fail(error_code::protocol_error, close_code::protocol_error, "a fragmented control frame",
                         output);
        }
        if (control && (second & 0x7Fu) > max_control_payload) {
            return _fail(error_code::protocol_error, close_code::protocol_error,
                         "a control frame with a payload over 125 bytes", output);
        }

        if (code == opcode::continuation && !m_receiving) {
            return _fail(error_code::protocol_error, close_code::protocol_error,
                         "a continuation frame outside a message", output);
        }
        if ((code == opcode::text || code == opcode::binary) && m_receiving) {
            return _fail(error_code::protocol_error, close_code::protocol_error,
                         "a new message before the last one ended", output);
        }

        return {};
    }

    auto protocol::_check_header(std::vector<std::byte>& output) -> std::expected<void, rei::error> {
        const auto header = std::span{m_header}.first(_header_size());
        const auto short_length = static_cast<std::uint8_t>(std::to_integer<std::uint8_t>(header[1]) & 0x7Fu);

        auto length = std::uint64_t{short_length};
        auto rest = header.subspan(2);
        if (short_length == two_byte_length) {
            length = big_endian(rest.first(2));
            rest = rest.subspan(2);

            if (length <= largest_short_length) {
                return _fail(error_code::protocol_error, close_code::protocol_error,
                             "a length not in its shortest encoding", output);
            }
        } else if (short_length == eight_byte_length) {
            length = big_endian(rest.first(8));
            rest = rest.subspan(8);

            if ((length >> 63u) != 0) {
                return _fail(error_code::protocol_error, close_code::protocol_error,
                             "a 64-bit length with its top bit set", output);
            }
            if (length <= 0xFFFFu) {
                return _fail(error_code::protocol_error, close_code::protocol_error,
                             "a length not in its shortest encoding", output);
            }
        }

        m_mask.reset();
        if (!rest.empty()) {
            m_mask.emplace();
            std::ranges::copy(rest, m_mask->begin());
        }
        m_mask_offset = 0;

        if (m_opcode == opcode::text || m_opcode == opcode::binary) {
            m_receiving = m_opcode == opcode::text ? websocket::kind::text : websocket::kind::binary;
            m_received_size = 0;
            m_received_text = {};
            m_receiving_compressed = (std::to_integer<std::uint8_t>(header[0]) & 0x40u) != 0;
            m_inflated_size = 0;

            if (m_inflated.capacity() > kept_inflated_capacity) {
                m_inflated.clear();
                m_inflated.shrink_to_fit();
            }
        }

        const auto data_frame =
            m_opcode == opcode::continuation || m_opcode == opcode::text || m_opcode == opcode::binary;
        if (data_frame && m_max_message_size && length > *m_max_message_size - m_received_size) {
            return _fail(error_code::message_too_large, close_code::message_too_big,
                         "a message exceeds max_message_size", output);
        }

        m_control.clear();
        m_payload_left = length;
        m_in_frame = true;
        m_header_size = 0;

        return {};
    }

    auto protocol::_read_header(std::span<const std::byte> input, std::vector<std::byte>& output)
        -> std::expected<std::size_t, rei::error> {
        auto taken = 0uz;

        while (true) {
            const auto wanted = m_header_size < 2 ? 2uz : _header_size();
            const auto count = std::min(wanted - m_header_size, input.size() - taken);
            std::ranges::copy(input.subspan(taken, count),
                              std::span{m_header}.subspan(m_header_size).begin());
            m_header_size += count;
            taken += count;

            if (m_header_size < wanted) {
                return taken;
            }

            if (wanted == 2) {
                if (auto checked = _check_start(output); !checked) {
                    return std::unexpected(checked.error());
                }
                if (_header_size() > 2) {
                    continue;
                }
            }

            if (auto checked = _check_header(output); !checked) {
                return std::unexpected(checked.error());
            }

            return taken;
        }
    }

    auto protocol::_control(std::vector<std::byte>& output)
        -> std::expected<std::optional<websocket::event>, rei::error> {
        if (m_opcode == opcode::ping) {
            _append_frame(opcode::pong, true, false, m_control, output);
            return std::nullopt;
        }
        if (m_opcode == opcode::pong) {
            return std::nullopt;
        }

        if (m_control.size() == 1) {
            return _fail(error_code::protocol_error, close_code::protocol_error,
                         "a close frame with a one-byte payload", output);
        }

        websocket::close_status status;
        if (m_control.size() >= 2) {
            const auto code = static_cast<std::uint16_t>(big_endian(std::span{m_control}.first(2)));
            if (!is_allowed(code)) {
                return _fail(error_code::protocol_error, close_code::protocol_error,
                             "a close frame with a code that isn't allowed", output);
            }

            const auto reason = core::as_text(std::span{m_control}.subspan(2));
            if (!core::utf8::is_valid(reason)) {
                return _fail(error_code::invalid_utf8, close_code::invalid_payload,
                             "a close reason that isn't UTF-8", output);
            }

            status.code = static_cast<websocket::close_code>(code);
            status.reason = reason;
        }

        m_close_received = true;
        if (!m_close_sent) {
            _append_frame(opcode::close, true, false,
                          std::span{m_control}.first(std::min(m_control.size(), 2uz)), output);
            m_close_sent = true;
        }

        return websocket::event{std::move(status)};
    }

    auto protocol::read(std::span<std::byte> input, std::vector<std::byte>& output)
        -> std::expected<websocket::read_result, rei::error> {
        if (m_failure) {
            return std::unexpected(*m_failure);
        }

        auto consumed = 0uz;
        while (!m_close_received) {
            if (!m_in_frame) {
                const auto taken = _read_header(input.subspan(consumed), output);
                if (!taken) {
                    return std::unexpected(taken.error());
                }

                consumed += *taken;
                if (!m_in_frame) {
                    break;
                }
            }

            const auto control =
                m_opcode == opcode::close || m_opcode == opcode::ping || m_opcode == opcode::pong;
            auto size =
                static_cast<std::size_t>(std::min<std::uint64_t>(m_payload_left, input.size() - consumed));
            if (!control && m_receiving_compressed) {
                size = std::min(size, inflated_piece_size);
            }
            if (size == 0 && m_payload_left > 0) {
                break;
            }

            const auto payload = input.subspan(consumed, size);
            if (m_mask) {
                apply_mask(payload, *m_mask, m_mask_offset);
                m_mask_offset = (m_mask_offset + size) % m_mask->size();
            }

            consumed += size;
            m_payload_left -= size;
            m_in_frame = m_payload_left > 0;

            if (control) {
                m_control.insert(m_control.end(), payload.begin(), payload.end());
                if (m_in_frame) {
                    continue;
                }

                auto event = _control(output);
                if (!event) {
                    return std::unexpected(event.error());
                }
                if (*event) {
                    return websocket::read_result{.consumed = consumed, .event = std::move(*event)};
                }

                continue;
            }

            const auto kind = *m_receiving;
            const auto last = m_fin && !m_in_frame;
            m_received_size += size;

            std::span<const std::byte> bytes = payload;
            if (m_receiving_compressed) {
                if (auto inflated = _inflate(payload, last, output); !inflated) {
                    return std::unexpected(inflated.error());
                }

                bytes = m_inflated;
            }

            if (kind == websocket::kind::text &&
                (!m_received_text.feed(core::as_text(bytes)) || (last && !m_received_text.complete()))) {
                return _fail(error_code::invalid_utf8, close_code::invalid_payload,
                             "a text message that isn't UTF-8", output);
            }

            if (bytes.empty() && !last) {
                continue;
            }

            if (last) {
                m_receiving.reset();
            }

            return websocket::read_result{
                .consumed = consumed,
                .event = websocket::data{.kind = kind, .bytes = bytes, .last = last},
            };
        }

        return websocket::read_result{.consumed = m_close_received ? input.size() : consumed};
    }

    auto protocol::_inflate(std::span<const std::byte> payload, bool last, std::vector<std::byte>& output)
        -> std::expected<void, rei::error> {
        m_inflated.clear();
        if (m_received_size == 0) {
            return {};
        }

        if (!m_inflater) {
            auto made = crypto::decompressor<crypto::compression_format::deflate>::make(
                m_compression->receive_window_bits);
            if (!made) {
                return _fail(made.error().code(), close_code::internal_error, made.error().detail(), output);
            }

            m_inflater.emplace(std::move(*made));
        }

        const auto left = m_max_message_size.transform(
            [&](std::size_t limit) -> std::size_t { return limit - m_inflated_size; });
        auto inflated = m_inflater->decompress_chunk(payload, m_inflated, left);
        if (inflated && last) {
            const auto tail_left =
                left.transform([&](std::size_t budget) -> std::size_t { return budget - m_inflated.size(); });
            inflated = m_inflater->decompress_chunk(deflate_tail, m_inflated, tail_left);
        }

        if (!inflated) {
            const auto code = inflated.error().code();
            if (code == crypto::error_code::output_too_large) {
                return _fail(error_code::message_too_large, close_code::message_too_big,
                             "a message exceeds max_message_size", output);
            }
            if (code == crypto::error_code::corrupt_data) {
                return _fail(error_code::invalid_compressed_data, close_code::invalid_payload,
                             "a compressed message that isn't valid DEFLATE", output);
            }

            return _fail(code, close_code::internal_error, inflated.error().detail(), output);
        }

        m_inflated_size += m_inflated.size();
        if (last && !m_compression->receive_context_takeover) {
            m_inflater->reset();
        }

        return {};
    }

    auto protocol::_deflate(std::span<const std::byte> bytes, bool last) -> std::expected<void, rei::error> {
        if (!m_deflater) {
            auto made = crypto::compressor<crypto::compression_format::deflate>::make({
                .level = m_compression->level,
                .window_bits = m_compression->send_window_bits,
            });
            if (!made) {
                return std::unexpected(made.error());
            }

            m_deflater.emplace(std::move(*made));
        }

        m_deflated.clear();
        if (auto deflated = m_deflater->compress_chunk(bytes, false, m_deflated); !deflated) {
            if (!m_sending) {
                m_deflater->reset();
            }

            return deflated;
        }

        if (last) {
            m_deflated.resize(m_deflated.size() - deflate_tail.size());
        }

        return {};
    }

    auto protocol::write(websocket::kind kind, std::span<const std::byte> bytes, bool last,
                         std::vector<std::byte>& output, bool compress) -> std::expected<void, rei::error> {
        if (m_close_sent) {
            return std::unexpected(
                rei::error{core::error_code::invalid_argument, "data after a close frame"});
        }
        if (m_sending && *m_sending != kind) {
            return std::unexpected(
                rei::error{core::error_code::invalid_argument, "a chunk of another kind than its message"});
        }

        auto text = m_sending ? m_sent_text : core::utf8::validator{};
        if (kind == websocket::kind::text &&
            (!text.feed(core::as_text(bytes)) || (last && !text.complete()))) {
            return std::unexpected(rei::error{core::error_code::invalid_argument, "text that isn't UTF-8"});
        }

        const auto compressed =
            m_sending
                ? m_sending_compressed
                : compress && m_compression && m_compression->send_window_bits >= smallest_compressing_window;
        auto payload = bytes;
        if (compressed) {
            if (auto deflated = _deflate(bytes, last); !deflated) {
                return deflated;
            }

            payload = m_deflated;
        }

        auto code = opcode::continuation;
        if (!m_sending) {
            code = kind == websocket::kind::text ? opcode::text : opcode::binary;
        }

        _append_frame(code, last, compressed && !m_sending, payload, output);
        m_sent_text = text;
        m_sending = last ? std::nullopt : std::optional{kind};
        m_sending_compressed = compressed;

        if (compressed && last && !m_compression->send_context_takeover) {
            m_deflater->reset();
        }

        return {};
    }

    auto protocol::write_ping(std::span<const std::byte> payload, std::vector<std::byte>& output)
        -> std::expected<void, rei::error> {
        if (m_close_sent) {
            return std::unexpected(
                rei::error{core::error_code::invalid_argument, "a ping after a close frame"});
        }
        if (payload.size() > max_control_payload) {
            return std::unexpected(
                rei::error{core::error_code::invalid_argument, "a control payload over 125 bytes"});
        }

        _append_frame(opcode::ping, true, false, payload, output);
        return {};
    }

    auto protocol::write_close(const websocket::close_status& status, std::vector<std::byte>& output)
        -> std::expected<void, rei::error> {
        if (m_close_sent) {
            return std::unexpected(
                rei::error{core::error_code::invalid_argument, "a close frame was already sent"});
        }
        if (status.code && !is_allowed(std::to_underlying(*status.code))) {
            return std::unexpected(
                rei::error{core::error_code::invalid_argument, "a close code that can't be sent"});
        }
        if (!status.code && !status.reason.empty()) {
            return std::unexpected(
                rei::error{core::error_code::invalid_argument, "a close reason without a code"});
        }
        if (status.reason.size() > max_reason_size) {
            return std::unexpected(
                rei::error{core::error_code::invalid_argument, "a close reason over 123 bytes"});
        }
        if (!core::utf8::is_valid(status.reason)) {
            return std::unexpected(
                rei::error{core::error_code::invalid_argument, "a close reason that isn't UTF-8"});
        }

        std::vector<std::byte> payload;
        if (status.code) {
            const auto value = std::to_underlying(*status.code);
            payload.push_back(static_cast<std::byte>(value >> 8u));
            payload.push_back(static_cast<std::byte>(value & 0xFFu));

            const auto reason = std::as_bytes(std::span{status.reason});
            payload.insert(payload.end(), reason.begin(), reason.end());
        }

        _append_frame(opcode::close, true, false, payload, output);
        m_close_sent = true;

        return {};
    }
} // namespace rei::net::websocket

template <> struct magic_enum::customize::enum_range<rei::net::websocket::close_code> {
    static constexpr auto min = 1000;
    static constexpr auto max = 1015;
};

template auto rei::core::detail::enum_text(rei::net::websocket::role value) -> std::string;
template auto rei::core::detail::enum_text(rei::net::websocket::kind value) -> std::string;
template auto rei::core::detail::enum_text(rei::net::websocket::close_code value) -> std::string;
