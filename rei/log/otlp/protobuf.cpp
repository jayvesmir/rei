#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "rei/core/utf8.hpp"
#include "rei/log/otlp/detail.hpp"

namespace rei::log::detail {
    namespace {
        enum class wire_type : std::uint8_t {
            varint = 0,
            fixed64 = 1,
            sized = 2,
            fixed32 = 5,
        };

        struct parsed_field {
            std::uint64_t tag{};
            std::uint64_t number{};
            std::string_view bytes{};
        };

        inline constexpr auto usual_record_size = 512uz;
        inline constexpr auto longest_varint = 10uz;

        constexpr auto tag_of(wire::field field, wire_type type) -> std::uint64_t {
            return (std::uint64_t{field.number} << 3) | std::to_underlying(type);
        }

        auto append_varint(std::string& out, std::uint64_t number) -> void {
            for (; number >= 0x80; number >>= 7) {
                out += static_cast<char>(number | 0x80);
            }
            out += static_cast<char>(number);
        }

        auto take_varint(std::string_view& bytes) -> std::optional<std::uint64_t> {
            auto number = std::uint64_t{};
            for (auto i = 0uz; i < std::min(bytes.size(), longest_varint); i++) {
                const auto byte = static_cast<std::uint8_t>(bytes[i]);
                number |= std::uint64_t{byte & 0x7FU} << (7 * i);
                if (byte < 0x80) {
                    bytes.remove_prefix(i + 1);
                    return number;
                }
            }

            return std::nullopt;
        }

        auto take_field(std::string_view& message) -> std::optional<parsed_field> {
            const auto tag = take_varint(message);
            if (!tag) {
                return std::nullopt;
            }

            auto size = std::optional<std::uint64_t>{};
            switch (static_cast<wire_type>(*tag & 7)) {
            case wire_type::varint: {
                const auto number = take_varint(message);
                return number ? std::optional{parsed_field{.tag = *tag, .number = *number}} : std::nullopt;
            }
            case wire_type::fixed64:
                size = sizeof(std::uint64_t);
                break;
            case wire_type::sized:
                size = take_varint(message);
                break;
            case wire_type::fixed32:
                size = sizeof(std::uint32_t);
                break;
            }
            if (!size || *size > message.size()) {
                return std::nullopt;
            }

            const auto bytes = message.substr(0, static_cast<std::size_t>(*size));
            message.remove_prefix(bytes.size());
            return parsed_field{.tag = *tag, .bytes = bytes};
        }
    } // namespace

    protobuf_writer::protobuf_writer() {
        m_out.reserve(usual_record_size);
    }

    auto protobuf_writer::_open(wire::field field) -> std::size_t {
        append_varint(m_out, tag_of(field, wire_type::sized));
        return m_out.size();
    }

    auto protobuf_writer::_close(std::size_t begin) -> void {
        auto size = std::string{};
        append_varint(size, m_out.size() - begin);
        m_out.insert(begin, size);
    }

    auto protobuf_writer::text(wire::field field, std::string_view text) -> void {
        message(field, [&] -> void {
            while (true) {
                const auto valid = core::utf8::valid_prefix(text);
                m_out += valid;
                text.remove_prefix(valid.size());
                if (text.empty()) {
                    return;
                }

                m_out += "\uFFFD";
                text.remove_prefix(1);
            }
        });
    }

    auto protobuf_writer::boolean(wire::field field, bool flag) -> void {
        append_varint(m_out, tag_of(field, wire_type::varint));
        append_varint(m_out, flag ? 1 : 0);
    }

    auto protobuf_writer::integer(wire::field field, std::int64_t number) -> void {
        append_varint(m_out, tag_of(field, wire_type::varint));
        append_varint(m_out, static_cast<std::uint64_t>(number));
    }

    auto protobuf_writer::enumerator(wire::field field, std::uint32_t number) -> void {
        append_varint(m_out, tag_of(field, wire_type::varint));
        append_varint(m_out, number);
    }

    auto protobuf_writer::fixed(wire::field field, std::uint64_t number) -> void {
        append_varint(m_out, tag_of(field, wire_type::fixed64));
        for (auto i = 0uz; i < sizeof(number); i++) {
            m_out += static_cast<char>(number >> (8 * i));
        }
    }

    auto protobuf_writer::floating(wire::field field, double number) -> void {
        fixed(field, std::bit_cast<std::uint64_t>(number));
    }

    auto protobuf_writer::encoded_message(wire::field field, std::string_view encoded) -> void {
        append_varint(m_out, tag_of(field, wire_type::sized));
        append_varint(m_out, encoded.size());
        m_out += encoded;
    }

    auto protobuf_writer::encoded_item(wire::field field, std::string_view encoded) -> void {
        encoded_message(field, encoded);
    }

    auto protobuf_writer::finish() && -> std::string {
        return std::move(m_out);
    }

    auto read_protobuf_rejections(std::string_view answer) -> std::optional<std::int64_t> {
        auto rejections = std::int64_t{};
        while (!answer.empty()) {
            const auto field = take_field(answer);
            if (!field) {
                return std::nullopt;
            }
            if (field->tag != tag_of(wire::partial_success, wire_type::sized)) {
                continue;
            }

            for (auto partial = field->bytes; !partial.empty();) {
                const auto inner = take_field(partial);
                if (!inner) {
                    return std::nullopt;
                }
                if (inner->tag == tag_of(wire::rejected_log_records, wire_type::varint)) {
                    rejections = static_cast<std::int64_t>(inner->number);
                }
            }
        }

        return rejections;
    }
} // namespace rei::log::detail
