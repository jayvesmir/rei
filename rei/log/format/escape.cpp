#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "rei/core/utf8.hpp"
#include "rei/log/detail/text.hpp"
#include "rei/log/format/render.hpp"

namespace rei::log::detail {
    namespace {
        constexpr auto replacement_character = std::string_view{"\xEF\xBF\xBD"};
        constexpr auto next_line_indent = std::string_view{"    "};

        auto append_hex(std::string& out, std::string_view before, std::uint8_t byte) -> void {
            constexpr auto digits = std::string_view{"0123456789abcdef"};
            out += before;
            out += digits[byte >> 4];
            out += digits[byte & 0xF];
        }

        template <typename Predicate>
        auto take_while(std::string& out, std::string_view& text, Predicate stays) -> void {
            const auto end = std::ranges::find_if_not(text, stays);
            const auto size = static_cast<std::size_t>(end - text.begin());
            out += text.substr(0, size);
            text.remove_prefix(size);
        }

        auto append_first(std::string& out, std::string_view text, detail::escape_style style)
            -> std::size_t {
            const auto lead = static_cast<std::uint8_t>(text.front());
            if (lead < 0x80) {
                append_hex(out, style == escape_style::json ? "\\u00" : "\\x", lead);
                return 1;
            }

            const auto character = text.substr(0, static_cast<std::size_t>(std::countl_one(lead)));
            if (!core::utf8::is_valid(character)) {
                if (style == escape_style::json) {
                    out += replacement_character;
                } else {
                    append_hex(out, "\\x", lead);
                }
                return 1;
            }

            if (character < "\u00A0") {
                append_hex(out, "\\u00", static_cast<std::uint8_t>(character.back()));
            } else {
                out += character;
            }
            return character.size();
        }
    } // namespace

    auto append_message(std::string& out, std::string_view text) -> void {
        const auto stays = [](char unit) -> bool { return (unit >= ' ' && unit < '\x7F') || unit == '\t'; };

        for (take_while(out, text, stays); !text.empty(); take_while(out, text, stays)) {
            if (text.starts_with('\n') || text.starts_with("\r\n")) {
                const auto line_break = text.substr(0, text.find('\n') + 1);
                out += line_break;
                out += next_line_indent;
                text.remove_prefix(line_break.size());
            } else if (text.starts_with('\r')) {
                out += "\\r";
                text.remove_prefix(1);
            } else {
                text.remove_prefix(append_first(out, text, escape_style::text));
            }
        }
    }

    auto append_escaped(std::string& out, std::string_view text, detail::escape_style style) -> void {
        constexpr auto named = std::string_view{"\"\\\n\r\t"};
        constexpr auto names = std::string_view{"\"\\nrt"};
        const auto stays = [](char unit) -> bool {
            return unit >= ' ' && unit < '\x7F' && unit != '"' && unit != '\\';
        };

        for (take_while(out, text, stays); !text.empty(); take_while(out, text, stays)) {
            if (const auto found = named.find(text.front()); found != std::string_view::npos) {
                out += '\\';
                out += names[found];
                text.remove_prefix(1);
            } else {
                text.remove_prefix(append_first(out, text, style));
            }
        }
    }

    auto append_json_text(std::string& out, std::string_view text) -> void {
        out += '"';
        detail::append_escaped(out, text, escape_style::json);
        out += '"';
    }
} // namespace rei::log::detail
