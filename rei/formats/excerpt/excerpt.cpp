#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

#include "rei/core/error.hpp"
#include "rei/core/utf8.hpp"
#include "rei/formats/excerpt.hpp"

namespace rei::formats {
    namespace {
        constexpr auto reach = 40uz;

        struct place {
            std::size_t line;
            std::size_t column;
        };

        auto place_of(std::string_view detail) noexcept -> std::optional<place> {
            const auto* last = detail.data() + detail.size();

            for (auto start = 0uz; start < detail.size(); start++) {
                if (start != 0 && detail[start - 1] != ':' && detail[start - 1] != ' ') {
                    continue;
                }

                place found{};
                const auto line = std::from_chars(detail.data() + start, last, found.line);
                if (line.ec != std::errc{} || line.ptr == last || *line.ptr != ':') {
                    continue;
                }

                const auto column = std::from_chars(line.ptr + 1, last, found.column);
                if (column.ec == std::errc{} && std::string_view{column.ptr, last}.starts_with(": ") &&
                    found.line != 0 && found.column != 0) {
                    return found;
                }
            }

            return std::nullopt;
        }

        auto first_character(std::string_view text) noexcept -> std::string_view {
            auto size = 1uz;
            while (size < text.size() && (static_cast<std::uint8_t>(text[size]) & 0xC0) == 0x80) {
                size++;
            }

            return text.substr(0, size);
        }

        auto legible(std::string_view character) noexcept -> std::string_view {
            if (!core::utf8::is_valid(character)) {
                return "?";
            }

            const auto control =
                character < " " || character == "\x7F" || (character >= "\xC2\x80" && character < "\xC2\xA0");
            return control ? " " : character;
        }
    } // namespace

    auto excerpt(std::string_view text, const rei::error& error) -> std::optional<std::string> {
        const auto place = place_of(error.detail());
        if (!place) {
            return std::nullopt;
        }

        for (auto line = 1uz; line < place->line; line++) {
            const auto newline = text.find('\n');
            if (newline == std::string_view::npos) {
                return std::nullopt;
            }

            text.remove_prefix(newline + 1);
        }

        auto rest = text.substr(0, text.find('\n'));
        if (rest.ends_with('\r')) {
            rest.remove_suffix(1);
        }

        const auto first = place->column > reach ? place->column - reach : 1;
        std::string shown = first > 1 ? "..." : "";
        const auto indent = shown.size() + place->column - first;

        auto column = 1uz;
        for (; !rest.empty() && column < place->column + reach; column++) {
            const auto character = first_character(rest);
            rest.remove_prefix(character.size());
            if (column >= first) {
                shown += legible(character);
            }
        }

        if (column < place->column) {
            return std::nullopt;
        }

        return std::format("{}{}\n{}^", shown, rest.empty() ? "" : "...", std::string(indent, ' '));
    }
} // namespace rei::formats
