#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include "rei/core/url.hpp"
#include "rei/core/url/detail.hpp"

namespace rei::core::detail {
    namespace {
        constexpr auto in_encode_set(char unit, detail::encode_set set) -> bool {
            auto byte = static_cast<std::uint8_t>(unit);
            if (byte < 0x20 || byte > 0x7E) {
                return true;
            }

            switch (set) {
            case encode_set::c0_control:
                return false;
            case encode_set::fragment:
                return std::string_view{" \"<>`"}.contains(unit);
            case encode_set::query:
                return std::string_view{" \"#<>"}.contains(unit);
            case encode_set::special_query:
                return std::string_view{" \"#<>'"}.contains(unit);
            case encode_set::path:
                return std::string_view{" \"#<>?^`{}"}.contains(unit);
            case encode_set::userinfo:
                return std::string_view{" \"#<>?^`{}/:;=@[\\]|"}.contains(unit);
            case encode_set::component:
                return in_encode_set(unit, encode_set::userinfo) || std::string_view{"$%&+,"}.contains(unit);
            case encode_set::form:
                return in_encode_set(unit, encode_set::component) || std::string_view{"!'()~"}.contains(unit);
            }

            std::unreachable();
        }

        // Bit `set` of a byte's entry tells whether that set encodes the byte, so encoding doesn't have to
        // search the set for every code unit.
        constexpr auto encode_set_table = [] -> std::array<std::uint8_t, 256> {
            std::array<std::uint8_t, 256> table{};
            for (auto set : {
                     encode_set::c0_control,
                     encode_set::fragment,
                     encode_set::query,
                     encode_set::special_query,
                     encode_set::path,
                     encode_set::userinfo,
                     encode_set::component,
                     encode_set::form,
                 }) {
                for (auto byte = 0uz; byte < table.size(); byte++) {
                    if (in_encode_set(static_cast<char>(byte), set)) {
                        table[byte] |= 1u << std::to_underlying(set);
                    }
                }
            }

            return table;
        }();

        auto needs_encoding(char unit, detail::encode_set set) -> bool {
            return ((encode_set_table[static_cast<std::uint8_t>(unit)] >> std::to_underlying(set)) & 1u) != 0;
        }
    } // namespace

    auto append_percent_encoded(std::string& output, char unit) -> void {
        constexpr std::string_view hex = "0123456789ABCDEF";
        auto byte = static_cast<std::uint8_t>(unit);

        output += '%';
        output += hex[byte >> 4];
        output += hex[byte & 0x0F];
    }

    auto percent_encode(std::string& output, char unit, detail::encode_set set) -> void {
        if (needs_encoding(unit, set)) {
            detail::append_percent_encoded(output, unit);
        } else {
            output += unit;
        }
    }

    auto percent_encode(std::string& output, std::string_view input, detail::encode_set set) -> void {
        while (true) {
            const auto encoded =
                std::ranges::find_if(input, [set](char unit) -> bool { return needs_encoding(unit, set); });
            const auto plain = input.substr(0, static_cast<std::size_t>(encoded - input.begin()));
            output += plain;
            if (plain.size() == input.size()) {
                return;
            }

            detail::append_percent_encoded(output, input[plain.size()]);
            input.remove_prefix(plain.size() + 1);
        }
    }

    auto percent_encode(std::string_view input, detail::encode_set set) -> std::string {
        std::string output;
        detail::percent_encode(output, input, set);
        return output;
    }
} // namespace rei::core::detail

namespace rei::core {
    auto percent_encode(std::string_view text) -> std::string {
        return detail::percent_encode(text, detail::encode_set::component);
    }

    auto percent_decode(std::string_view text) -> std::string {
        if (!text.contains('%')) {
            return std::string{text};
        }

        std::string output;
        for (auto i = 0uz; i < text.size(); i++) {
            auto hex = text.substr(i + 1, 2);

            std::uint8_t byte{};
            if (text[i] == '%' && hex.size() == 2 &&
                std::from_chars(hex.data(), hex.data() + hex.size(), byte, 16).ptr ==
                    hex.data() + hex.size()) {
                output += static_cast<char>(byte);
                i += 2;
            } else {
                output += text[i];
            }
        }

        return output;
    }
} // namespace rei::core
