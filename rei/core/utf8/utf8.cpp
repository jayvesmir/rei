#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

#include "rei/core/utf8.hpp"

namespace rei::core::utf8 {
    namespace {
        auto ascii_end(std::string_view text, std::size_t position) noexcept -> std::size_t {
            constexpr auto high_bits = std::uint64_t{0x8080808080808080};
            if (position == text.size() || static_cast<std::uint8_t>(text[position]) >= 0x80) {
                return position;
            }

            while (text.size() - position >= sizeof(high_bits)) {
                std::uint64_t word{};
                std::memcpy(&word, text.data() + position, sizeof(word));

                if ((word & high_bits) != 0) {
                    if constexpr (std::endian::native == std::endian::little) {
                        position += static_cast<std::size_t>(std::countr_zero(word & high_bits)) / 8;
                    }

                    break;
                }

                position += sizeof(word);
            }

            return position;
        }
    } // namespace

    auto is_valid(std::string_view text) noexcept -> bool {
        return valid_prefix(text).size() == text.size();
    }

    auto valid_prefix(std::string_view text) noexcept -> std::string_view {
        for (auto i = 0uz; i < text.size();) {
            auto lead = static_cast<std::uint8_t>(text[i]);
            if (lead < 0x80) {
                i = ascii_end(text, i + 1);
                continue;
            }

            // The second byte's range is narrowed for some leads to rule out overlong forms, surrogates
            // and code points above U+10FFFF.
            std::size_t length = 0;
            std::uint8_t lower = 0x80;
            std::uint8_t upper = 0xBF;
            if (lead >= 0xC2 && lead <= 0xDF) {
                length = 2;
            } else if (lead >= 0xE0 && lead <= 0xEF) {
                length = 3;
                lower = lead == 0xE0 ? 0xA0 : lower;
                upper = lead == 0xED ? 0x9F : upper;
            } else if (lead >= 0xF0 && lead <= 0xF4) {
                length = 4;
                lower = lead == 0xF0 ? 0x90 : lower;
                upper = lead == 0xF4 ? 0x8F : upper;
            } else {
                return text.substr(0, i);
            }

            if (i + length > text.size()) {
                return text.substr(0, i);
            }

            for (auto j = 1uz; j < length; j++) {
                auto byte = static_cast<std::uint8_t>(text[i + j]);
                if (byte < lower || byte > upper) {
                    return text.substr(0, i);
                }

                lower = 0x80;
                upper = 0xBF;
            }

            i += length;
        }

        return text;
    }

    auto validator::feed(std::string_view text) noexcept -> bool {
        for (auto i = 0uz; i < text.size() && !m_failed; i++) {
            const auto byte = static_cast<std::uint8_t>(text[i]);

            if (m_needed > 0) {
                m_failed = byte < m_lower || byte > m_upper;
                m_lower = 0x80;
                m_upper = 0xBF;
                m_needed--;
                continue;
            }

            if (byte < 0x80) {
                i = ascii_end(text, i + 1) - 1;
                continue;
            }

            if (byte >= 0xC2 && byte <= 0xDF) {
                m_needed = 1;
            } else if (byte >= 0xE0 && byte <= 0xEF) {
                m_needed = 2;
                m_lower = byte == 0xE0 ? 0xA0 : m_lower;
                m_upper = byte == 0xED ? 0x9F : m_upper;
            } else if (byte >= 0xF0 && byte <= 0xF4) {
                m_needed = 3;
                m_lower = byte == 0xF0 ? 0x90 : m_lower;
                m_upper = byte == 0xF4 ? 0x8F : m_upper;
            } else {
                m_failed = true;
            }
        }

        return !m_failed;
    }

    auto append(std::string& out, char32_t code_point) -> bool {
        const auto scalar = static_cast<std::uint32_t>(code_point);
        if (scalar > 0x10FFFF || (scalar >= 0xD800 && scalar <= 0xDFFF)) {
            return false;
        }

        const auto continuation = [&](std::uint32_t shift) -> char {
            return static_cast<char>(0x80 | ((scalar >> shift) & 0x3F));
        };

        if (scalar < 0x80) {
            out += static_cast<char>(scalar);
        } else if (scalar < 0x800) {
            out += static_cast<char>(0xC0 | (scalar >> 6));
            out += continuation(0);
        } else if (scalar < 0x10000) {
            out += static_cast<char>(0xE0 | (scalar >> 12));
            out += continuation(6);
            out += continuation(0);
        } else {
            out += static_cast<char>(0xF0 | (scalar >> 18));
            out += continuation(12);
            out += continuation(6);
            out += continuation(0);
        }

        return true;
    }
} // namespace rei::core::utf8
