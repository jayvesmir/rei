#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "rei/log/record.hpp"

namespace rei::log::detail {
    enum class escape_style : std::uint8_t {
        text,
        json,
    };

    auto render_text(const log::record& record, bool color, std::string& out) -> void;
    auto render_json(const log::record& record, std::string& out) -> void;

    auto append_level(std::string& out, log::level level, bool color) -> void;
    auto append_fields(std::string& out, std::span<const log::named_value> fields) -> void;
    auto append_escaped(std::string& out, std::string_view text, detail::escape_style style) -> void;
} // namespace rei::log::detail
