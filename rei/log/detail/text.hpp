#pragma once

#include <chrono>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "rei/log/record.hpp"

namespace rei::log::detail {
    auto append_value_text(std::string& out, const log::value& value) -> void;
    auto append_json_text(std::string& out, std::string_view text) -> void;
    auto append_message(std::string& out, std::string_view text) -> void;
    auto append_timestamp(std::string& out, std::chrono::system_clock::time_point time,
                          std::optional<std::uint8_t> digits) -> void;
    [[nodiscard]] auto local_offset(std::chrono::sys_seconds time) noexcept -> std::chrono::seconds;
    [[nodiscard]] auto function_name(std::string_view signature) noexcept -> std::string_view;

    template <std::floating_point Number> auto append_json_number(std::string& out, Number number) -> void {
        if (std::isnan(number)) {
            out += R"("NaN")";
        } else if (std::isinf(number)) {
            out += number > 0 ? R"("Infinity")" : R"("-Infinity")";
        } else {
            detail::append_value_text(out, number);
        }
    }
} // namespace rei::log::detail
