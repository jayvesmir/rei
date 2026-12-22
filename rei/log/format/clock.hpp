#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>

namespace rei::log::detail {
    struct clock_face {
        std::array<char, 10> date{'0', '0', '0', '0', '-', '0', '0', '-', '0', '0'};
        std::array<char, 8> time{'0', '0', ':', '0', '0', ':', '0', '0'};
    };

    struct clock_reading {
        std::chrono::sys_seconds second;
        std::chrono::seconds offset;
        std::array<char, 6> offset_text{'+', '0', '0', ':', '0', '0'};
        detail::clock_face local;
        detail::clock_face utc;
    };

    [[nodiscard]] auto read_clock(std::chrono::system_clock::time_point time) noexcept
        -> const detail::clock_reading&;
    auto append_time(std::string& out, const detail::clock_face& face,
                     std::chrono::system_clock::time_point time, std::optional<std::uint8_t> digits) -> void;
} // namespace rei::log::detail
