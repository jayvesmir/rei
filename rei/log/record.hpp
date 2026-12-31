#pragma once

#include <chrono>
#include <cstdint>
#include <format>
#include <optional>
#include <source_location>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>

#include "rei/core/ascii.hpp"
#include "rei/core/detail/formatters.hpp"
#include "rei/log/detail/thread_id.hpp"

namespace rei::log {
    enum class level : std::uint8_t {
        trace,
        debug,
        info,
        warning,
        error,
        critical,
    };

    [[nodiscard]] constexpr auto to_string(log::level level) noexcept -> std::string_view {
        switch (level) {
        case level::trace:
            return "trace";
        case level::debug:
            return "debug";
        case level::info:
            return "info";
        case level::warning:
            return "warning";
        case level::error:
            return "error";
        case level::critical:
            return "critical";
        }

        std::unreachable();
    }

    [[nodiscard]] constexpr auto parse_level(std::string_view name) noexcept -> std::optional<log::level> {
        using enum log::level;
        for (const auto candidate : {trace, debug, info, warning, error, critical}) {
            if (core::ascii_iequals(name, log::to_string(candidate))) {
                return candidate;
            }
        }

        return std::nullopt;
    }

    enum class when_full : std::uint8_t {
        wait,
        drop,
    };

    struct error_value {
        std::error_code code;
        std::string_view detail{};

        auto operator==(const error_value& other) const noexcept -> bool {
            return code == other.code && detail == other.detail;
        }
    };

    using value =
        std::variant<bool, std::int64_t, std::uint64_t, float, double, std::string_view, log::error_value>;

    struct named_value {
        std::string_view name;
        log::value value;
        bool in_message{};
    };

    struct record {
        std::chrono::system_clock::time_point time{std::chrono::system_clock::now()};
        log::level level{log::level::info};
        std::optional<std::string_view> logger{};
        std::string_view message{};
        std::span<const log::named_value> fields{};
        std::optional<std::source_location> location{};
        std::uint64_t thread{detail::thread_id()};
        log::when_full when_full{log::when_full::wait};
    };
} // namespace rei::log

template <> struct std::formatter<rei::log::level> : rei::core::detail::enum_formatter {};
