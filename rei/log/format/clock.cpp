#include "rei/log/format/clock.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>

#include "rei/log/detail/text.hpp"

namespace rei::log::detail {
    namespace {
        constexpr auto digit(std::int64_t value, std::int64_t unit) noexcept -> char {
            return static_cast<char>('0' + (value / unit % 10));
        }

        auto put_pair(std::span<char> text, std::size_t from, std::int64_t value) noexcept -> void {
            text[from] = digit(value, 10);
            text[from + 1] = digit(value, 1);
        }

        auto face_of(std::chrono::sys_seconds second) noexcept -> detail::clock_face {
            const auto midnight = std::chrono::floor<std::chrono::days>(second);
            const auto date = std::chrono::year_month_day{midnight};
            const auto time = std::chrono::hh_mm_ss{second - midnight};
            const auto year = static_cast<std::int32_t>(date.year());

            auto face = detail::clock_face{};
            put_pair(face.date, 0, year / 100);
            put_pair(face.date, 2, year);
            put_pair(face.date, 5, static_cast<std::uint32_t>(date.month()));
            put_pair(face.date, 8, static_cast<std::uint32_t>(date.day()));
            put_pair(face.time, 0, time.hours().count());
            put_pair(face.time, 3, time.minutes().count());
            put_pair(face.time, 6, time.seconds().count());
            return face;
        }
    } // namespace

    auto local_offset(std::chrono::sys_seconds time) noexcept -> std::chrono::seconds {
        const auto second = static_cast<std::time_t>(time.time_since_epoch().count());
        auto fields = std::tm{};
#if defined(_WIN32)
        const auto known = localtime_s(&fields, &second) == 0;
#else
        const auto known = localtime_r(&second, &fields) != nullptr;
#endif
        if (!known) {
            return {};
        }

        const auto date = std::chrono::year{fields.tm_year + 1900} / (fields.tm_mon + 1) / fields.tm_mday;
        return std::chrono::sys_days{date} + std::chrono::hours{fields.tm_hour} +
               std::chrono::minutes{fields.tm_min} + std::chrono::seconds{fields.tm_sec} - time;
    }

    auto read_clock(std::chrono::system_clock::time_point time) noexcept -> const detail::clock_reading& {
        constinit static thread_local auto last = std::optional<detail::clock_reading>{};
        static_assert(std::is_trivially_destructible_v<decltype(last)>);

        const auto second = std::chrono::floor<std::chrono::seconds>(time);
        if (last && last->second == second) {
            return *last;
        }

        const auto same_minute = last && std::chrono::floor<std::chrono::minutes>(last->second) ==
                                             std::chrono::floor<std::chrono::minutes>(second);
        const auto offset = same_minute ? last->offset : detail::local_offset(second);

        auto& now = last.emplace(detail::clock_reading{
            .second = second,
            .offset = offset,
            .local = face_of(second + offset),
            .utc = face_of(second),
        });
        const auto east = std::chrono::hh_mm_ss{offset};
        now.offset_text[0] = east.is_negative() ? '-' : '+';
        put_pair(now.offset_text, 1, east.hours().count());
        put_pair(now.offset_text, 4, east.minutes().count());
        return now;
    }

    auto append_time(std::string& out, const detail::clock_face& face,
                     std::chrono::system_clock::time_point time, std::optional<std::uint8_t> digits) -> void {
        out += std::string_view{face.time};
        if (!digits) {
            return;
        }

        const auto rest = std::chrono::duration_cast<std::chrono::nanoseconds>(
            time - std::chrono::floor<std::chrono::seconds>(time));
        out += '.';
        auto unit = std::int64_t{100'000'000};
        for (auto i = std::uint8_t{0}; i < *digits; i++) {
            out += digit(rest.count(), unit);
            unit /= 10;
        }
    }

    auto append_timestamp(std::string& out, std::chrono::system_clock::time_point time,
                          std::optional<std::uint8_t> digits) -> void {
        const auto& utc = detail::read_clock(time).utc;
        out += std::string_view{utc.date};
        out += 'T';
        detail::append_time(out, utc, time, digits);
        out += 'Z';
    }
} // namespace rei::log::detail
