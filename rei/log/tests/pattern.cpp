#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <source_location>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>

#include "gtest/gtest.h"

#include "rei/log/error_code.hpp"
#include "rei/log/format.hpp"
#include "rei/log/record.hpp"

namespace rei::log::tests {
    using namespace std::chrono_literals;
    using namespace std::string_view_literals;

    namespace {
        constexpr auto time =
            std::chrono::sys_days{std::chrono::December / 22 / 2026} + 23h + 4min + 31s + 208'923us;
    } // namespace

    TEST(log_pattern, every_name_writes_its_part) {
        const auto place = std::source_location::current();
        const auto fields = std::array{
            log::named_value{.name = "user", .value = "ann"sv, .in_message = true},
            log::named_value{.name = "path", .value = "/a b"sv},
            log::named_value{.name = "try", .value = std::int64_t{2}},
        };
        const auto record = log::record{
            .time = time,
            .level = log::level::warning,
            .logger = "net",
            .message = "hello ann\n\x1b",
            .fields = fields,
            .location = place,
            .thread = 77,
        };

        auto text = std::string{
            "{{{date} {time} {time:.3}{offset}}}|{utc_date} {utc_time} {utc_time:.1}|"
            "{timestamp} {timestamp:.6}|{level}|{logger}|{message}|{fields}|{file}|{path}|"
            "{line}|{function}|{thread}",
        };
        const auto expected =
            std::format("{{2026-12-23 00:04:31 00:04:31.208+01:00}}|2026-12-22 23:04:31 23:04:31.2|"
                        "2026-12-22T23:04:31Z 2026-12-22T23:04:31.208923Z|warning|net|hello ann\n    \\x1b|"
                        " path=\"/a b\" try=2|pattern.cpp|{}|{}|"
                        "rei::log::tests::log_pattern_every_name_writes_its_part_Test::TestBody|77",
                        place.file_name(), place.line());

        const auto parsed = log::pattern::parse(text);
        text.assign(text.size(), '-');
        ASSERT_TRUE(parsed.has_value());
        const auto copy = log::any_format{*parsed};
        EXPECT_EQ(parsed->operator()(record), expected);
        EXPECT_EQ(copy(record), expected);

        const auto layout =
            log::pattern{"{level}: {message}{fields} {logger}({file}{path}:{line} {function})"};
        EXPECT_EQ(layout({.level = log::level::error, .message = "lost"}), "error: lost (: )");
    }

    TEST(log_pattern, a_width_counts_columns) {
        const auto line = [](const log::pattern& layout, const log::record& record) -> std::string {
            auto out = std::string{"kept|"};
            detail::render(layout, record, true, out);
            return out.substr("kept|"sv.size());
        };

        for (const auto& [level, left, right] : {
                 std::tuple{log::level::trace, "\x1b[90mtrace\x1b[0m   "sv, "   \x1b[90mtrace\x1b[0m"sv},
                 {log::level::debug, "\x1b[36mdebug\x1b[0m   ", "   \x1b[36mdebug\x1b[0m"},
                 {log::level::info, "\x1b[32minfo\x1b[0m    ", "    \x1b[32minfo\x1b[0m"},
                 {log::level::warning, "\x1b[33mwarning\x1b[0m ", " \x1b[33mwarning\x1b[0m"},
                 {log::level::error, "\x1b[31merror\x1b[0m   ", "   \x1b[31merror\x1b[0m"},
                 {log::level::critical, "\x1b[1;31mcritical\x1b[0m", "\x1b[1;31mcritical\x1b[0m"},
             }) {
            EXPECT_EQ(line(log::pattern{"{level:<8}|{level:>8}"}, {.level = level}),
                      std::format("{}|{}", left, right));
        }

        for (const auto name : {
                 "net"sv,
                 "a longer name"sv,
                 ""sv,
                 "caf\xC3\xA9"sv,
                 "\xE6\x97\xA5\xE6\x9C\xAC"sv,
                 "\xF0\x9F\x99\x82"sv,
             }) {
            EXPECT_EQ(line(log::pattern{"{logger:7}|{logger:.>7}|{logger:*^7}"}, {.logger = name}),
                      std::format("{0:7}|{0:.>7}|{0:*^7}", name));
        }

        const auto place = std::source_location::current();
        EXPECT_EQ(line(log::pattern{"{line:5}|{line:<5}|{thread:3}"}, {.location = place, .thread = 7}),
                  std::format("{0:5}|{0:<5}|  7", place.line()));
        EXPECT_EQ(line(log::pattern{"{logger:{<6}"}, {.logger = "net"}), "net{{{");
        EXPECT_EQ(line(log::pattern{"{message:>6}"}, {.message = "a\tb\x1b"}), "a\tb\\x1b");
    }

    TEST(log_pattern, a_bad_text_gives_its_reason_and_position) {
        for (const auto& [text, detail] : {
                 std::pair{"{time} {levle}"sv, "the pattern has an unknown name, at position 8"sv},
                 {"{}", "the pattern has an unknown name, at position 1"},
                 {"{time:.0}", "a precision is a dot and a digit from 1 to 9, at position 6"},
                 {"{timestamp:%H}", "a precision is a dot and a digit from 1 to 9, at position 11"},
                 {"{level:<100}", "a width is an alignment and a number from 1 to 99, at position 7"},
                 {"{message:08}", "a width is an alignment and a number from 1 to 99, at position 9"},
                 {"{date:.3}", "this part takes nothing after its name, at position 6"},
                 {"{level} {message", "a brace is not closed, at position 8"},
                 {"a } b", "a closing brace is written twice, at position 2"},
             }) {
            const auto parsed = log::pattern::parse(text);
            ASSERT_FALSE(parsed.has_value()) << text;
            EXPECT_EQ(parsed.error().code(), log::error_code::bad_pattern);
            EXPECT_EQ(parsed.error().code(), std::errc::invalid_argument);
            EXPECT_EQ(parsed.error().detail(), detail);
        }

        const auto parsed = log::pattern::parse(std::string(70'000, 'x'));
        ASSERT_FALSE(parsed.has_value());
        EXPECT_EQ(parsed.error().detail(), "the pattern is too long, at position 65535");
    }
} // namespace rei::log::tests
