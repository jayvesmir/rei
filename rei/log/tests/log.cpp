#include <algorithm>
#include <array>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <ranges>
#include <source_location>
#include <string>
#include <string_view>
#include <system_error>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/log/log.hpp"

namespace rei::log::tests {
    using namespace std::chrono_literals;

    namespace {
        struct owning_sink {
            std::unique_ptr<log::memory> kept;
            std::shared_ptr<const bool> witness{};
            std::uint32_t written{};

            auto write(const log::record& record) -> std::expected<void, rei::error> {
                written++;
                return kept->write(record);
            }
            auto flush() -> std::expected<void, rei::error> { return {}; }
        };

        struct failing_sink {
            static auto write(const log::record& /*record*/) -> std::expected<void, rei::error> {
                return std::unexpected(rei::error{std::make_error_code(std::errc::no_space_on_device)});
            }
            static auto flush() -> std::expected<void, rei::error> { return {}; }
        };

        struct printing_sink {
            auto write(const log::record& record) const -> std::expected<void, rei::error> {
                log::info(*this, "inside {}", record.message);
                return {};
            }
            auto flush() const -> std::expected<void, rei::error> { return {}; }
        };

        template <typename Front>
        concept goes_before_the_text = requires(Front& front) { log::info(front, "text"); };

        auto without_times(std::string_view text) -> std::string {
            constexpr auto time_size = std::string_view{"2026-12-22 13:04:31.208 "}.size();

            auto lines = std::string{};
            for (const auto line : text | std::views::split('\n')) {
                lines += std::string_view{line}.substr(std::min(line.size(), time_size));
                lines += '\n';
            }
            lines.pop_back();
            return lines;
        }
    } // namespace

    TEST(log, the_agreed_calls_write_what_they_say) {
        const auto path = std::filesystem::path{::testing::TempDir()} / "the_agreed_calls.log";
        std::filesystem::remove(path);
        const auto file = log::file::open(
            path,
            {
                .format = log::pattern{"{time:.3} {level:<8} {logger}: {message}{fields} ({file}:{line})"},
            });
        ASSERT_TRUE(file.has_value()) << file.error().detail();
        const auto otlp = log::memory{};
        const auto host = std::string{"db"};
        const auto took = 1.234;

        ::testing::internal::CaptureStderr();
        const auto console = log::console{};
        auto out = log::logger{"net", {.level = log::level::debug}, console, log::async{{}, *file, otlp}};
        const auto here = std::source_location::current().line();
        out.info("listening on {}", std::uint16_t{8'080});
        out.warning("retrying {}", host, log::field("attempt", 3));
        out.debug("state: {}", [&host] -> std::string { return host + " is ready"; });
        auto request = out.with(log::field("request", 7));
        request.info("user {user} took {took:.2f} ms", "ann", took);
        auto retry = log::limit{.every = 1h};
        for (auto i = 0; i < 3; i++) {
            out.warning(retry, "still retrying {}", host);
        }
        EXPECT_TRUE(out.flush().has_value());
        log::info("took {} ms", took);
        log::info(*file, "took {} ms", took);
        const auto printed = ::testing::internal::GetCapturedStderr();

        const auto lines = std::array{
            std::format("info     net: listening on 8080 (log.cpp:{})\n", here + 1),
            std::format("warning  net: retrying db attempt=3 (log.cpp:{})\n", here + 2),
            std::format("debug    net: state: db is ready (log.cpp:{})\n", here + 3),
            std::format("info     net: user ann took 1.23 ms request=7 (log.cpp:{})\n", here + 5),
            std::format("warning  net: still retrying db (log.cpp:{})\n", here + 8),
        };
        const auto records = otlp.records();
        ASSERT_EQ(records.size(), lines.size());
        auto on_console = std::string{};
        auto in_file = std::string{};
        for (auto i = 0uz; i < lines.size(); i++) {
            on_console += log::pattern{"{date} {time:.3} "}(records[i]) + lines[i];
            in_file += log::pattern{"{time:.3} "}(records[i]) + lines[i];
        }

        ASSERT_TRUE(printed.starts_with(on_console)) << printed << "\nand not\n" << on_console;
        EXPECT_EQ(without_times(printed.substr(on_console.size())),
                  std::format("info     took 1.234 ms (log.cpp:{})\n", here + 11));

        auto input = std::ifstream{path, std::ios::binary};
        const auto content = std::string{std::istreambuf_iterator<char>{input}, {}};
        ASSERT_TRUE(content.starts_with(in_file)) << content << "\nand not\n" << in_file;
        EXPECT_TRUE(content.ends_with(std::format(" info     : took 1.234 ms (log.cpp:{})\n", here + 12)))
            << content;
        EXPECT_EQ(std::ranges::count(content, '\n'), 6);
    }

    TEST(log, a_level_comes_back_from_its_name_in_any_case) {
        using enum log::level;
        for (const auto level : {trace, debug, info, warning, error, critical}) {
            EXPECT_EQ(log::parse_level(log::to_string(level)), level);
        }

        EXPECT_EQ(log::parse_level("INFO"), info);
        EXPECT_EQ(log::parse_level("Warning"), warning);
        for (const auto* const name : {"", "warn", "info ", "2"}) {
            EXPECT_EQ(log::parse_level(name), std::nullopt) << name;
        }
    }

    TEST(log, free_functions_go_to_stderr_a_sink_or_a_format) {
        static_assert(goes_before_the_text<const log::memory> && goes_before_the_text<const log::any_format>);
        static_assert(!goes_before_the_text<std::int32_t> && !goes_before_the_text<std::string>);
        static_assert(!goes_before_the_text<log::limit> && !goes_before_the_text<log::when_full>);
        static_assert(goes_before_the_text<owning_sink> && !goes_before_the_text<const owning_sink>);
        static_assert(std::copyable<log::print_options>);

        const auto here = std::source_location::current().line();
        const auto print_all = [](auto&&... front) -> void {
            log::trace(front..., "{} {name}", 1, "one");
            log::debug(front..., "{} {name}", 2, "two");
            log::info(front..., "{} {name}", 3, "three");
            log::warning(front..., "{} {name}", 4, "four");
            log::error(front..., "{} {name}", 5, "five");
            log::critical(front..., "{} {name}", 6, "six");
            for (const auto level : {log::level::trace, log::level::critical}) {
                log::write(level, front..., "{} {name}", 7, "seven", log::field("host", "db"));
            }
        };
        const auto expected =
            std::format("trace    1 one (log.cpp:{})\n"
                        "debug    2 two (log.cpp:{})\n"
                        "info     3 three (log.cpp:{})\n"
                        "warning  4 four (log.cpp:{})\n"
                        "error    5 five (log.cpp:{})\n"
                        "critical 6 six (log.cpp:{})\n"
                        "trace    7 seven host=db (log.cpp:{})\n"
                        "critical 7 seven host=db (log.cpp:{})\n",
                        here + 2, here + 3, here + 4, here + 5, here + 6, here + 7, here + 9, here + 9);

        ::testing::internal::CaptureStderr();
        print_all();
        EXPECT_EQ(without_times(::testing::internal::GetCapturedStderr()), expected);

        ::testing::internal::CaptureStderr();
        const auto kept = log::memory{};
        print_all(kept);
        auto text = std::string{};
        for (const auto& record : kept.records()) {
            EXPECT_EQ(record.logger, std::nullopt);
            text += log::pattern{"{level:<8} {message}{fields} ({file}:{line})"}(record) + "\n";
        }
        EXPECT_EQ(text, expected);

        kept.clear();
        auto own = owning_sink{.kept = std::make_unique<log::memory>(kept)};
        log::info(own, "to the caller's own sink");
        log::info(owning_sink{.kept = std::make_unique<log::memory>(kept)}, "to a temporary one");
        EXPECT_EQ(own.written, 1);
        EXPECT_EQ(kept.records().size(), 2);
        EXPECT_EQ(::testing::internal::GetCapturedStderr(), "");

        const auto witness = std::make_shared<const bool>();
        const auto named = log::print_options{
            owning_sink{.kept = std::make_unique<log::memory>(kept), .witness = witness},
        };
        ASSERT_EQ(witness.use_count(), 2);
        log::info(named, "to a temporary one that the options keep");
        EXPECT_EQ(kept.records().size(), 3);

        ::testing::internal::CaptureStderr();
        const auto prefix = std::string{"mine: "};
        log::info(log::pattern{"{level} {message}"}, "a {}", "pattern");
        log::info(log::any_format{log::pattern{"{message}!"}}, "any format");
        log::info(
            [&prefix](const log::record& record) -> std::string {
                return prefix + std::string{record.message};
            },
            "a callable");
        log::info(log::json{}, "a {kind}", "json");
        const auto formatted = ::testing::internal::GetCapturedStderr();
        EXPECT_TRUE(formatted.starts_with("info a pattern\nany format!\nmine: a callable\n{\"time\":\""))
            << formatted;
        EXPECT_TRUE(formatted.contains(R"("message":"a json","fields":{"kind":"json"})")) << formatted;

        ::testing::internal::CaptureStderr();
        log::info(printing_sink{}, "outside");
        EXPECT_TRUE(without_times(::testing::internal::GetCapturedStderr())
                        .starts_with("info     inside outside (log.cpp:"));
    }

    TEST(log, a_failing_sink_gives_one_line_on_stderr) {
        ::testing::internal::CaptureStderr();
        log::info(failing_sink{}, "one");
        log::error(failing_sink{}, "two");
        const auto errors = without_times(::testing::internal::GetCapturedStderr());
        EXPECT_TRUE(errors.starts_with("error    rei::log: " +
                                       std::make_error_code(std::errc::no_space_on_device).message()))
            << errors;
        EXPECT_EQ(std::ranges::count(errors, '\n'), 1) << errors;
    }
} // namespace rei::log::tests
