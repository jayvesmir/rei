#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/log/error_code.hpp"
#include "rei/log/logger.hpp"
#include "rei/log/memory.hpp"
#include "rei/log/record.hpp"
#include "rei/log/sink.hpp"

namespace rei::log::tests {
    namespace {
        struct failing_sink {
            static auto write(const log::record& /*record*/) -> std::expected<void, rei::error> {
                return std::unexpected(rei::error{std::make_error_code(std::errc::no_space_on_device)});
            }
            auto flush() -> std::expected<void, rei::error> { return write({}); }
        };

        struct throwing_sink {
            static auto write(const log::record& /*record*/) -> std::expected<void, rei::error> {
                throw std::runtime_error{"the sink threw"};
            }
            auto flush() -> std::expected<void, rei::error> { return write({}); }
        };

        struct logging_sink {
            std::reference_wrapper<const std::optional<log::logger>> out;

            auto write(const log::record& record) const -> std::expected<void, rei::error> {
                out.get()->critical("inside {}", record.message);
                return out.get()->flush();
            }
            auto flush() const -> std::expected<void, rei::error> { return out.get()->flush(); }
        };

        struct leveled_sink {
            log::memory kept;
            std::shared_ptr<std::atomic<log::level>> level;

            auto write(const log::record& record) const -> std::expected<void, rei::error> {
                return record.level < *level ? std::expected<void, rei::error>{} : kept.write(record);
            }
            auto flush() -> std::expected<void, rei::error> { return {}; }
        };

        struct unwritable {};

        auto fields_of(const log::record& record) -> std::string {
            auto text = std::string{};
            for (const auto& field : record.fields) {
                text += std::format("{}{}=", text.empty() ? "" : " ", field.name);
                std::visit(
                    [&text](const auto& held) -> void {
                        if constexpr (std::same_as<decltype(held), const log::error_value&>) {
                            text += held.detail;
                        } else {
                            text += std::format("{}", held);
                        }
                    },
                    field.value);
            }
            return text;
        }

        template <typename... Args>
        auto drop_info(const log::logger& out, log::format_string<std::type_identity_t<Args>...> text,
                       Args&&... args) -> void {
            out.info(log::when_full::drop, text, std::forward<Args>(args)...);
        }
    } // namespace
} // namespace rei::log::tests

template <> struct std::formatter<rei::log::tests::unwritable> : std::formatter<std::string_view> {
    static auto format(const rei::log::tests::unwritable& /*value*/, std::format_context& /*context*/)
        -> std::format_context::iterator {
        throw std::runtime_error{"the formatter threw"};
    }
};

namespace rei::log::tests {
    TEST(log_logger, a_callable_runs_only_for_an_enabled_level) {
        const auto kept = log::memory{};
        const auto out = log::logger{"net", {.level = log::level::warning}, kept};
        auto calls = 0uz;
        const auto count = [&calls] -> std::size_t {
            calls++;
            return calls;
        };

        using enum log::level;
        for (const auto lowest : {warning, trace}) {
            out.level(lowest);
            EXPECT_EQ(out.level(), lowest);

            calls = 0uz;
            kept.clear();
            out.trace("{}", count);
            out.debug("{}", count);
            out.info("{}", count);
            out.warning("{}", count);
            out.error("{}", count);
            out.critical("{}", count);
            out.trace(log::when_full::drop, "{}", count);
            out.debug(log::when_full::drop, "{}", count);
            out.info(log::when_full::drop, "{}", count);
            out.warning(log::when_full::drop, "{}", count);
            out.error(log::when_full::drop, "{}", count);
            out.critical(log::when_full::drop, "{}", count);
            for (const auto level : {trace, debug, info, warning, error, critical}) {
                out.write(level, "{}", count);
            }
            for (const auto level : {trace, debug, info, warning, error, critical}) {
                out.write(level, log::when_full::drop, "{}", count);
            }

            auto expected = std::vector<std::pair<log::level, log::when_full>>{};
            for (const auto choice :
                 {log::when_full::wait, log::when_full::drop, log::when_full::wait, log::when_full::drop}) {
                for (const auto level : {trace, debug, info, warning, error, critical}) {
                    if (level >= lowest) {
                        expected.emplace_back(level, choice);
                    }
                }
            }
            const auto records = kept.records();
            EXPECT_EQ(calls, expected.size());
            ASSERT_EQ(records.size(), expected.size());
            for (auto i = 0uz; i < records.size(); i++) {
                EXPECT_EQ(records[i].level, expected[i].first);
                EXPECT_EQ(records[i].when_full, expected[i].second);
                EXPECT_EQ(records[i].message, std::to_string(i + 1));
            }
        }
    }

    TEST(log_logger, with_shares_level_and_sinks_and_adds_fields) {
        const auto kept = log::memory{};
        const auto other = log::memory{};
        auto sinks = std::vector<log::any_sink>{kept};
        sinks.emplace_back(other);
        const auto out = log::logger{"net", {}, sinks};

        auto path = std::string(40, 'p');
        auto calls = 0uz;
        const auto request = out.with(log::field("request", 7), log::field("path", path),
                                      log::field("error", rei::error{std::error_code{}, path}),
                                      log::field("calls", [&calls] -> std::size_t {
                                          calls++;
                                          return calls;
                                      }));
        path.assign(40, '-');
        request.info("one");
        request.with(log::field("step", 2)).info("two {host}", "db");
        out.info("three");

        const auto records = kept.records();
        ASSERT_EQ(records.size(), 3);
        const auto bound = std::format("request=7 path={0} error={0} calls=1", std::string(40, 'p'));
        EXPECT_EQ(fields_of(records[0]), bound);
        EXPECT_EQ(fields_of(records[1]), bound + " step=2 host=db");
        EXPECT_EQ(fields_of(records[2]), "");
        EXPECT_EQ(records[1].logger, "net");
        EXPECT_EQ(other.records().size(), 3);

        request.level(log::level::error);
        out.info("four");
        EXPECT_EQ(out.level(), log::level::error);
        EXPECT_EQ(kept.records().size(), 3);

        log::logger{"", {}, kept}.info("five");
        EXPECT_EQ(kept.records().back().logger, std::nullopt);
    }

    TEST(log_logger, sinks_may_follow_the_name_without_options) {
        const auto kept = log::memory{};
        const auto other = log::memory{};
        const auto out = log::logger{"net", kept, other};

        out.debug("one");
        out.info("two");
        ASSERT_EQ(kept.records().size(), 1);
        EXPECT_EQ(kept.records()[0].logger, "net");
        EXPECT_EQ(other.records().size(), 1);
    }

    TEST(log_logger, a_moved_from_logger_still_writes) {
        const auto kept = log::memory{};
        auto first = log::logger{"net", {}, kept}.with(log::field("user", "ann"));
        auto second = std::move(first);
        first.info("one");
        first = std::move(second);
        second.level(log::level::debug);
        second.debug("two");
        EXPECT_EQ(first.level(), log::level::debug);

        const auto records = kept.records();
        ASSERT_EQ(records.size(), 2);
        for (const auto& record : records) {
            EXPECT_EQ(record.logger, "net");
            EXPECT_EQ(fields_of(record), "user=ann");
        }
    }

    TEST(log_logger, the_later_of_two_equal_names_stays) {
        const auto kept = log::memory{};
        const auto out = log::logger{"net", {}, kept}.with(log::field("user", "ann"), log::field("step", 1),
                                                           log::field("user", "eve"));
        auto retry = log::limit{.every = std::chrono::nanoseconds{0}};
        retry.state.skipped = 5;

        out.info("one");
        out.info("{user} {}", "bob", 2, log::field("step", 3), log::field("host", "db"),
                 log::field("step", 4));
        out.info(retry, "{user}", "bob", log::field("user", "joe"), log::field("skipped", "none"));

        const auto records = kept.records();
        ASSERT_EQ(records.size(), 3);
        EXPECT_EQ(fields_of(records[0]), "user=eve step=1");
        EXPECT_EQ(fields_of(records[1]), "user=bob step=4 host=db");
        EXPECT_TRUE(records[1].fields[0].in_message);
        EXPECT_EQ(fields_of(records[2]), "user=joe step=1 skipped=5");
        EXPECT_FALSE(records[2].fields[0].in_message);
    }

    TEST(log_logger, a_limit_lets_one_line_through_and_counts_the_rest) {
        const auto kept = log::memory{};
        const auto out = log::logger{"net", {}, kept};
        auto calls = 0uz;
        const auto count = [&calls] -> std::size_t {
            calls++;
            return calls;
        };

        auto retry = log::limit{.every = std::chrono::hours{1}};
        out.debug(retry, "{}", count);
        out.info(retry, "{}", count);
        out.info(retry, "{}", count);
        out.error(retry, "{}", count);
        retry.state.next = std::chrono::steady_clock::now();
        out.info(retry, "{}", count);
        retry.state.next = std::chrono::steady_clock::now();
        out.info(retry, "{}", count);

        const auto records = kept.records();
        ASSERT_EQ(records.size(), 3);
        EXPECT_EQ(calls, 3);
        EXPECT_EQ(fields_of(records[0]), "");
        EXPECT_EQ(fields_of(records[1]), "skipped=2");
        EXPECT_EQ(fields_of(records[2]), "");

        kept.clear();
        auto once = log::limit{.every = std::chrono::nanoseconds::max()};
        for (auto i = 0; i < 3; i++) {
            out.info(once, "once");
        }
        EXPECT_EQ(kept.records().size(), 1);

        kept.clear();
        auto often = log::limit{.every = std::chrono::microseconds{20}};
        auto hourly = std::vector<log::limit>(2'000);
        for (auto& limit : hourly) {
            limit.every = std::chrono::hours{1};
        }
        {
            auto threads = std::array<std::jthread, 4>{};
            for (auto& thread : threads) {
                thread = std::jthread{[&] -> void {
                    for (auto& limit : hourly) {
                        out.info(limit, "hourly");
                        out.info(often, "often");
                    }
                }};
            }
        }
        auto lines = 0uz;
        auto total = often.state.skipped.load();
        for (const auto& record : kept.records()) {
            if (record.message == "hourly") {
                lines++;
            } else {
                total += record.fields.empty() ? 1 : 1 + std::get<std::uint64_t>(record.fields[0].value);
            }
        }
        EXPECT_EQ(lines, 2'000);
        EXPECT_EQ(total, 8'000);
    }

    TEST(log_logger, a_call_chooses_when_full_over_its_logger) {
        const auto kept = log::memory{};
        const auto audio = log::logger{"audio", {.when_full = log::when_full::drop}, kept};
        const auto net = log::logger{"net", {}, kept};
        auto retry = log::limit{.every = std::chrono::nanoseconds{0}};

        audio.info("one");
        audio.info(retry, "two");
        audio.info(log::when_full::wait, "three");
        audio.info({retry, log::when_full::wait}, "four");
        net.info("five");
        const auto here = std::source_location::current();
        drop_info(net, "six {}", 6);

        using enum log::when_full;
        const auto records = kept.records();
        const auto expected = std::array{drop, drop, wait, wait, wait, drop};
        ASSERT_EQ(records.size(), expected.size());
        for (auto i = 0uz; i < records.size(); i++) {
            EXPECT_EQ(records[i].when_full, expected[i]) << records[i].message;
        }
        EXPECT_EQ(records[5].message, "six 6");
        EXPECT_EQ(records[5].location->line(), here.line() + 1);
        EXPECT_STREQ(records[5].location->file_name(), here.file_name());
    }

    TEST(log_logger, a_failing_or_throwing_sink_reaches_on_error) {
        const auto kept = log::memory{};
        auto heard = std::vector<rei::error>{};
        const auto out = log::logger{
            "net",
            {.on_error = [&heard](const rei::error& error) -> void { heard.push_back(error); }},
            failing_sink{},
            throwing_sink{},
            kept,
        };

        out.info("one");
        ASSERT_EQ(heard.size(), 2);
        EXPECT_EQ(heard[0].code(), std::errc::no_space_on_device);
        EXPECT_EQ(heard[1].code(), core::error_code::unknown);
        EXPECT_EQ(heard[1].detail(), "the sink threw");
        EXPECT_EQ(kept.records().size(), 1);

        const auto flushed = out.flush();
        ASSERT_FALSE(flushed.has_value());
        EXPECT_EQ(flushed.error().code(), std::errc::no_space_on_device);
        ASSERT_EQ(heard.size(), 4);
        EXPECT_EQ(heard[2].code(), std::errc::no_space_on_device);
        EXPECT_EQ(heard[3].detail(), "the sink threw");

        const auto hopeless = log::logger{
            "net",
            {
                .on_error = [](const rei::error& /*error*/) -> void {
                    throw std::runtime_error{"on_error threw"};
                },
            },
            throwing_sink{},
            kept,
        };
        hopeless.info("two");
        EXPECT_EQ(kept.records().size(), 2);

        testing::internal::CaptureStderr();
        const auto unheard = log::logger{"net", {}, failing_sink{}, throwing_sink{}};
        unheard.info("three");
        unheard.info("four");
        const auto errors = testing::internal::GetCapturedStderr();
        EXPECT_TRUE(errors.contains(" error    rei::log: " + heard[0].code().message())) << errors;
        EXPECT_EQ(std::ranges::count(errors, '\n'), 1) << errors;
    }

    TEST(log_logger, a_throwing_argument_gives_no_line) {
        const auto kept = log::memory{};
        auto heard = std::vector<rei::error>{};
        const auto out = log::logger{
            "net",
            {.on_error = [&heard](const rei::error& error) -> void { heard.push_back(error); }},
            kept,
        };

        const auto here = std::source_location::current();
        out.info("count {}", unwritable{});
        out.info("count", log::field("count", unwritable{}));
        out.info("state {state}", [] -> std::int32_t { throw std::runtime_error{"the callable threw"}; });
        EXPECT_EQ(kept.records().size(), 0);
        ASSERT_EQ(heard.size(), 3);
        for (const auto& error : heard) {
            EXPECT_EQ(error.code(), log::error_code::message_failed);
        }
        EXPECT_EQ(heard[0].detail(), "count {}");
        EXPECT_EQ(heard[1].detail(), "count");
        EXPECT_EQ(heard[2].detail(), "state {state}");
        EXPECT_EQ(heard[2].location().line(), here.line() + 3);

        out.info("count {}", 1);
        EXPECT_EQ(kept.records().size(), 1);
    }

    TEST(log_logger, a_sink_that_logs_does_not_recurse) {
        const auto kept = log::memory{};
        auto out = std::optional<log::logger>{};
        out.emplace("net", log::logger_options{}, logging_sink{out}, kept);

        testing::internal::CaptureStderr();
        out->info("outer");
        const auto errors = testing::internal::GetCapturedStderr();
        EXPECT_TRUE(errors.contains("inside outer")) << errors;
        EXPECT_TRUE(out->flush().has_value());
        ASSERT_EQ(kept.records().size(), 1);
        EXPECT_EQ(kept.records()[0].message, "outer");
    }

    TEST(log_logger, a_sinks_level_changes_while_running) {
        const auto sink = leveled_sink{
            .kept = {},
            .level = std::make_shared<std::atomic<log::level>>(log::level::error),
        };
        const auto kept = log::memory{};
        const auto out = log::logger{"net", {}, sink, kept};

        out.info("one");
        EXPECT_EQ(sink.kept.records().size(), 0);
        EXPECT_EQ(kept.records().size(), 1);

        *sink.level = log::level::trace;
        out.info("two");
        out.debug("three");
        EXPECT_EQ(sink.kept.records().size(), 1);
        EXPECT_EQ(kept.records().size(), 2);
    }
} // namespace rei::log::tests
