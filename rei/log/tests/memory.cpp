#include <chrono>
#include <concepts>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <source_location>
#include <string>
#include <system_error>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/log/memory.hpp"
#include "rei/log/record.hpp"
#include "rei/log/sink.hpp"

namespace rei::log::tests {
    namespace {
        struct counting_sink {
            std::unique_ptr<std::string> name;
            std::uint32_t written{};

            auto write(const log::record& /*record*/) -> std::expected<void, rei::error> {
                written++;
                return {};
            }
            auto flush() -> std::expected<void, rei::error> { return {}; }
        };

        static_assert(log::sink<log::memory>);
        static_assert(log::sink<log::any_sink>);
        static_assert(log::sink<counting_sink>);
        static_assert(!log::sink<log::record>);
        static_assert(std::constructible_from<log::any_sink, counting_sink>);
        static_assert(!std::constructible_from<log::any_sink, log::record>);
    } // namespace

    TEST(log_memory, keeps_every_part_after_its_sources_are_gone) {
        const auto kept = log::memory{};
        const auto time = std::chrono::system_clock::time_point{std::chrono::seconds{1'000}};
        const auto location = std::source_location::current();

        {
            auto logger = std::string(40, 'l');
            auto message = std::string(3'000, 'm');
            auto name = std::string(40, 'n');
            auto text = std::string(40, 't');
            const auto fields = std::vector<log::named_value>{
                {.name = name, .value = std::string_view{text}, .in_message = true},
                {.name = "flag", .value = true},
                {.name = "signed", .value = std::int64_t{-5}},
                {.name = "unsigned", .value = std::uint64_t{18'446'744'073'709'551'615U}},
                {.name = "single", .value = 0.1F},
                {.name = "double", .value = 2.5},
                {
                    .name = "failure",
                    .value =
                        log::error_value{
                            .code = std::make_error_code(std::errc::connection_refused),
                            .detail = text,
                        },
                },
                {.name = "", .value = std::string_view{}},
            };
            const auto sink = log::any_sink{kept};
            ASSERT_TRUE(sink.write({
                                       .time = time,
                                       .level = log::level::critical,
                                       .logger = logger,
                                       .message = message,
                                       .fields = fields,
                                       .location = location,
                                       .thread = 7,
                                       .when_full = log::when_full::drop,
                                   })
                            .has_value());
            ASSERT_TRUE(sink.write({}).has_value());
            logger.assign(40, '-');
            message.assign(3'000, '-');
            name.assign(40, '-');
            text.assign(40, '-');
        }

        const auto records = kept.records();
        ASSERT_EQ(records.size(), 2);
        const auto& record = records[0];
        EXPECT_EQ(record.time, time);
        EXPECT_EQ(record.level, log::level::critical);
        EXPECT_EQ(record.logger, std::string(40, 'l'));
        EXPECT_EQ(record.message, std::string(3'000, 'm'));
        ASSERT_TRUE(record.location.has_value());
        EXPECT_EQ(record.location->line(), location.line());
        EXPECT_STREQ(record.location->file_name(), location.file_name());
        EXPECT_EQ(record.thread, 7);
        EXPECT_EQ(record.when_full, log::when_full::drop);

        ASSERT_EQ(record.fields.size(), 8);
        const auto text = std::string(40, 't');
        EXPECT_EQ(record.fields[0].name, std::string(40, 'n'));
        EXPECT_EQ(record.fields[0].value, log::value{std::string_view{text}});
        EXPECT_TRUE(record.fields[0].in_message);
        EXPECT_FALSE(record.fields[1].in_message);
        EXPECT_EQ(record.fields[1].value, log::value{true});
        EXPECT_EQ(record.fields[2].value, log::value{std::int64_t{-5}});
        EXPECT_EQ(record.fields[3].value, log::value{std::uint64_t{18'446'744'073'709'551'615U}});
        EXPECT_EQ(record.fields[4].value, log::value{0.1F});
        EXPECT_EQ(record.fields[5].value, log::value{2.5});
        const auto failure = log::error_value{
            .code = std::make_error_code(std::errc::connection_refused),
            .detail = text,
        };
        EXPECT_EQ(record.fields[6].value, log::value{failure});
        EXPECT_EQ(record.fields[7].value, log::value{std::string_view{}});

        EXPECT_EQ(records[1].logger, std::nullopt);
        EXPECT_EQ(records[1].location, std::nullopt);
        EXPECT_TRUE(records[1].fields.empty());

        kept.clear();
        EXPECT_TRUE(kept.records().empty());
    }
} // namespace rei::log::tests
