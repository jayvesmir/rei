#include <chrono>
#include <cstdint>
#include <expected>
#include <string>
#include <system_error>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/log/logger.hpp"
#include "rei/log/memory.hpp"
#include "rei/log/record.hpp"

#if defined(__cpp_exceptions)
#error "this translation unit is built without exceptions"
#endif

namespace rei::log::tests {
    namespace {
        struct failing_sink {
            static auto write(const log::record& /*record*/) -> std::expected<void, rei::error> {
                return std::unexpected(rei::error{std::make_error_code(std::errc::no_space_on_device)});
            }
            auto flush() -> std::expected<void, rei::error> { return {}; }
        };
    } // namespace

    TEST(log_no_exceptions, a_logger_works) {
        const auto kept = log::memory{};
        auto heard = std::vector<rei::error>{};
        const auto out =
            log::logger{
                "net",
                {.on_error = [&heard](const rei::error& error) -> void { heard.push_back(error); }},
                failing_sink{},
                kept,
            }
                .with(log::field("request", 7));
        auto retry = log::limit{.every = std::chrono::hours{1}};

        out.debug("{}", [] -> std::int32_t { return 1; });
        out.warning(
            {retry, log::when_full::drop}, "user {user} took {took:.2f} ms, {}", std::string{"ann"}, 1.5,
            [] -> rei::error { return rei::error{std::error_code{}, "late"}; },
            log::field("sizes", std::vector{1, 2}));
        out.warning(retry, "again");
        EXPECT_TRUE(out.flush().has_value());

        ASSERT_EQ(heard.size(), 1);
        EXPECT_EQ(heard[0].code(), std::errc::no_space_on_device);
        const auto records = kept.records();
        ASSERT_EQ(records.size(), 1);
        EXPECT_TRUE(records[0].message.starts_with("user ann took 1.50 ms, "));
        EXPECT_TRUE(records[0].message.ends_with(": late"));
        ASSERT_EQ(records[0].fields.size(), 4);
        EXPECT_EQ(records[0].fields[0].value, log::value{std::int64_t{7}});
        EXPECT_EQ(records[0].fields[2].value, log::value{1.5});
        EXPECT_EQ(records[0].fields[3].value, log::value{std::string_view{"[1, 2]"}});
    }
} // namespace rei::log::tests
