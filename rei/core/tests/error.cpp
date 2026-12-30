#include <expected>
#include <format>
#include <system_error>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"

namespace rei::core::tests {
    TEST(error, prints_the_message_of_its_code_and_its_detail) {
        const auto detailed = rei::error{core::error_code::not_supported, "a {} in the detail"};
        EXPECT_EQ(detailed.message(), "operation not supported: a {} in the detail");
        EXPECT_EQ(std::format("{}", detailed), detailed.message());

        const auto bare = rei::error{core::error_code::invalid_argument};
        EXPECT_EQ(bare.message(), "invalid argument");
        EXPECT_EQ(std::format("{:.>20}", bare), "....invalid argument");
    }

    TEST(error, takes_context_and_keeps_its_code_and_location) {
        const auto first = rei::error{std::errc::no_such_file_or_directory};
        const auto second = first.context("index.json");
        const auto third = rei::error{second}.context("while reading the index");

        EXPECT_EQ(first.detail(), "");
        EXPECT_EQ(second.detail(), "index.json");
        EXPECT_EQ(third.detail(), "while reading the index: index.json");
        EXPECT_EQ(third.code(), first.code());
        EXPECT_EQ(third.location().line(), first.location().line());
    }

    TEST(error, compares_with_codes_and_conditions_as_its_code_does) {
        const auto error = rei::error{core::error_code::invalid_argument, "a detail"};
        EXPECT_TRUE(error == core::error_code::invalid_argument);
        EXPECT_TRUE(std::errc::invalid_argument == error);
        EXPECT_TRUE(error != core::error_code::not_supported);
        EXPECT_TRUE(error != rei::error{std::errc::invalid_argument});

        const auto failed = std::expected<int, rei::error>{std::unexpected{error}};
        EXPECT_TRUE(failed == std::unexpected{std::errc::invalid_argument});
    }
} // namespace rei::core::tests
