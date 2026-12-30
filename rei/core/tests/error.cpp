#include <format>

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
} // namespace rei::core::tests
