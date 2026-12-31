#include <array>
#include <cstddef>
#include <span>
#include <string_view>

#include "gtest/gtest.h"

#include "rei/core/bytes.hpp"

namespace rei::core::tests {
    TEST(bytes, read_as_text_and_print_as_lower_case_hexadecimal) {
        constexpr std::string_view text{"a\0\xFFz", 4};
        const auto bytes = std::as_bytes(std::span{text});

        EXPECT_EQ(core::as_text(bytes), text);
        EXPECT_EQ(core::as_text(bytes).data(), text.data());
        EXPECT_EQ(core::to_hex(bytes), "6100ff7a");
        EXPECT_EQ(core::to_hex(std::array{std::byte{0x0B}, std::byte{0xC0}}), "0bc0");

        EXPECT_TRUE(core::as_text({}).empty());
        EXPECT_TRUE(core::to_hex({}).empty());
    }
} // namespace rei::core::tests
