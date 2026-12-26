#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <span>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/convert.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::tests {
    TEST(ml_convert, widening_is_exact_and_narrowing_it_again_gives_the_same_bits) {
        struct half_format {
            ml::dtype dtype;
            std::uint16_t exponent_mask;
            std::uint16_t mantissa_mask;
        };

        auto patterns = std::vector<std::uint16_t>(65536);

        for (auto i = 0uz; i < patterns.size(); i++) {
            patterns[i] = static_cast<std::uint16_t>(i);
        }

        for (const auto& [dtype, exponent_mask, mantissa_mask] : {
                 half_format{.dtype = ml::dtype::float16, .exponent_mask = 0x7C00, .mantissa_mask = 0x03FF},
                 half_format{.dtype = ml::dtype::bfloat16, .exponent_mask = 0x7F80, .mantissa_mask = 0x007F},
             }) {
            const auto narrow =
                ml::tensor_view::make(dtype, ml::shape{65536}, std::as_bytes(std::span{patterns}));
            ASSERT_TRUE(narrow.has_value()) << narrow.error().detail();

            const auto single = ml::convert(*narrow, ml::dtype::float32);
            const auto wide = ml::convert(*narrow, ml::dtype::float64);
            ASSERT_TRUE(single.has_value() && wide.has_value());
            const auto singles = *single->values<float>();
            const auto doubles = *wide->values<double>();

            for (const auto target : {ml::dtype::float32, ml::dtype::float64}) {
                const auto back =
                    ml::convert(target == ml::dtype::float32 ? single->view() : wide->view(), dtype);
                ASSERT_TRUE(back.has_value()) << back.error().detail();
                const auto again = *back->values<std::uint16_t>();

                for (auto i = 0uz; i < patterns.size(); i++) {
                    const auto pattern = patterns[i];
                    const auto nan =
                        (pattern & exponent_mask) == exponent_mask && (pattern & mantissa_mask) != 0;
                    ASSERT_EQ(std::isnan(singles[i]), nan) << std::format("{} {:#06x}", dtype, pattern);
                    ASSERT_EQ(std::isnan(doubles[i]), nan) << std::format("{} {:#06x}", dtype, pattern);
                    if (nan) {
                        EXPECT_TRUE((again[i] & exponent_mask) == exponent_mask &&
                                    (again[i] & mantissa_mask) != 0)
                            << std::format("{} {:#06x} back from {}", dtype, pattern, target);
                        continue;
                    }

                    EXPECT_EQ(static_cast<double>(singles[i]), doubles[i])
                        << std::format("{} {:#06x}", dtype, pattern);
                    EXPECT_EQ(std::signbit(singles[i]), (pattern & 0x8000) != 0)
                        << std::format("{:#06x}", pattern);
                    EXPECT_EQ(again[i], pattern)
                        << std::format("{} {:#06x} back from {}", dtype, pattern, target);
                }
            }

            for (auto pattern = 1uz; pattern <= exponent_mask; pattern++) {
                ASSERT_LT(singles[pattern - 1], singles[pattern])
                    << std::format("{} {:#06x}", dtype, pattern);
            }
        }

        const auto brain_floats =
            ml::tensor_view::make(ml::dtype::bfloat16, ml::shape{65536}, std::as_bytes(std::span{patterns}));
        ASSERT_TRUE(brain_floats.has_value()) << brain_floats.error().detail();
        const auto shifted = ml::convert(*brain_floats, ml::dtype::float32);
        ASSERT_TRUE(shifted.has_value());
        const auto shifted_bits = *shifted->values<std::uint32_t>();
        for (auto i = 0uz; i < patterns.size(); i++) {
            const auto nan = (patterns[i] & 0x7F80) == 0x7F80 && (patterns[i] & 0x007F) != 0;
            if (!nan) {
                ASSERT_EQ(shifted_bits[i], std::uint32_t{patterns[i]} << 16)
                    << std::format("{:#06x}", patterns[i]);
            }
        }

        const auto half =
            ml::tensor_view::make(ml::dtype::float16, ml::shape{65536}, std::as_bytes(std::span{patterns}));
        ASSERT_TRUE(half.has_value()) << half.error().detail();
        const auto halves = ml::convert(*half, ml::dtype::float32);
        ASSERT_TRUE(halves.has_value());
        const auto values = *halves->values<float>();
        EXPECT_EQ(values[0x0001], 0x1p-24F);
        EXPECT_EQ(values[0x03FF], 1023 * 0x1p-24F);
        EXPECT_EQ(values[0x0400], 0x1p-14F);
        EXPECT_EQ(values[0x3C00], 1.0F);
        EXPECT_EQ(values[0x7BFF], 65504.0F);
        EXPECT_EQ(values[0x7C00], std::numeric_limits<float>::infinity());
        EXPECT_EQ(values[0xFC00], -std::numeric_limits<float>::infinity());
        EXPECT_TRUE(values[0x8000] == 0.0F && std::signbit(values[0x8000]));

        auto unaligned = std::vector<std::byte>((patterns.size() * 2) + 1);
        std::ranges::copy(std::as_bytes(std::span{patterns}), unaligned.begin() + 1);
        const auto odd =
            ml::tensor_view::make(ml::dtype::float16, ml::shape{65536}, std::span{unaligned}.subspan(1));
        ASSERT_TRUE(odd.has_value()) << odd.error().detail();
        const auto from_odd = ml::convert(*odd, ml::dtype::float32);
        ASSERT_TRUE(from_odd.has_value()) << from_odd.error().detail();
        EXPECT_TRUE(std::ranges::equal(from_odd->bytes(), halves->bytes()));
    }

    TEST(ml_convert, narrowing_rounds_to_nearest_even_and_keeps_infinities_and_nans) {
        struct rounded {
            ml::dtype source;
            double value;
            ml::dtype target;
            std::uint64_t bits;
        };

        constexpr auto float32 = ml::dtype::float32;
        constexpr auto float64 = ml::dtype::float64;
        constexpr auto float16 = ml::dtype::float16;
        constexpr auto bfloat16 = ml::dtype::bfloat16;
        const auto cases = std::array{
            rounded{.source = float32, .value = 1 + 0x1p-11, .target = float16, .bits = 0x3C00},
            rounded{.source = float32, .value = 1 + (3 * 0x1p-11), .target = float16, .bits = 0x3C02},
            rounded{.source = float32, .value = 1 + 0x1p-11 + 0x1p-23, .target = float16, .bits = 0x3C01},
            rounded{.source = float32, .value = 65519, .target = float16, .bits = 0x7BFF},
            rounded{.source = float32, .value = 65520, .target = float16, .bits = 0x7C00},
            rounded{.source = float32, .value = -65520, .target = float16, .bits = 0xFC00},
            rounded{.source = float32, .value = 0x1p20, .target = float16, .bits = 0x7C00},
            rounded{.source = float32, .value = 0x1p-25, .target = float16, .bits = 0x0000},
            rounded{.source = float32, .value = 3 * 0x1p-25, .target = float16, .bits = 0x0002},
            rounded{.source = float32, .value = -0x1p-25, .target = float16, .bits = 0x8000},
            rounded{.source = float32, .value = 1023.5 * 0x1p-24, .target = float16, .bits = 0x0400},
            rounded{.source = float32, .value = 1 + 0x1p-8, .target = bfloat16, .bits = 0x3F80},
            rounded{.source = float32, .value = 1 + (3 * 0x1p-8), .target = bfloat16, .bits = 0x3F82},
            rounded{.source = float32, .value = 0x1.ffp127, .target = bfloat16, .bits = 0x7F80},
            rounded{.source = float32, .value = 3 * 0x1p-134, .target = bfloat16, .bits = 0x0002},
            rounded{.source = float64, .value = 1 + 0x1p-11 + 0x1p-40, .target = float16, .bits = 0x3C01},
            rounded{.source = float64, .value = 1 + 0x1p-11, .target = float16, .bits = 0x3C00},
            rounded{.source = float64, .value = 0x1p-25, .target = float16, .bits = 0x0000},
            rounded{.source = float64, .value = 3 * 0x1p-25, .target = float16, .bits = 0x0002},
            rounded{.source = float64, .value = 65520, .target = float16, .bits = 0x7C00},
            rounded{.source = float64, .value = 1e300, .target = float16, .bits = 0x7C00},
            rounded{.source = float64, .value = 1 + 0x1p-24, .target = float32, .bits = 0x3F800000},
            rounded{.source = float64, .value = 1 + (3 * 0x1p-24), .target = float32, .bits = 0x3F800002},
            rounded{.source = float64, .value = 0x1.ffffffp127, .target = float32, .bits = 0x7F800000},
            rounded{.source = float64, .value = -1e300, .target = float32, .bits = 0xFF800000},
            rounded{.source = float64, .value = 0x1p-150, .target = float32, .bits = 0x00000000},
            rounded{.source = float64, .value = 3 * 0x1p-150, .target = float32, .bits = 0x00000002},
            rounded{.source = float64, .value = -0x1p-150, .target = float32, .bits = 0x80000000},
            rounded{.source = float64, .value = 0x1p-1074, .target = float32, .bits = 0x00000000},
            rounded{.source = float64, .value = 1 + 0x1p-8, .target = bfloat16, .bits = 0x3F80},
            rounded{.source = float64, .value = 1 + (3 * 0x1p-8), .target = bfloat16, .bits = 0x3F82},
            rounded{.source = float64, .value = 0x1.ffp127, .target = bfloat16, .bits = 0x7F80},
            rounded{.source = float64, .value = 1e300, .target = bfloat16, .bits = 0x7F80},
            rounded{.source = float64, .value = 0x1p-134, .target = bfloat16, .bits = 0x0000},
        };

        for (const auto& [source, value, target, bits] : cases) {
            const auto single = std::array{static_cast<float>(value)};
            const auto wide = std::array{value};
            auto bytes = std::as_bytes(std::span<const double>{wide});
            if (source == ml::dtype::float32) {
                bytes = std::as_bytes(std::span<const float>{single});
            }
            const auto view = ml::tensor_view::make(source, ml::shape{1}, bytes);
            ASSERT_TRUE(view.has_value()) << view.error().detail();

            const auto converted = ml::convert(*view, target);
            ASSERT_TRUE(converted.has_value()) << converted.error().detail();
            auto got = std::uint64_t{};
            std::memcpy(&got, converted->bytes().data(), converted->bytes().size());
            EXPECT_EQ(got, bits) << std::format("{:a} from {} to {}", value, source, target);
        }

        const auto single_specials = std::array{
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(),
            std::bit_cast<float>(std::uint32_t{0x7F800001}),
        };
        const auto double_specials = std::array{
            std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::quiet_NaN(),
            std::bit_cast<double>(std::uint64_t{0x7FF0000000000001}),
        };
        struct narrowing {
            ml::dtype source;
            ml::dtype target;
        };
        for (const auto& [source, target] : {
                 narrowing{.source = float32, .target = float16},
                 narrowing{.source = float32, .target = bfloat16},
                 narrowing{.source = float64, .target = float32},
                 narrowing{.source = float64, .target = float16},
                 narrowing{.source = float64, .target = bfloat16},
             }) {
            auto bytes = std::as_bytes(std::span<const double>{double_specials});
            if (source == ml::dtype::float32) {
                bytes = std::as_bytes(std::span<const float>{single_specials});
            }
            const auto view = ml::tensor_view::make(source, ml::shape{4}, bytes);
            ASSERT_TRUE(view.has_value()) << view.error().detail();
            const auto narrowed = ml::convert(*view, target);
            ASSERT_TRUE(narrowed.has_value()) << narrowed.error().detail();
            const auto widened = ml::convert(narrowed->view(), ml::dtype::float64);
            ASSERT_TRUE(widened.has_value()) << widened.error().detail();

            const auto results = *widened->values<double>();
            EXPECT_EQ(results[0], std::numeric_limits<double>::infinity())
                << std::format("{} to {}", source, target);
            EXPECT_EQ(results[1], -std::numeric_limits<double>::infinity())
                << std::format("{} to {}", source, target);
            EXPECT_TRUE(std::isnan(results[2])) << std::format("{} to {}", source, target);
            EXPECT_TRUE(std::isnan(results[3])) << std::format("{} to {}", source, target);
        }
    }

    TEST(ml_convert, decodes_the_four_float8_dtypes_to_float32) {
        struct known {
            ml::dtype dtype;
            std::uint8_t bits;
            float value;
        };

        constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
        constexpr auto infinity = std::numeric_limits<float>::infinity();
        constexpr auto e4m3 = ml::dtype::float8_e4m3;
        constexpr auto e5m2 = ml::dtype::float8_e5m2;
        constexpr auto e4m3fnuz = ml::dtype::float8_e4m3fnuz;
        constexpr auto e5m2fnuz = ml::dtype::float8_e5m2fnuz;
        const auto values = std::array{
            known{.dtype = e4m3, .bits = 0x38, .value = 1},
            known{.dtype = e4m3, .bits = 0x7E, .value = 448},
            known{.dtype = e4m3, .bits = 0x01, .value = 0x1p-9F},
            known{.dtype = e4m3, .bits = 0x7F, .value = nan},
            known{.dtype = e4m3, .bits = 0x08, .value = 0x1p-6F},
            known{.dtype = e4m3, .bits = 0x80, .value = -0.0F},
            known{.dtype = e4m3, .bits = 0xFE, .value = -448},
            known{.dtype = e4m3, .bits = 0xFF, .value = nan},
            known{.dtype = e5m2, .bits = 0x3C, .value = 1},
            known{.dtype = e5m2, .bits = 0x7B, .value = 57344},
            known{.dtype = e5m2, .bits = 0x01, .value = 0x1p-16F},
            known{.dtype = e5m2, .bits = 0x7C, .value = infinity},
            known{.dtype = e5m2, .bits = 0xFC, .value = -infinity},
            known{.dtype = e5m2, .bits = 0x7D, .value = nan},
            known{.dtype = e5m2, .bits = 0x80, .value = -0.0F},
            known{.dtype = e4m3fnuz, .bits = 0x40, .value = 1},
            known{.dtype = e4m3fnuz, .bits = 0x7F, .value = 240},
            known{.dtype = e4m3fnuz, .bits = 0x80, .value = nan},
            known{.dtype = e4m3fnuz, .bits = 0x01, .value = 0x1p-10F},
            known{.dtype = e4m3fnuz, .bits = 0xFF, .value = -240},
            known{.dtype = e4m3fnuz, .bits = 0x00, .value = 0},
            known{.dtype = e5m2fnuz, .bits = 0x40, .value = 1},
            known{.dtype = e5m2fnuz, .bits = 0x7F, .value = 57344},
            known{.dtype = e5m2fnuz, .bits = 0x80, .value = nan},
            known{.dtype = e5m2fnuz, .bits = 0x01, .value = 0x1p-17F},
            known{.dtype = e5m2fnuz, .bits = 0xFF, .value = -57344},
        };

        for (const auto& [dtype, bits, value] : values) {
            const auto byte = std::array{std::byte{bits}};
            const auto view = ml::tensor_view::make(dtype, ml::shape{1}, byte);
            ASSERT_TRUE(view.has_value()) << view.error().detail();
            const auto converted = ml::convert(*view, ml::dtype::float32);
            ASSERT_TRUE(converted.has_value()) << converted.error().detail();

            const auto got = (*converted->values<float>())[0];
            if (std::isnan(value)) {
                EXPECT_TRUE(std::isnan(got)) << std::format("{} {:#04x} gave {}", dtype, bits, got);
            } else {
                EXPECT_EQ(std::bit_cast<std::uint32_t>(got), std::bit_cast<std::uint32_t>(value))
                    << std::format("{} {:#04x} gave {}, not {}", dtype, bits, got, value);
            }
        }
    }

    TEST(ml_convert, refuses_types_outside_the_float_family) {
        constexpr auto family = std::array{
            ml::dtype::float16,
            ml::dtype::bfloat16,
            ml::dtype::float32,
            ml::dtype::float64,
        };
        const auto bytes = std::array<std::byte, 8>{};

        for (const auto source : family) {
            const auto view =
                ml::tensor_view::make(source, ml::shape{1}, std::span{bytes}.first(ml::bits(source) / 8));
            ASSERT_TRUE(view.has_value()) << view.error().detail();
            for (const auto target : family) {
                EXPECT_TRUE(ml::convert(*view, target).has_value())
                    << std::format("{} to {}", source, target);
            }
        }

        struct conversion {
            ml::dtype source;
            ml::dtype target;
        };
        for (const auto& [source, target] : {
                 conversion{.source = ml::dtype::int32, .target = ml::dtype::float32},
                 conversion{.source = ml::dtype::uint8, .target = ml::dtype::float16},
                 conversion{.source = ml::dtype::boolean, .target = ml::dtype::float32},
                 conversion{.source = ml::dtype::complex64, .target = ml::dtype::float32},
                 conversion{.source = ml::dtype::float32, .target = ml::dtype::int32},
                 conversion{.source = ml::dtype::float32, .target = ml::dtype::complex64},
                 conversion{.source = ml::dtype::float32, .target = ml::dtype::float8_e4m3},
                 conversion{.source = ml::dtype::float8_e4m3, .target = ml::dtype::float16},
                 conversion{.source = ml::dtype::float8_e5m2fnuz, .target = ml::dtype::float64},
                 conversion{.source = ml::dtype::float8_e5m2, .target = ml::dtype::float8_e4m3},
                 conversion{.source = ml::dtype::float8_e8m0, .target = ml::dtype::float32},
             }) {
            const auto view =
                ml::tensor_view::make(source, ml::shape{1}, std::span{bytes}.first(ml::bits(source) / 8));
            ASSERT_TRUE(view.has_value()) << view.error().detail();
            const auto converted = ml::convert(*view, target);
            ASSERT_FALSE(converted.has_value()) << std::format("{} to {}", source, target);
            EXPECT_EQ(converted.error().code(), ml::error_code::unsupported_conversion);
        }
    }
} // namespace rei::ml::tests
