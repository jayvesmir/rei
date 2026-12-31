#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::tests {
    TEST(ml_tensor, every_dtype_has_its_width_and_its_name_reads_back) {
        struct named_dtype {
            ml::dtype dtype;
            std::string_view name;
            std::uint32_t bits;
        };

        constexpr auto table = std::array{
            named_dtype{.dtype = ml::dtype::boolean, .name = "boolean", .bits = 8},
            named_dtype{.dtype = ml::dtype::float4, .name = "float4", .bits = 4},
            named_dtype{.dtype = ml::dtype::float6_e2m3, .name = "float6_e2m3", .bits = 6},
            named_dtype{.dtype = ml::dtype::float6_e3m2, .name = "float6_e3m2", .bits = 6},
            named_dtype{.dtype = ml::dtype::uint8, .name = "uint8", .bits = 8},
            named_dtype{.dtype = ml::dtype::int8, .name = "int8", .bits = 8},
            named_dtype{.dtype = ml::dtype::float8_e5m2, .name = "float8_e5m2", .bits = 8},
            named_dtype{.dtype = ml::dtype::float8_e4m3, .name = "float8_e4m3", .bits = 8},
            named_dtype{.dtype = ml::dtype::float8_e8m0, .name = "float8_e8m0", .bits = 8},
            named_dtype{.dtype = ml::dtype::float8_e4m3fnuz, .name = "float8_e4m3fnuz", .bits = 8},
            named_dtype{.dtype = ml::dtype::float8_e5m2fnuz, .name = "float8_e5m2fnuz", .bits = 8},
            named_dtype{.dtype = ml::dtype::int16, .name = "int16", .bits = 16},
            named_dtype{.dtype = ml::dtype::uint16, .name = "uint16", .bits = 16},
            named_dtype{.dtype = ml::dtype::float16, .name = "float16", .bits = 16},
            named_dtype{.dtype = ml::dtype::bfloat16, .name = "bfloat16", .bits = 16},
            named_dtype{.dtype = ml::dtype::int32, .name = "int32", .bits = 32},
            named_dtype{.dtype = ml::dtype::uint32, .name = "uint32", .bits = 32},
            named_dtype{.dtype = ml::dtype::float32, .name = "float32", .bits = 32},
            named_dtype{.dtype = ml::dtype::complex64, .name = "complex64", .bits = 64},
            named_dtype{.dtype = ml::dtype::float64, .name = "float64", .bits = 64},
            named_dtype{.dtype = ml::dtype::int64, .name = "int64", .bits = 64},
            named_dtype{.dtype = ml::dtype::uint64, .name = "uint64", .bits = 64},
        };

        for (auto i = 0uz; i < table.size(); i++) {
            const auto& [dtype, name, bits] = table[i];
            EXPECT_EQ(std::to_underlying(dtype), i) << name;
            EXPECT_EQ(ml::to_string(dtype), name);
            EXPECT_EQ(ml::bits(dtype), bits) << name;
            EXPECT_EQ(ml::to_dtype(name), dtype) << name;
        }

        EXPECT_EQ(ml::to_dtype("F16"), std::nullopt);
        EXPECT_EQ(ml::to_dtype("float"), std::nullopt);
        EXPECT_EQ(ml::to_dtype(""), std::nullopt);
    }

    TEST(ml_tensor, a_shape_counts_its_elements_and_refuses_an_overflowing_product) {
        constexpr auto most = std::numeric_limits<std::uint64_t>::max();
        constexpr auto half_width = std::uint64_t{1} << 32;

        EXPECT_EQ(ml::shape{}.elements(), 1U);
        EXPECT_TRUE(ml::shape{}.extents().empty());
        EXPECT_EQ((ml::shape{2, 3, 4}.elements()), 24U);
        EXPECT_EQ(ml::shape{std::vector<std::uint64_t>(40, 2)}.elements(), std::uint64_t{1} << 40);
        EXPECT_EQ(ml::shape{std::vector<std::uint64_t>(40, 2)}.extents().size(), 40U);
        EXPECT_EQ(ml::shape{most}.elements(), most);
        EXPECT_EQ((ml::shape{half_width, half_width - 1}.elements()), most - (half_width - 1));
        EXPECT_EQ((ml::shape{half_width, half_width}.elements()), std::nullopt);

        EXPECT_EQ((ml::shape{0, 5}.elements()), 0U);
        EXPECT_EQ((ml::shape{0, most, 2}.elements()), std::nullopt);
        EXPECT_EQ((ml::shape{half_width, 0, half_width}.elements()), std::nullopt);
    }

    TEST(ml_tensor, strides_and_offsets_are_row_major) {
        const auto cube = ml::shape{2, 3, 4};
        EXPECT_EQ(cube.strides(), (std::vector<std::uint64_t>{12, 4, 1}));
        EXPECT_EQ(cube.offset(std::array<std::uint64_t, 3>{0, 0, 0}), 0U);
        EXPECT_EQ(cube.offset(std::array<std::uint64_t, 3>{0, 0, 1}), 1U);
        EXPECT_EQ(cube.offset(std::array<std::uint64_t, 3>{1, 0, 0}), 12U);
        EXPECT_EQ(cube.offset(std::array<std::uint64_t, 3>{1, 2, 3}), 23U);
        EXPECT_EQ(cube.offset(std::array<std::uint64_t, 3>{2, 0, 0}), std::nullopt);
        EXPECT_EQ(cube.offset(std::array<std::uint64_t, 3>{0, 0, 4}), std::nullopt);
        EXPECT_EQ(cube.offset(std::array<std::uint64_t, 2>{1, 2}), std::nullopt);

        EXPECT_EQ(ml::shape{}.strides(), std::vector<std::uint64_t>{});
        EXPECT_EQ(ml::shape{}.offset({}), 0U);

        const auto empty = ml::shape{5, 0, 3};
        EXPECT_EQ(empty.strides(), (std::vector<std::uint64_t>{0, 3, 1}));
        EXPECT_EQ(empty.offset(std::array<std::uint64_t, 3>{0, 0, 0}), std::nullopt);

        const auto overflowing = ml::shape{std::uint64_t{1} << 40, std::uint64_t{1} << 40};
        EXPECT_EQ(overflowing.strides(), std::nullopt);
        EXPECT_EQ(overflowing.offset(std::array<std::uint64_t, 2>{1, 1}), std::nullopt);
    }

    TEST(ml_tensor, a_view_must_hold_exactly_its_shape) {
        struct sized {
            ml::dtype dtype;
            ml::shape shape;
            std::size_t size;
        };

        const auto bytes = std::vector<std::byte>(40);
        const auto held = std::array{
            sized{.dtype = ml::dtype::float32, .shape = ml::shape{2, 4}, .size = 32},
            sized{.dtype = ml::dtype::float32, .shape = ml::shape{}, .size = 4},
            sized{.dtype = ml::dtype::float32, .shape = ml::shape{0, 5}, .size = 0},
            sized{.dtype = ml::dtype::float4, .shape = ml::shape{3, 2}, .size = 3},
            sized{.dtype = ml::dtype::float6_e2m3, .shape = ml::shape{4}, .size = 3},
            sized{.dtype = ml::dtype::boolean, .shape = ml::shape{3}, .size = 3},
        };
        for (const auto& [dtype, shape, size] : held) {
            const auto view = ml::tensor_view::make(dtype, shape, std::span{bytes}.first(size));
            ASSERT_TRUE(view.has_value()) << std::format("{} {}: {}", dtype, shape, view.error().detail());
            EXPECT_EQ(view->bytes().size(), size);
            EXPECT_EQ(view->bytes().data(), bytes.data());
            EXPECT_EQ(view->elements(), *shape.elements());
            EXPECT_TRUE(ml::tensor::make(dtype, shape, std::vector<std::byte>(size)).has_value());
        }

        const auto refused = std::array{
            sized{.dtype = ml::dtype::float32, .shape = ml::shape{2, 4}, .size = 31},
            sized{.dtype = ml::dtype::float32, .shape = ml::shape{2, 4}, .size = 33},
            sized{.dtype = ml::dtype::float4, .shape = ml::shape{3}, .size = 1},
            sized{.dtype = ml::dtype::float4, .shape = ml::shape{3}, .size = 2},
            sized{.dtype = ml::dtype::float6_e3m2, .shape = ml::shape{3}, .size = 2},
            sized{
                .dtype = ml::dtype::uint8,
                .shape = ml::shape{std::uint64_t{1} << 40, std::uint64_t{1} << 40},
                .size = 0,
            },
            sized{.dtype = ml::dtype::float64, .shape = ml::shape{std::uint64_t{1} << 61}, .size = 0},
        };
        for (const auto& [dtype, shape, size] : refused) {
            const auto view = ml::tensor_view::make(dtype, shape, std::span{bytes}.first(size));
            ASSERT_FALSE(view.has_value()) << std::format("{} {} in {} bytes", dtype, shape, size);
            EXPECT_EQ(view.error().code(), ml::error_code::shape_mismatch);

            const auto owned = ml::tensor::make(dtype, shape, std::vector<std::byte>(size));
            ASSERT_FALSE(owned.has_value()) << std::format("{} {} in {} bytes", dtype, shape, size);
            EXPECT_EQ(owned.error().code(), ml::error_code::shape_mismatch);
        }

        const auto zeroed = ml::tensor::make(ml::dtype::float64, ml::shape{3});
        ASSERT_TRUE(zeroed.has_value()) << zeroed.error().detail();
        EXPECT_EQ(zeroed->bytes().size(), 24U);
        EXPECT_TRUE(std::ranges::all_of(zeroed->bytes(),
                                        [](std::byte value) -> bool { return value == std::byte{}; }));
        EXPECT_FALSE(ml::tensor::make(ml::dtype::float4, ml::shape{3}).has_value());

#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
        const auto endless = ml::tensor::make(ml::dtype::float32, ml::shape{std::uint64_t{1} << 58});
        ASSERT_FALSE(endless.has_value());
        EXPECT_EQ(endless.error().code(), ml::error_code::too_large);
        EXPECT_EQ(endless.error().detail(),
                  "float32 [288230376151711744] takes 1152921504606846976 bytes, more than the system gives");
#endif
    }

    TEST(ml_tensor, typed_access_needs_a_type_that_holds_and_aligned_bytes) {
        static_assert(ml::holds<std::uint16_t>(ml::dtype::bfloat16));
        static_assert(ml::holds<std::uint8_t>(ml::dtype::boolean));
        static_assert(!ml::holds<float>(ml::dtype::float16));
        static_assert(!ml::holds<std::uint8_t>(ml::dtype::float4));

        const auto floats = std::array{1.5F, -2.0F, 0.25F};
        const auto aligned =
            ml::tensor_view::make(ml::dtype::float32, ml::shape{3}, std::as_bytes(std::span{floats}));
        ASSERT_TRUE(aligned.has_value()) << aligned.error().detail();
        const auto read = aligned->values<float>();
        ASSERT_TRUE(read.has_value());
        EXPECT_TRUE(std::ranges::equal(*read, floats));
        EXPECT_EQ(read->data(), floats.data());
        EXPECT_TRUE(aligned->values<std::uint32_t>().has_value());
        EXPECT_EQ(aligned->values<double>(), std::nullopt);
        EXPECT_EQ(aligned->values<std::int32_t>(), std::nullopt);

        auto shifted = std::vector<std::byte>(sizeof(floats) + 1);
        std::ranges::copy(std::as_bytes(std::span{floats}), shifted.begin() + 1);
        const auto odd =
            ml::tensor_view::make(ml::dtype::float32, ml::shape{3}, std::span{shifted}.subspan(1));
        ASSERT_TRUE(odd.has_value()) << odd.error().detail();
        EXPECT_EQ(odd->values<float>(), std::nullopt);
        const auto copy = ml::tensor{*odd};
        const auto copied = copy.values<float>();
        ASSERT_TRUE(copied.has_value());
        EXPECT_TRUE(std::ranges::equal(*copied, floats));

        const auto halves = std::array<std::uint16_t, 2>{0x3C00, 0xC000};
        const auto half =
            ml::tensor_view::make(ml::dtype::float16, ml::shape{2}, std::as_bytes(std::span{halves}));
        ASSERT_TRUE(half.has_value()) << half.error().detail();
        const auto half_bits = half->values<std::uint16_t>();
        ASSERT_TRUE(half_bits.has_value());
        EXPECT_TRUE(std::ranges::equal(*half_bits, halves));
        EXPECT_EQ(half->values<std::int16_t>(), std::nullopt);

        const auto packed = std::array{std::byte{0x21}, std::byte{0x43}};
        const auto nibbles = ml::tensor_view::make(ml::dtype::float4, ml::shape{4}, packed);
        ASSERT_TRUE(nibbles.has_value()) << nibbles.error().detail();
        EXPECT_EQ(nibbles->values<std::uint8_t>(), std::nullopt);

        auto ints = ml::tensor::make(ml::dtype::int32, ml::shape{2});
        ASSERT_TRUE(ints.has_value()) << ints.error().detail();
        const auto writable = ints->values<std::int32_t>();
        ASSERT_TRUE(writable.has_value());
        (*writable)[1] = -7;
        const auto written = ints->view().values<std::int32_t>();
        ASSERT_TRUE(written.has_value());
        EXPECT_EQ((*written)[1], -7);
        EXPECT_EQ(ints->values<float>(), std::nullopt);
    }

    TEST(ml_tensor, an_owned_tensor_copies_a_view_and_survives_a_move) {
        auto source = std::array<std::uint16_t, 4>{1, 2, 3, 4};
        const auto view =
            ml::tensor_view::make(ml::dtype::uint16, ml::shape{2, 2}, std::as_bytes(std::span{source}));
        ASSERT_TRUE(view.has_value()) << view.error().detail();

        auto owned = ml::tensor{*view};
        source[0] = 99;
        EXPECT_EQ((*view->values<std::uint16_t>())[0], 99);
        EXPECT_EQ(owned.dtype(), ml::dtype::uint16);
        EXPECT_EQ(owned.shape(), (ml::shape{2, 2}));
        EXPECT_EQ(owned.elements(), 4U);
        EXPECT_NE(owned.bytes().data(), view->bytes().data());
        EXPECT_TRUE(
            std::ranges::equal(*owned.values<std::uint16_t>(), std::array<std::uint16_t, 4>{1, 2, 3, 4}));

        const auto before = owned.bytes();
        const auto moved = std::move(owned);
        EXPECT_EQ(moved.bytes().data(), before.data());
        EXPECT_TRUE(
            std::ranges::equal(*moved.values<std::uint16_t>(), std::array<std::uint16_t, 4>{1, 2, 3, 4}));

        const auto viewed = moved.view();
        EXPECT_EQ(viewed.dtype(), ml::dtype::uint16);
        EXPECT_EQ(viewed.shape(), (ml::shape{2, 2}));
        EXPECT_EQ(viewed.bytes().data(), moved.bytes().data());
        EXPECT_EQ(viewed.bytes().size(), 8U);
    }

    TEST(ml_tensor, formats_dtypes_shapes_and_tensors) {
        static_assert(std::formattable<ml::dtype, char> && std::formattable<ml::shape, char> &&
                      std::formattable<ml::tensor_view, char> && std::formattable<ml::tensor, char>);

        EXPECT_EQ(std::format("{}", ml::dtype::float16), "float16");
        EXPECT_EQ(std::format("{:>6}", ml::dtype::int8), "  int8");
        EXPECT_EQ(std::format("{}", ml::shape{2, 3}), "[2, 3]");
        EXPECT_EQ(std::format("{}", ml::shape{}), "[]");

        const auto bytes = std::array<std::byte, 12>{};
        const auto view = ml::tensor_view::make(ml::dtype::float16, ml::shape{2, 3}, bytes);
        ASSERT_TRUE(view.has_value()) << view.error().detail();
        EXPECT_EQ(std::format("{}", *view), "float16 [2, 3]");
        EXPECT_EQ(std::format("{}", ml::tensor{*view}), "float16 [2, 3]");
    }
} // namespace rei::ml::tests
