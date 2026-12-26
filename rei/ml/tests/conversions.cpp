#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/support.hpp"
#include "rei/ml/vk/support.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    using words = std::vector<std::uint64_t>;

    constexpr auto signed_integers = std::array{
        ml::dtype::int8,
        ml::dtype::int16,
        ml::dtype::int32,
        ml::dtype::int64,
    };
    constexpr auto unsigned_integers = std::array{
        ml::dtype::uint8,
        ml::dtype::uint16,
        ml::dtype::uint32,
        ml::dtype::uint64,
    };
    constexpr auto floats = std::array{
        ml::dtype::float16,
        ml::dtype::bfloat16,
        ml::dtype::float32,
        ml::dtype::float64,
    };
    constexpr auto only_sources = std::array{
        ml::dtype::boolean,         ml::dtype::float8_e5m2,     ml::dtype::float8_e4m3,
        ml::dtype::float8_e4m3fnuz, ml::dtype::float8_e5m2fnuz,
    };

    auto is_integer(ml::dtype dtype) -> bool {
        return dtype == ml::dtype::boolean || std::ranges::contains(signed_integers, dtype) ||
               std::ranges::contains(unsigned_integers, dtype);
    }

    auto tensor_of(ml::dtype dtype, ml::shape shape, const words& values) -> ml::tensor {
        auto tensor = *ml::tensor::make(dtype, std::move(shape));
        const auto width = ml::bits(dtype) / 8;
        for (auto i = 0uz; i < values.size(); i++) {
            std::memcpy(&tensor.bytes()[i * width], &values[i], width);
        }

        return tensor;
    }

    auto words_of(const ml::tensor& tensor) -> words {
        const auto width = ml::bits(tensor.dtype()) / 8;
        auto values = words(tensor.elements());
        for (auto i = 0uz; i < values.size(); i++) {
            std::memcpy(&values[i], &tensor.bytes()[i * width], width);
        }

        return values;
    }

    auto rounded_to_odd(std::uint64_t value) -> double {
        const auto dropped = std::max(0, std::bit_width(value) - std::numeric_limits<double>::digits);
        const auto kept = value >> dropped;
        const auto inexact = (kept << dropped) != value;

        return std::ldexp(static_cast<double>(inexact ? kept | 1U : kept), dropped);
    }

    auto integers_on_the_host(const ml::tensor& source, ml::dtype target) -> ml::tensor {
        const auto has_sign = std::ranges::contains(signed_integers, source.dtype());
        const auto unused = 64 - ml::bits(source.dtype());

        auto values = words_of(source);
        for (auto& value : values) {
            if (has_sign) {
                value = std::bit_cast<std::uint64_t>(std::bit_cast<std::int64_t>(value << unused) >> unused);
            } else if (source.dtype() == ml::dtype::boolean) {
                value = std::min(value, std::uint64_t{1});
            }
        }
        if (is_integer(target)) {
            return tensor_of(target, source.shape(), values);
        }

        for (auto& value : values) {
            const auto negative = has_sign && std::bit_cast<std::int64_t>(value) < 0;
            const auto magnitude = negative ? 0 - value : value;
            const auto number =
                target == ml::dtype::float64 ? static_cast<double>(magnitude) : rounded_to_odd(magnitude);
            value = std::bit_cast<std::uint64_t>(negative ? -number : number);
        }

        return *ml::convert(tensor_of(ml::dtype::float64, source.shape(), values).view(), target);
    }

    auto floats_on_the_host(const ml::tensor& source, ml::dtype target) -> ml::tensor {
        const auto is_small = ml::bits(source.dtype()) == 8;
        const auto wide = is_small ? *ml::convert(source.view(), ml::dtype::float32) : source;
        const auto exact = *ml::convert(wide.view(), ml::dtype::float64);
        if (!is_integer(target)) {
            return *ml::convert(exact.view(), target);
        }

        const auto has_sign = std::ranges::contains(signed_integers, target);
        const auto digits = static_cast<std::int32_t>(ml::bits(target)) - (has_sign ? 1 : 0);
        const auto largest = ~std::uint64_t{} >> (64 - digits);
        const auto end = std::ldexp(1.0, digits);

        auto values = words_of(exact);
        for (auto& value : values) {
            const auto number = std::bit_cast<double>(value);
            if (std::isnan(number) || (number < 0.0 && !has_sign)) {
                value = 0;
            } else if (number >= end) {
                value = largest;
            } else if (number <= -end) {
                value = ~largest;
            } else if (number < 0.0) {
                value = std::bit_cast<std::uint64_t>(static_cast<std::int64_t>(number));
            } else {
                value = static_cast<std::uint64_t>(number);
            }
        }

        return tensor_of(target, source.shape(), values);
    }

    auto drawn_bits(std::mt19937_64& random, std::uint64_t width) -> std::uint64_t {
        const auto length = random() % width;
        const auto half = (std::uint64_t{1} << length) >> 1U;
        const auto low = std::array{std::uint64_t{0}, half - 1, half, half + 1}[random() % 4];
        const auto high = random() >> (64 - width) >> length;

        return (high << length) + low;
    }

    auto drawn_integers(std::mt19937_64& random, ml::dtype dtype) -> ml::tensor {
        auto values = words(4096);
        for (auto i = 0uz; i < values.size(); i++) {
            const auto value = drawn_bits(random, 1 + (random() % ml::bits(dtype)));
            values[i] = i % 2 == 0 ? value : 0 - value;
        }

        return tensor_of(dtype, {32, 128}, values);
    }

    auto drawn_floats(std::mt19937_64& random, ml::dtype dtype) -> ml::tensor {
        auto values = words(4096);
        for (auto i = 0uz; i < values.size(); i++) {
            auto mantissa = drawn_bits(random, 52) & ((std::uint64_t{1} << 52U) - 1);
            auto exponent = i % 2 == 0 ? 995 + (random() % 64) : 863 + (random() % 320);
            if (i % 16 < 4) {
                exponent = i % 16 < 2 ? 0 : 2047;
                mantissa = i % 2 == 0 ? 0 : mantissa;
            }

            values[i] = (random() << 63U) | (exponent << 52U) | mantissa;
        }

        return *ml::convert(tensor_of(ml::dtype::float64, {32, 128}, values).view(), dtype);
    }

    auto drawn(std::mt19937_64& random, ml::dtype dtype) -> ml::tensor {
        if (ml::bits(dtype) == 8) {
            return tensor_of(dtype, {8, 32},
                             std::views::iota(std::uint64_t{0}, std::uint64_t{256}) |
                                 std::ranges::to<std::vector>());
        }

        return is_integer(dtype) ? drawn_integers(random, dtype) : drawn_floats(random, dtype);
    }

    class wrapping : public ml::tests::engines {
      protected:
        [[nodiscard]] auto wrapped_from_the_second_element(const ml::tensor& values,
                                                           std::size_t behind = 0) const -> ml::array {
            const auto width = ml::bits(values.dtype()) / 8;
            auto bytes = std::vector(width, std::byte{0xA5});
            bytes.append_range(values.bytes());
            bytes.resize(bytes.size() + (behind * width), std::byte{0xA5});

            auto buffer = gpu::vk::buffer::make(device(), {
                                                              .size = bytes.size(),
                                                              .usage = gpu::vk::buffer_usage::storage_buffer,
                                                              .host = gpu::vk::host_access::write,
                                                          });
            EXPECT_TRUE(buffer) << buffer.error();
            EXPECT_TRUE(buffer->write(bytes));

            return engine().wrap(std::make_shared<const gpu::vk::buffer>(std::move(*buffer)), values.dtype(),
                                 values.shape(), width);
        }
    };

    class ml_conversions : public wrapping {
      protected:
        auto expect_the_hosts_bits(const ml::array& array, const ml::tensor& values,
                                   std::span<const ml::dtype> targets) const -> void {
            const auto converted = targets | std::views::transform([&](ml::dtype target) -> ml::array {
                                       return ml::convert(array, target);
                                   }) |
                                   std::ranges::to<std::vector>();
            const auto done = engine().evaluate(converted);
            ASSERT_TRUE(done) << done.error();

            for (const auto& each : converted) {
                SCOPED_TRACE(std::format("{} to {}", array.dtype(), each.dtype()));
                EXPECT_EQ(engine().path(each), ml::path::generic);

                const auto read = engine().read(each);
                ASSERT_TRUE(read) << read.error();

                const auto got = words_of(*read);
                const auto expected =
                    words_of(is_integer(values.dtype()) ? integers_on_the_host(values, each.dtype())
                                                        : floats_on_the_host(values, each.dtype()));
                const auto differs = std::ranges::mismatch(got, expected).in1;
                EXPECT_TRUE(differs == got.end())
                    << std::format("element {} is {:#x}", differs - got.begin(), *differs);
            }
        }
    };

    TEST_F(ml_conversions, every_pair_of_dtypes_gives_the_hosts_bits) {
        make_engine();
        if (!ready()) {
            return;
        }

        auto targets = std::ranges::to<std::vector>(signed_integers);
        targets.append_range(unsigned_integers);
        targets.append_range(floats);
        auto sources = targets;
        sources.append_range(only_sources);

        auto random = std::mt19937_64{12};
        for (const auto from : sources) {
            const auto values = drawn(random, from);
            auto others = targets;
            std::erase(others, from);
            expect_the_hosts_bits(ml::array{values}, values, others);

            const auto rows = values.shape().extents()[0];
            const auto columns = values.shape().extents()[1];
            const auto in_order = words_of(values);
            auto turned = words(in_order.size());
            for (auto i = 0uz; i < turned.size(); i++) {
                turned[i] = in_order[(i % rows * columns) + (i / rows)];
            }
            for (const auto behind : {0uz, 3uz}) {
                SCOPED_TRACE(std::format("wrapped, {} elements before the buffer's end", behind));
                const auto wrapped = wrapped_from_the_second_element(values, behind);
                expect_the_hosts_bits(ml::transpose(wrapped, {1, 0}),
                                      tensor_of(from, {columns, rows}, turned), std::span{others}.last(1));
            }
        }

        make_engine({gpu::vk::feature::shader_int8});
        const auto bytes = drawn(random, ml::dtype::int8);
        expect_the_hosts_bits(ml::array{bytes}, bytes, std::array{ml::dtype::float32});
        const auto to_bytes = ml::convert(ml::array{bytes}, ml::dtype::uint8);
        EXPECT_EQ(engine().path(to_bytes), std::nullopt);
        const auto refused = engine().evaluate({to_bytes});
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().code(), ml::error_code::no_kernel);
    }

    TEST_F(ml_conversions, numbers_outside_an_integer_are_clamped_and_nan_is_zero) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto check = [&]<typename IntegerType>(ml::dtype target, IntegerType minus_one) -> void {
            using limits = std::numeric_limits<IntegerType>;
            constexpr auto infinity = std::numeric_limits<double>::infinity();
            const auto end = std::ldexp(1.0, limits::digits);

            const auto numbers = std::vector{
                std::numeric_limits<double>::quiet_NaN(),
                infinity,
                end,
                101.5,
                0.75,
                -0.75,
                -1.75,
                -end,
                -1.5 * end,
                -infinity,
            };
            const auto expected = std::vector<IntegerType>{
                0, limits::max(), limits::max(), 101,           0,
                0, minus_one,     limits::min(), limits::min(), limits::min(),
            };

            const auto view = ml::tensor_view::make(ml::dtype::float64, {numbers.size()},
                                                    std::as_bytes(std::span{numbers}));
            for (const auto from : floats) {
                SCOPED_TRACE(std::format("{} to {}", from, target));
                const auto array = ml::array{*ml::convert(*view, from)};
                EXPECT_EQ(values_of<IntegerType>(ml::convert(array, target)), expected);
            }
        };

        check(ml::dtype::int8, std::int8_t{-1});
        check(ml::dtype::uint8, std::uint8_t{0});
        check(ml::dtype::int16, std::int16_t{-1});
        check(ml::dtype::uint16, std::uint16_t{0});
        check(ml::dtype::int32, std::int32_t{-1});
        check(ml::dtype::uint32, std::uint32_t{0});
        check(ml::dtype::int64, std::int64_t{-1});
        check(ml::dtype::uint64, std::uint64_t{0});
    }

    template <typename HostType> struct comparison {
        std::string_view name;
        std::function<auto(const ml::operand&, const ml::operand&)->ml::array> on_arrays;
        std::function<auto(HostType, HostType)->bool> on_values;
    };

    template <typename HostType> auto comparisons() -> std::vector<comparison<HostType>> {
        using operand = const ml::operand&;

        return {
            {
                .name = "equal",
                .on_arrays = [](operand left, operand right) -> ml::array { return ml::equal(left, right); },
                .on_values = std::equal_to{},
            },
            {
                .name = "not_equal",
                .on_arrays = [](operand left, operand right) -> ml::array {
                    return ml::not_equal(left, right);
                },
                .on_values = std::not_equal_to{},
            },
            {
                .name = "less",
                .on_arrays = [](operand left, operand right) -> ml::array { return left < right; },
                .on_values = std::less{},
            },
            {
                .name = "less_equal",
                .on_arrays = [](operand left, operand right) -> ml::array { return left <= right; },
                .on_values = std::less_equal{},
            },
            {
                .name = "greater",
                .on_arrays = [](operand left, operand right) -> ml::array { return left > right; },
                .on_values = std::greater{},
            },
            {
                .name = "greater_equal",
                .on_arrays = [](operand left, operand right) -> ml::array { return left >= right; },
                .on_values = std::greater_equal{},
            },
        };
    }

    class ml_selection : public wrapping {
      protected:
        template <typename HostType>
        auto check_comparisons(ml::dtype dtype, ml::path otherwise = ml::path::generic) const -> void {
            const auto levels = ml::vk::support(device(), dtype);
            const auto computes = levels.storage && levels.arithmetic;
            if (!computes && otherwise == ml::path::generic && dtype != ml::dtype::float16 &&
                dtype != ml::dtype::bfloat16) {
                return;
            }

            const auto numbers = [&](const ml::shape& shape,
                                     const std::vector<HostType>& values) -> ml::array {
                auto tensor = *ml::tensor::make(dtype, shape);
                if constexpr (std::same_as<HostType, double>) {
                    const auto view =
                        ml::tensor_view::make(ml::dtype::float64, shape, std::as_bytes(std::span{values}));
                    tensor = *ml::convert(*view, dtype);
                } else {
                    std::ranges::copy(values, tensor.template values<HostType>()->begin());
                }

                return wrapped_from_the_second_element(tensor);
            };

            const auto lowest = std::numeric_limits<HostType>::lowest();
            const auto highest = std::numeric_limits<HostType>::max();
            auto high = std::vector<HostType>(24);
            auto low = std::vector<HostType>(12);
            for (auto i = 0uz; i < high.size(); i++) {
                high[i] = static_cast<HostType>(i * 7 % 5);
            }
            for (auto i = 0uz; i < low.size(); i++) {
                low[i] = static_cast<HostType>(i * 5 % 4);
            }
            if constexpr (std::integral<HostType>) {
                high[0] = highest;
                high[1] = lowest;
                low[4] = highest;
                low[7] = lowest;
            } else {
                std::ranges::transform(high, high.begin(),
                                       [](double value) -> double { return (value - 2.0) / 4.0; });
                std::ranges::transform(low, low.begin(),
                                       [](double value) -> double { return (value - 1.0) / 4.0; });
            }

            const auto left = numbers({2, 3, 4}, high);
            const auto right = ml::transpose(numbers({4, 3}, low), {1, 0});
            const auto opposite = [&](std::size_t index) -> HostType {
                return low[(index % 4 * 3) + (index / 4 % 3)];
            };

            for (const auto& each : comparisons<HostType>()) {
                SCOPED_TRACE(std::format("{} of {}", each.name, dtype));

                const auto holds = each.on_arrays(left, right);
                EXPECT_EQ(holds.dtype(), ml::dtype::boolean);
                EXPECT_EQ(engine().path(holds), computes ? ml::path::hardware : otherwise);

                auto expected = std::vector<std::uint8_t>(high.size());
                for (auto i = 0uz; i < expected.size(); i++) {
                    expected[i] = each.on_values(high[i], opposite(i)) ? 1 : 0;
                }
                EXPECT_EQ(values_of<std::uint8_t>(holds), expected);
            }
        }
    };

    TEST_F(ml_selection, comparisons_and_select_pick_whole_elements_of_every_width) {
        make_engine();
        if (!ready()) {
            return;
        }

        for (const auto dtype : floats) {
            check_comparisons<double>(dtype);
        }
        check_comparisons<std::int8_t>(ml::dtype::int8);
        check_comparisons<std::uint8_t>(ml::dtype::uint8);
        check_comparisons<std::int16_t>(ml::dtype::int16);
        check_comparisons<std::uint16_t>(ml::dtype::uint16);
        check_comparisons<std::int32_t>(ml::dtype::int32);
        check_comparisons<std::uint32_t>(ml::dtype::uint32);
        check_comparisons<std::int64_t>(ml::dtype::int64);
        check_comparisons<std::uint64_t>(ml::dtype::uint64);

        constexpr auto fragile_bits = std::uint64_t{0x7FF0'0001'7F81'0001};
        const auto asked = tensor_of(ml::dtype::boolean, {3, 1}, {1, 0, 2});
        const auto condition = wrapped_from_the_second_element(asked);
        for (auto i = 0U; i <= std::to_underlying(ml::dtype::uint64); i++) {
            const auto dtype = static_cast<ml::dtype>(i);
            if (ml::bits(dtype) < 8) {
                continue;
            }

            SCOPED_TRACE(std::format("select of {}", dtype));
            auto ones = words(24);
            auto others = words(12);
            std::ranges::iota(ones, fragile_bits);
            std::ranges::iota(others, fragile_bits + ones.size());

            const auto if_true = wrapped_from_the_second_element(tensor_of(dtype, {2, 3, 4}, ones));
            const auto if_false =
                ml::transpose(wrapped_from_the_second_element(tensor_of(dtype, {4, 3}, others)), {1, 0});
            const auto picked = ml::select(condition, if_true, if_false);
            EXPECT_EQ(engine().path(picked), std::nullopt);

            auto expected = words(24);
            for (auto k = 0uz; k < expected.size(); k++) {
                const auto row = k / 4 % 3;
                expected[k] = row == 1 ? others[(k % 4 * 3) + row] : ones[k];
            }
            const auto read = engine().read(picked);
            ASSERT_TRUE(read) << read.error();
            EXPECT_EQ(words_of(*read), words_of(tensor_of(dtype, {2, 3, 4}, expected)));
        }

        make_engine({gpu::vk::feature::shader_float16, gpu::vk::feature::shader_float64},
                    {.narrow_float64 = true});
        check_comparisons<double>(ml::dtype::float16);
        check_comparisons<double>(ml::dtype::float64, ml::path::converted);

        make_engine({gpu::vk::feature::shader_int8});
        const auto numbers = ml::full({3, 1}, 1.0F);
        for (const auto& needs_bytes :
             {ml::equal(numbers, numbers), ml::select(ml::array{asked}, numbers, numbers)}) {
            const auto refused = engine().evaluate({needs_bytes});
            ASSERT_FALSE(refused);
            EXPECT_EQ(refused.error().code(), ml::error_code::no_kernel);
        }
    }
} // namespace
