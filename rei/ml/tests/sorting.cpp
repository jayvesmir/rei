#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <random>
#include <ranges>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/array.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/tests/support.hpp"
#include "rei/ml/tests/tensors.hpp"

namespace ml = rei::ml;

namespace {
    using extents = std::array<std::uint64_t, 3>;

    template <typename HostType> struct in_order {
        std::vector<HostType> numbers;
        std::vector<std::int32_t> places;
    };

    template <typename HostType>
    auto sorted_on_the_host(const std::vector<HostType>& values, const extents& shape, std::size_t axis)
        -> in_order<HostType> {
        const auto strides = extents{shape[1] * shape[2], shape[2], 1};
        auto result = in_order<HostType>{
            .numbers = std::vector<HostType>(values.size()),
            .places = std::vector<std::int32_t>(values.size()),
        };
        for (auto first = 0uz; first < values.size(); first++) {
            if (first / strides[axis] % shape[axis] != 0) {
                continue;
            }

            const auto number_at = [&](std::int32_t place) -> HostType {
                return values[first + (static_cast<std::uint64_t>(place) * strides[axis])];
            };
            auto places = std::ranges::to<std::vector>(
                std::views::iota(std::int32_t{0}, static_cast<std::int32_t>(shape[axis])));
            std::ranges::stable_sort(places, {}, number_at);
            for (auto i = 0uz; i < places.size(); i++) {
                result.numbers[first + (i * strides[axis])] = number_at(places[i]);
                result.places[first + (i * strides[axis])] = places[i];
            }
        }

        return result;
    }

    class ml_sorting : public ml::tests::engines {
      protected:
        template <typename HostType>
        auto check_lines(ml::dtype dtype, const extents& shape, std::int32_t axis) const -> void {
            SCOPED_TRACE(std::format("{} {} along {}", dtype, shape, axis));
            auto random = std::mt19937{static_cast<std::uint32_t>(shape[0] * shape[1])};
            auto values = std::vector<HostType>(shape[0] * shape[1] * shape[2]);
            std::ranges::generate(values, [&] -> HostType {
                const auto drawn = random();
                if constexpr (std::integral<HostType>) {
                    return drawn % 5 == 0 ? static_cast<HostType>(random())
                                          : static_cast<HostType>(drawn % 9);
                } else {
                    return (static_cast<double>(drawn % 41) - 20) / 4;
                }
            });

            auto moved = std::vector<HostType>(values.size());
            for (auto i = 0uz; i < values.size(); i++) {
                moved[(i % shape[2] * shape[0] * shape[1]) + (i / shape[2])] = values[i];
            }
            const auto turned = numbers<HostType>(dtype, {shape[2], shape[0], shape[1]}, moved);
            const auto value = ml::transpose(turned, {1, 2, 0});
            const auto order = ml::argsort(value, axis);
            const auto sorted = ml::sort(value, axis);
            const auto done = engine().evaluate({order, sorted});
            ASSERT_TRUE(done) << done.error();

            const auto expected = sorted_on_the_host(values, shape, axis < 0 ? axis + 3 : axis);
            EXPECT_EQ(values_of<std::int32_t>(order), expected.places);
            EXPECT_EQ(read<HostType>(sorted), expected.numbers);
        }
    };

    TEST_F(ml_sorting, lines_along_any_axis_are_in_order_and_equal_numbers_keep_theirs) {
        make_engine();
        if (!ready()) {
            return;
        }

        in_every_dtype([&]<typename HostType>(ml::dtype dtype) -> void {
            if (!arithmetic_path(dtype)) {
                return;
            }
            for (const auto length : std::to_array<std::uint64_t>({1, 15, 16, 17, 1025, 4096})) {
                check_lines<HostType>(dtype, {length, 2, 3}, 0);
                check_lines<HostType>(dtype, {3, length, 2}, 1);
                check_lines<HostType>(dtype, {2, 3, length}, -1);
            }
        });
        check_lines<double>(ml::dtype::float32, {1, 300001, 1}, 1);
    }

    TEST_F(ml_sorting, nan_comes_last_both_zeros_are_equal_and_every_number_keeps_its_bits) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto order = std::vector<std::int32_t>{5, 7, 2, 4, 8, 1, 3, 0, 6};
        using words_of_a_type = std::pair<ml::dtype, std::vector<std::uint64_t>>;
        for (const auto& [dtype, words] : std::to_array<words_of_a_type>({
                 {ml::dtype::float16, {0x7E01, 0x3C00, 0, 0x7C00, 0x8000, 0xFC00, 0xFE00, 0xC100, 0}},
                 {ml::dtype::bfloat16, {0x7FC1, 0x3F80, 0, 0x7F80, 0x8000, 0xFF80, 0xFFC0, 0xC020, 0}},
                 {
                     ml::dtype::float32,
                     {
                         0x7FC00001,
                         0x3F800000,
                         0,
                         0x7F800000,
                         0x80000000,
                         0xFF800000,
                         0xFFC00000,
                         0xC0200000,
                         0,
                     },
                 },
                 {
                     ml::dtype::float64,
                     {
                         0x7FF0000000000001,
                         0x3FF0000000000000,
                         0,
                         0x7FF0000000000000,
                         0x8000000000000000,
                         0xFFF0000000000000,
                         0xFFF8000000000000,
                         0xC004000000000000,
                         0,
                     },
                 },
             })) {
            if (!arithmetic_path(dtype)) {
                continue;
            }

            SCOPED_TRACE(ml::to_string(dtype));
            const auto ends = ml::array{ml::tests::tensor_of_words(dtype, {words.size()}, words)};
            EXPECT_EQ(values_of<std::int32_t>(ml::argsort(ends, 0)), order);

            const auto sorted = engine().read(ml::sort(ends, 0));
            ASSERT_TRUE(sorted) << sorted.error();
            const auto in_order = order | std::views::transform([&](std::int32_t place) -> std::uint64_t {
                                      return words[static_cast<std::size_t>(place)];
                                  }) |
                                  std::ranges::to<std::vector>();
            EXPECT_EQ(ml::tests::words_of(*sorted), in_order);
        }
    }

    TEST_F(ml_sorting, slopes_go_back_to_the_places_that_equal_numbers_had) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto value = floats({2, 4}, {2, 1, 2, 1, 5, 5, 5, -3});
        const auto weights = floats({4}, {10, 20, 30, 40});
        const auto sorted = ml::sort(value, 1);
        const auto once = ml::gradients(ml::sum(sorted * weights), {value}).front();
        EXPECT_EQ(values_of<float>(once), (std::vector<float>{30, 10, 40, 20, 20, 30, 40, 10}));

        const auto bent = ml::gradients(ml::sum(sorted * sorted * weights), {value}).front();
        const auto shares = floats({2, 4}, {1, 2, 3, 4, 5, 6, 7, 8});
        const auto twice = ml::gradients(ml::sum(bent * shares), {value}).front();
        EXPECT_EQ(values_of<float>(twice), (std::vector<float>{60, 40, 240, 160, 200, 360, 560, 160}));
    }
} // namespace
