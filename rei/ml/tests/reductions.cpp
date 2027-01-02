#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <format>
#include <limits>
#include <random>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/array.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;

namespace {
    using ml::tests::without;
    using extents = std::array<std::uint64_t, 3>;

    template <typename HostType> struct reduced {
        std::vector<HostType> sums;
        std::vector<HostType> maxima;
        std::vector<HostType> minima;
    };

    template <typename HostType>
    auto on_the_host(const std::vector<HostType>& values, const extents& shape, const ml::axes& axes)
        -> reduced<HostType> {
        auto results = std::uint64_t{1};
        for (auto axis = 0; axis < 3; axis++) {
            results *= std::ranges::contains(axes, axis) ? 1 : shape[axis];
        }

        auto result = reduced<HostType>{
            .sums = std::vector<HostType>(results),
            .maxima = std::vector<HostType>(results, std::numeric_limits<HostType>::lowest()),
            .minima = std::vector<HostType>(results, std::numeric_limits<HostType>::max()),
        };
        for (auto i = 0uz; i < values.size(); i++) {
            const auto position = extents{i / (shape[1] * shape[2]), i / shape[2] % shape[1], i % shape[2]};
            auto slot = std::uint64_t{};
            for (auto axis = 0; axis < 3; axis++) {
                if (!std::ranges::contains(axes, axis)) {
                    slot = (slot * shape[axis]) + position[axis];
                }
            }

            auto& sum = result.sums[slot];
            if constexpr (std::integral<HostType>) {
                sum = static_cast<HostType>(static_cast<std::uint64_t>(sum) +
                                            static_cast<std::uint64_t>(values[i]));
            } else {
                sum += values[i];
            }
            result.maxima[slot] = std::max(result.maxima[slot], values[i]);
            result.minima[slot] = std::min(result.minima[slot], values[i]);
        }

        return result;
    }

    class ml_reductions : public ml::tests::engines {
      protected:
        template <typename HostType> auto check_every_choice_of_axes(ml::dtype dtype) const -> void {
            const auto best = arithmetic_path(dtype);
            if (!best) {
                return;
            }

            auto random = std::mt19937{7};
            auto values = std::vector<HostType>(6000);
            for (auto& value : values) {
                if constexpr (std::integral<HostType>) {
                    value = static_cast<HostType>(random());
                } else {
                    value = static_cast<HostType>(random() % 9) - 4.0;
                }
            }
            auto turned = std::vector<HostType>(values.size());
            for (auto i = 0uz; i < turned.size(); i++) {
                turned[i] = values[(i / 300 % 4 * 1500) + (i % 300 * 5) + (i / 1200)];
            }

            const auto whole = numbers<HostType>(dtype, {4, 300, 5}, values);
            const auto strided = ml::transpose(whole, {2, 0, 1});
            const auto added = dtype == ml::dtype::float16 ? ml::path::generic : *best;

            for (const auto& axes : std::vector<ml::axes>{{0}, {1}, {2}, {0, 1}, {0, 2}, {1, 2}, {0, 1, 2}}) {
                SCOPED_TRACE(std::format("{} over {}", dtype, axes));

                const auto results = std::vector{
                    ml::sum(whole, axes),
                    ml::max(whole, axes),
                    ml::sum(strided, axes, ml::reduced_axes::keep),
                    ml::max(strided, axes, ml::reduced_axes::keep),
                    ml::min(strided, axes),
                };
                EXPECT_EQ(results[0].shape().extents().size(), 3 - axes.size());
                EXPECT_EQ(results[2].shape().extents().size(), 3U);
                EXPECT_EQ(engine().path(results[0]), added);
                EXPECT_EQ(engine().path(results[1]), best);
                const auto done = engine().evaluate(results);
                ASSERT_TRUE(done) << done.error();

                const auto of_whole = on_the_host(values, {4, 300, 5}, axes);
                const auto of_strided = on_the_host(turned, {5, 4, 300}, axes);
                EXPECT_EQ(read<HostType>(results[0]), rounded(dtype, of_whole.sums));
                EXPECT_EQ(read<HostType>(results[1]), of_whole.maxima);
                EXPECT_EQ(read<HostType>(results[2]), rounded(dtype, of_strided.sums));
                EXPECT_EQ(read<HostType>(results[3]), of_strided.maxima);
                EXPECT_EQ(read<HostType>(results[4]), of_strided.minima);
            }
        }

        template <typename HostType> auto check_places(ml::dtype dtype) const -> void {
            if (!arithmetic_path(dtype)) {
                return;
            }

            constexpr auto shape = extents{4, 130, 5};
            constexpr auto strides = extents{shape[1] * shape[2], shape[2], 1};
            auto random = std::mt19937{9};
            auto values = std::vector<HostType>(shape[0] * strides[0]);
            std::ranges::generate(values, [&] -> HostType { return static_cast<HostType>(random() % 7); });
            const auto whole = numbers<HostType>(dtype, {shape[0], shape[1], shape[2]}, values);

            for (const auto axis : {0, 1, 2}) {
                auto largest = std::vector<std::int32_t>{};
                auto smallest = std::vector<std::int32_t>{};
                for (auto i = 0uz; i < values.size(); i++) {
                    if (i / strides[axis] % shape[axis] != 0) {
                        continue;
                    }

                    const auto line = std::views::iota(std::uint64_t{0}, shape[axis]) |
                                      std::views::transform([&](std::uint64_t place) -> HostType {
                                          return values[i + (place * strides[axis])];
                                      }) |
                                      std::ranges::to<std::vector>();
                    largest.push_back(static_cast<std::int32_t>(
                        std::distance(line.begin(), std::ranges::max_element(line))));
                    smallest.push_back(static_cast<std::int32_t>(
                        std::distance(line.begin(), std::ranges::min_element(line))));
                }

                SCOPED_TRACE(std::format("{} along {}", dtype, axis));
                EXPECT_EQ(values_of<std::int32_t>(ml::argmax(whole, axis)), largest);
                const auto kept = ml::argmax(whole, axis, ml::reduced_axes::keep);
                EXPECT_EQ(kept.shape().extents()[axis], 1U);
                EXPECT_EQ(values_of<std::int32_t>(kept), largest);
                EXPECT_EQ(values_of<std::int32_t>(ml::argmin(whole, axis - 3)), smallest);
            }
        }
    };

    TEST_F(ml_reductions, folds_over_any_axes_are_exact_in_every_dtype) {
        make_engine();
        if (!ready()) {
            return;
        }

        in_every_dtype(
            [&]<typename HostType>(ml::dtype dtype) -> void { check_every_choice_of_axes<HostType>(dtype); });
    }

    TEST_F(ml_reductions, a_running_sum_is_exact_along_any_axis_in_every_dtype) {
        make_engine();
        if (!ready()) {
            return;
        }

        in_every_dtype([&]<typename HostType>(ml::dtype dtype) -> void {
            if (!arithmetic_path(dtype)) {
                return;
            }

            auto random = std::mt19937{7};
            auto values = std::vector<HostType>(4 * 130 * 5);
            for (auto& value : values) {
                value = static_cast<HostType>(random() % 9);
            }
            const auto whole = numbers<HostType>(dtype, {4, 130, 5}, values);
            for (const auto& [axis, stride, count] :
                 {std::array{0, 650, 4}, std::array{1, 5, 130}, std::array{-1, 1, 5}}) {
                SCOPED_TRACE(std::format("{} along {}", dtype, axis));
                auto totals = values;
                for (auto i = 0uz; i < totals.size(); i++) {
                    if (i / stride % count != 0) {
                        totals[i] = static_cast<HostType>(totals[i] + totals[i - stride]);
                    }
                }
                const auto added = ml::cumsum(whole, axis);
                EXPECT_EQ(added.dtype(), dtype);
                EXPECT_EQ(read<HostType>(added), rounded(dtype, totals));
            }
        });
    }

    TEST_F(ml_reductions, the_place_of_an_extreme_is_the_first_of_equals_in_every_dtype) {
        make_engine();
        if (!ready()) {
            return;
        }

        in_every_dtype([&]<typename HostType>(ml::dtype dtype) -> void { check_places<HostType>(dtype); });

        constexpr auto no_number = std::numeric_limits<float>::quiet_NaN();
        const auto with_gaps = floats({2, 4}, {no_number, 1, 3, 3, 2, no_number, -1, 2});
        EXPECT_EQ(values_of<std::int32_t>(ml::argmax(with_gaps, 1)), (std::vector{2, 0}));
        EXPECT_EQ(values_of<std::int32_t>(ml::argmin(with_gaps, 1)), (std::vector{1, 2}));
        EXPECT_EQ(values_of<float>(ml::min(with_gaps, {1})), (std::vector{1.0F, -1.0F}));
        EXPECT_EQ(values_of<float>(ml::min(with_gaps)), std::vector{-1.0F});
    }

    TEST_F(ml_reductions, small_dtypes_add_in_32_bits_and_round_once) {
        constexpr auto rows = 16uz;
        constexpr auto columns = 400uz;

        const auto check_rounding = [&](ml::dtype dtype, double large) -> void {
            auto values = std::vector<double>(rows * columns);
            auto exact = std::vector<double>(rows);
            for (auto row = 0uz; row < rows; row++) {
                const auto ones = 200 + row;
                values[row * columns] = large;
                for (auto column = 1uz; column <= ones; column++) {
                    values[(row * columns) + column] = 1.0;
                }
                exact[row] = large + static_cast<double>(ones);
            }

            const auto sums = ml::sum(numbers<double>(dtype, {rows, columns}, values), {1});
            EXPECT_EQ(engine().path(sums), ml::path::generic);

            const auto read_back = read<double>(sums);
            ASSERT_EQ(read_back.size(), rows);
            EXPECT_EQ(read_back[1], large + 200.0);
            EXPECT_EQ(read_back[2], large + 202.0);
            EXPECT_EQ(read_back[3], large + 204.0);
            EXPECT_EQ(read_back, rounded(dtype, exact));
        };
        const auto sum_of_400 = [&]<typename HostType>(ml::dtype dtype,
                                                       HostType value) -> std::vector<HostType> {
            return read<HostType>(
                ml::sum(numbers<HostType>(dtype, {columns}, std::vector<HostType>(columns, value))));
        };

        for (const auto withheld : {without::float64, without::float16}) {
            make_engine({withheld}, {.narrow_float64 = true});
            if (!ready()) {
                continue;
            }

            check_rounding(ml::dtype::float16, 2048.0);
            check_rounding(ml::dtype::bfloat16, 256.0);
            EXPECT_EQ(sum_of_400(ml::dtype::int8, std::int8_t{100}), std::vector<std::int8_t>{64});
            EXPECT_EQ(sum_of_400(ml::dtype::uint8, std::uint8_t{200}), std::vector<std::uint8_t>{128});
            EXPECT_EQ(sum_of_400(ml::dtype::int16, std::int16_t{-1000}), std::vector<std::int16_t>{-6784});
            EXPECT_EQ(sum_of_400(ml::dtype::uint16, std::uint16_t{60000}), std::vector<std::uint16_t>{13824});
            EXPECT_EQ(sum_of_400(ml::dtype::float64, 0.25), std::vector{100.0});

            const auto has_double = computes(ml::dtype::float64);
            const auto has_half = computes(ml::dtype::float16);
            const auto of_doubles = ml::sum(ml::full({2}, 1, ml::dtype::float64));
            const auto highest = ml::max(numbers<double>(ml::dtype::float16, {3}, {-2.5, -0.5, -7.0}));
            EXPECT_EQ(engine().path(of_doubles), has_double ? ml::path::hardware : ml::path::converted);
            EXPECT_EQ(engine().path(highest), has_half ? ml::path::hardware : ml::path::generic);
            EXPECT_EQ(read<double>(highest), std::vector{-0.5});
        }

        make_engine({without::int16});
        if (!ready()) {
            return;
        }

        const auto in_half = ml::sum(numbers<double>(ml::dtype::float16, {2}, {2048.0, 1.0}));
        EXPECT_TRUE(has_error(engine().evaluate({in_half}), ml::error_code::no_kernel));
    }

    TEST_F(ml_reductions, a_mean_adds_in_32_bits_and_divides_by_the_elements_it_added) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto array =
            numbers<double>(ml::dtype::float32, {2, 4}, {1.0, 2.0, 6.0, -4.0, 0.5, 5.0, 3.0, 2.5});
        EXPECT_EQ(read<double>(ml::mean(array)), std::vector{2.0});
        EXPECT_EQ(read<double>(ml::mean(array, {0})), (std::vector{0.75, 3.5, 4.5, -0.75}));
        EXPECT_EQ(read<double>(ml::mean(array, {1})), (std::vector{1.25, 2.75}));

        const auto large =
            ml::mean(numbers<double>(ml::dtype::float16, {4}, {40960.0, 40960.0, 40960.0, 0.0}));
        EXPECT_EQ(large.dtype(), ml::dtype::float16);
        EXPECT_EQ(read<double>(large), std::vector{30720.0});

        if (computes(ml::dtype::float64)) {
            const auto fine = ml::mean(numbers<double>(ml::dtype::float64, {2}, {1.0, 0x1p-40}));
            EXPECT_EQ(read<double>(fine), std::vector{0.5 + 0x1p-41});
        }
    }

    TEST_F(ml_reductions, a_sum_of_16_million_elements_is_exact) {
        make_engine();
        if (!ready()) {
            return;
        }

        constexpr auto count = std::uint64_t{1} << 24U;
        auto values = std::vector<float>(count);
        for (auto i = 0uz; i < count; i++) {
            values[i] = static_cast<float>(i % 4);
        }
        values.back() = 7.0F;

        const auto array = floats({count}, values);
        EXPECT_EQ(values_of<float>(ml::sum(array)), std::vector{25'165'828.0F});
        EXPECT_EQ(values_of<float>(ml::max(array)), std::vector{7.0F});

        const auto of_ones = ml::sum(ml::full({count}, 1.0F));
        const auto of_threes = ml::sum(ml::full({count}, 3.0F));
        ASSERT_TRUE(engine().evaluate({of_ones, of_threes}));
        EXPECT_EQ(values_of<float>(of_ones), std::vector{16'777'216.0F});
        EXPECT_EQ(values_of<float>(of_threes), std::vector{50'331'648.0F});

        const auto of_pairs = ml::sum(ml::reshape(array, {count / 2, 2}), {1});
        const auto below_two = array < 2.0F;
        EXPECT_EQ(values_of<float>(ml::sum(of_pairs)), std::vector{25'165'828.0F});
        EXPECT_EQ(values_of<std::int32_t>(ml::sum(ml::convert(below_two, ml::dtype::int32))),
                  std::vector{8'388'608});
        EXPECT_EQ(values_of<float>(ml::sum(ml::select(below_two, array, 0.0F))), std::vector{4'194'304.0F});

        const auto of_more_than_32_bits_count = ml::sum(ml::full({256, count}, 1.0F));
        if (counts_in_32_bits) {
            EXPECT_TRUE(
                has_error(engine().evaluate({of_more_than_32_bits_count}), ml::error_code::too_large));
        } else {
            EXPECT_EQ(values_of<float>(of_more_than_32_bits_count), std::vector{0x1p32F});
        }
    }
} // namespace
