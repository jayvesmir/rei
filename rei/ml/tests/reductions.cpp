#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <random>
#include <ranges>
#include <span>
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
    using extents = std::array<std::uint64_t, 3>;

    template <typename HostType> struct reduced {
        std::vector<HostType> sums;
        std::vector<HostType> maxima;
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
        }

        return result;
    }

    class ml_reductions : public ml::tests::engines {
      protected:
        template <typename HostType>
        static auto numbers(ml::dtype dtype, ml::shape shape, const std::vector<HostType>& values)
            -> ml::array {
            if constexpr (std::same_as<HostType, double>) {
                const auto view = ml::tensor_view::make(ml::dtype::float64, std::move(shape),
                                                        std::as_bytes(std::span{values}));
                return ml::array{*ml::convert(*view, dtype)};
            } else {
                return array_of<HostType>(dtype, std::move(shape), values);
            }
        }

        template <typename HostType>
        [[nodiscard]] auto read(const ml::array& array) const -> std::vector<HostType> {
            const auto tensor = engine().read(array);
            EXPECT_TRUE(tensor) << tensor.error();
            if (!tensor) {
                return {};
            }

            if constexpr (std::same_as<HostType, double>) {
                const auto wide = ml::convert(tensor->view(), ml::dtype::float64);
                return std::ranges::to<std::vector>(*wide->template values<double>());
            } else {
                return std::ranges::to<std::vector>(*tensor->template values<HostType>());
            }
        }

        template <typename HostType>
        [[nodiscard]] auto rounded(ml::dtype dtype, const std::vector<HostType>& values) const
            -> std::vector<HostType> {
            return read<HostType>(numbers<HostType>(dtype, {values.size()}, values));
        }

        template <typename HostType> auto check_every_choice_of_axes(ml::dtype dtype) const -> void {
            const auto levels = ml::vk::support(device(), dtype);
            const auto computes = levels.storage && levels.arithmetic;
            if (!computes && dtype != ml::dtype::float16 && dtype != ml::dtype::bfloat16) {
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
            const auto best = computes ? ml::path::hardware : ml::path::generic;
            const auto added = dtype == ml::dtype::float16 ? ml::path::generic : best;

            for (const auto& axes : std::vector<ml::axes>{{0}, {1}, {2}, {0, 1}, {0, 2}, {1, 2}, {0, 1, 2}}) {
                SCOPED_TRACE(std::format("{} over {}", dtype, axes));

                const auto results = std::vector{
                    ml::sum(whole, axes),
                    ml::max(whole, axes),
                    ml::sum(strided, axes),
                    ml::max(strided, axes),
                };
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
            }
        }
    };

    TEST_F(ml_reductions, sums_and_maxima_over_any_axes_are_exact_in_every_dtype) {
        make_engine();
        if (!ready()) {
            return;
        }

        for (const auto dtype :
             {ml::dtype::float32, ml::dtype::float16, ml::dtype::bfloat16, ml::dtype::float64}) {
            check_every_choice_of_axes<double>(dtype);
        }
        check_every_choice_of_axes<std::int8_t>(ml::dtype::int8);
        check_every_choice_of_axes<std::uint8_t>(ml::dtype::uint8);
        check_every_choice_of_axes<std::int16_t>(ml::dtype::int16);
        check_every_choice_of_axes<std::uint16_t>(ml::dtype::uint16);
        check_every_choice_of_axes<std::int32_t>(ml::dtype::int32);
        check_every_choice_of_axes<std::uint32_t>(ml::dtype::uint32);
        check_every_choice_of_axes<std::int64_t>(ml::dtype::int64);
        check_every_choice_of_axes<std::uint64_t>(ml::dtype::uint64);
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

        for (const auto withheld : {gpu::vk::feature::shader_float64, gpu::vk::feature::shader_float16}) {
            make_engine({withheld}, {.narrow_float64 = true});
            if (!ready()) {
                return;
            }

            check_rounding(ml::dtype::float16, 2048.0);
            check_rounding(ml::dtype::bfloat16, 256.0);
            EXPECT_EQ(sum_of_400(ml::dtype::int8, std::int8_t{100}), std::vector<std::int8_t>{64});
            EXPECT_EQ(sum_of_400(ml::dtype::uint8, std::uint8_t{200}), std::vector<std::uint8_t>{128});
            EXPECT_EQ(sum_of_400(ml::dtype::int16, std::int16_t{-1000}), std::vector<std::int16_t>{-6784});
            EXPECT_EQ(sum_of_400(ml::dtype::uint16, std::uint16_t{60000}), std::vector<std::uint16_t>{13824});
            EXPECT_EQ(sum_of_400(ml::dtype::float64, 0.25), std::vector{100.0});

            const auto has_double = device().has(gpu::vk::feature::shader_float64);
            const auto has_half = device().has(gpu::vk::feature::shader_float16);
            const auto of_doubles = ml::sum(ml::full({2}, 1, ml::dtype::float64));
            const auto highest = ml::max(numbers<double>(ml::dtype::float16, {3}, {-2.5, -0.5, -7.0}));
            EXPECT_EQ(engine().path(of_doubles), has_double ? ml::path::hardware : ml::path::converted);
            EXPECT_EQ(engine().path(highest), has_half ? ml::path::hardware : ml::path::generic);
            EXPECT_EQ(read<double>(highest), std::vector{-0.5});
        }

        make_engine({gpu::vk::feature::shader_int16});
        const auto in_half = ml::sum(numbers<double>(ml::dtype::float16, {2}, {2048.0, 1.0}));
        const auto refused = engine().evaluate({in_half});
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().code(), ml::error_code::no_kernel);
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

        const auto array = array_of<float>(ml::dtype::float32, {count}, values);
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

        const auto refused = engine().evaluate({ml::sum(ml::full({256, count}, 1.0F))});
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().code(), ml::error_code::too_large);
    }
} // namespace
