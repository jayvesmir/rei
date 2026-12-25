#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <random>
#include <span>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/backend/cpu/chains.hpp"
#include "rei/ml/backend/cpu/loops.hpp"
#include "rei/ml/backend/cpu/reductions.hpp"
#include "rei/ml/backend/cpu/tests/support.hpp"
#include "rei/ml/backend/cpu/types.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace ml = rei::ml;
namespace cpu = rei::ml::backend::cpu;
namespace nodes = rei::ml::detail::nodes;

namespace {
    using cpu::tests::every_order;
    using cpu::tests::numbers;
    using cpu::tests::order;
    using cpu::tests::placed;
    using cpu::tests::tensor_of;

    using enum ml::dtype;

    struct fold {
        ml::shape shape;
        std::vector<std::uint32_t> axes;
    };

    auto folds() -> std::vector<fold> {
        return {
            {.shape = {4, 300, 5}, .axes = {0}},       {.shape = {4, 300, 5}, .axes = {1}},
            {.shape = {4, 300, 5}, .axes = {2}},       {.shape = {4, 300, 5}, .axes = {0, 1}},
            {.shape = {4, 300, 5}, .axes = {0, 2}},    {.shape = {4, 300, 5}, .axes = {1, 2}},
            {.shape = {4, 300, 5}, .axes = {0, 1, 2}}, {.shape = {2, 1, 20'000}, .axes = {1, 2}},
            {.shape = {45, 1300}, .axes = {0}},        {.shape = {7, 1}, .axes = {1}},
            {.shape = {128, 128}, .axes = {0}},        {.shape = {2, 128, 128}, .axes = {1}},
        };
    }

    auto shape_of(const fold& fold) -> ml::shape {
        auto extents = std::vector<std::uint64_t>(fold.shape.extents().begin(), fold.shape.extents().end());
        for (const auto axis : fold.axes) {
            extents[axis] = 1;
        }

        return ml::shape{extents};
    }

    template <typename HostType, typename JoinType>
    auto folded(const ml::tensor& values, const fold& fold, HostType start, const JoinType& join)
        -> std::vector<HostType> {
        const auto from = *values.values<HostType>();
        const auto extents = fold.shape.extents();
        const auto results = shape_of(fold);
        auto totals = std::vector<HostType>(*results.elements(), start);
        for (auto i = 0uz; i < from.size(); i++) {
            auto slot = std::uint64_t{};
            auto step = std::uint64_t{1};
            auto rest = std::uint64_t{i};
            for (auto axis = extents.size(); axis > 0; axis--) {
                slot += results.extents()[axis - 1] == 1 ? 0 : rest % extents[axis - 1] * step;
                step *= results.extents()[axis - 1];
                rest /= extents[axis - 1];
            }
            totals[slot] = join(totals[slot], from[i]);
        }

        return totals;
    }

    class ml_cpu_reductions : public cpu::tests::every_unit {
      protected:
        auto check(const ml::tensor& values, const fold& fold, nodes::reduction kind,
                   const ml::tensor& expected) -> void {
            const auto node = nodes::reduce{.kind = kind, .axes = fold.axes};
            for (const auto lie : every_order) {
                expect_equal(computed(node, {placed{values, lie}}, values.dtype(), expected.shape(), lie),
                             expected);
            }
        }

        auto check_floats(std::mt19937& random, ml::dtype dtype, const fold& fold) -> void {
            constexpr auto no_number = std::numeric_limits<double>::quiet_NaN();
            auto drawn = std::vector<double>(*fold.shape.elements());
            std::ranges::generate(drawn, [&] -> double {
                return std::ldexp(static_cast<double>(random() >> 10U) - 0x1p20, -14);
            });
            const auto values = numbers(dtype, fold.shape, drawn);
            const auto sums = folded<double>(*ml::convert(values.view(), float64), fold, 0,
                                             [](double sum, double value) -> double { return sum + value; });
            check(values, fold, nodes::reduction::sum, numbers(dtype, shape_of(fold), sums));

            const auto results = *shape_of(fold).elements();
            for (auto i = 0uz; i < drawn.size(); i++) {
                const auto is_first_result = results > 1 && fold.axes.back() == 1 && i % results == 0;
                drawn[i] = random() % 3 == 0 || is_first_result ? no_number : drawn[i];
            }
            const auto holed = numbers(dtype, fold.shape, drawn);
            const auto maxima = folded<double>(
                *ml::convert(holed.view(), float64), fold, no_number,
                [](double largest, double value) -> double { return std::fmax(largest, value); });
            const auto expected = numbers(dtype, shape_of(fold), maxima);
            const auto found = computed(nodes::reduce{.kind = nodes::reduction::max, .axes = fold.axes},
                                        {placed{holed, order::apart}}, dtype, expected.shape());
            const auto as_numbers = [](const ml::tensor& tensor) -> std::vector<double> {
                const auto wide = *ml::convert(tensor.view(), float64);
                auto numbers = std::vector<double>{};
                for (const auto value : *wide.values<double>()) {
                    numbers.push_back(std::isnan(value) ? 1e300 : value);
                }
                return numbers;
            };
            EXPECT_EQ(as_numbers(found), as_numbers(expected));
        }

        template <std::integral HostType>
        auto check_whole_numbers(std::mt19937& random, ml::dtype dtype, const fold& fold) -> void {
            auto drawn = std::vector<HostType>(*fold.shape.elements());
            std::ranges::generate(drawn, [&] -> HostType { return static_cast<HostType>(random()); });
            const auto values = tensor_of(dtype, fold.shape, drawn);
            const auto sums = folded<HostType>(values, fold, 0, [](HostType sum, HostType value) -> HostType {
                return static_cast<HostType>(static_cast<std::uint64_t>(sum) +
                                             static_cast<std::uint64_t>(value));
            });
            const auto maxima = folded<HostType>(
                values, fold, std::numeric_limits<HostType>::min(),
                [](HostType largest, HostType value) -> HostType { return std::max(largest, value); });
            check(values, fold, nodes::reduction::sum, tensor_of(dtype, shape_of(fold), sums));
            check(values, fold, nodes::reduction::max, tensor_of(dtype, shape_of(fold), maxima));
        }
    };

    TEST_F(ml_cpu_reductions, sums_round_once_or_wrap_and_maxima_pass_over_nan_along_any_axes) {
        auto random = std::mt19937{5};
        for (const auto& fold : folds()) {
            SCOPED_TRACE(std::format("{} over {}", fold.shape, fold.axes));
            for (const auto dtype : {float32, float64, float16, bfloat16}) {
                SCOPED_TRACE(ml::to_string(dtype));
                check_floats(random, dtype, fold);
            }
            for (const auto dtype : {int8, uint8, int16, uint16, int32, uint32, int64, uint64}) {
                SCOPED_TRACE(ml::to_string(dtype));
                cpu::in_type_of(dtype, [&]<typename HostType> -> void {
                    if constexpr (std::integral<HostType>) {
                        check_whole_numbers<HostType>(random, dtype, fold);
                    }
                });
            }

            auto drawn = std::vector<double>(*fold.shape.elements());
            std::ranges::generate(drawn, [&] -> double { return static_cast<double>(random() % 101) / 7; });
            const auto one = numbers(float32, fold.shape, drawn);
            std::ranges::reverse(drawn);
            const auto inputs =
                std::vector{placed{one}, placed{numbers(float32, fold.shape, drawn), order::turned}};
            const auto chain = std::array{
                cpu::link{.node = nodes::binary::subtract, .reads = {0, 1}},
                cpu::link{.node = nodes::unary{.function = nodes::function::tanh}, .reads = {2}},
                cpu::link{.node = nodes::binary::multiply, .reads = {3, 0}},
            };
            const auto separate =
                placed{computed(std::span<const cpu::link>{chain}, inputs, float32, fold.shape)};
            const auto node = nodes::reduce{.kind = nodes::reduction::sum, .axes = fold.axes};
            auto joined = placed{float32, shape_of(fold), order::apart};
            cpu::compute(node, chain, std::array{inputs[0].view(), inputs[1].view()}, joined.writable(),
                         pool());
            expect_equal(joined.values(), computed(node, {separate}, float32, shape_of(fold)));
        }
    }
} // namespace
