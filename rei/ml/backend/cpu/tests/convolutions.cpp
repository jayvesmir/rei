#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/array.hpp"
#include "rei/ml/backend/cpu/convolutions.hpp"
#include "rei/ml/backend/cpu/products.hpp"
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
    using nodes::role;

    using enum ml::dtype;

    using extents = std::array<std::uint64_t, 4>;

    struct outline {
        std::string_view name;
        extents large;
        extents weight;
        ml::convolution_options options{};
    };

    struct figures {
        extents shape;
        std::vector<double> values;
    };

    struct problem {
        figures small;
        figures weight;
        figures large;
        ml::convolution_options options;

        [[nodiscard]] auto made(role target) const -> const figures& {
            switch (target) {
            case role::result:
                return small;
            case role::first:
                return large;
            case role::second:
                break;
            }

            return weight;
        }
    };

    struct precise {
        double sum{};
        double rest{};

        auto add_product(double one, double other) -> void {
            const auto product = one * other;
            const auto of_the_product = std::fma(one, other, -product);
            const auto next = sum + product;
            const auto taken = next - sum;
            rest += (sum - (next - taken)) + (product - taken) + of_the_product;
            sum = next;
        }
    };

    auto outlines() -> std::vector<outline> {
        return {
            {
                .name = "strides, dilations and two groups",
                .large = {2, 4, 9, 7},
                .weight = {6, 2, 3, 2},
                .options = {.stride = {2, 1}, .padding = {1, 2}, .dilation = {1, 2}, .groups = 2},
            },
            {
                .name = "one tap",
                .large = {2, 3, 5, 6},
                .weight = {4, 3, 1, 1},
            },
            {
                .name = "a group for each of 17 channels",
                .large = {1, 17, 8, 8},
                .weight = {17, 1, 3, 3},
                .options = {.padding = {1, 1}, .groups = 17},
            },
            {
                .name = "pixels that no tap reaches",
                .large = {2, 3, 14, 11},
                .weight = {2, 3, 2, 1},
                .options = {.stride = {5, 3}, .dilation = {3, 1}},
            },
            {
                .name = "more taps than pixels",
                .large = {1, 1, 3, 3},
                .weight = {1, 1, 5, 5},
                .options = {.padding = {2, 2}},
            },
            {
                .name = "sums of 1,200 products",
                .large = {1, 300, 3, 3},
                .weight = {2, 300, 2, 2},
            },
            {
                .name = "slopes over 2,204 pixels",
                .large = {1, 1, 40, 60},
                .weight = {2, 1, 3, 3},
            },
        };
    }

    auto shape_of(const extents& given) -> ml::shape {
        return {given[0], given[1], given[2], given[3]};
    }

    auto elements_of(const extents& given) -> std::uint64_t {
        return given[0] * given[1] * given[2] * given[3];
    }

    template <typename DrawType> auto drawn(const outline& given, const DrawType& draw) -> problem {
        auto small = extents{given.large[0], given.weight[0]};
        for (auto axis = 0uz; axis < 2; axis++) {
            const auto reach = ((given.weight[axis + 2] - 1) * given.options.dilation[axis]) + 1;
            const auto whole = given.large[axis + 2] + (2 * std::uint64_t{given.options.padding[axis]});
            small[axis + 2] = ((whole - reach) / given.options.stride[axis]) + 1;
        }
        const auto figures_in = [&](const extents& shape) -> figures {
            auto values = std::vector<double>(elements_of(shape));
            std::ranges::generate(values, draw);
            return {.shape = shape, .values = std::move(values)};
        };
        return {
            .small = figures_in(small),
            .weight = figures_in(given.weight),
            .large = figures_in(given.large),
            .options = given.options,
        };
    }

    template <typename CallType> auto for_each_product(const problem& given, const CallType& call) -> void {
        const auto& options = given.options;
        const auto [outputs, inputs, rows, columns] = given.weight.shape;
        const auto [pictures, channels, height, width] = given.small.shape;
        const auto [same, large_channels, large_height, large_width] = given.large.shape;
        for (auto i = 0uz; i < given.weight.values.size(); i++) {
            const auto output = i / (inputs * rows * columns);
            const auto group = output / (outputs / options.groups);
            const auto input = (group * inputs) + (i / (rows * columns) % inputs);
            const auto down = (i / columns % rows * options.dilation[0]) - options.padding[0];
            const auto across = (i % columns * options.dilation[1]) - options.padding[1];
            for (auto pixel = 0uz; pixel < pictures * height * width; pixel++) {
                const auto picture = pixel / (height * width);
                const auto row = pixel / width % height;
                const auto from_row = (row * options.stride[0]) + down;
                const auto from_column = (pixel % width * options.stride[1]) + across;
                if (from_row < large_height && from_column < large_width) {
                    call((((((picture * channels) + output) * height) + row) * width) + (pixel % width), i,
                         (((((picture * large_channels) + input) * large_height) + from_row) * large_width) +
                             from_column);
                }
            }
        }
    }

    auto solved(const problem& given, role target, std::span<const double> bias) -> figures {
        auto result = given.made(target);
        auto sums = std::vector<precise>(result.values.size());
        for_each_product(given, [&](std::size_t small, std::size_t weight, std::size_t large) -> void {
            const auto values = std::array{
                given.small.values[small],
                given.weight.values[weight],
                given.large.values[large],
            };
            if (target == role::result) {
                sums[small].add_product(values[1], values[2]);
            } else if (target == role::first) {
                sums[large].add_product(values[0], values[1]);
            } else {
                sums[weight].add_product(values[0], values[2]);
            }
        });
        const auto plane = result.shape[2] * result.shape[3];
        for (auto i = 0uz; i < sums.size(); i++) {
            const auto more = bias.empty() ? 0.0 : bias[i / plane % result.shape[1]];
            result.values[i] = sums[i].sum + (sums[i].rest + more);
        }

        return result;
    }

    auto product_of(ml::dtype dtype) -> ml::dtype {
        switch (dtype) {
        case int8:
            return int32;
        case uint8:
            return uint32;
        case float8_e4m3:
        case float8_e5m2:
            return float32;
        default:
            return dtype;
        }
    }

    auto tensor_in(ml::dtype dtype, const ml::shape& shape, const std::vector<double>& values) -> ml::tensor {
        if (dtype != float8_e4m3 && dtype != float8_e5m2) {
            return cpu::in_type_of(dtype, [&]<typename HostType> -> ml::tensor {
                if constexpr (std::floating_point<HostType>) {
                    return numbers(dtype, shape, values);
                } else {
                    auto whole = std::vector<HostType>(values.size());
                    std::ranges::transform(values, whole.begin(), [](double value) -> HostType {
                        return static_cast<HostType>(value);
                    });
                    return cpu::tests::tensor_of(dtype, shape, whole);
                }
            });
        }

        constexpr auto in_e4m3 = std::array{0x00U, 0x38U, 0x40U, 0x44U, 0x48U, 0x4AU};
        constexpr auto in_e5m2 = std::array{0x00U, 0x3CU, 0x40U, 0x42U, 0x44U, 0x45U};
        auto tensor = *ml::tensor::make(dtype, shape);
        for (auto i = 0uz; i < values.size(); i++) {
            const auto& up_to_five = dtype == float8_e4m3 ? in_e4m3 : in_e5m2;
            const auto sign = values[i] < 0 ? 0x80U : 0U;
            const auto size = static_cast<std::size_t>(std::abs(values[i]));
            tensor.bytes()[i] = static_cast<std::byte>(up_to_five[size] | sign);
        }

        return tensor;
    }

    auto error_of(const ml::tensor& found, const std::vector<double>& exact) -> double {
        const auto wide = *ml::convert(found.view(), float64);
        auto largest = 0.0;
        auto off = 0.0;
        for (auto i = 0uz; i < exact.size(); i++) {
            const auto difference = std::abs((*wide.values<double>())[i] - exact[i]);
            off = difference <= off ? off : difference;
            largest = std::max(largest, std::abs(exact[i]));
        }

        return off / largest;
    }

    class ml_cpu_convolutions : public cpu::tests::every_unit {
      protected:
        auto convolved(const problem& given, role target, ml::dtype dtype, const std::vector<double>& bias,
                       order lie, const cpu::product_options& options = {}) -> ml::tensor {
            const auto placed_as = [&](const figures& from, order into) -> placed {
                return placed{tensor_in(dtype, shape_of(from.shape), from.values), into};
            };
            const auto& one = target == role::result ? given.large : given.small;
            const auto& other = target == role::second ? given.large : given.weight;
            const auto& made = given.made(target);
            const auto total = product_of(dtype);
            const auto next_lie = every_order[(std::to_underlying(lie) + 1) % every_order.size()];
            auto held = std::vector{placed_as(one, lie), placed_as(other, next_lie)};
            if (!bias.empty()) {
                held.emplace_back(tensor_in(total, {bias.size()}, bias), order::apart);
            }
            auto inputs = std::vector<cpu::view>{};
            for (const auto& input : held) {
                inputs.push_back(input.view());
            }
            auto result = placed{total, shape_of(made.shape), lie};
            cpu::compute(nodes::convolve{.target = target, .options = given.options}, inputs,
                         result.writable(), options, pool());
            return result.values();
        }

        auto check_whole_numbers(const outline& given, ml::dtype dtype) -> void {
            auto random = std::mt19937{7};
            const auto lowest = dtype == uint8 ? 0 : -5;
            const auto draw = [&] -> double { return static_cast<double>(random() % 11) + lowest; };
            const auto problem = drawn(given, draw);
            const auto has_slopes = product_of(dtype) == dtype;
            for (const auto target : {role::result, role::first, role::second}) {
                if (target == role::second && !has_slopes) {
                    continue;
                }
                auto bias = std::vector<double>(target == role::second ? 0 : problem.made(target).shape[1]);
                std::ranges::generate(bias, draw);
                const auto expected = solved(problem, target, bias);
                for (const auto lie : every_order) {
                    SCOPED_TRACE(std::format("target {}, order {}", std::to_underlying(target),
                                             std::to_underlying(lie)));
                    expect_equal(convolved(problem, target, dtype, bias, lie),
                                 tensor_in(product_of(dtype), shape_of(expected.shape), expected.values));
                }
            }
        }

        auto check_normal_numbers(const outline& given) -> void {
            auto random = std::mt19937{3};
            auto normal = std::normal_distribution<float>{};
            const auto problem = drawn(given, [&] -> double { return normal(random); });
            for (const auto target : {role::result, role::first, role::second}) {
                SCOPED_TRACE(std::format("target {}", std::to_underlying(target)));
                const auto exact = solved(problem, target, {}).values;
                const auto accurate = cpu::product_options{.sums = cpu::sums::in_float64};
                EXPECT_LE(error_of(convolved(problem, target, float64, {}, order::dense), exact), 1e-14);
                EXPECT_LE(error_of(convolved(problem, target, float32, {}, order::dense), exact), 2.5e-6);
                expect_equal(convolved(problem, target, float32, {}, order::dense, accurate),
                             numbers(float32, shape_of(problem.made(target).shape), exact));
            }
        }

        auto check_windows_beside_the_picture() -> void {
            auto random = std::mt19937{11};
            auto spread = std::uniform_real_distribution<float>{10.0F, 11.0F};
            const auto near_ten = [&] -> double { return spread(random); };
            const auto beside = drawn(
                {
                    .name = "no window over the picture",
                    .large = {2, 5, 2, 2},
                    .weight = {3, 5, 1, 1},
                    .options = {.stride = {3, 3}, .padding = {0, 1}},
                },
                near_ten);
            const auto nothing = convolved(beside, role::second, float32, {}, order::dense);
            EXPECT_TRUE(std::ranges::all_of(*nothing.values<float>(),
                                            [](float slope) -> bool { return slope == 0.0F; }));

            const auto over_some = std::vector<outline>{
                {
                    .name = "one window of 49 over the picture",
                    .large = {2, 5, 1, 1},
                    .weight = {3, 5, 1, 1},
                    .options = {.padding = {3, 3}},
                },
                {
                    .name = "rows of 1,502 windows",
                    .large = {1, 2, 3, 1500},
                    .weight = {2, 2, 1, 3},
                    .options = {.padding = {1, 2}},
                },
            };
            for (const auto& outline : over_some) {
                SCOPED_TRACE(outline.name);
                const auto problem = drawn(outline, near_ten);
                const auto exact = solved(problem, role::second, {}).values;
                const auto slopes = convolved(problem, role::second, float32, {}, order::dense);
                EXPECT_LE(error_of(slopes, exact), 1.5e-7);
            }
        }

        auto check_overflow() -> void {
            auto random = std::mt19937{5};
            const auto one_tap = outline{.name = "one", .large = {1, 1, 4, 8}, .weight = {1, 1, 1, 1}};
            auto problem = drawn(one_tap, [&] -> double { return static_cast<double>(1 + (random() % 7)); });
            std::ranges::for_each(problem.small.values, [](double& value) -> void { value = 1e30; });
            std::ranges::for_each(problem.large.values, [](double& value) -> void { value *= 1e30; });
            for (const auto sign : {1.0, -1.0}) {
                std::ranges::for_each(problem.small.values, [&](double& value) -> void { value *= sign; });
                expect_equal(
                    convolved(problem, role::second, float32, {}, order::dense),
                    numbers(float32, {1, 1, 1, 1}, {sign * std::numeric_limits<double>::infinity()}));
            }
        }

        auto check_narrow_factors() -> void {
            constexpr auto infinity = std::numeric_limits<double>::infinity();
            struct rounding {
                ml::dtype narrow;
                std::vector<double> given;
                std::vector<double> becomes;
            };
            const auto roundings = std::array{
                rounding{
                    .narrow = float16,
                    .given = {8191, -8191, 2049, 2051, -2053, 0x3p-26},
                    .becomes = {8192, -8192, 2048, 2052, -2052, 0x3p-26},
                },
                rounding{
                    .narrow = bfloat16,
                    .given = {8191, -infinity, 257, 259, -261, 0x3p-26},
                    .becomes = {8192, -infinity, 256, 260, -260, 0x3p-26},
                },
                rounding{
                    .narrow = float8_e4m3,
                    .given = {8191, -8191, 17, 19, -21, 0x3p-4},
                    .becomes = {8192, -8192, 16, 20, -20, 0x3p-4},
                },
                rounding{
                    .narrow = float8_e5m2,
                    .given = {8191, -8191, 9, 11, -13, 0x3p-18},
                    .becomes = {8192, -8192, 8, 12, -12, 0x3p-18},
                },
                rounding{
                    .narrow = int8,
                    .given = {8191, -8191, 160, 224, -161, 192},
                    .becomes = {8128, -8128, 128, 256, -192, 192},
                },
            };
            for (const auto& [narrow, given, becomes] : roundings) {
                SCOPED_TRACE(ml::to_string(narrow));
                auto problem = drawn({.name = "one", .large = {1, 1, 1, 6}, .weight = {1, 1, 1, 1}},
                                     [] -> double { return 3; });
                problem.options.multiply_in = narrow;
                problem.large.values = given;
                auto expected = becomes;
                std::ranges::for_each(expected, [](double& value) -> void { value *= 3; });
                expect_equal(convolved(problem, role::result, float32, {}, order::dense),
                             numbers(float32, {1, 1, 1, 6}, expected));

                if (narrow != bfloat16) {
                    problem.large.values[2] = infinity;
                    const auto none = *ml::convert(
                        convolved(problem, role::result, float32, {1}, order::turned).view(), float64);
                    EXPECT_TRUE(std::ranges::all_of(*none.values<double>(),
                                                    [](double value) -> bool { return std::isnan(value); }));
                }
            }
        }
    };

    TEST_F(ml_cpu_convolutions, every_target_is_the_sum_of_its_products_in_every_dtype) {
        for (const auto& outline : outlines()) {
            SCOPED_TRACE(outline.name);
            for (const auto dtype :
                 {float32, float64, float16, bfloat16, int8, uint8, float8_e4m3, float8_e5m2}) {
                SCOPED_TRACE(ml::to_string(dtype));
                check_whole_numbers(outline, dtype);
            }
            check_normal_numbers(outline);
        }
        check_windows_beside_the_picture();
        check_overflow();
        check_narrow_factors();
    }
} // namespace
