#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/backend/cpu/pictures.hpp"
#include "rei/ml/backend/cpu/tests/support.hpp"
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
    using cpu::tests::placed;
    using nodes::role;

    using enum ml::dtype;

    using pixels_of = std::vector<double>;
    using size = std::array<std::uint64_t, 2>;

    constexpr auto planes = std::uint64_t{6};
    constexpr auto no_number = std::numeric_limits<double>::quiet_NaN();
    constexpr auto infinity = std::numeric_limits<double>::infinity();

    auto picture(ml::dtype dtype, const size& size, const pixels_of& values) -> ml::tensor {
        return numbers(dtype, {2, 3, size[0], size[1]}, values);
    }

    auto whole_numbers(std::mt19937& random, std::uint64_t count, std::uint32_t most) -> pixels_of {
        auto values = pixels_of(count);
        std::ranges::generate(values, [&] -> double { return static_cast<double>(random() % most) - 3; });
        return values;
    }

    auto values_of(const ml::tensor& tensor) -> pixels_of {
        const auto wide = *ml::convert(tensor.view(), float64);
        const auto values = *wide.values<double>();
        return {values.begin(), values.end()};
    }

    struct tap {
        std::size_t onto;
        std::size_t from;
        double weight;
    };

    auto taps_along(std::uint64_t given, std::uint64_t made) -> std::vector<tap> {
        const auto ratio = static_cast<double>(given) / static_cast<double>(made);
        const auto last = static_cast<double>(given - 1);
        auto taps = std::vector<tap>{};
        for (auto i = 0uz; i < made; i++) {
            const auto position = std::clamp(((static_cast<double>(i) + 0.5) * ratio) - 0.5, 0.0, last);
            const auto part = position - std::floor(position);
            const auto corner = static_cast<std::size_t>(position);
            taps.push_back({.onto = i, .from = corner, .weight = 1 - part});
            if (part > 0) {
                taps.push_back({.onto = i, .from = corner + 1, .weight = part});
            }
        }

        return taps;
    }

    class ml_cpu_pictures : public cpu::tests::every_unit {
      protected:
        template <typename NodeType>
        auto expect_pixels(const NodeType& node, const std::vector<ml::tensor>& inputs,
                           const ml::tensor& expected, double error = 0) -> void {
            for (const auto lie : every_order) {
                SCOPED_TRACE(std::format("{} in the order {}", expected.dtype(), std::to_underlying(lie)));
                auto given = std::vector<placed>{};
                for (const auto& input : inputs) {
                    given.emplace_back(input, lie);
                }
                const ml::tensor found = computed(node, given, expected.dtype(), expected.shape(), lie);
                const auto pixels = values_of(found);
                const auto wanted = values_of(expected);
                for (auto i = 0uz; i < pixels.size(); i++) {
                    const auto is_right = std::isnan(pixels[i]) ? std::isnan(wanted[i])
                                                                : std::abs(pixels[i] - wanted[i]) <= error;
                    ASSERT_TRUE(is_right) << "pixel " << i << " is " << pixels[i] << " and not " << wanted[i];
                }
            }
        }

        auto check_pools(std::mt19937& random, ml::dtype dtype, nodes::max_pool node, const size& given)
            -> void {
            SCOPED_TRACE(std::format("windows of {}, {} apart, over {}", node.window, node.stride, given));
            const auto along = [&](std::size_t axis) -> std::uint64_t {
                return ((given[axis] + (2 * std::uint64_t{node.padding[axis]}) - node.window[axis]) /
                        node.stride[axis]) +
                       1;
            };
            const auto made = size{along(0), along(1)};
            const auto pixels = given[0] * given[1];
            const auto windows = made[0] * made[1];
            auto values = whole_numbers(random, planes * pixels, 4);
            std::ranges::fill_n(values.begin(), 3 * given[1], no_number);
            values[(2 * pixels) + 9] = no_number;
            const auto slopes = whole_numbers(random, planes * windows, 30);
            const auto others = whole_numbers(random, planes * pixels, 30);

            auto largest = pixels_of(planes * windows, no_number);
            auto shares = pixels_of(planes * pixels);
            auto means = pixels_of(planes * windows);
            for (auto window = 0uz; window < largest.size(); window++) {
                auto inside = std::vector<std::size_t>{};
                for (auto pixel = 0uz; pixel < pixels; pixel++) {
                    const auto down =
                        (pixel / given[1]) + node.padding[0] - (window % windows / made[1] * node.stride[0]);
                    const auto across =
                        (pixel % given[1]) + node.padding[1] - (window % made[1] * node.stride[1]);
                    if (down < node.window[0] && across < node.window[1]) {
                        inside.push_back((window / windows * pixels) + pixel);
                    }
                }
                for (const auto pixel : inside) {
                    largest[window] = std::fmax(largest[window], values[pixel]);
                }
                std::erase_if(inside,
                              [&](std::size_t pixel) -> bool { return values[pixel] != largest[window]; });
                for (const auto pixel : inside) {
                    shares[pixel] += slopes[window] / static_cast<double>(inside.size());
                    means[window] += others[pixel];
                }
                means[window] /= static_cast<double>(inside.size());
            }

            const auto value = picture(dtype, given, values);
            const auto slope = picture(dtype, made, slopes);
            expect_pixels(node, {value}, picture(dtype, made, largest));
            node.target = role::first;
            expect_pixels(node, {slope, value}, picture(dtype, given, shares));
            node.target = role::second;
            expect_pixels(node, {picture(dtype, given, others), value}, picture(dtype, made, means));
        }

        auto check_resizing(std::mt19937& random, ml::dtype dtype, const size& given, const size& made)
            -> void {
            SCOPED_TRACE(std::format("{} to {}", given, made));
            const auto rows = taps_along(given[0], made[0]);
            const auto columns = taps_along(given[1], made[1]);
            const auto values = whole_numbers(random, planes * given[0] * given[1], 9);
            const auto slopes = whole_numbers(random, planes * made[0] * made[1], 9);
            auto resized = pixels_of(slopes.size());
            auto spread = pixels_of(values.size());
            for (auto plane = 0uz; plane < planes; plane++) {
                for (const auto& down : rows) {
                    for (const auto& across : columns) {
                        const auto from = (((plane * given[0]) + down.from) * given[1]) + across.from;
                        const auto onto = (((plane * made[0]) + down.onto) * made[1]) + across.onto;
                        resized[onto] += values[from] * down.weight * across.weight;
                        spread[from] += slopes[onto] * down.weight * across.weight;
                    }
                }
            }

            const auto is_exact = made[1] % 2 == 0;
            const auto close = ml::bits(dtype) == 16 ? 0x1p-4 : 0x1p-16;
            const auto error = is_exact ? 0 : close;
            expect_pixels(nodes::resize{role::result}, {picture(dtype, given, values)},
                          picture(dtype, made, resized), error);
            expect_pixels(nodes::resize{role::first}, {picture(dtype, made, slopes)},
                          picture(dtype, given, spread), error);
        }

        auto check_samples(std::mt19937& random, ml::dtype dtype) -> void {
            constexpr auto given = size{4, 5};
            constexpr auto made = size{6, 7};
            constexpr auto pixels = given[0] * given[1];
            constexpr auto places = made[0] * made[1];
            const auto values = whole_numbers(random, planes * pixels, 9);
            const auto slopes = whole_numbers(random, planes * places, 9);
            auto positions = pixels_of(4 * places);
            std::ranges::generate(positions,
                                  [&] -> double { return (static_cast<double>(random() % 25) / 4) - 1; });
            const auto special =
                std::array{no_number, std::copysign(no_number, -1.0), infinity, -infinity, 1e30, -0.0};
            std::ranges::copy(special, positions.begin());
            std::ranges::copy(special, positions.begin() + places + special.size());

            const auto within = [](double wanted, std::uint64_t size) -> double {
                const auto last = static_cast<double>(size - 1);
                if (std::isnan(wanted)) {
                    return std::signbit(wanted) ? 0 : last;
                }
                return std::clamp(wanted, 0.0, last);
            };
            const auto side_of = [](double offset, double position, std::uint64_t size) -> double {
                const auto is_edge = position == 0 || position == static_cast<double>(size - 1);
                if (is_edge || offset <= -1 || offset > 1) {
                    return 0;
                }
                return offset > 0 ? 1 : -1;
            };
            auto sampled = pixels_of(slopes.size());
            auto scattered = pixels_of(values.size());
            auto pulled = pixels_of(positions.size());
            for (auto i = 0uz; i < slopes.size(); i++) {
                const auto plane = i / places;
                const auto place = (plane / 3 * 2 * places) + (i % places);
                const auto column = within(positions[place], given[1]);
                const auto row = within(positions[place + places], given[0]);
                for (auto pixel = 0uz; pixel < pixels; pixel++) {
                    const auto across = static_cast<double>(pixel % given[1]) - column;
                    const auto down = static_cast<double>(pixel / given[1]) - row;
                    const auto along_row = std::max(1 - std::abs(across), 0.0);
                    const auto along_column = std::max(1 - std::abs(down), 0.0);
                    const auto from = (plane * pixels) + pixel;
                    sampled[i] += values[from] * along_row * along_column;
                    scattered[from] += slopes[i] * along_row * along_column;

                    const auto slope = slopes[i] * values[from];
                    pulled[place] += slope * side_of(across, column, given[1]) * along_column;
                    pulled[place + places] += slope * side_of(down, row, given[0]) * along_row;
                }
            }

            const auto value = picture(dtype, given, values);
            const auto slope = picture(dtype, made, slopes);
            const auto place = numbers(float32, {2, 2, made[0], made[1]}, positions);
            expect_pixels(nodes::sample{role::result}, {value, place}, picture(dtype, made, sampled));
            expect_pixels(nodes::sample{role::first}, {slope, place}, picture(dtype, given, scattered));
            expect_pixels(nodes::sample{role::second}, {slope, value, place},
                          numbers(float32, {2, 2, made[0], made[1]}, pulled));
        }
    };

    TEST_F(ml_cpu_pictures, windows_sizes_and_positions_read_and_spread_the_pixels_written_out_here) {
        auto random = std::mt19937{9};
        for (const auto dtype : {float32, float64, float16, bfloat16}) {
            SCOPED_TRACE(ml::to_string(dtype));
            using pair = std::array<std::uint32_t, 2>;
            const auto check = [&](const pair& window, const pair& stride, const pair& padding,
                                   const size& given) -> void {
                check_pools(random, dtype,
                            {
                                .target = role::result,
                                .window = window,
                                .stride = stride,
                                .padding = padding,
                            },
                            given);
            };
            check({3, 2}, {2, 1}, {1, 1}, {7, 6});
            check({2, 3}, {1, 2}, {0, 1}, {7, 6});
            check({2, 2}, {2, 2}, {0, 0}, {56, 50});
            check({48, 56}, {1, 1}, {1, 2}, {52, 62});
            check_resizing(random, dtype, {6, 8}, {12, 32});
            check_resizing(random, dtype, {16, 8}, {4, 8});
            check_resizing(random, dtype, {1, 1}, {3, 2});
            check_resizing(random, dtype, {5, 4}, {9, 3});
            check_samples(random, dtype);
        }
    }
} // namespace
