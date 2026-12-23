#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <optional>
#include <ranges>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    using gpu::vk::feature;

    struct figures {
        std::array<std::uint64_t, 4> extents{};
        std::vector<double> values{};
    };

    struct problem {
        bool is_transposed{false};
        ml::convolution_options options{};
        figures value{};
        figures weight{};
        std::optional<std::vector<double>> bias{};
        figures result{};
    };

    class ml_convolution : public ml::tests::engines {
      private:
        static auto _numbers_of(const ml::tensor_view& tensor) -> std::vector<double> {
            if (const auto bytes = tensor.values<std::int8_t>()) {
                return std::ranges::to<std::vector<double>>(*bytes);
            }

            return std::ranges::to<std::vector<double>>(*tensor.values<std::int16_t>());
        }

        static auto _figures_of(const std::string& name) -> figures {
            const auto& tensor = reference().find(name)->get();

            auto result = figures{.values = _numbers_of(tensor)};
            std::ranges::copy(tensor.shape().extents(), result.extents.begin());

            return result;
        }

        static auto _array_of(ml::dtype dtype, const figures& given) -> ml::array {
            const auto [pictures, channels, rows, columns] = given.extents;
            return numbers<double>(dtype, {pictures, channels, rows, columns}, given.values);
        }

        static auto _part_of_a_larger_one(ml::dtype dtype, const figures& given) -> ml::array {
            constexpr auto anything = 99.0;
            const auto [pictures, channels, rows, columns] = given.extents;
            const auto shape = ml::shape{columns + 2, rows + 2, channels + 2, pictures + 2};
            const auto strides = *shape.strides();

            auto values = std::vector<double>(*shape.elements(), anything);
            for (const auto [i, value] : std::views::zip(std::views::iota(0uz), given.values)) {
                const auto column = (i % columns) + 1;
                const auto row = (i / columns % rows) + 1;
                const auto channel = (i / columns / rows % channels) + 1;
                const auto picture = (i / columns / rows / channels) + 1;
                values[(column * strides[0]) + (row * strides[1]) + (channel * strides[2]) + picture] = value;
            }

            auto result = ml::transpose(numbers<double>(dtype, shape, values), {3, 2, 1, 0});
            for (auto axis = 0; axis < 4; axis++) {
                result = ml::slice(result, axis, {.begin = 1, .end = 1 + given.extents[axis]});
            }

            return result;
        }

      protected:
        static auto problem_of(std::uint32_t index) -> problem {
            const auto name = std::format("convolve.{}", index);
            const auto given = reference().find(name + ".options");
            const auto options = *given->get().values<std::uint32_t>();

            auto result = problem{
                .is_transposed = options[7] == 1,
                .options =
                    {
                        .stride = {options[0], options[1]},
                        .padding = {options[2], options[3]},
                        .dilation = {options[4], options[5]},
                        .groups = options[6],
                    },
                .value = _figures_of(name + ".value"),
                .weight = _figures_of(name + ".weight"),
                .result = _figures_of(name + ".result"),
            };
            if (const auto bias = reference().find(name + ".bias")) {
                result.bias = _numbers_of(bias->get());
            }

            return result;
        }

        auto check(ml::dtype dtype, const problem& problem, ml::path path) const -> void {
            const auto bias = problem.bias.transform([&](const std::vector<double>& values) -> ml::array {
                return numbers<double>(dtype, {values.size()}, values);
            });
            const auto expected = rounded<double>(dtype, problem.result.values);

            for (const auto& [name, value, weight] : {
                     std::tuple{"dense", _array_of(dtype, problem.value), _array_of(dtype, problem.weight)},
                     std::tuple{"a part of a turned value", _part_of_a_larger_one(dtype, problem.value),
                                _array_of(dtype, problem.weight)},
                     std::tuple{"a part of a turned weight", _array_of(dtype, problem.value),
                                _part_of_a_larger_one(dtype, problem.weight)},
                 }) {
                SCOPED_TRACE(name);
                const auto result = problem.is_transposed
                                        ? ml::convolve_transposed(value, weight, bias, problem.options)
                                        : ml::convolve(value, weight, bias, problem.options);
                EXPECT_EQ(engine().path(result), path);

                const auto read = this->read<double>(result);
                ASSERT_EQ(read.size(), expected.size());
                const auto wrong = std::ranges::mismatch(read, expected);
                EXPECT_TRUE(wrong.in1 == read.end()) << "element " << wrong.in1 - read.begin() << " is "
                                                     << *wrong.in1 << " and not " << *wrong.in2;
            }
        }
    };

    TEST_F(ml_convolution, whole_numbers_equal_pytorch_in_every_dtype) {
        make_engine({feature::cooperative_matrix_khr});
        if (!ready()) {
            return;
        }

        for (auto index = 0U; index < 10; index++) {
            const auto problem = problem_of(index);
            for (const auto dtype :
                 {ml::dtype::float32, ml::dtype::float16, ml::dtype::bfloat16, ml::dtype::float64}) {
                SCOPED_TRACE(std::format("case {} in {}", index, dtype));
                check(dtype, problem, ml::path::generic);
            }
        }
    }
} // namespace
