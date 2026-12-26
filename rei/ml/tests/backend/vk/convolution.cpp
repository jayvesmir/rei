#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/kernels/unfold.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/rules.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/vk/device.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;

namespace {
    namespace backend = ml::backend;
    namespace nodes = ml::detail::nodes;
    namespace unfold = ml::backend::kernels::unfold;

    class ml_vk_convolution : public ml::tests::engines {
      protected:
        static auto drawn(std::mt19937& random, const ml::shape& shape) -> ml::tensor {
            auto tensor = *ml::tensor::make(ml::dtype::float32, shape);
            for (auto& value : *tensor.values<float>()) {
                value = static_cast<float>(random() % 7) + 1;
            }

            return tensor;
        }

        [[nodiscard]] auto laid_out(const backend::facts& facts, std::span<const ml::tensor> given,
                                    const ml::array& made) const -> std::vector<float> {
            const auto& node = std::get<nodes::convolve>(ml::detail::operation::of(made).node());
            const auto choice = backend::choice{
                .kernel = "unfold",
                .path = ml::path::hardware,
                .variant = std::to_underlying(unfold::variant::bits32),
            };
            const auto bytes =
                bytes_recorded(facts, given, made,
                               [&](backend::recorder& recorder, std::span<const backend::tensor> operands,
                                   const backend::tensor& result) -> backend::recorded {
                                   return backend::record(recorder, node, choice, operands, result);
                               });

            auto values = std::vector<float>(bytes.size() / sizeof(float));
            std::memcpy(values.data(), bytes.data(), bytes.size());
            return values;
        }
    };

    TEST_F(ml_vk_convolution, products_of_laid_out_taps_equal_the_direct_sums) {
        struct outline {
            std::string_view name;
            ml::shape value;
            ml::shape weight;
            ml::convolution_options options{};
        };
        const auto outlines = std::array{
            outline{
                .name = "a sheet for each picture",
                .value = {3, 2, 9, 17},
                .weight = {16, 2, 3, 3},
                .options = {.stride = {2, 2}},
            },
            outline{
                .name = "all pictures on one sheet",
                .value = {3, 5, 9, 9},
                .weight = {16, 5, 3, 2},
                .options = {.stride = {2, 3}, .padding = {1, 0}, .dilation = {1, 2}},
            },
            outline{
                .name = "one picture that fills its sheet",
                .value = {1, 64, 8, 8},
                .weight = {16, 64, 1, 1},
            },
        };

        make_engine({}, {.matrices = ml::matrix_units::never});
        if (!ready()) {
            return;
        }

        auto facts = backend::vk::device::make(device(), {})->facts();
        for (const auto& [portions, most_bytes] : {
                 std::pair{"at once", std::uint64_t{1} << 20U},
                 std::pair{"one by one", std::uint64_t{1}},
             }) {
            const auto rule_of = [&](nodes::role target) -> backend::unfolding {
                return {
                    .target = target,
                    .fewest_stride = 1,
                    .fewest_outputs = 1,
                    .most_bytes = most_bytes,
                };
            };
            const auto unfoldings = std::array{
                rule_of(nodes::role::result),
                rule_of(nodes::role::first),
                rule_of(nodes::role::second),
            };
            facts.rules.unfoldings = unfoldings;

            for (const auto& given : outlines) {
                SCOPED_TRACE(std::format("{}, pictures {}", given.name, portions));
                auto random = std::mt19937{7};
                auto value = drawn(random, given.value);
                value.values<float>()->back() = std::numeric_limits<float>::infinity();
                const auto weight = drawn(random, given.weight);
                const auto pictures = ml::array{value};
                const auto factor = ml::array{weight};
                const auto made = ml::convolve(pictures, factor, std::nullopt, given.options);
                auto slope = drawn(random, made.shape());
                const auto positions = made.shape().extents()[2] * made.shape().extents()[3];
                slope.values<float>()->last(positions)[positions / 2] =
                    std::numeric_limits<float>::infinity();
                const auto slopes = ml::gradients(ml::sum(made * ml::array{slope}), {pictures, factor});

                EXPECT_EQ(laid_out(facts, std::array{value, weight}, made), values_of<float>(made));
                EXPECT_EQ(laid_out(facts, std::array{slope, weight}, slopes[0]), values_of<float>(slopes[0]));
                EXPECT_EQ(laid_out(facts, std::array{slope, value}, slopes[1]), values_of<float>(slopes[1]));
            }
        }
    }
} // namespace
