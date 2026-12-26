#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/kernels/matmul.hpp"
#include "rei/ml/backend/gpu/kernels/matrices.hpp"
#include "rei/ml/backend/gpu/matrices.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/rules.hpp"
#include "rei/ml/backend/gpu/steps.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/vk/device.hpp"
#include "rei/ml/backend/vk/shaders.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/products.hpp"
#include "rei/ml/tests/support.hpp"
#include "rei/ml/tests/tensors.hpp"

namespace ml = rei::ml;

namespace {
    namespace backend = ml::backend;
    namespace kernels = ml::backend::kernels;
    using ml::tests::tensor_of;
    using ml::tests::products::exact_range_of;
    using ml::tests::products::extents;
    using ml::tests::products::problem_of;
    using ml::tests::products::turned;

    class ml_vk_matmul : public ml::tests::engines {
      protected:
        [[nodiscard]] auto product_with(const backend::facts& facts, const ml::tensor& left,
                                        const ml::tensor& right, bool turns_right) const
            -> std::vector<std::byte> {
            const auto product =
                ml::matmul(left, turns_right ? ml::transpose(right, {1, 0}) : ml::array{right});

            return bytes_recorded(facts, std::array{left, right}, product,
                                  [&](backend::recorder& recorder, std::vector<backend::tensor> operands,
                                      const backend::tensor& result) -> backend::recorded {
                                      if (turns_right) {
                                          std::ranges::reverse(operands[1].extents);
                                          std::ranges::reverse(operands[1].storage.strides);
                                      }

                                      return backend::choose(facts, product)
                                          .and_then([&](const backend::choice& choice) -> backend::recorded {
                                              return backend::record(recorder, ml::detail::nodes::matmul{},
                                                                     choice, operands, result);
                                          });
                                  });
        }
    };

    TEST_F(ml_vk_matmul, a_product_is_right_on_a_device_with_less) {
        constexpr auto first_with_full_subgroups = 0x00010600U;
        const auto plain =
            backend::vk::module_of("matmul", std::to_underlying(kernels::matmul::variant::float32));
        ASSERT_TRUE(plain) << plain.error();
        EXPECT_GE((*plain)[1], first_with_full_subgroups);

        make_engine();
        if (!ready()) {
            return;
        }

        const auto whole = backend::vk::device::make(device(), {})->facts();
        auto least = whole;
        least.shared_memory = 16384;
        least.threads_of_a_group = 128;
        auto smallest = whole;
        smallest.lanes.max = smallest.lanes.min;
        smallest.shared_memory = 32768;
        auto unpinned = whole;
        unpinned.lanes = {.min = 8, .max = 32};
        for (const auto& [name, facts] : {
                 std::pair{"the least that Vulkan promises", least},
                 std::pair{"the fewest lanes", smallest},
                 std::pair{"lanes that cannot be chosen", unpinned},
             }) {
            for (const auto& size : {
                     extents{.rows = 13, .inner = 263, .columns = 70},
                     extents{.rows = 300, .inner = 71, .columns = 301},
                 }) {
                const auto [rows, inner, columns] = size;
                SCOPED_TRACE(std::format("{}: {} x {} x {}", name, rows, inner, columns));
                const auto exact = problem_of(size, exact_range_of(ml::dtype::float32));
                const auto left = tensor_of(ml::dtype::float32, {rows, inner}, exact.left);
                const auto right = tensor_of(ml::dtype::float32, {inner, columns}, exact.right);
                const auto right_turned =
                    tensor_of(ml::dtype::float32, {columns, inner}, turned(exact.right, inner, columns));
                const auto expected = tensor_of(ml::dtype::float32, {rows, columns}, exact.product);

                EXPECT_TRUE(std::ranges::equal(product_with(facts, left, right, false), expected.bytes()));
                EXPECT_TRUE(
                    std::ranges::equal(product_with(facts, left, right_turned, true), expected.bytes()));
            }
        }
    }

    TEST_F(ml_vk_matmul, a_sum_that_subgroups_share_is_right) {
        constexpr auto five_parts = extents{.rows = 48, .inner = 80, .columns = 70};
        static constexpr auto tilings = std::array{
            backend::product_tiling{
                .variant = std::to_underlying(kernels::matrices::variant::float16_8_split),
                .dtype = ml::dtype::float16,
                .total = ml::dtype::float32,
                .side = 8,
                .tiles = {.rows = 2, .columns = 4, .inner = 2},
                .lanes = 8,
                .most_splits = 8,
                .enough_subgroups = 64,
            },
        };

        make_engine();
        if (!ready()) {
            return;
        }
        auto facts = backend::vk::device::make(device(), {})->facts();
        if (!backend::multiplies(facts, 8, ml::dtype::float16, ml::dtype::float32, ml::dtype::float16)) {
            GTEST_SKIP() << "the device lists no 8 by 8 matrices of float16";
        }

        facts.rules.products = tilings;
        const auto [rows, inner, columns] = five_parts;
        const auto exact = problem_of(five_parts, exact_range_of(ml::dtype::float16));
        const auto left = tensor_of(ml::dtype::float16, {rows, inner}, exact.left);
        const auto right_turned =
            tensor_of(ml::dtype::float16, {columns, inner}, turned(exact.right, inner, columns));
        const auto expected = tensor_of(ml::dtype::float16, {rows, columns}, exact.product);
        const auto product = ml::matmul(left, ml::transpose(right_turned, {1, 0}));
        EXPECT_EQ(backend::choose(facts, ml::detail::nodes::matmul{}, product)->path, ml::path::hardware);
        EXPECT_TRUE(std::ranges::equal(product_with(facts, left, right_turned, true), expected.bytes()));
    }
} // namespace
