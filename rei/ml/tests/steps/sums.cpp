#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <ranges>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/array.hpp"
#include "rei/ml/backend/chains.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/places.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/sums.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/checks.hpp"

namespace ml = rei::ml;

namespace {
    namespace backend = ml::backend;
    using ml::detail::operation;

    struct sum_case {
        std::string_view name;
        std::vector<bool> turned;
        std::function<auto()->ml::array> made;
    };

    struct ending {
        std::string_view name;
        std::vector<std::size_t> sums;
        std::function<auto()->ml::array> made;
    };

    class ml_sums : public ml::tests::checks {
      protected:
        static auto leaf(const ml::shape& shape) -> ml::array {
            return ml::array{*ml::tensor::make(ml::dtype::float32, shape)};
        }

        static auto product() -> ml::array { return ml::matmul(leaf({4, 7}), leaf({7, 5})); }
        static auto turned_product() -> ml::array {
            return ml::transpose(ml::matmul(leaf({5, 7}), leaf({7, 4})), {1, 0});
        }

        static auto joined(const ml::array& result, const backend::sum_rule& takes) -> backend::plan {
            auto plan = backend::plan_of({&result, 1});
            backend::join_sums(plan, takes);
            backend::join_chains(plan, {.axes = 4, .inputs = 8, .steps = 16});

            return plan;
        }

        static auto everything([[maybe_unused]] const ml::array& product) -> bool { return true; }
    };

    TEST_F(ml_sums, products_that_only_their_sum_reads_are_added_up_in_one_step) {
        const auto cases = std::vector<sum_case>{
            {
                .name = "two products",
                .turned = {false, false},
                .made = [] -> ml::array { return product() + product(); },
            },
            {
                .name = "on both sides, some turned",
                .turned = {false, true, true, false},
                .made = [] -> ml::array {
                    return (product() + turned_product()) + (turned_product() + product());
                },
            },
            {
                .name = "a sum that is turned as a whole",
                .turned = {true, false, false},
                .made = [] -> ml::array {
                    const auto wide = ml::matmul(leaf({5, 7}), leaf({7, 4}));
                    const auto twice = ml::transpose(ml::matmul(leaf({4, 3}), leaf({3, 5})), {1, 0});
                    return ml::transpose(wide + twice, {1, 0}) + product();
                },
            },
            {
                .name = "stacks",
                .turned = {true, false},
                .made = [] -> ml::array {
                    const auto wide = ml::matmul(leaf({3, 5, 7}), leaf({3, 7, 4}));
                    return ml::transpose(wide, {0, 2, 1}) + ml::matmul(leaf({3, 4, 2}), leaf({3, 2, 5}));
                },
            },
        };
        for (const auto& [name, turned, made] : cases) {
            SCOPED_TRACE(name);
            const auto sum = made();
            const auto plan = joined(sum, &everything);
            const auto& last = plan.steps.back();
            ASSERT_TRUE(last.sum);
            EXPECT_FALSE(last.chain);
            EXPECT_EQ(*last.sum | std::views::transform(&backend::product::is_turned) |
                          std::ranges::to<std::vector>(),
                      turned);

            auto factors = std::vector<std::size_t>{};
            for (const auto& [index, is_turned] : *last.sum) {
                EXPECT_TRUE(plan.steps[index].is_replaced);
                for (const auto& factor : operation::of(plan.order[index]).inputs()) {
                    factors.push_back(plan.index_of(factor));
                }
            }
            EXPECT_EQ(last.reads, factors);

            const auto steps = backend::explained(plan);
            ASSERT_EQ(steps.size(), 1U);
            EXPECT_EQ(steps.front().operation, "matmul");
            EXPECT_EQ(std::ranges::count(steps.front().fused, "matmul"), std::ssize(turned) - 1);
            EXPECT_EQ(steps.front().fused.back(), "add");
        }
    }

    TEST_F(ml_sums, what_ends_a_sum_of_products) {
        const auto held = product();
        const auto cases = std::vector<ending>{
            {
                .name = "nothing",
                .sums = {64},
                .made = [] -> ml::array {
                    return std::ranges::fold_left(std::views::iota(0, 63), product(),
                                                  [](const ml::array& sum, std::int32_t) -> ml::array {
                                                      return turned_product() + sum;
                                                  });
                },
            },
            {
                .name = "a product that somebody holds",
                .sums = {2},
                .made = [&] -> ml::array { return (held + product()) + (product() + product()); },
            },
            {
                .name = "a sum that is read twice",
                .sums = {2},
                .made = [] -> ml::array {
                    const auto sum = product() + product();
                    return (sum + product()) * sum;
                },
            },
            {
                .name = "a product that is read twice",
                .sums = {},
                .made = [] -> ml::array {
                    const auto read_twice = product();
                    return read_twice + read_twice;
                },
            },
            {
                .name = "another summand",
                .sums = {2},
                .made = [] -> ml::array { return (product() + product()) + leaf({4, 5}); },
            },
            {
                .name = "one product and another summand",
                .sums = {},
                .made = [] -> ml::array { return product() + leaf({4, 5}); },
            },
            {
                .name = "a difference",
                .sums = {},
                .made = [] -> ml::array { return product() - product(); },
            },
            {
                .name = "a stack that is turned along its layers",
                .sums = {},
                .made = [] -> ml::array {
                    const auto turned =
                        ml::transpose(ml::matmul(leaf({3, 4, 7}), leaf({3, 7, 5})), {1, 0, 2});
                    return turned + ml::matmul(leaf({4, 3, 7}), leaf({4, 7, 5}));
                },
            },
            {
                .name = "a type that the rule does not take",
                .sums = {},
                .made = [] -> ml::array {
                    const auto half = [] -> ml::array {
                        return ml::matmul(ml::full({4, 7}, 1, ml::dtype::float16),
                                          ml::full({7, 5}, 1, ml::dtype::float16));
                    };
                    return half() + half();
                },
            },
        };
        for (const auto& [name, sums, made] : cases) {
            SCOPED_TRACE(name);
            const auto plan = joined(made(), [](const ml::array& product) -> bool {
                return product.dtype() == ml::dtype::float32;
            });
            auto found = std::vector<std::size_t>{};
            for (const auto& step : plan.steps) {
                if (step.sum) {
                    EXPECT_FALSE(step.is_replaced || step.chain);
                    found.push_back(step.sum->size());
                }
            }
            EXPECT_EQ(found, sums);
        }
    }

    TEST_F(ml_sums, a_sum_is_never_written_over_a_factor) {
        const auto side = std::uint64_t{512};
        const auto sum = [&] -> ml::array {
            const auto factor = ml::tanh(leaf({side, side}));
            const auto other = ml::tanh(leaf({side, side}));
            return ml::matmul(factor, leaf({side, side})) + ml::matmul(leaf({side, side}), other);
        }();
        const auto plan = joined(sum, &everything);
        const auto memory = backend::plan_memory(plan, {.bound = 1U << 24U, .allocated = 1U << 24U});
        ASSERT_TRUE(memory) << memory.error();
        for (const auto read : plan.steps.back().reads) {
            EXPECT_NE(memory->places[read]->region, memory->places.back()->region);
        }
    }
} // namespace
