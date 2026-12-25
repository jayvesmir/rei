#include <cstdint>
#include <source_location>

#include "gtest/gtest.h"

#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/scatter.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/tests/checks.hpp"

namespace ml = rei::ml;

namespace {
    using ml::detail::operation;
    namespace nodes = ml::detail::nodes;

    class ml_scatter : public ml::tests::checks {};

    TEST_F(ml_scatter, how_a_slope_is_added_up_follows_from_the_table_and_the_indices) {
        const auto facts = ml::backend::facts{
            .adds_int64 = true,
            .adds_float32 = true,
            .largest_buffer = 800,
        };
        const auto chosen = [&](std::uint64_t rows, std::uint64_t count) -> ml::backend::chosen {
            const auto indices = ml::full({count}, 0, ml::dtype::int32);
            const auto added =
                operation::make(nodes::take{.target = nodes::role::first}, {ml::full({count}, 1), indices},
                                ml::dtype::float32, {rows}, std::source_location::current());
            return ml::backend::choose(facts, nodes::take{.target = nodes::role::first}, added);
        };
        EXPECT_EQ(chosen(100, 200)->path, ml::path::hardware);
        EXPECT_EQ(chosen(101, 200)->path, ml::path::generic);
        EXPECT_TRUE(has_error(chosen(1, 201), ml::error_code::too_large));
    }

    TEST_F(ml_scatter, how_a_slope_of_a_picture_is_added_up_follows_from_the_facts) {
        auto facts = ml::backend::facts{
            .adds_int64 = true,
            .adds_float32 = true,
            .largest_buffer = 800,
        };
        const auto chosen = [&](std::uint64_t elements) -> ml::backend::summing {
            return *ml::backend::choose_summing(facts, "", ml::dtype::float32, elements, 200);
        };
        EXPECT_EQ(chosen(100), ml::backend::summing::whole);
        EXPECT_EQ(chosen(101), ml::backend::summing::floating);
        const auto refused = ml::backend::choose_summing(facts, "a sum", ml::dtype::float32, 1, 201);
        EXPECT_TRUE(has_error(refused, ml::error_code::too_large));
        facts.adds_int64 = false;
        EXPECT_EQ(chosen(100), ml::backend::summing::floating);
    }
} // namespace
