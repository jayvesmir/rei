#pragma once

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/tests.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/vk/detail/facts.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/plan.hpp"
#include "rei/ml/vk/detail/recording.hpp"
#include "rei/ml/vk/engine.hpp"

namespace rei::ml::tests {
    inline auto square_matrix(std::uint32_t side, gpu::vk::component_type left, gpu::vk::component_type right,
                              gpu::vk::component_type total) -> gpu::vk::cooperative_matrix_properties {
        return {
            .rows = side,
            .columns = side,
            .inner = side,
            .left = left,
            .right = right,
            .addend = total,
            .result = total,
            .saturating = false,
            .scope = gpu::vk::scope::subgroup,
        };
    }

    inline auto square_matrix(std::uint32_t side, gpu::vk::component_type element,
                              gpu::vk::component_type total) -> gpu::vk::cooperative_matrix_properties {
        return square_matrix(side, element, element, total);
    }

    inline auto facts_listing(const std::vector<gpu::vk::cooperative_matrix_properties>& matrices,
                              std::initializer_list<gpu::vk::feature> withheld = {}) -> vk::detail::facts {
        auto features = vk::engine::features();
        std::erase_if(features, [&](gpu::vk::feature feature) -> bool {
            return std::ranges::contains(withheld, feature);
        });

        return vk::detail::facts_of(features, matrices);
    }

    inline auto rdna4(std::initializer_list<gpu::vk::feature> withheld = {}) -> vk::detail::facts {
        using gpu::vk::component_type;

        auto listed = std::vector<gpu::vk::cooperative_matrix_properties>{};
        for (const auto left : {component_type::float8_e4m3, component_type::float8_e5m2}) {
            for (const auto right : {component_type::float8_e4m3, component_type::float8_e5m2}) {
                listed.push_back(square_matrix(16, left, right, component_type::float32));
            }
        }
        for (const auto left : {component_type::uint8, component_type::sint8}) {
            for (const auto right : {component_type::uint8, component_type::sint8}) {
                listed.push_back(square_matrix(16, left, right, component_type::uint32));
                listed.push_back(square_matrix(16, left, right, component_type::sint32));
                listed.push_back(square_matrix(16, left, right, component_type::sint32));
                listed.back().saturating = true;
            }
        }
        for (const auto element : {component_type::float16, component_type::bfloat16}) {
            listed.push_back(square_matrix(16, element, element));
            listed.push_back(square_matrix(16, element, component_type::float32));
        }

        auto facts = facts_listing(listed, withheld);
        facts.lanes = {.min = 32, .max = 64, .selectable = true};
        facts.largest_buffer = std::uint64_t{1} << 32U;

        return facts;
    }

    inline auto lavapipe() -> vk::detail::facts {
        using gpu::vk::component_type;

        auto facts = facts_listing({
            square_matrix(8, component_type::float16, component_type::float16),
            square_matrix(8, component_type::float16, component_type::float32),
            square_matrix(8, component_type::sint8, component_type::sint32),
            square_matrix(8, component_type::uint8, component_type::uint32),
        });
        facts.lanes = {.min = 8, .max = 8, .selectable = true};
        facts.largest_buffer = std::uint64_t{1} << 32U;

        return facts;
    }

    inline auto m4() -> vk::detail::facts {
        constexpr auto dtypes = vk::detail::dtype_set{
            ml::dtype::boolean, ml::dtype::int8,      ml::dtype::uint8, ml::dtype::int16,
            ml::dtype::uint16,  ml::dtype::float16,   ml::dtype::int32, ml::dtype::uint32,
            ml::dtype::float32, ml::dtype::complex64, ml::dtype::int64, ml::dtype::uint64,
        };

        return {
            .stored = dtypes,
            .computed = dtypes,
            .lanes = {.min = 32, .max = 32},
            .adds_float32 = true,
            .largest_buffer = std::uint64_t{1} << 32U,
            .offset_alignment = 16,
            .shared_memory = 32768,
            .threads_of_a_group = 1024,
            .subgroups_of_a_group = 32,
            .most_groups = {65535, 65535, 65535},
        };
    }

    inline auto chosen(const vk::detail::facts& facts, const ml::array& array) -> std::string {
        return std::visit(
            [&]<typename NodeType>(const NodeType& node) -> std::string {
                if constexpr (requires { vk::detail::describe(facts, node, vk::detail::choice{}); }) {
                    const auto choice = vk::detail::choose(facts, node, array);
                    EXPECT_TRUE(choice) << choice.error();
                    return choice ? vk::detail::describe(facts, node, *choice) : "";
                } else {
                    return "it is no product";
                }
            },
            ml::detail::operation::of(array).node());
    }
} // namespace rei::ml::tests
