#pragma once

#include <cstdint>
#include <string>
#include <variant>

#include "gtest/gtest.h"

#include "rei/core/tests.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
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

    inline auto rdna4() -> vk::detail::facts {
        using gpu::vk::component_type;

        auto facts = vk::detail::facts{
            .features = vk::engine::features(),
            .subgroups = {.min = 32, .max = 64, .selectable = true},
            .largest_buffer = std::uint64_t{1} << 32U,
        };
        auto& listed = facts.matrices;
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

        return facts;
    }

    inline auto lavapipe() -> vk::detail::facts {
        using gpu::vk::component_type;

        return {
            .features = vk::engine::features(),
            .matrices =
                {
                    square_matrix(8, component_type::float16, component_type::float16),
                    square_matrix(8, component_type::float16, component_type::float32),
                    square_matrix(8, component_type::sint8, component_type::sint32),
                    square_matrix(8, component_type::uint8, component_type::uint32),
                },
            .subgroups = {.min = 8, .max = 8, .selectable = true},
            .largest_buffer = std::uint64_t{1} << 32U,
        };
    }

    inline auto chosen(const vk::detail::facts& facts, const ml::array& array) -> std::string {
        return std::visit(
            [&]<typename NodeType>(const NodeType& node) -> std::string {
                if constexpr (requires { vk::detail::describe(node, vk::detail::choice{}); }) {
                    const auto choice = vk::detail::choose(facts, node, array);
                    EXPECT_TRUE(choice) << choice.error();
                    return choice ? vk::detail::describe(node, *choice) : "";
                } else {
                    return "it is no product";
                }
            },
            ml::detail::operation::of(array).node());
    }
} // namespace rei::ml::tests
