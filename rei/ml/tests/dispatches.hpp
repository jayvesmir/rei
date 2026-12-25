#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/backend/gpu/dispatch.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels/convolve_tiles.hpp"
#include "rei/ml/backend/gpu/kernels/matrices.hpp"
#include "rei/ml/backend/gpu/rules.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/tests/devices.hpp"

namespace rei::ml::tests {
    struct noted_dispatch {
        std::string kernel;
        std::uint32_t variant;
        std::vector<backend::constant> constants;
        std::vector<std::uint32_t> pushed;
        std::array<std::uint32_t, 3> groups;
    };

    class noting_target {
      private:
        std::uintptr_t m_lent{};
        std::vector<tests::noted_dispatch> m_noted{};

      public:
        auto lend(std::uint64_t bytes) -> std::expected<backend::lent_memory, rei::error> {
            m_lent++;
            return backend::lent_memory{.memory = {.handle = m_lent, .size = bytes}};
        }

        auto run(const backend::dispatch& dispatch) -> backend::recorded {
            const auto& [kernel, variant, constants, lanes] = dispatch.program;
            auto words = std::vector<std::uint32_t>(dispatch.pushed.size() / sizeof(std::uint32_t));
            std::memcpy(words.data(), dispatch.pushed.data(), dispatch.pushed.size());
            m_noted.push_back({
                .kernel = std::string{kernel},
                .variant = variant,
                .constants = {constants.begin(), constants.end()},
                .pushed = std::move(words),
                .groups = dispatch.groups,
            });

            return {};
        }

        auto wait_for_writes() -> void {}

        [[nodiscard]] auto noted() const noexcept -> std::span<const tests::noted_dispatch> {
            return m_noted;
        }
    };

    inline auto m4_with_matrices() -> backend::facts {
        using tiled = backend::kernels::matrices::variant;
        using boxed = backend::kernels::convolve_tiles::variant;
        static constexpr auto products = std::array{
            backend::product_tiling{
                .variant = std::to_underlying(tiled::float32_8_tall),
                .dtype = ml::dtype::float32,
                .total = ml::dtype::float32,
                .side = 8,
                .tiles = {.rows = 4, .columns = 4, .inner = 2},
                .lanes = 32,
                .most_splits = 4,
                .longest_sum_in_parts = 1024,
                .fewest_blocks = 128,
                .variant_in_parts = std::to_underlying(tiled::float32_8_tall_in_parts),
            },
            backend::product_tiling{
                .variant = std::to_underlying(tiled::float32_8),
                .dtype = ml::dtype::float32,
                .total = ml::dtype::float32,
                .side = 8,
                .tiles = {.rows = 2, .columns = 4, .inner = 2},
                .lanes = 32,
                .most_splits = 8,
                .enough_subgroups = 64,
                .longest_sum_in_parts = 1024,
                .variant_in_parts = std::to_underlying(tiled::float32_8_in_parts),
            },
        };
        static constexpr auto convolutions = std::array{
            backend::convolution_tiling{
                .variant = std::to_underlying(boxed::float32_8_tall),
                .dtype = ml::dtype::float32,
                .sum = ml::dtype::float32,
                .result = ml::dtype::float32,
                .side = 8,
                .lines = 4,
                .lanes = 32,
                .fewest_tiles = 2,
                .most_places_of_a_pixel = 3,
                .largest_box = 8192,
            },
        };
        using enum ml::detail::nodes::role;
        static constexpr auto unfoldings = std::array{
            backend::unfolding{
                .target = result,
                .fewest_stride = 2,
                .fewest_outputs = 256,
                .most_bytes = 32U << 20U,
            },
            backend::unfolding{
                .target = first,
                .fewest_stride = 2,
                .fewest_outputs = 256,
                .most_bytes = 32U << 20U,
            },
            backend::unfolding{
                .target = second,
                .fewest_stride = 1,
                .fewest_outputs = 64,
                .most_bytes = 32U << 20U,
            },
        };
        static constexpr auto winograd_first = std::array{
            backend::convolution_kind{.target = result, .stride = 1},
            backend::convolution_kind{.target = first, .stride = 1},
            backend::convolution_kind{.target = second, .stride = 1},
        };

        auto facts = tests::m4();
        facts.multiplied.add(ml::dtype::float32);
        facts.matrices.push_back({
            .rows = 8,
            .columns = 8,
            .inner = 8,
            .left = ml::dtype::float32,
            .right = ml::dtype::float32,
            .addend = ml::dtype::float32,
            .result = ml::dtype::float32,
        });
        facts.rules.products = products;
        facts.rules.convolutions = convolutions;
        facts.rules.unfoldings = unfoldings;
        facts.rules.winograd_before_tiles = winograd_first;
        facts.rules.smallest_tiled_extent = 1;
        facts.rules.cost_of_filling_up = 3'000'000;

        return facts;
    }
} // namespace rei::ml::tests
