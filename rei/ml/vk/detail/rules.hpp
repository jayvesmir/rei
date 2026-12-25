#pragma once

#include <cstdint>
#include <span>

#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::vk::detail {
    struct block {
        std::uint32_t rows;
        std::uint32_t columns;
        std::uint32_t inner;
    };

    struct product_tiling {
        std::uint32_t variant;
        ml::dtype dtype;
        ml::dtype total;
        std::uint32_t side;
        detail::block tiles;
        std::uint32_t lanes;
        std::uint32_t fewest_lanes{1};
        std::uint32_t subgroups{1};
        std::uint32_t band{1};
    };

    struct convolution_tiling {
        std::uint32_t variant;
        ml::dtype dtype;
        ml::dtype sum;
        ml::dtype result;
        std::uint32_t side;
        std::uint32_t lines;
        std::uint32_t lanes;
    };

    struct slope_tiling {
        std::uint32_t variant;
        ml::dtype dtype;
        ml::dtype sum;
        std::uint32_t side;
        std::uint32_t lanes;
    };

    struct convolution_kind {
        ml::detail::nodes::role target;
        std::uint32_t stride;

        auto operator==(const convolution_kind& other) const noexcept -> bool = default;
    };

    struct rules {
        std::span<const detail::product_tiling> products{};
        std::span<const detail::convolution_tiling> convolutions{};
        std::span<const detail::slope_tiling> slopes{};
        std::uint64_t smallest_tiled_extent{32};
        std::uint64_t fewest_channels_of_winograd{48};
        std::uint64_t fewest_channels_of_winograd_beside_matrices{256};
        std::span<const detail::convolution_kind> winograd_before_tiles{};
    };
} // namespace rei::ml::vk::detail
