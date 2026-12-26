#pragma once

#include <cstdint>
#include <optional>
#include <span>

#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend {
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
        backend::block tiles;
        std::uint32_t lanes;
        std::uint32_t fewest_lanes{1};
        std::uint32_t subgroups{1};
        std::uint32_t band{1};
        std::uint32_t most_splits{1};
        std::uint64_t enough_subgroups{};
        std::optional<std::uint64_t> longest_sum_in_parts{};
        std::uint64_t fewest_blocks{};
        std::optional<std::uint32_t> variant_in_parts{};
    };

    struct convolution_tiling {
        std::uint32_t variant;
        ml::dtype dtype;
        ml::dtype sum;
        ml::dtype result;
        std::uint32_t side;
        std::uint32_t lines;
        std::uint32_t lanes;
        std::uint64_t fewest_tiles{1};
        std::optional<std::uint64_t> most_places_of_a_pixel{};
        std::optional<std::uint64_t> largest_box{};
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

    struct unfolding {
        ml::detail::nodes::role target;
        std::uint32_t fewest_stride;
        std::uint64_t fewest_outputs;
        std::uint64_t most_bytes;
    };

    struct rules {
        std::span<const backend::product_tiling> products{};
        std::span<const backend::convolution_tiling> convolutions{};
        std::span<const backend::slope_tiling> slopes{};
        std::span<const backend::unfolding> unfoldings{};
        std::uint64_t smallest_tiled_extent{32};
        std::optional<std::uint64_t> cost_of_filling_up{};
        std::uint64_t fewest_channels_of_winograd{48};
        std::uint64_t fewest_channels_of_winograd_beside_matrices{256};
        std::uint64_t most_channels_of_a_plain_sum{256};
        std::span<const backend::convolution_kind> winograd_before_tiles{};
    };
} // namespace rei::ml::backend
