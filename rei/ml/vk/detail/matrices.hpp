#pragma once

#include <cstdint>
#include <vector>

#include "rei/ml/dtype.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"

namespace rei::ml::vk::detail {
    struct block {
        std::uint32_t rows;
        std::uint32_t columns;
        std::uint32_t inner;
    };

    struct layers_in_memory {
        std::uint64_t left;
        std::uint64_t right;
        std::uint64_t result;
    };

    struct product_size {
        detail::layers_in_memory layers;
        std::uint64_t rows;
        std::uint64_t columns;
        std::uint64_t inner;
    };

    enum class dense : std::uint32_t { in_neither, in_columns, in_rows };

    struct strips {
        std::uint32_t lanes;
        std::uint32_t subgroups;
        std::uint32_t split;
        std::uint32_t rows;
        std::uint32_t columns;
        bool packs;
        bool pinned;
    };

    [[nodiscard]] auto parts(std::uint64_t whole, std::uint64_t part) noexcept -> std::uint64_t;
    [[nodiscard]] auto grid_over(const detail::facts& facts, std::uint64_t down, std::uint64_t across)
        -> detail::grid;
    [[nodiscard]] auto multiplies(const detail::facts& facts, const detail::block& tile, ml::dtype element,
                                  ml::dtype total, ml::dtype result) -> bool;
    [[nodiscard]] auto lanes_of(const detail::facts& facts, std::uint32_t wanted, std::uint32_t fewest = 1)
        -> std::vector<std::uint32_t>;
    [[nodiscard]] auto subgroups_within(const detail::facts& facts, std::uint32_t lanes) noexcept
        -> std::uint64_t;
    [[nodiscard]] auto strips_of(const detail::facts& facts, const detail::product_size& size,
                                 detail::dense right, std::uint64_t bytes_of_a_sum) -> detail::strips;
} // namespace rei::ml::vk::detail
