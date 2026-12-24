#pragma once

#include <cstdint>
#include <vector>

#include "rei/gpu/vk/device.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"

namespace rei::ml::vk::detail {
    struct block {
        std::uint32_t rows;
        std::uint32_t columns;
        std::uint32_t inner;
    };

    [[nodiscard]] auto parts(std::uint64_t whole, std::uint64_t part) noexcept -> std::uint64_t;
    [[nodiscard]] auto grid_over(const gpu::vk::device& device, std::uint64_t down, std::uint64_t across)
        -> detail::grid;
    [[nodiscard]] auto multiplies(const detail::facts& facts, const detail::block& tile, ml::dtype element,
                                  ml::dtype total, ml::dtype result) -> bool;
    [[nodiscard]] auto lanes_of(const detail::facts& facts, std::uint32_t wanted, std::uint32_t fewest = 1)
        -> std::vector<std::uint32_t>;
} // namespace rei::ml::vk::detail
