#pragma once

#include <cstdint>
#include <optional>
#include <span>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"

namespace rei::ml::vk::detail {
    enum class rank : std::uint8_t { first, before_plain, last };

    [[nodiscard]] auto is_a_tile_of_winograd(std::uint32_t side) noexcept -> bool;
    [[nodiscard]] auto by_winograd(const detail::facts& facts, const nodes::convolve& node,
                                   const ml::array& array) -> std::optional<detail::candidate>;
    [[nodiscard]] auto rank_of_winograd(const nodes::convolve& node, const ml::array& array) -> detail::rank;
    [[nodiscard]] auto winograd_keeps_whole_numbers(const nodes::convolve& node, const ml::array& array)
        -> bool;
    auto winograd(detail::recorder& recorder, const nodes::convolve& node, const detail::choice& choice,
                  std::span<const detail::tensor> inputs, const detail::tail& tail,
                  const detail::tensor& result) -> detail::recorded;
} // namespace rei::ml::vk::detail
