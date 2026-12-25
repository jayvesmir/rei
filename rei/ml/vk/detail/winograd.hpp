#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/vk/detail/facts.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/memory.hpp"
#include "rei/ml/vk/detail/plan.hpp"
#include "rei/ml/vk/detail/recorder.hpp"

namespace rei::ml::vk::detail {
    inline constexpr auto sides_of_winograd = std::array{2U, 4U};

    enum class standing : std::uint8_t { first, before_plain, last };

    [[nodiscard]] auto winograd_candidate(const detail::facts& facts, const nodes::convolve& node,
                                          const ml::array& array) -> std::optional<detail::candidate>;
    [[nodiscard]] auto standing_of_winograd(const detail::facts& facts, const nodes::convolve& node,
                                            const ml::array& array) -> detail::standing;
    [[nodiscard]] auto winograd_keeps_whole_numbers(const nodes::convolve& node, const ml::array& array)
        -> bool;
    auto record_winograd(detail::recorder& recorder, const nodes::convolve& node,
                         const detail::choice& choice, std::span<const detail::tensor> inputs,
                         const detail::tail& tail, const detail::tensor& result) -> detail::recorded;
} // namespace rei::ml::vk::detail
