#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "rei/ml/detail/graph.hpp"
#include "rei/ml/vk/detail/chains.hpp"
#include "rei/ml/vk/detail/memory.hpp"
#include "rei/ml/vk/detail/plan.hpp"
#include "rei/ml/vk/detail/recorder.hpp"

namespace rei::ml::vk::detail {
    struct folding {
        nodes::reduction kind;
        std::size_t axis;
        std::uint64_t pieces;
    };

    [[nodiscard]] auto limits_of_chains() noexcept -> detail::chain_limits;
    auto record(detail::recorder& recorder, const detail::chain& chain,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded;
    auto record(detail::recorder& recorder, const detail::chain& chain, const nodes::reduce& node,
                const detail::choice& choice, std::span<const detail::tensor> inputs,
                const detail::tensor& result) -> detail::recorded;
    auto fold(detail::recorder& recorder, const detail::chain& chain, std::span<const detail::tensor> inputs,
              const detail::layout& layout, const detail::folding& folding, const detail::tensor& target)
        -> detail::recorded;
} // namespace rei::ml::vk::detail
