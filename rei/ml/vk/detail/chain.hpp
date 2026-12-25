#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "rei/ml/detail/graph.hpp"
#include "rei/ml/vk/detail/kernels.hpp"

namespace rei::ml::vk::detail {
    struct layout;
    struct plan;

    struct link {
        std::size_t step;
        std::uint32_t word;
    };

    using chain = std::vector<detail::link>;

    struct chain_limits {
        std::size_t axes;
        std::size_t inputs;
        std::size_t steps;
    };

    struct folding {
        nodes::reduction kind;
        std::size_t axis;
        std::uint64_t pieces;
    };

    auto join_chains(detail::plan& plan, const detail::chain_limits& limits) -> void;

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
