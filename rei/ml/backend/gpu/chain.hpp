#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "rei/ml/backend/chains.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::backend {
    struct folding {
        nodes::reduction kind;
        std::size_t axis;
        std::uint64_t pieces;
    };

    [[nodiscard]] auto limits_of_chains() noexcept -> backend::chain_limits;
    auto record(backend::recorder& recorder, std::span<const backend::link> chain,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded;
    auto record(backend::recorder& recorder, std::span<const backend::link> chain, const nodes::reduce& node,
                const backend::choice& choice, std::span<const backend::tensor> inputs,
                const backend::tensor& result) -> backend::recorded;
    auto fold(backend::recorder& recorder, std::span<const backend::link> chain,
              std::span<const backend::tensor> inputs, const backend::layout& layout,
              const backend::folding& folding, const backend::tensor& target) -> backend::recorded;
} // namespace rei::ml::backend
