#pragma once

#include <optional>
#include <span>

#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::backend {
    [[nodiscard]] auto unfold_candidate(const backend::facts& facts, const nodes::convolve& node,
                                        const ml::array& array) -> std::optional<backend::candidate>;
    auto record_unfolded(backend::recorder& recorder, const nodes::convolve& node,
                         std::span<const backend::tensor> inputs, const backend::tensor& result)
        -> backend::recorded;
} // namespace rei::ml::backend
