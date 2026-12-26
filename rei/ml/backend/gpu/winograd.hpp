#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>

#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/tails.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::backend {
    inline constexpr auto sides_of_winograd = std::array{2U, 4U};

    enum class standing : std::uint8_t { first, before_plain, last };

    [[nodiscard]] auto winograd_candidate(const backend::facts& facts, const nodes::convolve& node,
                                          const ml::array& array) -> std::optional<backend::candidate>;
    [[nodiscard]] auto standing_of_winograd(const backend::facts& facts, const nodes::convolve& node,
                                            const ml::array& array) -> backend::standing;
    [[nodiscard]] auto winograd_keeps_whole_numbers(const nodes::convolve& node, const ml::array& array)
        -> bool;
    auto record_winograd(backend::recorder& recorder, const nodes::convolve& node,
                         const backend::choice& choice, std::span<const backend::tensor> inputs,
                         const backend::tail& tail, const backend::tensor& result) -> backend::recorded;
} // namespace rei::ml::backend
