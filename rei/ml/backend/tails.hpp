#pragma once

#include <functional>
#include <optional>

#include "rei/ml/array.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::backend {
    struct tail {
        std::optional<backend::tensor> factor{};
        std::optional<backend::tensor> addend{};
        std::optional<nodes::unary> function{};
    };

    using is_private = std::function<auto(const ml::array& array)->bool>;
    using tail_rule = std::function<
        auto(const nodes::convolve& node, const backend::choice& choice, const ml::array& array)->bool>;

    [[nodiscard]] auto tail_ending_in(const ml::array& last, const backend::is_private& is_private)
        -> std::optional<backend::tail_steps>;
    auto join_tails(backend::plan& plan, const backend::tail_rule& takes_a_tail) -> void;
} // namespace rei::ml::backend
