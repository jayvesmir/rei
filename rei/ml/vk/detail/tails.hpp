#pragma once

#include <functional>
#include <optional>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/vk/detail/plan.hpp"

namespace rei::ml::vk::detail {
    using is_private = std::function<auto(const ml::array& array)->bool>;
    using tail_rule = std::function<
        auto(const nodes::convolve& node, const detail::choice& choice, const ml::array& array)->bool>;

    [[nodiscard]] auto tail_ending_in(const ml::array& last, const detail::is_private& is_private)
        -> std::optional<detail::tail_steps>;
    auto join_tails(detail::plan& plan, const detail::tail_rule& takes_a_tail) -> void;
} // namespace rei::ml::vk::detail
