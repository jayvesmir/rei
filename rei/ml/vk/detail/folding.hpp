#pragma once

#include <functional>
#include <optional>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::vk::detail {
    struct folded {
        std::vector<ml::array> replaced;
        std::optional<ml::array> factor{};
        std::optional<ml::array> addend{};
        std::optional<ml::detail::nodes::unary> function{};
    };

    using is_private = std::function<auto(const ml::array& array)->bool>;

    [[nodiscard]] auto fold(const ml::array& last, const detail::is_private& is_private)
        -> std::optional<detail::folded>;
} // namespace rei::ml::vk::detail
