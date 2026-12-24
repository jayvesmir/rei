#pragma once

#include <expected>
#include <functional>
#include <optional>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/vk/detail/kernels.hpp"

namespace rei::ml::vk::detail {
    struct plan;

    struct tail_steps {
        std::vector<ml::array> replaced;
        std::optional<ml::array> factor{};
        std::optional<ml::array> addend{};
        std::optional<ml::detail::nodes::unary> function{};
    };

    using is_private = std::function<auto(const ml::array& array)->bool>;

    [[nodiscard]] auto tail_ending_in(const ml::array& last, const detail::is_private& is_private)
        -> std::optional<detail::tail_steps>;
    auto join_tails(detail::plan& plan) -> void;
    [[nodiscard]] auto function_of(const detail::tail& tail) noexcept -> detail::rectifier;
    [[nodiscard]] auto leak_of(const detail::tail& tail, ml::dtype dtype)
        -> std::expected<double, rei::error>;
} // namespace rei::ml::vk::detail
