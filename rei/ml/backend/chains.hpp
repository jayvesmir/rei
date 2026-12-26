#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

#include "rei/ml/backend/plan.hpp"

namespace rei::ml::backend {
    enum class step_kind : std::uint32_t { unary, binary, comparison, select };

    template <typename OperationType>
    [[nodiscard]] constexpr auto word_of(backend::step_kind kind, OperationType operation) noexcept
        -> std::uint32_t {
        return std::to_underlying(kind) | (std::uint32_t{std::to_underlying(operation)} << 4U);
    }

    struct chain_limits {
        std::size_t axes;
        std::size_t inputs;
        std::size_t steps;
    };

    auto join_chains(backend::plan& plan, const backend::chain_limits& limits) -> void;
} // namespace rei::ml::backend
