#pragma once

#include <expected>
#include <variant>

#include "rei/core/error.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::cpu {
    class engine;
} // namespace rei::ml::cpu

namespace rei::ml::backend {
    using ml::cpu::engine;
    using ticket = std::monostate;

    [[nodiscard]] auto open(const ml::engine_options& options) -> std::expected<backend::engine, rei::error>;
} // namespace rei::ml::backend
