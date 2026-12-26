#pragma once

#include <expected>
#include <memory>
#include <utility>
#include <variant>

#include "rei/core/error.hpp"
#include "rei/ml/backend/engines.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::cpu {
    class engine;
} // namespace rei::ml::cpu

namespace rei::ml::backend {
    using engines = std::variant<std::shared_ptr<const ml::cpu::engine>>;
    using submissions = std::variant<backend::submission<ml::cpu::engine, std::monostate>>;

    inline constexpr auto own_kind = ml::engine_kind::cpu;

    [[nodiscard]] inline auto open_gpu([[maybe_unused]] const ml::engine_options& options)
        -> std::expected<backend::engines, rei::error> {
        std::unreachable();
    }
} // namespace rei::ml::backend
