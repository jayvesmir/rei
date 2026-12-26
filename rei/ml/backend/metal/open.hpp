#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <variant>

#include "rei/core/error.hpp"
#include "rei/ml/backend/engines.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::metal {
    class engine;
} // namespace rei::ml::metal

namespace rei::ml::cpu {
    class engine;
} // namespace rei::ml::cpu

namespace rei::ml::backend {
    using engines =
        std::variant<std::shared_ptr<const ml::metal::engine>, std::shared_ptr<const ml::cpu::engine>>;
    using submissions = std::variant<backend::submission<ml::metal::engine, std::uint64_t>,
                                     backend::submission<ml::cpu::engine, std::monostate>>;

    inline constexpr auto own_kind = ml::engine_kind::metal;

    [[nodiscard]] auto open_gpu(const ml::engine_options& options)
        -> std::expected<backend::engines, rei::error>;
} // namespace rei::ml::backend
