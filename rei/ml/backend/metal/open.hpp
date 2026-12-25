#pragma once

#include <cstdint>
#include <expected>

#include "rei/core/error.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::metal {
    class engine;
} // namespace rei::ml::metal

namespace rei::ml::backend {
    using ml::metal::engine;
    using ticket = std::uint64_t;

    [[nodiscard]] auto open(const ml::engine_options& options) -> std::expected<backend::engine, rei::error>;
} // namespace rei::ml::backend
