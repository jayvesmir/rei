#pragma once

#include <expected>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/ticket.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::vk {
    class engine;
} // namespace rei::ml::vk

namespace rei::ml::backend {
    using gpu::vk::ticket;
    using ml::vk::engine;

    [[nodiscard]] auto open(const ml::engine_options& options) -> std::expected<backend::engine, rei::error>;
} // namespace rei::ml::backend
