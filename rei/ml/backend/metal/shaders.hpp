#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <string_view>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/shader.hpp"

namespace rei::ml::backend::metal {
    [[nodiscard]] auto text_of(std::string_view kernel, std::uint32_t variant)
        -> std::expected<std::reference_wrapper<const gpu::metal::shader_text>, rei::error>;
} // namespace rei::ml::backend::metal
