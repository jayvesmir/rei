#pragma once

#include <expected>
#include <string>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/instance.hpp"
#include "rei/nsh/surface.hpp"

namespace rei::nsh::vk {
    [[nodiscard]] auto instance_extensions(const nsh::native_surface& surface) -> std::vector<std::string>;

    [[nodiscard]] auto make_surface(const gpu::vk::instance& instance, const nsh::native_surface& surface)
        -> std::expected<gpu::vk::surface, rei::error>;
} // namespace rei::nsh::vk
