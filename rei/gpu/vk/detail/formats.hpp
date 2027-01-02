#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string_view>

#include <vulkan/vulkan_core.h>

#include "rei/gpu/vk/format.hpp"
#include "rei/gpu/vk/vocabulary.hpp"

namespace rei::gpu::vk::detail {
    enum class numeric : std::uint8_t { floating, uint, sint };

    struct format_plane {
        vk::format format;
        std::uint32_t width_divisor;
        std::uint32_t height_divisor;
    };

    struct format_info {
        std::string_view name;
        std::uint32_t block_size;
        vk::extent block;
        VkImageAspectFlags aspects;
        std::span<const detail::format_plane> planes;
        detail::numeric numeric;
        std::array<std::uint8_t, 4> color_bits;
        std::string_view compatibility;
    };

    [[nodiscard]] auto info_of(vk::format format) noexcept -> detail::format_info;
} // namespace rei::gpu::vk::detail
