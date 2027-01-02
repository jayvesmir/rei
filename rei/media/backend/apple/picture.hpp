#pragma once

#include <cstdint>
#include <expected>
#include <string_view>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/media/backend/apple/pixel_buffer.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::vk::detail {
    [[nodiscard]] auto planes_image(const gpu::vk::device& device, media::frame_format format,
                                    std::uint32_t width, std::uint32_t height, gpu::vk::image_usage usage,
                                    std::string_view name) -> std::expected<gpu::vk::image, rei::error>;
    [[nodiscard]] auto upload(gpu::vk::commands& commands, const apple::pixel_buffer& source,
                              const gpu::vk::image& destination) -> std::expected<void, rei::error>;
    [[nodiscard]] auto download(const gpu::vk::device& device, const gpu::vk::image& source,
                                gpu::vk::ticket after, apple::pixel_buffer& destination)
        -> std::expected<void, rei::error>;
} // namespace rei::media::vk::detail
