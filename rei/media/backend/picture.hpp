#pragma once

#include <expected>
#include <string_view>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/descriptor.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/gpu/vk/pipeline.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::vk::detail {
    struct input_picture {
        gpu::vk::image image;
        gpu::vk::image_view luma;
        gpu::vk::image_view chroma;

        [[nodiscard]] static auto make(gpu::vk::image image, std::string_view name)
            -> std::expected<input_picture, rei::error>;
    };

    class picture_pass {
      private:
        gpu::vk::set_layout m_layout;
        gpu::vk::compute_pipeline m_pipeline;
        gpu::vk::set_layout m_copy_layout;
        gpu::vk::compute_pipeline m_copy;
        media::frame_format m_format;
        media::matrix m_matrix;
        media::chroma_siting m_siting;

        picture_pass(gpu::vk::set_layout layout, gpu::vk::compute_pipeline pipeline,
                     gpu::vk::set_layout copy_layout, gpu::vk::compute_pipeline copy,
                     media::frame_format format, media::matrix matrix, media::chroma_siting siting) noexcept;

      public:
        [[nodiscard]] static auto make(const gpu::vk::device& device, media::frame_format format,
                                       media::matrix matrix, media::chroma_siting siting)
            -> std::expected<picture_pass, rei::error>;

        [[nodiscard]] auto record(gpu::vk::commands& commands, const gpu::vk::image& source,
                                  const detail::input_picture& picture) const
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto copy(gpu::vk::commands& commands, const gpu::vk::image& frame, VkExtent2D extent,
                                const detail::input_picture& picture) const
            -> std::expected<void, rei::error>;
    };
} // namespace rei::media::vk::detail
