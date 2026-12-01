#include <cstddef>
#include <expected>
#include <filesystem>
#include <span>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/media/vk.hpp"

namespace rei::media::vk {
    auto load(const gpu::vk::device& device, const std::filesystem::path& file,
              const vk::texture_options& options) -> std::expected<gpu::vk::image, rei::error> {
        return vk::load<media::png, media::jpeg, media::avif>(device, file, options);
    }

    auto decode(const gpu::vk::device& device, std::span<const std::byte> data,
                const vk::texture_options& options) -> std::expected<gpu::vk::image, rei::error> {
        return vk::decode<media::png, media::jpeg, media::avif>(device, data, options);
    }

    auto save(const gpu::vk::device& device, const gpu::vk::image& texture, const std::filesystem::path& file)
        -> std::expected<void, rei::error> {
        return vk::save<media::png, media::jpeg, media::avif>(device, texture, file);
    }
} // namespace rei::media::vk
