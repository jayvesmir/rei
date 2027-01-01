#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/descriptor.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/pipeline.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/tracks.hpp"
#include "rei/media/vk/video.hpp"

namespace rei::media::vk::detail {
    inline constexpr auto buffer_milliseconds = 1000U;

    struct texture_pipelines {
        gpu::vk::device device;
        std::mutex mutex;
        std::optional<gpu::vk::set_layout> layout;
        std::vector<std::pair<gpu::vk::format, gpu::vk::graphics_pipeline>> made;
    };

    struct frame_kind {
        media::frame_format format;
        std::uint32_t bits;
        std::string_view name;
    };

    struct taken_format {
        media::pixel_format pixels;
        media::frame_format frames;
        gpu::vk::format format;
        std::string_view name;
    };

    inline constexpr auto taken_formats = std::to_array<taken_format>({
        {
            .pixels = media::pixel_format::rgba8,
            .frames = media::frame_format::nv12,
            .format = gpu::vk::format::r8g8b8a8_unorm,
            .name = "rgba8",
        },
        {
            .pixels = media::pixel_format::bgra8,
            .frames = media::frame_format::nv12,
            .format = gpu::vk::format::b8g8r8a8_unorm,
            .name = "bgra8",
        },
        {
            .pixels = media::pixel_format::rgba16,
            .frames = media::frame_format::p010,
            .format = gpu::vk::format::r16g16b16a16_unorm,
            .name = "rgba16",
        },
    });

    template <typename CodecType>
    concept takes_records = requires(const CodecType& settings, std::span<const std::byte> headers,
                                     media::time_base tick, const vk::video_encoder_options& options) {
        CodecType::encoder::make(settings, headers, tick, options.mastering, options.light_level);
    };

    [[nodiscard]] auto kind_of(media::frame_format format) noexcept -> const frame_kind&;
    [[nodiscard]] auto name_of(media::chroma_siting siting) noexcept -> std::string_view;
    [[nodiscard]] auto matrix_of(const vk::video_encoder_options& options) noexcept -> media::matrix;
    template <typename CodecType>
    [[nodiscard]] auto fits_options(const vk::video_encoder_options& options, const CodecType& settings)
        -> std::expected<void, rei::error>;
    [[nodiscard]] auto fits_picture(const vk::frame& frame) -> std::expected<void, rei::error>;
    [[nodiscard]] auto fits_stream(const media::frame_info& frames, std::uint32_t width, std::uint32_t height,
                                   const media::frame_info& info, media::orientation orientation)
        -> std::expected<void, rei::error>;
} // namespace rei::media::vk::detail
