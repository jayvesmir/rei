#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>

#include <CoreVideo/CVPixelBuffer.h>

#include "rei/core/error.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::apple {
    class pixel_buffer {
      private:
        CVPixelBufferRef m_buffer;

        explicit pixel_buffer(CVPixelBufferRef buffer) noexcept;

      public:
        using reader =
            std::function<void(std::span<const std::byte> luma, std::span<const std::byte> chroma)>;

        static auto adopt(CVPixelBufferRef retained) noexcept -> pixel_buffer;
        static auto share(CVPixelBufferRef borrowed) noexcept -> pixel_buffer;
        [[nodiscard]] static auto make(media::frame_format format, media::range range, std::uint32_t width,
                                       std::uint32_t height) -> std::expected<pixel_buffer, rei::error>;

        pixel_buffer(const pixel_buffer& other) = delete;
        pixel_buffer(pixel_buffer&& other) noexcept;
        auto operator=(const pixel_buffer& other) -> pixel_buffer& = delete;
        auto operator=(pixel_buffer&& other) noexcept -> pixel_buffer&;
        ~pixel_buffer();

        [[nodiscard]] auto handle() const noexcept -> CVPixelBufferRef;
        [[nodiscard]] auto width() const noexcept -> std::uint32_t;
        [[nodiscard]] auto height() const noexcept -> std::uint32_t;
        [[nodiscard]] auto format() const noexcept -> std::optional<media::frame_format>;
        [[nodiscard]] auto range() const noexcept -> media::range;

        [[nodiscard]] auto read(const reader& packed) const -> std::expected<void, rei::error>;
        [[nodiscard]] auto write(std::span<const std::byte> luma, std::span<const std::byte> chroma)
            -> std::expected<void, rei::error>;
    };
} // namespace rei::media::apple
