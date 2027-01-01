#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/yuv.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    struct frame_plane {
        std::span<const std::byte> data;
        std::size_t stride{};
    };

    class frame {
      private:
        media::frame_info m_info;
        media::ticks m_time{};
        media::orientation m_orientation{media::orientation::upright};
        std::vector<std::byte> m_data;

        frame(const media::frame_info& info, media::ticks time, media::orientation orientation,
              std::vector<std::byte> data) noexcept;

      public:
        [[nodiscard]] static auto make(const media::frame_info& info, media::ticks time = {},
                                       media::orientation orientation = media::orientation::upright)
            -> std::expected<media::frame, rei::error>;

        frame(const frame& other) = default;
        frame(frame&& other) noexcept;
        auto operator=(const frame& other) -> frame& = default;
        auto operator=(frame&& other) noexcept -> frame&;
        ~frame() = default;

        [[nodiscard]] auto info() const noexcept -> const media::frame_info&;
        [[nodiscard]] auto time() const noexcept -> media::ticks;
        [[nodiscard]] auto orientation() const noexcept -> media::orientation;
        [[nodiscard]] auto luma() const noexcept -> media::frame_plane;
        [[nodiscard]] auto chroma() const noexcept -> media::frame_plane;
        [[nodiscard]] auto bytes() noexcept -> std::span<std::byte>;

        [[nodiscard]] auto to_image(media::pixel_format format) const
            -> std::expected<media::image, rei::error>;
    };

    [[nodiscard]] auto convert(const media::frame& source, media::pixels destination)
        -> std::expected<void, rei::error>;

    namespace detail {
        [[nodiscard]] auto yuv_planes(const media::frame_info& info) noexcept -> yuv::planes;
    } // namespace detail

    template <typename CodecType>
    concept video_codec = std::default_initializable<CodecType> &&
                          requires(const CodecType& codec, const media::video_stream& stream) {
                              { codec.name() } noexcept -> std::convertible_to<std::string_view>;
                              { codec.matches(stream) } noexcept -> std::same_as<bool>;
                              typename CodecType::decoder;
                          };

    template <typename CodecType>
    concept repeating_codec =
        media::video_codec<CodecType> && requires(typename CodecType::encoder& encoder) {
            { encoder.repeat() } -> std::same_as<std::expected<media::packet, rei::error>>;
        };
} // namespace rei::media
