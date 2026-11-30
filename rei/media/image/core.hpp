#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string_view>

#include "rei/core/error.hpp"

namespace rei::media {
    enum class pixel_format : std::uint8_t {
        gray8,
        gray_alpha8,
        rgb8,
        rgba8,
        bgra8,
        gray16,
        gray_alpha16,
        rgb16,
        rgba16,
    };

    enum class primaries : std::uint8_t {
        bt709 = 1,
        unspecified = 2,
        bt601 = 6,
        bt2020 = 9,
        dci_p3 = 11,
        display_p3 = 12,
    };

    enum class transfer : std::uint8_t {
        bt709 = 1,
        unspecified = 2,
        gamma22 = 4,
        linear = 8,
        srgb = 13,
        pq = 16,
        hlg = 18,
    };

    struct color_space {
        media::primaries primaries{media::primaries::bt709};
        media::transfer transfer{media::transfer::srgb};

        auto operator==(const color_space& other) const noexcept -> bool = default;
    };

    inline constexpr auto srgb = media::color_space{};
    inline constexpr auto linear_srgb = media::color_space{.transfer = media::transfer::linear};
    inline constexpr auto display_p3 = media::color_space{.primaries = media::primaries::display_p3};
    inline constexpr auto rec2020_pq =
        media::color_space{.primaries = media::primaries::bt2020, .transfer = media::transfer::pq};

    enum class alpha_mode : std::uint8_t { straight, premultiplied };
    enum class chroma : std::uint8_t { yuv444, yuv422, yuv420 };

    enum class orientation : std::uint8_t {
        upright = 1,
        mirrored,
        rotated_180,
        flipped,
        transposed,
        rotated_90,
        transversed,
        rotated_270,
    };

    struct image_info {
        std::uint32_t width{};
        std::uint32_t height{};
        media::pixel_format format{media::pixel_format::rgba8};
        media::color_space color{};
        media::alpha_mode alpha{media::alpha_mode::straight};

        [[nodiscard]] auto row_bytes() const noexcept -> std::size_t;
        [[nodiscard]] auto size_bytes() const noexcept -> std::size_t;
    };

    struct const_pixels {
        media::image_info info;
        std::span<const std::byte> data;
        std::optional<std::size_t> stride{};
        std::span<const std::byte> icc{};
    };

    struct pixels {
        media::image_info info;
        std::span<std::byte> data;
        std::optional<std::size_t> stride{};

        operator media::const_pixels() const noexcept {
            return {.info = info, .data = data, .stride = stride};
        }
    };

    namespace detail {
        struct layout {
            std::uint8_t channels;
            std::uint8_t sample_bytes;
            bool color;
            bool alpha;
            bool bgr;
        };

        [[nodiscard]] auto layout_of(media::pixel_format format) noexcept -> detail::layout;
        [[nodiscard]] auto check(const media::const_pixels& view, std::string_view role)
            -> std::expected<void, rei::error>;
    } // namespace detail

    auto convert(media::const_pixels source, media::pixels destination) -> std::expected<void, rei::error>;
} // namespace rei::media
