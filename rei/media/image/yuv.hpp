#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "rei/media/image/core.hpp"

namespace rei::media::yuv {
    enum class layout : std::uint8_t { yuv444, yuv422, yuv420, monochrome };
    enum class siting : std::uint8_t { between = 0, on_first = 1, on_second = 2 };

    enum class matrix : std::uint8_t {
        identity = 0,
        bt709 = 1,
        bt601 = 6,
        bt2020 = 9,
    };

    struct plane {
        std::span<const std::byte> data;
        std::size_t stride;
    };

    struct planes {
        std::uint32_t width;
        std::uint32_t height;
        std::uint8_t depth;
        yuv::layout layout;
        yuv::matrix matrix;
        bool full_range;
        yuv::plane y;
        yuv::plane u;
        yuv::plane v;
        std::optional<yuv::plane> alpha{};
        media::alpha_mode alpha_mode{media::alpha_mode::straight};
        bool interleaved{false};
        bool high_bits{false};
        yuv::siting across{yuv::siting::between};
        yuv::siting down{yuv::siting::between};
    };

    struct coefficients {
        float luma_scale;
        float luma_offset;
        float red_luma;
        float red_chroma;
        float red_offset;
        float green_blue;
        float green_red;
        float green_offset;
        float blue_luma;
        float blue_chroma;
        float blue_offset;
    };

    [[nodiscard]] auto coefficients_of(const yuv::planes& source) noexcept -> yuv::coefficients;
    auto convert(const yuv::planes& source, const media::pixels& destination) -> void;
} // namespace rei::media::yuv
