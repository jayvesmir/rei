#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/detail.hpp"

namespace rei::media {
    image::image(const media::image_info& info, std::vector<std::byte> data) noexcept
        : m_info(info), m_data(std::move(data)) {}

    image::image(image&& other) noexcept
        : m_info(std::exchange(other.m_info, {})), m_data(std::move(other.m_data)),
          m_icc(std::move(other.m_icc)) {}

    auto image::operator=(image&& other) noexcept -> image& {
        m_info = std::exchange(other.m_info, {});
        m_data = std::move(other.m_data);
        m_icc = std::move(other.m_icc);
        return *this;
    }

    auto image::make(const media::image_info& info) -> std::expected<media::image, rei::error> {
        const auto size = detail::required_bytes(info, std::nullopt);
        if (size == 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("an image of {}x{} pixels holds nothing", info.width, info.height),
            });
        }
        if (!size) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("an image of {}x{} pixels doesn't fit in memory", info.width, info.height),
            });
        }

        return media::image{info, std::vector<std::byte>(*size)};
    }

    auto image::convert(media::pixel_format format) const -> media::image {
        auto info = m_info;
        info.format = format;

        auto converted = media::image{info, std::vector<std::byte>(info.size_bytes())};
        converted.m_icc = m_icc;
        detail::transfer(*this, converted.pixels(), media::orientation::upright);

        return converted;
    }

    image::operator media::const_pixels() const noexcept {
        return {.info = m_info, .data = m_data, .stride = std::nullopt, .icc = m_icc};
    }

    auto image::pixels() noexcept -> media::pixels {
        return {.info = m_info, .data = m_data, .stride = std::nullopt};
    }

    auto image::pixels() const noexcept -> media::const_pixels {
        return *this;
    }

    auto image::info() const noexcept -> const media::image_info& {
        return m_info;
    }

    auto image::width() const noexcept -> std::uint32_t {
        return m_info.width;
    }

    auto image::height() const noexcept -> std::uint32_t {
        return m_info.height;
    }

    auto image::format() const noexcept -> media::pixel_format {
        return m_info.format;
    }

    auto image::bytes() noexcept -> std::span<std::byte> {
        return m_data;
    }

    auto image::bytes() const noexcept -> std::span<const std::byte> {
        return m_data;
    }

    auto image::color() const noexcept -> media::color_space {
        return m_info.color;
    }

    auto image::color(media::color_space color) noexcept -> void {
        m_info.color = color;
    }

    auto image::icc() const noexcept -> std::span<const std::byte> {
        return m_icc;
    }

    auto image::icc(std::vector<std::byte> profile) noexcept -> void {
        m_icc = std::move(profile);
    }
} // namespace rei::media
