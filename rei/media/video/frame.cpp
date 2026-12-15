#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/yuv.hpp"
#include "rei/media/video/core.hpp"

namespace rei::media {
    namespace {
        struct layout {
            std::size_t luma_stride;
            std::size_t luma_size;
            std::size_t chroma_stride;
            std::size_t chroma_size;
        };

        auto layout_of(const media::frame_info& info) noexcept -> layout {
            const auto sample = info.format == media::frame_format::nv12 ? 1uz : 2uz;
            const auto luma_stride = std::size_t{info.width} * sample;
            const auto chroma_stride = ((std::size_t{info.width} + 1) / 2) * 2 * sample;

            return {
                .luma_stride = luma_stride,
                .luma_size = luma_stride * info.height,
                .chroma_stride = chroma_stride,
                .chroma_size = chroma_stride * ((std::size_t{info.height} + 1) / 2),
            };
        }
    } // namespace

    frame::frame(const media::frame_info& info, media::ticks time, media::orientation orientation,
                 std::vector<std::byte> data) noexcept
        : m_info(info), m_time(time), m_orientation(orientation), m_data(std::move(data)) {}

    frame::frame(frame&& other) noexcept
        : m_info(std::exchange(other.m_info, {})), m_time(std::exchange(other.m_time, {})),
          m_orientation(std::exchange(other.m_orientation, media::orientation::upright)),
          m_data(std::move(other.m_data)) {}

    auto frame::operator=(frame&& other) noexcept -> frame& {
        m_info = std::exchange(other.m_info, {});
        m_time = std::exchange(other.m_time, {});
        m_orientation = std::exchange(other.m_orientation, media::orientation::upright);
        m_data = std::move(other.m_data);
        return *this;
    }

    auto frame::make(const media::frame_info& info, media::ticks time, media::orientation orientation)
        -> std::expected<media::frame, rei::error> {
        if (info.format != media::frame_format::nv12 && info.format != media::frame_format::p010 &&
            info.format != media::frame_format::p012) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a frame's format is nv12, p010 or p012, not {}",
                            std::to_underlying(info.format)),
            });
        }
        if (info.width == 0 || info.height == 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a frame of {}x{} pixels holds nothing", info.width, info.height),
            });
        }

        const auto planes = layout_of(info);
        if (planes.luma_size > std::numeric_limits<std::size_t>::max() - planes.chroma_size) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a frame of {}x{} pixels doesn't fit in memory", info.width, info.height),
            });
        }

        return media::frame{info, time, orientation,
                            std::vector<std::byte>(planes.luma_size + planes.chroma_size)};
    }

    auto frame::info() const noexcept -> const media::frame_info& {
        return m_info;
    }

    auto frame::time() const noexcept -> media::ticks {
        return m_time;
    }

    auto frame::orientation() const noexcept -> media::orientation {
        return m_orientation;
    }

    auto frame::luma() const noexcept -> media::frame_plane {
        const auto planes = layout_of(m_info);
        return {.data = std::span{m_data}.first(planes.luma_size), .stride = planes.luma_stride};
    }

    auto frame::chroma() const noexcept -> media::frame_plane {
        const auto planes = layout_of(m_info);
        return {.data = std::span{m_data}.subspan(planes.luma_size), .stride = planes.chroma_stride};
    }

    auto frame::bytes() noexcept -> std::span<std::byte> {
        return m_data;
    }

    auto frame::to_image(media::pixel_format format) const -> std::expected<media::image, rei::error> {
        auto made = media::image::make({
            .width = m_info.width,
            .height = m_info.height,
            .format = format,
            .color = m_info.color,
        });
        if (!made) {
            return made;
        }

        return media::convert(*this, made->pixels()).transform([&] -> media::image {
            return *std::move(made);
        });
    }

    auto detail::yuv_planes(const media::frame_info& info) noexcept -> yuv::planes {
        auto depth = std::uint8_t{8};
        if (info.format == media::frame_format::p010) {
            depth = 10;
        } else if (info.format == media::frame_format::p012) {
            depth = 12;
        }

        auto matrix = yuv::matrix::bt601;
        if (info.matrix == media::matrix::identity) {
            matrix = yuv::matrix::identity;
        } else if (info.matrix == media::matrix::bt709) {
            matrix = yuv::matrix::bt709;
        } else if (info.matrix == media::matrix::bt2020) {
            matrix = yuv::matrix::bt2020;
        }

        const auto siting = info.siting;
        auto across = yuv::siting::between;
        if (siting == media::chroma_siting::left || siting == media::chroma_siting::top_left ||
            siting == media::chroma_siting::bottom_left || siting == media::chroma_siting::unspecified) {
            across = yuv::siting::on_first;
        }
        auto down = yuv::siting::between;
        if (siting == media::chroma_siting::top_left || siting == media::chroma_siting::top) {
            down = yuv::siting::on_first;
        } else if (siting == media::chroma_siting::bottom_left || siting == media::chroma_siting::bottom) {
            down = yuv::siting::on_second;
        }

        return {
            .width = info.width,
            .height = info.height,
            .depth = depth,
            .layout = yuv::layout::yuv420,
            .matrix = matrix,
            .full_range = info.range == media::range::full,
            .y = {},
            .u = {},
            .v = {},
            .interleaved = true,
            .high_bits = depth > 8,
            .across = across,
            .down = down,
        };
    }

    auto convert(const media::frame& source, media::pixels destination) -> std::expected<void, rei::error> {
        const auto& info = source.info();
        if (auto fits = detail::check(destination, "destination"); !fits) {
            return fits;
        }
        if (info.width == 0 || info.height == 0) {
            return std::unexpected(
                rei::error{media::error_code::invalid_argument, "the frame holds nothing"});
        }
        if (info.width != destination.info.width || info.height != destination.info.height) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the frame is {}x{} and the destination {}x{}", info.width, info.height,
                            destination.info.width, destination.info.height),
            });
        }

        const auto luma = source.luma();
        const auto chroma = source.chroma();
        auto planes = detail::yuv_planes(info);
        planes.y = {.data = luma.data, .stride = luma.stride};
        planes.u = {.data = chroma.data, .stride = chroma.stride};
        planes.v = planes.u;
        yuv::convert(planes, destination);
        return {};
    }
} // namespace rei::media
