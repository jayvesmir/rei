#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/media/backend/apple/picture.hpp"
#include "rei/media/backend/apple/pixel_buffer.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::vk::detail {
    namespace {
        auto format_of(media::frame_format format) noexcept -> gpu::vk::format {
            return format == media::frame_format::nv12 ? gpu::vk::format::g8_b8r8_2plane_420_unorm
                                                       : gpu::vk::format::g16_b16r16_2plane_420_unorm;
        }

        auto padded(std::span<const std::byte> plane, std::size_t unit, std::size_t columns, std::size_t rows,
                    std::size_t wide, std::size_t tall) -> std::vector<std::byte> {
            auto grown = std::vector<std::byte>(unit * wide * tall);
            for (auto row = 0uz; row < tall; row++) {
                const auto from = plane.subspan(std::min(row, rows - 1) * columns * unit, columns * unit);
                const auto into = std::span{grown}.subspan(row * wide * unit, wide * unit);
                std::ranges::copy(from, into.begin());
                for (auto column = columns; column < wide; column++) {
                    std::ranges::copy(from.last(unit), into.subspan(column * unit, unit).begin());
                }
            }

            return grown;
        }
    } // namespace

    auto planes_image(const gpu::vk::device& device, media::frame_format format, std::uint32_t width,
                      std::uint32_t height, gpu::vk::image_usage usage, std::string_view name)
        -> std::expected<gpu::vk::image, rei::error> {
        if (format == media::frame_format::p012) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                "CoreVideo has pixel buffers of 8 and 10-bit two-plane 4:2:0 frames, and none of 12 bits",
            });
        }

        return gpu::vk::image::make(
            device, {
                        .format = format_of(format),
                        .extent = {.width = width + (width % 2), .height = height + (height % 2)},
                        .usage = usage,
                        .name = std::string{name},
                    });
    }

    auto upload(gpu::vk::commands& commands, const apple::pixel_buffer& source,
                const gpu::vk::image& destination) -> std::expected<void, rei::error> {
        const auto format = source.format();
        const auto extent = destination.extent();
        const auto width = source.width();
        const auto height = source.height();
        if (!format || destination.format() != format_of(*format) || width == 0 || height == 0 ||
            width > extent.width || height > extent.height) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a {}x{} pixel buffer doesn't go into a {}x{} image of VkFormat {}", width,
                            height, extent.width, extent.height, std::to_underlying(destination.format())),
            });
        }

        const auto sample = *format == media::frame_format::nv12 ? 1uz : 2uz;
        return source.read([&](std::span<const std::byte> luma, std::span<const std::byte> chroma) -> void {
            if (width == extent.width && height == extent.height) {
                commands.upload(destination, luma, {.plane = 0});
                commands.upload(destination, chroma, {.plane = 1});
                return;
            }

            commands.upload(destination, padded(luma, sample, width, height, extent.width, extent.height),
                            {.plane = 0});
            commands.upload(destination,
                            padded(chroma, sample * 2, (width + 1) / 2, (height + 1) / 2, extent.width / 2,
                                   extent.height / 2),
                            {.plane = 1});
        });
    }

    auto download(const gpu::vk::device& device, const gpu::vk::image& source, gpu::vk::ticket after,
                  apple::pixel_buffer& destination) -> std::expected<void, rei::error> {
        const auto format = destination.format();
        const auto extent = source.extent();
        if (!format || source.format() != format_of(*format) || destination.width() != extent.width ||
            destination.height() != extent.height) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a {}x{} image of VkFormat {} doesn't go into a {}x{} pixel buffer", extent.width,
                            extent.height, std::to_underlying(source.format()), destination.width(),
                            destination.height()),
            });
        }

        const auto sample = *format == media::frame_format::nv12 ? 1uz : 2uz;
        const auto luma_size = std::size_t{extent.width} * extent.height * sample;
        const auto chroma_size = luma_size / 2;
        const auto buffer = gpu::vk::buffer::make(device, {
                                                              .size = luma_size + chroma_size,
                                                              .usage = gpu::vk::buffer_usage::transfer_dst,
                                                              .host = gpu::vk::host_access::read_write,
                                                              .name = "pixel buffer readback",
                                                          });
        if (!buffer) {
            return std::unexpected(buffer.error());
        }

        const auto queue = device.queue();
        auto commands = queue.record("read planes");
        commands.take(source);
        commands.copy(source, *buffer, {.plane = 0});
        commands.copy(source, *buffer, {.plane = 1, .buffer_offset = luma_size});
        const auto copied = queue.submit(std::move(commands), {after});
        if (!copied) {
            return std::unexpected(copied.error());
        }
        if (auto waited = device.wait(*copied); !waited) {
            return waited;
        }

        auto planes = std::vector<std::byte>(luma_size + chroma_size);
        if (auto fetched = buffer->read(planes, 0); !fetched) {
            return fetched;
        }

        return destination.write(std::span{planes}.first(luma_size), std::span{planes}.subspan(luma_size));
    }
} // namespace rei::media::vk::detail
