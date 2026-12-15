#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <string_view>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/vk/texture.hpp"

namespace rei::media::vk {
    namespace {
        constexpr auto formats = std::to_array<detail::texture_format>({
            {.format = gpu::vk::format::r8_unorm, .storage = media::pixel_format::gray8},
            {.format = gpu::vk::format::r8g8_unorm, .storage = media::pixel_format::gray_alpha8},
            {.format = gpu::vk::format::r8g8b8a8_unorm, .storage = media::pixel_format::rgba8},
            {.format = gpu::vk::format::r8g8b8a8_srgb, .storage = media::pixel_format::rgba8},
            {.format = gpu::vk::format::b8g8r8a8_unorm, .storage = media::pixel_format::bgra8},
            {.format = gpu::vk::format::b8g8r8a8_srgb, .storage = media::pixel_format::bgra8},
            {.format = gpu::vk::format::r16_unorm, .storage = media::pixel_format::gray16},
            {.format = gpu::vk::format::r16g16_unorm, .storage = media::pixel_format::gray_alpha16},
            {.format = gpu::vk::format::r16g16b16a16_unorm, .storage = media::pixel_format::rgba16},
        });

        constexpr auto listed = std::string_view{
            "r8_unorm, r8g8_unorm, r8g8b8a8_unorm, r8g8b8a8_srgb, b8g8r8a8_unorm, b8g8r8a8_srgb, r16_unorm, "
            "r16g16_unorm and r16g16b16a16_unorm",
        };

        auto storage_of(gpu::vk::format format) noexcept -> std::optional<media::pixel_format> {
            for (const auto& known : formats) {
                if (known.format == format) {
                    return known.storage;
                }
            }

            return std::nullopt;
        }
    } // namespace

    auto detail::format_for(const media::image_info& source, std::optional<gpu::vk::format> chosen)
        -> std::expected<detail::texture_format, rei::error> {
        const auto transfer = source.color.transfer;
        const auto encoded = transfer == media::transfer::srgb || transfer == media::transfer::bt709 ||
                             transfer == media::transfer::unspecified;
        auto format = encoded ? gpu::vk::format::r8g8b8a8_srgb : gpu::vk::format::r8g8b8a8_unorm;
        if (chosen) {
            format = *chosen;
        } else if (media::detail::layout_of(source.format).sample_bytes == 2) {
            format = gpu::vk::format::r16g16b16a16_unorm;
        }

        const auto storage = storage_of(format);
        if (!storage) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a texture's format is one of {}, not VkFormat {}", listed,
                            std::to_underlying(format)),
            });
        }

        return detail::texture_format{.format = format, .storage = *storage};
    }

    auto detail::stage(const gpu::vk::device& device, const media::image_info& source,
                       const vk::texture_options& options) -> std::expected<detail::staging, rei::error> {
        if (options.home == gpu::vk::access::manual) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "a texture rei fills can't have the manual home: rei records the copy itself and needs a "
                "home to leave the image in",
            });
        }

        const auto chosen = detail::format_for(source, options.format);
        if (!chosen) {
            return std::unexpected(chosen.error());
        }

        const auto extent = gpu::vk::extent{.width = source.width, .height = source.height};
        auto texture = gpu::vk::image::make(
            device, {
                        .format = chosen->format,
                        .extent = extent,
                        .usage = options.usage | gpu::vk::image_usage::transfer_src |
                                 gpu::vk::image_usage::transfer_dst,
                        .mip_levels = options.mipmaps ? gpu::vk::mip_count(extent) : std::uint32_t{1},
                        .home = options.home,
                        .name = options.name,
                    });
        if (!texture) {
            return std::unexpected(std::move(texture).error());
        }

        auto target = source;
        target.format = chosen->storage;
        auto buffer = gpu::vk::buffer::make(device, {
                                                        .size = target.size_bytes(),
                                                        .usage = gpu::vk::buffer_usage::transfer_src,
                                                        .host = gpu::vk::host_access::write,
                                                        .name = "staging",
                                                    });
        if (!buffer) {
            return std::unexpected(std::move(buffer).error());
        }

        const auto bytes = buffer->bytes();
        return detail::staging{
            .texture = std::move(*texture),
            .buffer = std::move(*buffer),
            .target = {.info = target, .data = bytes},
        };
    }

    auto detail::submit(const gpu::vk::device& device, detail::staging staged,
                        const vk::texture_options& options) -> std::expected<gpu::vk::image, rei::error> {
        if (auto flushed = staged.buffer.flush(); !flushed) {
            return std::unexpected(std::move(flushed).error());
        }

        const auto queue = device.queue();
        auto commands = queue.record(options.name);
        commands.copy(staged.buffer, staged.texture);
        if (options.mipmaps) {
            commands.generate_mipmaps(staged.texture);
        }

        return queue.submit(std::move(commands)).transform([&](gpu::vk::ticket) -> gpu::vk::image {
            return std::move(staged.texture);
        });
    }

    auto upload(const gpu::vk::device& device, media::const_pixels source, const vk::texture_options& options)
        -> std::expected<gpu::vk::image, rei::error> {
        if (auto fits = media::detail::check(source, "source"); !fits) {
            return std::unexpected(std::move(fits).error());
        }

        auto staged = detail::stage(device, source.info, options);
        if (!staged) {
            return std::unexpected(std::move(staged).error());
        }
        if (auto converted = media::convert(source, staged->target); !converted) {
            return std::unexpected(std::move(converted).error());
        }

        return detail::submit(device, *std::move(staged), options);
    }

    auto read(const gpu::vk::device& device, const gpu::vk::image& texture, const vk::read_options& options)
        -> std::expected<media::image, rei::error> {
        const auto storage = storage_of(texture.format());
        const auto extent = texture.extent();
        if (!storage) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the texture's format is VkFormat {}, and rei reads {}: blit a float or "
                            "block-compressed texture into an r8g8b8a8 or r16g16b16a16_unorm image first, or "
                            "draw a depth one into such an image",
                            std::to_underlying(texture.format()), listed),
            });
        }
        if (texture.samples() != 1) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the texture has {} samples per pixel, and rei reads one: resolve it into a "
                            "single-sampled image first",
                            texture.samples()),
            });
        }
        if (extent.depth != 1) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the texture is 3D, {}x{}x{}, and rei reads 2D textures into an image",
                            extent.width, extent.height, extent.depth),
            });
        }
        if (options.mip >= texture.mip_levels()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the texture's mips go up to {}, so it has no mip {}", texture.mip_levels() - 1,
                            options.mip),
            });
        }
        if (options.layer >= texture.array_layers()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the texture's layers go up to {}, so it has no layer {}",
                            texture.array_layers() - 1, options.layer),
            });
        }

        auto made = media::image::make({
            .width = std::max(extent.width >> options.mip, std::uint32_t{1}),
            .height = std::max(extent.height >> options.mip, std::uint32_t{1}),
            .format = *storage,
            .color = options.color.value_or(media::srgb),
        });
        if (!made) {
            return made;
        }

        auto buffer = gpu::vk::buffer::make(device, {
                                                        .size = made->bytes().size(),
                                                        .usage = gpu::vk::buffer_usage::transfer_dst,
                                                        .host = gpu::vk::host_access::read_write,
                                                        .name = "readback",
                                                    });
        if (!buffer) {
            return std::unexpected(std::move(buffer).error());
        }

        const auto queue = device.queue();
        auto commands = queue.record("read");
        commands.copy(texture, *buffer, {.mip = options.mip, .layer = options.layer});

        const auto ticket = queue.submit(std::move(commands));
        if (!ticket) {
            return std::unexpected(ticket.error());
        }
        if (auto waited = device.wait(*ticket); !waited) {
            return std::unexpected(std::move(waited).error());
        }
        if (auto copied = buffer->read(made->bytes()); !copied) {
            return std::unexpected(std::move(copied).error());
        }

        return made;
    }
} // namespace rei::media::vk
