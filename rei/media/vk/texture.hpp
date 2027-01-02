#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/media/image/core.hpp"

namespace rei::media::vk {
    struct texture_options {
        media::decode_options decode{};
        std::optional<gpu::vk::format> format{};
        bool mipmaps{false};
        gpu::vk::image_usage usage{gpu::vk::image_usage::sampled};
        std::optional<gpu::vk::access> home{};
        std::string name{};
    };

    struct read_options {
        std::uint32_t mip{};
        std::uint32_t layer{};
        std::optional<media::color_space> color{};
    };

    namespace detail {
        struct texture_format {
            gpu::vk::format format;
            media::pixel_format storage;
        };

        struct staging {
            gpu::vk::image texture;
            gpu::vk::buffer buffer;
            media::pixels target;
        };

        [[nodiscard]] auto format_for(const media::image_info& source, std::optional<gpu::vk::format> chosen)
            -> std::expected<detail::texture_format, rei::error>;
        [[nodiscard]] auto stage(const gpu::vk::device& device, const media::image_info& source,
                                 const vk::texture_options& options)
            -> std::expected<detail::staging, rei::error>;
        [[nodiscard]] auto submit(const gpu::vk::device& device, detail::staging staged,
                                  const vk::texture_options& options)
            -> std::expected<gpu::vk::image, rei::error>;
    } // namespace detail

    [[nodiscard]] auto upload(const gpu::vk::device& device, media::const_pixels source,
                              const vk::texture_options& options = {})
        -> std::expected<gpu::vk::image, rei::error>;

    [[nodiscard]] auto load(const gpu::vk::device& device, const std::filesystem::path& file,
                            const vk::texture_options& options = {})
        -> std::expected<gpu::vk::image, rei::error>;
    [[nodiscard]] auto decode(const gpu::vk::device& device, std::span<const std::byte> data,
                              const vk::texture_options& options = {})
        -> std::expected<gpu::vk::image, rei::error>;

    template <media::readable_image_format... FormatTypes>
        requires(sizeof...(FormatTypes) > 0)
    [[nodiscard]] auto decode(const gpu::vk::device& device, std::span<const std::byte> data,
                              const vk::texture_options& options = {})
        -> std::expected<gpu::vk::image, rei::error> {
        auto decoder = media::basic_image_decoder<FormatTypes...>::make(data, options.decode);
        if (!decoder) {
            return std::unexpected(std::move(decoder).error());
        }

        auto info = decoder->info();
        info.alpha = options.decode.alpha;

        auto staged = detail::stage(device, info, options);
        if (!staged) {
            return std::unexpected(std::move(staged).error());
        }
        if (auto read = decoder->read(staged->target); !read) {
            return std::unexpected(std::move(read).error());
        }

        return detail::submit(device, *std::move(staged), options);
    }

    template <media::readable_image_format... FormatTypes>
        requires(sizeof...(FormatTypes) > 0)
    [[nodiscard]] auto load(const gpu::vk::device& device, const std::filesystem::path& file,
                            const vk::texture_options& options = {})
        -> std::expected<gpu::vk::image, rei::error> {
        return media::detail::read_file(file).and_then(
            [&](const std::vector<std::byte>& bytes) -> std::expected<gpu::vk::image, rei::error> {
                return vk::decode<FormatTypes...>(device, bytes, options)
                    .transform_error([&](const rei::error& error) -> rei::error {
                        return media::detail::in_file(error, file);
                    });
            });
    }

    [[nodiscard]] auto read(const gpu::vk::device& device, const gpu::vk::image& texture,
                            const vk::read_options& options = {}) -> std::expected<media::image, rei::error>;

    [[nodiscard]] auto save(const gpu::vk::device& device, const gpu::vk::image& texture,
                            const std::filesystem::path& file) -> std::expected<void, rei::error>;

    template <media::writable_image_format... FormatTypes>
        requires(sizeof...(FormatTypes) > 0)
    [[nodiscard]] auto save(const gpu::vk::device& device, const gpu::vk::image& texture,
                            const std::filesystem::path& file) -> std::expected<void, rei::error> {
        return vk::read(device, texture)
            .and_then([&](const media::image& contents) -> std::expected<void, rei::error> {
                return contents.save<FormatTypes...>(file);
            });
    }

    template <media::image_encoding EncodingType>
    [[nodiscard]] auto save(const gpu::vk::device& device, const gpu::vk::image& texture,
                            const std::filesystem::path& file, const EncodingType& encoding)
        -> std::expected<void, rei::error> {
        return vk::read(device, texture)
            .and_then([&](const media::image& contents) -> std::expected<void, rei::error> {
                return contents.save(file, encoding);
            });
    }

    template <media::image_encoding EncodingType>
    [[nodiscard]] auto encode(const gpu::vk::device& device, const gpu::vk::image& texture,
                              const EncodingType& encoding)
        -> std::expected<std::vector<std::byte>, rei::error> {
        return vk::read(device, texture)
            .and_then([&](const media::image& contents) -> std::expected<std::vector<std::byte>, rei::error> {
                return contents.encode(encoding);
            });
    }
} // namespace rei::media::vk
