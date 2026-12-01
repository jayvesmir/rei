#include <cstddef>
#include <expected>
#include <filesystem>
#include <span>

#include "rei/core/error.hpp"
#include "rei/media/image.hpp"

namespace rei::media {
    auto image::load(const std::filesystem::path& file, const media::decode_options& options)
        -> std::expected<media::image, rei::error> {
        return image::load<media::png, media::jpeg, media::avif>(file, options);
    }

    auto image::decode(std::span<const std::byte> data, const media::decode_options& options)
        -> std::expected<media::image, rei::error> {
        return image::decode<media::png, media::jpeg, media::avif>(data, options);
    }

    auto image::save(const std::filesystem::path& file) const -> std::expected<void, rei::error> {
        return media::save<media::png, media::jpeg, media::avif>(*this, file);
    }

    auto save(media::const_pixels source, const std::filesystem::path& file)
        -> std::expected<void, rei::error> {
        return media::save<media::png, media::jpeg, media::avif>(source, file);
    }
} // namespace rei::media
