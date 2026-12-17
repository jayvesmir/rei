#include <array>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <span>
#include <string_view>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/media/audio.hpp"
#include "rei/media/image/core.hpp"

namespace rei::media {
    namespace {
        constexpr auto wav_extensions = std::to_array<std::string_view>({".wav"});
        constexpr auto flac_extensions = std::to_array<std::string_view>({".flac"});
        constexpr auto mp3_extensions = std::to_array<std::string_view>({".mp3"});
        constexpr auto mp4_extensions = std::to_array<std::string_view>({".m4a", ".mp4"});
        constexpr auto matroska_extensions = std::to_array<std::string_view>({".mka", ".mkv"});
        constexpr auto ogg_extensions = std::to_array<std::string_view>({".opus", ".ogg", ".oga"});

        template <typename ContainerType, typename CodecType>
        auto write(const media::sound& sound, const std::filesystem::path& file, const CodecType& encoding)
            -> std::expected<void, rei::error> {
            using writer = media::basic_audio_writer<media::basic_muxer<ContainerType>,
                                                     media::basic_audio_encoder<CodecType>>;
            auto output = writer::create(file, sound.info(), encoding);
            if (!output) {
                return std::unexpected(std::move(output).error());
            }
            if (auto written = output->write(sound); !written) {
                return std::unexpected(detail::in_file(written.error(), file));
            }

            return output->close().transform_error(
                [&](const rei::error& error) -> rei::error { return detail::in_file(error, file); });
        }
    } // namespace

    auto sound::load(const std::filesystem::path& file) -> std::expected<media::sound, rei::error> {
        return sound::load<media::demuxer, media::audio_decoder>(file);
    }

    auto sound::decode(std::span<const std::byte> data) -> std::expected<media::sound, rei::error> {
        return sound::decode<media::demuxer, media::audio_decoder>(data);
    }

    auto sound::save(const std::filesystem::path& file) const -> std::expected<void, rei::error> {
        if (detail::has_extension(file, flac_extensions)) {
            return save(file, media::flac{});
        }
        if (detail::has_extension(file, mp3_extensions)) {
            return save(file, media::mp3{});
        }
        if (detail::has_extension(file, mp4_extensions)) {
            return save(file, media::aac{});
        }
        if (detail::has_extension(file, matroska_extensions) || detail::has_extension(file, ogg_extensions)) {
            return save(file, media::opus{});
        }

        return save(file, media::pcm{});
    }

    template <media::encoding_audio_codec CodecType>
    auto sound::save(const std::filesystem::path& file, const CodecType& encoding) const
        -> std::expected<void, rei::error> {
        if (detail::has_extension(file, wav_extensions)) {
            return write<media::wav>(*this, file, encoding);
        }
        if (detail::has_extension(file, flac_extensions)) {
            return write<media::flac>(*this, file, encoding);
        }
        if (detail::has_extension(file, mp3_extensions)) {
            return write<media::mp3>(*this, file, encoding);
        }
        if (detail::has_extension(file, mp4_extensions)) {
            return write<media::mp4>(*this, file, encoding);
        }
        if (detail::has_extension(file, matroska_extensions)) {
            return write<media::matroska>(*this, file, encoding);
        }
        if (detail::has_extension(file, ogg_extensions)) {
            return write<media::ogg>(*this, file, encoding);
        }

        return std::unexpected(
            detail::unknown_extension(file, {"WAV (.wav)", "FLAC (.flac)", "MP3 (.mp3)", "MP4 (.m4a, .mp4)",
                                             "Matroska (.mka, .mkv)", "Ogg (.opus, .ogg, .oga)"}));
    }

    template auto sound::save<media::pcm>(const std::filesystem::path& file, const media::pcm& encoding) const
        -> std::expected<void, rei::error>;
    template auto sound::save<media::flac>(const std::filesystem::path& file,
                                           const media::flac& encoding) const
        -> std::expected<void, rei::error>;
    template auto sound::save<media::aac>(const std::filesystem::path& file, const media::aac& encoding) const
        -> std::expected<void, rei::error>;
    template auto sound::save<media::mp3>(const std::filesystem::path& file, const media::mp3& encoding) const
        -> std::expected<void, rei::error>;
    template auto sound::save<media::opus>(const std::filesystem::path& file,
                                           const media::opus& encoding) const
        -> std::expected<void, rei::error>;
} // namespace rei::media
