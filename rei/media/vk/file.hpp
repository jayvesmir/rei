#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/media/audio.hpp"
#include "rei/media/audio/core.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/tracks.hpp"
#include "rei/media/vk/video.hpp"

namespace rei::media::vk {
    struct file_options {
        vk::video_decoder_options video{};
        media::audio_options audio{};
    };

    template <media::file_demuxer DemuxerType, vk::frame_decoder FrameDecoderType, typename AudioDecoderType>
    class basic_file {
      public:
        using video_type = vk::basic_video<DemuxerType, FrameDecoderType>;
        using audio_type = media::basic_audio<DemuxerType, AudioDecoderType>;
        using part = std::variant<vk::frame, media::sound>;

      private:
        std::optional<video_type> m_video;
        std::optional<audio_type> m_audio;

        basic_file(std::optional<video_type> video, std::optional<audio_type> audio) noexcept
            : m_video(std::move(video)), m_audio(std::move(audio)) {}

      public:
        [[nodiscard]] static auto open(const gpu::vk::device& device, const DemuxerType& demuxer,
                                       const vk::file_options& options = {})
            -> std::expected<basic_file, rei::error> {
            const auto has = [&]<typename StreamType>(std::type_identity<StreamType>) -> bool {
                return std::ranges::any_of(demuxer.tracks(), [](const media::track_info& track) -> bool {
                    return std::holds_alternative<StreamType>(track.stream);
                });
            };
            const auto pictures = has(std::type_identity<media::video_stream>{});
            const auto sounds = has(std::type_identity<media::audio_stream>{});
            if (!pictures && !sounds) {
                return std::unexpected(
                    rei::error{media::error_code::not_supported, "the file has no video and no audio track"});
            }

            auto video = std::optional<video_type>{};
            if (pictures) {
                auto opened = video_type::open(device, demuxer, options.video);
                if (!opened) {
                    return std::unexpected(std::move(opened).error());
                }

                video = *std::move(opened);
            }

            auto audio = std::optional<audio_type>{};
            if (sounds) {
                auto opened = audio_type::open(demuxer, options.audio);
                if (!opened) {
                    return std::unexpected(std::move(opened).error());
                }

                audio = *std::move(opened);
            }

            return basic_file{std::move(video), std::move(audio)};
        }

        [[nodiscard]] static auto open(const gpu::vk::device& device, const std::filesystem::path& file,
                                       const vk::file_options& options = {})
            -> std::expected<basic_file, rei::error> {
            auto demuxer = DemuxerType::open(file);
            if (!demuxer) {
                return std::unexpected(std::move(demuxer).error());
            }

            return open(device, *demuxer, options)
                .transform_error([&](const rei::error& error) -> rei::error {
                    return media::detail::in_file(error, file);
                });
        }

        [[nodiscard]] auto video() noexcept -> std::optional<video_type>& { return m_video; }
        [[nodiscard]] auto video() const noexcept -> const std::optional<video_type>& { return m_video; }
        [[nodiscard]] auto audio() noexcept -> std::optional<audio_type>& { return m_audio; }
        [[nodiscard]] auto audio() const noexcept -> const std::optional<audio_type>& { return m_audio; }

        [[nodiscard]] auto next() -> std::expected<std::optional<part>, rei::error> {
            auto picture = std::optional<std::chrono::nanoseconds>{};
            if (m_video) {
                const auto upcoming = m_video->upcoming();
                if (!upcoming) {
                    return std::unexpected(upcoming.error());
                }

                picture = upcoming->transform([&](media::ticks time) -> std::chrono::nanoseconds {
                    return m_video->stream().time_base.to_duration(time);
                });
            }

            if (m_audio && (!picture || m_audio->position() <= *picture)) {
                auto sound = m_audio->next();
                if (!sound) {
                    return std::unexpected(std::move(sound).error());
                }
                if (*sound) {
                    return part{**std::move(sound)};
                }
            }
            if (!picture) {
                return std::nullopt;
            }

            return m_video->next().transform([](std::optional<vk::frame> frame) -> std::optional<part> {
                return std::move(frame).transform([](vk::frame shown) -> part { return std::move(shown); });
            });
        }

        [[nodiscard]] auto seek(std::chrono::nanoseconds time) -> std::expected<void, rei::error> {
            if (m_video) {
                if (auto sought = m_video->seek(time); !sought) {
                    return sought;
                }
            }

            return m_audio ? m_audio->seek(time) : std::expected<void, rei::error>{};
        }
    };

    using file = vk::basic_file<media::demuxer, vk::video_decoder, media::audio_decoder>;
} // namespace rei::media::vk
