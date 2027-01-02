#pragma once

#include <algorithm>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <filesystem>
#include <format>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/media/audio.hpp"
#include "rei/media/audio/aac.hpp"
#include "rei/media/audio/core.hpp"
#include "rei/media/audio/opus.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/tracks.hpp"
#include "rei/media/video/av1.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/h264.hpp"
#include "rei/media/video/h265.hpp"
#include "rei/media/video/matroska.hpp"
#include "rei/media/video/mp4.hpp"

namespace rei::media::vk {
    namespace detail {
        template <typename CodecType> class codec_decoder;
        struct texture_pipelines;
    } // namespace detail

    class frame;

    template <media::video_codec CodecType> class basic_video_encoder;

    struct frame_texture_options {
        std::optional<gpu::vk::format> format{};
        bool orient{true};
        gpu::vk::image_usage usage{gpu::vk::image_usage::sampled};
        std::string name{};
    };

    [[nodiscard]] auto texture(const gpu::vk::device& device, const vk::frame& frame,
                               const vk::frame_texture_options& options = {})
        -> std::expected<gpu::vk::image, rei::error>;

    class frame {
      private:
        template <typename CodecType> friend class detail::codec_decoder;
        template <media::video_codec CodecType> friend class vk::basic_video_encoder;
        friend auto vk::texture(const gpu::vk::device& device, const vk::frame& frame,
                                const vk::frame_texture_options& options)
            -> std::expected<gpu::vk::image, rei::error>;

        std::shared_ptr<const gpu::vk::image> m_picture;
        std::shared_ptr<detail::texture_pipelines> m_pipelines;
        media::frame_info m_info;
        media::orientation m_orientation{media::orientation::upright};
        media::ticks m_time{};
        media::time_base m_time_base{};
        std::optional<media::ticks> m_duration;
        gpu::vk::ticket m_ticket{};

        frame(std::shared_ptr<const gpu::vk::image> picture,
              std::shared_ptr<detail::texture_pipelines> pipelines, const media::frame_info& info,
              media::orientation orientation, media::ticks time, media::time_base base,
              std::optional<media::ticks> duration, gpu::vk::ticket ticket) noexcept;

      public:
        [[nodiscard]] auto info() const noexcept -> const media::frame_info&;
        [[nodiscard]] auto orientation() const noexcept -> media::orientation;
        [[nodiscard]] auto time() const noexcept -> media::ticks;
        [[nodiscard]] auto time_base() const noexcept -> media::time_base;
        [[nodiscard]] auto duration() const noexcept -> std::optional<media::ticks>;
        [[nodiscard]] auto image() const noexcept -> const gpu::vk::image&;
        [[nodiscard]] auto ticket() const noexcept -> gpu::vk::ticket;

        auto time(media::ticks time) noexcept -> void;
    };

    struct video_decoder_options {
        std::string name{};
    };

    namespace detail {
        template <typename CodecType> class codec_decoder {
          private:
            struct state;

            std::unique_ptr<codec_decoder::state> m_state;

            explicit codec_decoder(std::unique_ptr<codec_decoder::state> state) noexcept;

          public:
            [[nodiscard]] static auto supports(const gpu::vk::device& device,
                                               const media::video_stream& stream)
                -> std::expected<void, rei::error>;
            [[nodiscard]] static auto make(const gpu::vk::device& device, const media::video_stream& stream,
                                           const vk::video_decoder_options& options)
                -> std::expected<codec_decoder, rei::error>;

            codec_decoder(codec_decoder&& other) noexcept;
            auto operator=(codec_decoder&& other) noexcept -> codec_decoder&;
            ~codec_decoder();

            [[nodiscard]] auto decode(const media::packet& packet)
                -> std::expected<std::vector<vk::frame>, rei::error>;
            [[nodiscard]] auto flush() -> std::expected<std::vector<vk::frame>, rei::error>;
            auto reset() noexcept -> void;
        };

        extern template class codec_decoder<media::av1>;
        extern template class codec_decoder<media::h264>;
        extern template class codec_decoder<media::h265>;
    } // namespace detail

    template <media::video_codec... CodecTypes>
        requires(sizeof...(CodecTypes) > 0)
    class basic_video_decoder {
      private:
        using decoders = std::variant<detail::codec_decoder<CodecTypes>...>;

        decoders m_decoder;

        explicit basic_video_decoder(decoders decoder) noexcept : m_decoder(std::move(decoder)) {}

        template <std::size_t index>
        [[nodiscard]] static auto _supports(const gpu::vk::device& device, const media::video_stream& stream)
            -> std::expected<void, rei::error> {
            using codec_type = std::tuple_element_t<index, std::tuple<CodecTypes...>>;

            if (!codec_type{}.matches(stream)) {
                if constexpr (index + 1 < sizeof...(CodecTypes)) {
                    return _supports<index + 1>(device, stream);
                } else {
                    return std::unexpected(
                        media::detail::unrecognized({std::string_view{CodecTypes{}.name()}...}));
                }
            }

            return detail::codec_decoder<codec_type>::supports(device, stream);
        }

        template <std::size_t index>
        [[nodiscard]] static auto _make(const gpu::vk::device& device, const media::video_stream& stream,
                                        const vk::video_decoder_options& options)
            -> std::expected<basic_video_decoder, rei::error> {
            using codec_type = std::tuple_element_t<index, std::tuple<CodecTypes...>>;

            if (!codec_type{}.matches(stream)) {
                if constexpr (index + 1 < sizeof...(CodecTypes)) {
                    return _make<index + 1>(device, stream, options);
                } else {
                    return std::unexpected(
                        media::detail::unrecognized({std::string_view{CodecTypes{}.name()}...}));
                }
            }

            return detail::codec_decoder<codec_type>::make(device, stream, options)
                .transform([](detail::codec_decoder<codec_type> decoder) -> basic_video_decoder {
                    return basic_video_decoder{decoders{std::in_place_index<index>, std::move(decoder)}};
                });
        }

      public:
        [[nodiscard]] static auto supports(const gpu::vk::device& device, const media::video_stream& stream)
            -> std::expected<void, rei::error> {
            return _supports<0>(device, stream);
        }

        [[nodiscard]] static auto make(const gpu::vk::device& device, const media::video_stream& stream,
                                       const vk::video_decoder_options& options = {})
            -> std::expected<basic_video_decoder, rei::error> {
            return _make<0>(device, stream, options);
        }

        [[nodiscard]] auto decode(const media::packet& packet)
            -> std::expected<std::vector<vk::frame>, rei::error> {
            return std::visit(
                [&](auto& decoder) -> std::expected<std::vector<vk::frame>, rei::error> {
                    return decoder.decode(packet);
                },
                m_decoder);
        }

        [[nodiscard]] auto flush() -> std::expected<std::vector<vk::frame>, rei::error> {
            return std::visit(
                [](auto& decoder) -> std::expected<std::vector<vk::frame>, rei::error> {
                    return decoder.flush();
                },
                m_decoder);
        }

        auto reset() noexcept -> void {
            std::visit([](auto& decoder) noexcept -> void { decoder.reset(); }, m_decoder);
        }
    };

    using video_decoder = vk::basic_video_decoder<media::av1, media::h264, media::h265>;

    [[nodiscard]] auto read(const gpu::vk::device& device, const vk::frame& frame)
        -> std::expected<media::frame, rei::error>;

    template <typename DecoderType>
    concept frame_decoder =
        std::movable<DecoderType> &&
        requires(DecoderType& decoder, const gpu::vk::device& device, const media::video_stream& stream,
                 const vk::video_decoder_options& options, const media::packet& packet) {
            {
                DecoderType::make(device, stream, options)
            } -> std::same_as<std::expected<DecoderType, rei::error>>;
            { decoder.decode(packet) } -> std::same_as<std::expected<std::vector<vk::frame>, rei::error>>;
            { decoder.flush() } -> std::same_as<std::expected<std::vector<vk::frame>, rei::error>>;
            { decoder.reset() } noexcept -> std::same_as<void>;
        };

    template <media::file_demuxer DemuxerType, vk::frame_decoder DecoderType> class basic_video {
      private:
        using track = DemuxerType::video_track;

        track m_track;
        DecoderType m_decoder;
        std::deque<vk::frame> m_ready;
        std::optional<media::ticks> m_target;
        std::optional<media::ticks> m_start;
        std::optional<media::ticks> m_backed_from;
        std::optional<vk::frame> m_held;

        basic_video(track opened, DecoderType decoder) noexcept
            : m_track(std::move(opened)), m_decoder(std::move(decoder)) {}

        [[nodiscard]] auto _back_up() -> std::expected<bool, rei::error> {
            if (!m_start || *m_start > *m_target || *m_start == std::numeric_limits<media::ticks>::min() ||
                (m_backed_from && *m_start >= *m_backed_from)) {
                return false;
            }

            m_backed_from = std::exchange(m_start, std::nullopt);
            if (auto sought = m_track.seek(*m_backed_from - 1); !sought) {
                return std::unexpected(std::move(sought).error());
            }

            m_decoder.reset();
            m_ready.clear();
            m_held.reset();
            return true;
        }

      public:
        [[nodiscard]] static auto open(const gpu::vk::device& device, track opened,
                                       const vk::video_decoder_options& options = {})
            -> std::expected<basic_video, rei::error> {
            auto decoder = DecoderType::make(device, opened.stream(), options);
            if (!decoder) {
                return std::unexpected(std::move(decoder).error());
            }

            return basic_video{std::move(opened), *std::move(decoder)};
        }

        [[nodiscard]] static auto open(const gpu::vk::device& device, const DemuxerType& demuxer,
                                       const vk::video_decoder_options& options = {})
            -> std::expected<basic_video, rei::error> {
            return demuxer.video().and_then([&](track opened) -> std::expected<basic_video, rei::error> {
                return open(device, std::move(opened), options);
            });
        }

        [[nodiscard]] static auto open(const gpu::vk::device& device, const std::filesystem::path& file,
                                       const vk::video_decoder_options& options = {})
            -> std::expected<basic_video, rei::error> {
            auto demuxer = DemuxerType::open(file);
            if (!demuxer) {
                return std::unexpected(std::move(demuxer).error());
            }

            return open(device, *demuxer, options)
                .transform_error([&](const rei::error& error) -> rei::error {
                    return media::detail::in_file(error, file);
                });
        }

        [[nodiscard]] auto stream() const noexcept -> const media::video_stream& { return m_track.stream(); }

        [[nodiscard]] auto next() -> std::expected<std::optional<vk::frame>, rei::error> {
            while (true) {
                while (!m_ready.empty()) {
                    auto frame = std::move(m_ready.front());
                    m_ready.pop_front();
                    if (!m_target) {
                        return frame;
                    }
                    if (frame.time() <= *m_target) {
                        m_held = std::move(frame);
                        continue;
                    }
                    if (!m_held) {
                        const auto backed = _back_up();
                        if (!backed) {
                            return std::unexpected(backed.error());
                        }
                        if (*backed) {
                            continue;
                        }
                    }

                    m_target.reset();
                    if (!m_held) {
                        return frame;
                    }

                    m_ready.push_front(std::move(frame));
                    return std::exchange(m_held, std::nullopt);
                }

                auto packet = m_track.read();
                if (!packet) {
                    return std::unexpected(std::move(packet).error());
                }
                if (*packet && m_target && !m_start) {
                    m_start = (*packet)->time;
                }
                if (*packet && m_target && !m_held && (*packet)->key && (*packet)->time > *m_target) {
                    const auto backed = _back_up();
                    if (!backed) {
                        return std::unexpected(backed.error());
                    }
                    if (*backed) {
                        continue;
                    }
                }

                auto frames = *packet ? m_decoder.decode(**packet) : m_decoder.flush();
                if (!frames) {
                    return std::unexpected(std::move(frames).error());
                }
                if (!*packet && frames->empty()) {
                    if (m_target && !m_held) {
                        const auto backed = _back_up();
                        if (!backed) {
                            return std::unexpected(backed.error());
                        }
                        if (*backed) {
                            continue;
                        }
                    }

                    const auto target = std::exchange(m_target, std::nullopt);
                    auto last = std::exchange(m_held, std::nullopt);
                    if (last && last->duration() && target && last->time() + *last->duration() <= *target) {
                        return std::nullopt;
                    }

                    return last;
                }

                std::ranges::move(*frames, std::back_inserter(m_ready));
            }
        }

        [[nodiscard]] auto upcoming() -> std::expected<std::optional<media::ticks>, rei::error> {
            if (m_ready.empty() || m_target) {
                auto frame = next();
                if (!frame) {
                    return std::unexpected(std::move(frame).error());
                }
                if (!*frame) {
                    return std::nullopt;
                }

                m_ready.push_front(**std::move(frame));
            }

            return m_ready.front().time();
        }

        [[nodiscard]] auto seek(std::chrono::nanoseconds time) -> std::expected<void, rei::error> {
            const auto target = m_track.stream().time_base.to_ticks(time);
            if (auto sought = m_track.seek(target); !sought) {
                return sought;
            }

            m_decoder.reset();
            m_ready.clear();
            m_held.reset();
            m_target = target;
            m_start.reset();
            m_backed_from.reset();
            return {};
        }
    };

    using video = vk::basic_video<media::demuxer, vk::video_decoder>;

    struct video_encoder_options {
        std::uint32_t width{};
        std::uint32_t height{};
        media::frame_rate rate{};
        media::frame_format format{media::frame_format::nv12};
        media::color_space color{.primaries = media::primaries::bt709, .transfer = media::transfer::bt709};
        std::optional<media::matrix> matrix{};
        media::chroma_siting siting{media::chroma_siting::left};
        std::optional<media::mastering_display> mastering{};
        std::optional<media::content_light_level> light_level{};
        std::uint32_t in_flight{4};
        std::string name{};
    };

    struct encode_options {
        bool key{false};
    };

    namespace detail {
        [[nodiscard]] auto stated_rate(media::frame_rate asked, std::uint64_t repeated, bool key) noexcept
            -> media::frame_rate;
    } // namespace detail

    template <media::video_codec CodecType> class basic_video_encoder {
      private:
        struct state;

        std::unique_ptr<basic_video_encoder::state> m_state;

        explicit basic_video_encoder(std::unique_ptr<basic_video_encoder::state> state) noexcept;

      public:
        using codec = CodecType;

        [[nodiscard]] static auto supports(const gpu::vk::device& device,
                                           const vk::video_encoder_options& options,
                                           const CodecType& settings = {}) -> std::expected<void, rei::error>;
        [[nodiscard]] static auto make(const gpu::vk::device& device,
                                       const vk::video_encoder_options& options,
                                       const CodecType& settings = {})
            -> std::expected<basic_video_encoder, rei::error>;

        basic_video_encoder(basic_video_encoder&& other) noexcept;
        auto operator=(basic_video_encoder&& other) noexcept -> basic_video_encoder&;
        ~basic_video_encoder();

        [[nodiscard]] auto stream() const noexcept -> const media::video_stream&;
        [[nodiscard]] auto busy() const -> bool;

        [[nodiscard]] auto encode(const gpu::vk::image& picture, const vk::encode_options& options = {})
            -> std::expected<std::vector<media::packet>, rei::error>;
        [[nodiscard]] auto encode(const vk::frame& picture, const vk::encode_options& options = {})
            -> std::expected<std::vector<media::packet>, rei::error>;
        [[nodiscard]] auto encode(const media::image& picture, const vk::encode_options& options = {})
            -> std::expected<std::vector<media::packet>, rei::error>;
        [[nodiscard]] auto encode(const media::frame& picture, const vk::encode_options& options = {})
            -> std::expected<std::vector<media::packet>, rei::error>;
        [[nodiscard]] auto repeat() -> std::expected<std::vector<media::packet>, rei::error>
            requires media::repeating_codec<CodecType>;
        template <typename SameCodecType = CodecType>
            requires(!media::repeating_codec<SameCodecType>)
        auto repeat() -> void {
            static_assert(
                media::repeating_codec<SameCodecType>,
                "repeat() shows the last frame again without encoding it, which of rei's codecs only "
                "av1 can do: give encode() the picture again");
        }
        [[nodiscard]] auto flush() -> std::expected<std::vector<media::packet>, rei::error>;
    };

    extern template class basic_video_encoder<media::av1>;
    extern template class basic_video_encoder<media::h264>;
    extern template class basic_video_encoder<media::h265>;

    using video_encoder = vk::basic_video_encoder<media::av1>;

    template <typename EncoderType>
    concept frame_encoder =
        std::movable<EncoderType> && requires { typename EncoderType::codec; } &&
        requires(EncoderType& encoder, const gpu::vk::device& device,
                 const vk::video_encoder_options& options, const typename EncoderType::codec& settings,
                 const gpu::vk::image& image, const vk::frame& frame, const media::image& pixels,
                 const media::frame& planes, const vk::encode_options& encoding) {
            {
                EncoderType::make(device, options, settings)
            } -> std::same_as<std::expected<EncoderType, rei::error>>;
            { std::as_const(encoder).stream() } noexcept -> std::same_as<const media::video_stream&>;
            { std::as_const(encoder).busy() } -> std::same_as<bool>;
            {
                encoder.encode(image, encoding)
            } -> std::same_as<std::expected<std::vector<media::packet>, rei::error>>;
            {
                encoder.encode(frame, encoding)
            } -> std::same_as<std::expected<std::vector<media::packet>, rei::error>>;
            {
                encoder.encode(pixels, encoding)
            } -> std::same_as<std::expected<std::vector<media::packet>, rei::error>>;
            {
                encoder.encode(planes, encoding)
            } -> std::same_as<std::expected<std::vector<media::packet>, rei::error>>;
            { encoder.flush() } -> std::same_as<std::expected<std::vector<media::packet>, rei::error>>;
        };

    template <typename EncoderType>
    concept repeating_encoder = vk::frame_encoder<EncoderType> && requires(EncoderType& encoder) {
        { encoder.repeat() } -> std::same_as<std::expected<std::vector<media::packet>, rei::error>>;
    };

    template <typename WriterType>
    concept repeating_writer = requires(WriterType& writer) {
        { writer.repeat() } -> std::same_as<std::expected<void, rei::error>>;
    };

    template <media::file_muxer MuxerType, vk::frame_encoder EncoderType,
              media::encoding_audio_codec SoundCodecType = media::opus>
    class basic_video_writer {
      private:
        using encoded = std::expected<std::vector<media::packet>, rei::error>;
        using sound_encoder = media::basic_audio_encoder<SoundCodecType>;

        static constexpr auto picture_track = 0uz;
        static constexpr auto sound_track = 1uz;

        EncoderType m_encoder;
        std::optional<sound_encoder> m_sound;
        std::optional<MuxerType> m_muxer;
        std::optional<rei::error> m_failure;
        media::time_base m_frame;
        media::ticks m_pictures{};
        media::ticks m_samples{};
        std::optional<std::chrono::duration<double, std::nano>> m_origin;
        std::optional<std::chrono::nanoseconds> m_shown;

        basic_video_writer(EncoderType encoder, std::optional<sound_encoder> sound, MuxerType muxer,
                           media::frame_rate rate) noexcept
            : m_encoder(std::move(encoder)), m_sound(std::move(sound)), m_muxer(std::move(muxer)),
              m_frame{.numerator = rate.denominator, .denominator = rate.numerator} {}

        [[nodiscard]] static auto _create(const gpu::vk::device& device, const std::filesystem::path& file,
                                          const vk::video_encoder_options& options,
                                          const typename EncoderType::codec& settings,
                                          std::optional<sound_encoder> sound)
            -> std::expected<basic_video_writer, rei::error> {
            auto encoder = EncoderType::make(device, options, settings);
            if (!encoder) {
                return std::unexpected(std::move(encoder).error());
            }

            auto tracks = std::vector<media::track_info>{{.stream = encoder->stream()}};
            if (sound) {
                tracks.push_back({.stream = sound->stream()});
            }

            auto muxer = MuxerType::create(file, tracks);
            if (!muxer) {
                return std::unexpected(std::move(muxer).error());
            }

            return basic_video_writer{*std::move(encoder), std::move(sound), *std::move(muxer), options.rate};
        }

        [[nodiscard]] auto _mux(const std::vector<media::packet>& packets, std::size_t track)
            -> std::expected<void, rei::error> {
            for (const auto& packet : packets) {
                if (auto written = m_muxer->write(packet, track); !written) {
                    return written;
                }
            }

            return {};
        }

        template <typename EncodeType>
        [[nodiscard]] auto _write(const EncodeType& encode, std::size_t track)
            -> std::expected<void, rei::error> {
            if (!m_muxer) {
                return std::unexpected(
                    rei::error{media::error_code::invalid_argument, "the video writer is closed"});
            }
            if (m_failure) {
                return std::unexpected(rei::error{
                    m_failure->code(),
                    std::format("the video writer takes no more frames after a failed write to its file: {}",
                                m_failure->detail()),
                });
            }

            auto packets = encode();
            if (!packets) {
                return std::unexpected(std::move(packets).error());
            }

            auto written = _mux(*packets, track);
            if (!written) {
                m_failure = written.error();
            }

            return written;
        }

        template <typename EncodeType>
        [[nodiscard]] auto _write_picture(const EncodeType& encode) -> std::expected<void, rei::error> {
            auto written = _write(encode, picture_track);
            m_pictures += written ? 1 : 0;
            return written;
        }

        [[nodiscard]] auto _check_step(std::chrono::nanoseconds shown) const
            -> std::expected<void, rei::error> {
            if (!m_origin || shown == m_shown) {
                return {};
            }

            const auto due = *m_origin + m_frame.to_duration(m_pictures);
            if (2 * std::chrono::abs(shown - due) <= m_frame.to_duration(1)) {
                return {};
            }

            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "the frame is shown at {:.3f} s, and picture {} of the file is due at {:.3f} s, at "
                    "{}/{} frames a second: the writer's rate is constant, so create it with the rate of "
                    "the frames, or give it for each step the frame nearest to it, and where other frames "
                    "join on, move their times on with time()",
                    std::chrono::duration<double>{shown}.count(), m_pictures + 1,
                    std::chrono::duration<double>{due}.count(), m_frame.denominator, m_frame.numerator),
            });
        }

      public:
        [[nodiscard]] static auto create(const gpu::vk::device& device, const std::filesystem::path& file,
                                         const vk::video_encoder_options& options,
                                         const typename EncoderType::codec& settings = {})
            -> std::expected<basic_video_writer, rei::error> {
            return _create(device, file, options, settings, std::nullopt);
        }

        [[nodiscard]] static auto
        create(const gpu::vk::device& device, const std::filesystem::path& file,
               const vk::video_encoder_options& options, const media::sound_info& sound,
               const typename EncoderType::codec& settings = {}, const SoundCodecType& sound_settings = {})
            -> std::expected<basic_video_writer, rei::error> {
            return sound_encoder::make(sound, sound_settings)
                .and_then([&](sound_encoder made) -> std::expected<basic_video_writer, rei::error> {
                    return _create(device, file, options, settings, std::move(made));
                });
        }

        [[nodiscard]] auto stream() const noexcept -> const media::video_stream& {
            return m_encoder.stream();
        }

        [[nodiscard]] auto busy() const -> bool { return m_encoder.busy(); }

        [[nodiscard]] auto lead() const noexcept -> std::chrono::nanoseconds {
            const auto sound =
                m_sound ? m_sound->stream().time_base.to_duration(m_samples) : std::chrono::nanoseconds{};
            return sound - m_frame.to_duration(m_pictures);
        }

        [[nodiscard]] auto write(const gpu::vk::image& picture, const vk::encode_options& options = {})
            -> std::expected<void, rei::error> {
            return _write_picture([&] -> encoded { return m_encoder.encode(picture, options); });
        }

        [[nodiscard]] auto write(const vk::frame& picture, const vk::encode_options& options = {})
            -> std::expected<void, rei::error> {
            const auto shown = picture.time_base().to_duration(picture.time());
            auto written = _write_picture([&] -> encoded {
                return _check_step(shown).and_then(
                    [&] -> encoded { return m_encoder.encode(picture, options); });
            });
            if (written) {
                m_origin = m_origin.value_or(std::chrono::duration<double, std::nano>{shown} -
                                             m_frame.to_duration(m_pictures - 1));
                m_shown = shown;
            }

            return written;
        }

        [[nodiscard]] auto write(const media::image& picture, const vk::encode_options& options = {})
            -> std::expected<void, rei::error> {
            return _write_picture([&] -> encoded { return m_encoder.encode(picture, options); });
        }

        [[nodiscard]] auto write(const media::frame& picture, const vk::encode_options& options = {})
            -> std::expected<void, rei::error> {
            return _write_picture([&] -> encoded { return m_encoder.encode(picture, options); });
        }

        [[nodiscard]] auto write(media::const_samples sound) -> std::expected<void, rei::error> {
            if (!m_sound) {
                return std::unexpected(rei::error{media::error_code::invalid_argument,
                                                  "the video writer was created without sound"});
            }

            auto written = _write([&] -> encoded { return m_sound->encode(sound); }, sound_track);
            m_samples +=
                written ? static_cast<media::ticks>(sound.data.size() / sound.info.channels.count) : 0;
            return written;
        }

        [[nodiscard]] auto repeat() -> std::expected<void, rei::error>
            requires vk::repeating_encoder<EncoderType>
        {
            return _write_picture([&] -> encoded { return m_encoder.repeat(); });
        }

        template <typename SameEncoderType = EncoderType>
            requires(!vk::repeating_encoder<SameEncoderType>)
        auto repeat() -> void {
            static_assert(
                vk::repeating_encoder<SameEncoderType>,
                "repeat() shows the last frame again without encoding it, which of rei's codecs only "
                "av1 can do: give write() the picture again");
        }

        [[nodiscard]] auto close() -> std::expected<void, rei::error> {
            if (!m_muxer) {
                return std::unexpected(
                    rei::error{media::error_code::invalid_argument, "the video writer is closed"});
            }

            auto first = m_failure;
            const auto keep = [&](const std::expected<void, rei::error>& result) -> void {
                if (!result && !first) {
                    first = result.error();
                }
            };
            const auto end = [&](auto& encoder, std::size_t track) -> void {
                auto flushed = encoder.flush();
                if (!flushed) {
                    keep(std::unexpected(flushed.error()));
                    flushed = encoder.flush();
                }

                keep(_mux(std::move(flushed).value_or(std::vector<media::packet>{}), track));
                keep(m_muxer->finish(track, encoder.stream()));
            };
            if (!m_failure) {
                if (m_sound) {
                    end(*m_sound, sound_track);
                }

                end(m_encoder, picture_track);
            }

            auto closed = m_muxer->close();
            m_muxer.reset();
            if (first) {
                return std::unexpected(*std::move(first));
            }

            return closed;
        }
    };

    using video_writer = vk::basic_video_writer<media::basic_muxer<media::matroska>, vk::video_encoder>;
    using mp4_writer = vk::basic_video_writer<media::basic_muxer<media::mp4>,
                                              vk::basic_video_encoder<media::h264>, media::aac>;
} // namespace rei::media::vk
