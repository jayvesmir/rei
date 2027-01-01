#pragma once

#include <algorithm>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <initializer_list>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/resample.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    struct const_samples {
        media::sound_info info;
        std::span<const float> data;
    };

    struct samples {
        media::sound_info info;
        std::span<float> data;

        operator media::const_samples() const noexcept { return {.info = info, .data = data}; }
    };

    template <typename CodecType>
    concept audio_codec =
        std::default_initializable<CodecType> && std::movable<typename CodecType::decoder> &&
        requires(const CodecType& codec, const media::audio_stream& stream,
                 typename CodecType::decoder& decoder, std::span<const std::byte> data,
                 std::vector<float>& into) {
            { codec.name() } noexcept -> std::convertible_to<std::string_view>;
            { codec.matches(stream) } noexcept -> std::same_as<bool>;
            {
                CodecType::decoder::make(stream)
            } -> std::same_as<std::expected<typename CodecType::decoder, rei::error>>;
            { decoder.decode(data, into) } -> std::same_as<std::expected<void, rei::error>>;
            { decoder.reset() } noexcept -> std::same_as<void>;
        };

    template <typename CodecType>
    concept encoding_audio_codec =
        media::audio_codec<CodecType> && std::movable<typename CodecType::encoder> &&
        requires(const CodecType& settings, const media::sound_info& info,
                 typename CodecType::encoder& encoder, std::span<const float> block,
                 std::vector<std::byte>& into) {
            { CodecType::encoder::whole_blocks } -> std::convertible_to<bool>;
            {
                CodecType::encoder::make(info, settings)
            } -> std::same_as<std::expected<typename CodecType::encoder, rei::error>>;
            { std::as_const(encoder).stream() } noexcept -> std::same_as<const media::audio_stream&>;
            { std::as_const(encoder).block() } noexcept -> std::same_as<media::ticks>;
            { encoder.encode(block, into) } -> std::same_as<std::expected<void, rei::error>>;
        };

    class sound;

    template <typename DecoderType>
    concept sound_decoder =
        std::movable<DecoderType> &&
        requires(DecoderType& decoder, const media::audio_stream& stream, const media::packet& packet) {
            { DecoderType::make(stream) } -> std::same_as<std::expected<DecoderType, rei::error>>;
            { std::as_const(decoder).stream() } noexcept -> std::same_as<const media::audio_stream&>;
            { decoder.decode(packet) } -> std::same_as<std::expected<media::sound, rei::error>>;
            { decoder.reset() } noexcept -> std::same_as<void>;
        };

    template <typename EncoderType>
    concept sound_encoder =
        std::movable<EncoderType> && media::encoding_audio_codec<typename EncoderType::codec> &&
        requires(EncoderType& encoder, const media::sound_info& info,
                 const typename EncoderType::codec& settings, media::const_samples sound) {
            { EncoderType::make(info, settings) } -> std::same_as<std::expected<EncoderType, rei::error>>;
            { std::as_const(encoder).stream() } noexcept -> std::same_as<const media::audio_stream&>;
            { encoder.encode(sound) } -> std::same_as<std::expected<std::vector<media::packet>, rei::error>>;
            { encoder.flush() } -> std::same_as<std::expected<std::vector<media::packet>, rei::error>>;
        };

    template <media::file_demuxer DemuxerType, media::sound_decoder DecoderType> class basic_audio;

    namespace detail {
        inline constexpr auto longest_gap = std::chrono::seconds{600};
        inline constexpr auto silence_block = media::ticks{4'096};

        [[nodiscard]] auto check_info(const media::sound_info& info) -> std::expected<void, rei::error>;
        [[nodiscard]] auto check_samples(media::const_samples sound, const media::sound_info& expected)
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto no_decoder(std::string_view codec, std::initializer_list<std::string_view> codecs)
            -> rei::error;
        [[nodiscard]] auto heard(const media::sound_info& info, std::vector<float> decoded,
                                 const media::packet& packet) -> std::expected<media::sound, rei::error>;
        [[nodiscard]] auto too_much_silence(std::uint32_t rate) -> rei::error;
        [[nodiscard]] auto too_long_gap(media::ticks position, media::ticks time, std::uint32_t rate)
            -> rei::error;
    } // namespace detail

    class sound {
      private:
        media::sound_info m_info;
        media::ticks m_time{};
        std::vector<float> m_data;

        sound(const media::sound_info& info, std::vector<float> data, media::ticks time) noexcept;

        template <typename AudioType>
        [[nodiscard]] static auto _read(AudioType& audio) -> std::expected<media::sound, rei::error> {
            const auto& from = audio.stream().sound;
            const auto longest = static_cast<media::ticks>(from.rate) * detail::longest_gap.count();
            auto data = std::vector<float>{};
            while (true) {
                auto next = audio.next();
                if (!next) {
                    return std::unexpected(std::move(next).error());
                }
                if (audio.m_silence > longest) {
                    return std::unexpected(detail::too_much_silence(from.rate));
                }
                if (!*next) {
                    return sound::make(audio.info(), std::move(data));
                }

                data.append_range((*next)->samples().data);
            }
        }

      public:
        [[nodiscard]] static auto make(const media::sound_info& info, media::ticks length,
                                       media::ticks time = {}) -> std::expected<media::sound, rei::error>;
        [[nodiscard]] static auto make(const media::sound_info& info, std::vector<float> data,
                                       media::ticks time = {}) -> std::expected<media::sound, rei::error>;

        [[nodiscard]] static auto load(const std::filesystem::path& file)
            -> std::expected<media::sound, rei::error>;
        [[nodiscard]] static auto decode(std::span<const std::byte> data)
            -> std::expected<media::sound, rei::error>;

        template <media::file_demuxer DemuxerType, media::sound_decoder DecoderType>
        [[nodiscard]] static auto load(const std::filesystem::path& file)
            -> std::expected<media::sound, rei::error> {
            using audio_type = media::basic_audio<DemuxerType, DecoderType>;

            return audio_type::open(file).and_then(
                [&](audio_type audio) -> std::expected<media::sound, rei::error> {
                    return _read(audio).transform_error(
                        [&](const rei::error& error) -> rei::error { return detail::in_file(error, file); });
                });
        }

        template <media::file_demuxer DemuxerType, media::sound_decoder DecoderType>
        [[nodiscard]] static auto decode(std::span<const std::byte> data)
            -> std::expected<media::sound, rei::error> {
            using audio_type = media::basic_audio<DemuxerType, DecoderType>;

            return DemuxerType::open(media::file_source{data | std::ranges::to<std::vector>()})
                .and_then([](const DemuxerType& file) -> std::expected<audio_type, rei::error> {
                    return audio_type::open(file);
                })
                .and_then(
                    [](audio_type audio) -> std::expected<media::sound, rei::error> { return _read(audio); });
        }

        sound(const sound& other) = default;
        sound(sound&& other) noexcept = default;
        auto operator=(const sound& other) -> sound& = default;
        auto operator=(sound&& other) noexcept -> sound& = default;
        ~sound() = default;

        operator media::const_samples() const noexcept;

        [[nodiscard]] auto info() const noexcept -> const media::sound_info&;
        [[nodiscard]] auto time() const noexcept -> media::ticks;
        [[nodiscard]] auto length() const noexcept -> media::ticks;
        [[nodiscard]] auto samples() noexcept -> media::samples;
        [[nodiscard]] auto samples() const noexcept -> media::const_samples;
        [[nodiscard]] auto convert(const media::sound_info& info) const
            -> std::expected<media::sound, rei::error>;

        [[nodiscard]] auto save(const std::filesystem::path& file) const -> std::expected<void, rei::error>;

        template <media::encoding_audio_codec CodecType>
        [[nodiscard]] auto save(const std::filesystem::path& file, const CodecType& encoding) const
            -> std::expected<void, rei::error>;
    };

    template <media::audio_codec... CodecTypes>
        requires(sizeof...(CodecTypes) > 0)
    class basic_audio_decoder {
      private:
        using decoders = std::variant<typename CodecTypes::decoder...>;

        decoders m_decoder;
        media::audio_stream m_stream;
        std::vector<float> m_decoded;
        std::optional<media::ticks> m_end;

        basic_audio_decoder(decoders decoder, media::audio_stream stream)
            : m_decoder(std::move(decoder)), m_stream(std::move(stream)) {}

        template <std::size_t index>
        [[nodiscard]] static auto _make(const media::audio_stream& stream)
            -> std::expected<basic_audio_decoder, rei::error> {
            using codec_type = std::tuple_element_t<index, std::tuple<CodecTypes...>>;
            using decoder_type = codec_type::decoder;

            if (!codec_type{}.matches(stream)) {
                if constexpr (index + 1 < sizeof...(CodecTypes)) {
                    return _make<index + 1>(stream);
                } else {
                    return std::unexpected(
                        detail::no_decoder(stream.codec, {std::string_view{CodecTypes{}.name()}...}));
                }
            }

            return decoder_type::make(stream).transform([&](decoder_type decoder) -> basic_audio_decoder {
                return {decoders{std::in_place_index<index>, std::move(decoder)}, stream};
            });
        }

      public:
        [[nodiscard]] static auto make(const media::audio_stream& stream)
            -> std::expected<basic_audio_decoder, rei::error> {
            return detail::check_info(stream.sound)
                .and_then([&] -> std::expected<basic_audio_decoder, rei::error> { return _make<0>(stream); });
        }

        [[nodiscard]] static auto supports(const media::audio_stream& stream)
            -> std::expected<void, rei::error> {
            return make(stream).transform([]([[maybe_unused]] const basic_audio_decoder& made) -> void {});
        }

        [[nodiscard]] auto stream() const noexcept -> const media::audio_stream& { return m_stream; }

        [[nodiscard]] auto decode(const media::packet& packet) -> std::expected<media::sound, rei::error> {
            if (m_end && packet.time < *m_end) {
                reset();
            }

            m_end = packet.time + packet.duration.value_or(0);
            auto decoded = std::visit(
                [&](auto& decoder) -> std::expected<void, rei::error> {
                    return decoder.decode(packet.data, m_decoded);
                },
                m_decoder);
            if (!decoded) {
                return std::unexpected(std::move(decoded).error());
            }

            return detail::heard(m_stream.sound, std::exchange(m_decoded, {}), packet);
        }

        auto reset() noexcept -> void {
            std::visit([](auto& decoder) noexcept -> void { decoder.reset(); }, m_decoder);
            m_end.reset();
        }
    };

    template <media::encoding_audio_codec CodecType> class basic_audio_encoder {
      private:
        using encoder = CodecType::encoder;

        encoder m_encoder;
        media::sound_info m_info;
        media::audio_stream m_stream;
        media::ticks m_block;
        std::vector<float> m_pending;
        std::vector<std::byte> m_bytes;
        media::ticks m_taken{};
        media::ticks m_next;
        std::optional<rei::error> m_failure;
        bool m_flushed{};

        basic_audio_encoder(encoder made, const media::sound_info& info)
            : m_encoder(std::move(made)), m_info(info), m_stream(m_encoder.stream()),
              m_block(m_encoder.block()), m_next(-m_stream.priming) {}

        [[nodiscard]] auto _usable() const -> std::expected<void, rei::error> {
            if (m_failure) {
                return std::unexpected(rei::error{
                    m_failure->code(),
                    "the encoder takes no more sound after a failure: " + m_failure->detail(),
                });
            }
            if (m_flushed) {
                return std::unexpected(
                    rei::error{media::error_code::invalid_argument, "the encoder was flushed"});
            }

            return {};
        }

        [[nodiscard]] auto _encode(std::span<const float> block, std::vector<media::packet>& into)
            -> std::expected<void, rei::error> {
            if (auto encoded = m_encoder.encode(block, m_bytes); !encoded) {
                m_failure = encoded.error();
                return encoded;
            }

            const auto length = static_cast<media::ticks>(block.size() / m_info.channels.count);
            into.push_back({.data = m_bytes, .time = m_next, .duration = length, .key = true});
            m_next += length;
            return {};
        }

        [[nodiscard]] auto _finish() -> std::expected<void, rei::error> {
            if constexpr (requires(encoder& finished) {
                              { finished.finish() } -> std::same_as<std::expected<void, rei::error>>;
                          }) {
                if (auto finished = m_encoder.finish(); !finished) {
                    m_failure = finished.error();
                    return finished;
                }
            } else if constexpr (requires(encoder& finished) { finished.finish(); }) {
                m_encoder.finish();
            }

            m_stream = m_encoder.stream();
            m_stream.duration = m_taken;
            return {};
        }

      public:
        using codec = CodecType;

        [[nodiscard]] static auto make(const media::sound_info& info, const CodecType& settings = {})
            -> std::expected<basic_audio_encoder, rei::error> {
            if (auto checked = detail::check_info(info); !checked) {
                return std::unexpected(std::move(checked).error());
            }

            auto made = encoder::make(info, settings);
            if (!made) {
                return std::unexpected(std::move(made).error());
            }

            const auto block = std::as_const(*made).block();
            if (block < 1 || block > std::numeric_limits<std::int32_t>::max()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the {} encoder asks for blocks of {} samples", CodecType{}.name(), block),
                });
            }

            return basic_audio_encoder{*std::move(made), info};
        }

        [[nodiscard]] auto info() const noexcept -> const media::sound_info& { return m_info; }
        [[nodiscard]] auto stream() const noexcept -> const media::audio_stream& { return m_stream; }

        [[nodiscard]] auto encode(media::const_samples sound)
            -> std::expected<std::vector<media::packet>, rei::error> {
            if (auto usable = _usable().and_then(
                    [&] -> std::expected<void, rei::error> { return detail::check_samples(sound, m_info); });
                !usable) {
                return std::unexpected(std::move(usable).error());
            }

            m_pending.append_range(sound.data);
            m_taken += static_cast<media::ticks>(sound.data.size() / m_info.channels.count);

            const auto block = static_cast<std::size_t>(m_block) * m_info.channels.count;
            auto packets = std::vector<media::packet>{};
            auto used = 0uz;
            for (; m_pending.size() - used >= block; used += block) {
                if (auto encoded = _encode(std::span{m_pending}.subspan(used, block), packets); !encoded) {
                    return std::unexpected(std::move(encoded).error());
                }
            }

            m_pending.erase(m_pending.begin(), m_pending.begin() + static_cast<std::ptrdiff_t>(used));
            return packets;
        }

        [[nodiscard]] auto flush() -> std::expected<std::vector<media::packet>, rei::error> {
            if (auto usable = _usable(); !usable) {
                return std::unexpected(std::move(usable).error());
            }

            m_flushed = true;
            auto packets = std::vector<media::packet>{};
            if (m_taken > 0) {
                const auto channels = std::size_t{m_info.channels.count};
                const auto block = static_cast<std::size_t>(m_block) * channels;
                m_pending.resize(m_pending.size() + (static_cast<std::size_t>(m_stream.priming) * channels));
                if (encoder::whole_blocks) {
                    m_pending.resize((m_pending.size() + block - 1) / block * block);
                }

                for (auto rest = std::span<const float>{m_pending}; !rest.empty();) {
                    const auto taken = std::min(block, rest.size());
                    if (auto encoded = _encode(rest.first(taken), packets); !encoded) {
                        return std::unexpected(std::move(encoded).error());
                    }

                    rest = rest.subspan(taken);
                }

                for (auto& packet : packets) {
                    packet.duration = std::clamp<media::ticks>(m_taken - packet.time, 0, *packet.duration);
                }
            }

            m_pending.clear();
            return _finish().transform([&] -> std::vector<media::packet> { return std::move(packets); });
        }
    };

    struct audio_options {
        std::optional<std::uint32_t> rate{};
        std::optional<media::channel_layout> channels{};
    };

    template <media::file_demuxer DemuxerType, media::sound_decoder DecoderType> class basic_audio {
      private:
        using track_type = DemuxerType::audio_track;

        track_type m_track;
        DecoderType m_decoder;
        media::sound_info m_info;
        std::optional<media::resampler> m_resampler;
        std::vector<float> m_ready;
        std::size_t m_given{};
        std::vector<float> m_converted;
        std::optional<media::sound> m_waiting;
        media::ticks m_input{};
        media::ticks m_output{};
        media::ticks m_discard{};
        media::ticks m_silence{};
        bool m_ended{};

        friend class media::sound;

        basic_audio(track_type track, DecoderType decoder, const media::sound_info& info,
                    std::optional<media::resampler> resampler)
            : m_track(std::move(track)), m_decoder(std::move(decoder)), m_info(info),
              m_resampler(std::move(resampler)) {}

        [[nodiscard]] auto _available() const noexcept -> std::size_t { return m_ready.size() - m_given; }

        auto _append(std::span<const float> output) -> void {
            const auto channels = std::size_t{m_info.channels.count};
            const auto dropped = std::min(static_cast<std::size_t>(m_discard), output.size() / channels);
            m_discard -= static_cast<media::ticks>(dropped);
            if (m_given == m_ready.size()) {
                m_ready.clear();
                m_given = 0;
            }

            m_ready.append_range(output.subspan(dropped * channels));
        }

        [[nodiscard]] auto _feed(std::span<const float> input) -> std::expected<void, rei::error> {
            m_input += static_cast<media::ticks>(input.size() / m_track.stream().sound.channels.count);
            if (!m_resampler) {
                _append(input);
                return {};
            }

            return m_resampler->convert(input, m_converted).transform([&] -> void { _append(m_converted); });
        }

        auto _end() -> void {
            if (m_resampler) {
                m_resampler->flush(m_converted);
                _append(m_converted);
            }

            m_waiting.reset();
            m_ended = true;
        }

        [[nodiscard]] auto _produce() -> std::expected<void, rei::error> {
            const auto& from = m_track.stream().sound;
            if (m_waiting) {
                const auto gap = m_waiting->time() - m_input;
                if (gap > 0) {
                    const auto silence = std::min(gap, detail::silence_block);
                    m_silence += silence;
                    return _feed(std::vector<float>(static_cast<std::size_t>(silence) * from.channels.count));
                }

                const auto heard =
                    m_waiting->samples().data.subspan(static_cast<std::size_t>(-gap) * from.channels.count);
                auto fed = _feed(heard);
                m_waiting.reset();
                return fed;
            }

            auto packet = m_track.read();
            if (!packet) {
                return std::unexpected(std::move(packet).error());
            }
            if (!*packet) {
                _end();
                return {};
            }

            auto decoded = m_decoder.decode(**packet);
            if (!decoded) {
                return std::unexpected(std::move(decoded).error());
            }

            const auto time = decoded->time();
            const auto longest = static_cast<media::ticks>(from.rate) * detail::longest_gap.count();
            if (decoded->length() == 0 || time <= m_input - decoded->length()) {
                return {};
            }
            const auto end = m_track.stream().duration;
            if (time > m_input && time - m_input > longest && (!end || time >= *end)) {
                const auto error = detail::too_long_gap(m_input, time, from.rate);
                _end();
                return std::unexpected(error);
            }

            m_waiting = *std::move(decoded);
            return {};
        }

        [[nodiscard]] auto _fill(std::size_t count) -> std::expected<void, rei::error> {
            while (_available() < count && !m_ended) {
                if (auto made = _produce(); !made) {
                    return made;
                }
            }

            return {};
        }

      public:
        [[nodiscard]] static auto open(track_type track, const media::audio_options& options = {})
            -> std::expected<basic_audio, rei::error> {
            const auto from = track.stream().sound;
            auto decoder = DecoderType::make(track.stream());
            if (!decoder) {
                return std::unexpected(std::move(decoder).error());
            }

            const auto info = media::sound_info{
                .rate = options.rate.value_or(from.rate),
                .channels = options.channels.value_or(from.channels),
            };
            auto resampler = std::optional<media::resampler>{};
            if (info != from) {
                auto made = media::resampler::make(from, info);
                if (!made) {
                    return std::unexpected(std::move(made).error());
                }

                resampler = *std::move(made);
            }

            return basic_audio{std::move(track), *std::move(decoder), info, std::move(resampler)};
        }

        [[nodiscard]] static auto open(const DemuxerType& file, const media::audio_options& options = {})
            -> std::expected<basic_audio, rei::error> {
            return file.audio().and_then([&](track_type track) -> std::expected<basic_audio, rei::error> {
                return open(std::move(track), options);
            });
        }

        [[nodiscard]] static auto open(const std::filesystem::path& file,
                                       const media::audio_options& options = {})
            -> std::expected<basic_audio, rei::error> {
            return DemuxerType::open(file).and_then(
                [&](const DemuxerType& opened) -> std::expected<basic_audio, rei::error> {
                    return open(opened, options).transform_error([&](const rei::error& error) -> rei::error {
                        return detail::in_file(error, file);
                    });
                });
        }

        [[nodiscard]] auto stream() const noexcept -> const media::audio_stream& { return m_track.stream(); }
        [[nodiscard]] auto info() const noexcept -> const media::sound_info& { return m_info; }

        [[nodiscard]] auto position() const noexcept -> std::chrono::nanoseconds {
            return media::time_base{.numerator = 1, .denominator = m_info.rate}.to_duration(m_output);
        }

        [[nodiscard]] auto read(std::span<float> into) -> std::expected<std::size_t, rei::error> {
            const auto channels = std::size_t{m_info.channels.count};
            if (into.size() % channels != 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("a span of {} floats doesn't hold whole samples of {} channels", into.size(),
                                channels),
                });
            }
            if (auto filled = _fill(into.size()); !filled) {
                return std::unexpected(std::move(filled).error());
            }

            const auto count = std::min(into.size(), _available());
            std::ranges::copy(std::span{m_ready}.subspan(m_given, count), into.begin());
            m_given += count;
            m_output += static_cast<media::ticks>(count / channels);
            return count;
        }

        [[nodiscard]] auto next() -> std::expected<std::optional<media::sound>, rei::error> {
            if (auto filled = _fill(1); !filled) {
                return std::unexpected(std::move(filled).error());
            }
            if (_available() == 0) {
                return std::nullopt;
            }

            if (m_given > 0) {
                m_ready.erase(m_ready.begin(), m_ready.begin() + static_cast<std::ptrdiff_t>(m_given));
                m_given = 0;
            }

            const auto time = m_output;
            m_output += static_cast<media::ticks>(m_ready.size() / m_info.channels.count);
            return media::sound::make(m_info, std::exchange(m_ready, {}), time)
                .transform([](media::sound made) -> std::optional<media::sound> { return made; });
        }

        [[nodiscard]] auto seek(std::chrono::nanoseconds time) -> std::expected<void, rei::error> {
            const auto target = media::time_base{.numerator = 1, .denominator = m_info.rate}.to_ticks(
                std::max(time, std::chrono::nanoseconds{}));
            auto start = media::resampler::start{.input = target, .output = target};
            if (m_resampler) {
                start = m_resampler->start_before(target);
                m_resampler->reset();
            }

            m_decoder.reset();
            m_ready.clear();
            m_given = 0;
            m_waiting.reset();
            m_input = start.input;
            m_output = target;
            m_discard = target - start.output;
            m_ended = false;
            if (auto sought = m_track.seek(start.input); !sought) {
                m_ended = true;
                return sought;
            }

            return {};
        }
    };

    template <media::file_muxer MuxerType, media::sound_encoder EncoderType> class basic_audio_writer {
      private:
        EncoderType m_encoder;
        std::optional<MuxerType> m_muxer;
        std::optional<rei::error> m_failure;

        basic_audio_writer(EncoderType encoder, MuxerType muxer) noexcept
            : m_encoder(std::move(encoder)), m_muxer(std::move(muxer)) {}

        [[nodiscard]] auto _write(std::expected<std::vector<media::packet>, rei::error> packets)
            -> std::expected<void, rei::error> {
            if (!packets) {
                return std::unexpected(std::move(packets).error());
            }
            for (const auto& packet : *packets) {
                if (auto written = m_muxer->write(packet); !written) {
                    m_failure = written.error();
                    return written;
                }
            }

            return {};
        }

      public:
        [[nodiscard]] static auto create(const std::filesystem::path& file, const media::sound_info& info,
                                         const typename EncoderType::codec& settings = {})
            -> std::expected<basic_audio_writer, rei::error> {
            auto encoder = EncoderType::make(info, settings);
            if (!encoder) {
                return std::unexpected(detail::in_file(encoder.error(), file));
            }

            auto muxer = MuxerType::create(file, media::stream{encoder->stream()});
            if (!muxer) {
                return std::unexpected(std::move(muxer).error());
            }

            return basic_audio_writer{*std::move(encoder), *std::move(muxer)};
        }

        [[nodiscard]] auto stream() const noexcept -> const media::audio_stream& {
            return m_encoder.stream();
        }

        [[nodiscard]] auto write(media::const_samples sound) -> std::expected<void, rei::error> {
            if (!m_muxer) {
                return std::unexpected(
                    rei::error{media::error_code::invalid_argument, "the audio writer is closed"});
            }
            if (m_failure) {
                return std::unexpected(rei::error{
                    m_failure->code(),
                    "the audio writer takes no more sound after a failed write to its file: " +
                        m_failure->detail(),
                });
            }

            return _write(m_encoder.encode(sound));
        }

        [[nodiscard]] auto close() -> std::expected<void, rei::error> {
            if (!m_muxer) {
                return std::unexpected(
                    rei::error{media::error_code::invalid_argument, "the audio writer is closed"});
            }

            auto first = m_failure;
            if (!first) {
                auto written = _write(m_encoder.flush()).and_then([&] -> std::expected<void, rei::error> {
                    return m_muxer->finish(0, media::stream{m_encoder.stream()});
                });
                if (!written) {
                    first = std::move(written).error();
                }
            }

            auto closed = m_muxer->close();
            m_muxer.reset();
            if (first) {
                return std::unexpected(*std::move(first));
            }

            return closed;
        }
    };
} // namespace rei::media
