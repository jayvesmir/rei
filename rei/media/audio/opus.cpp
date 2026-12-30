#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "opus.h"
#include "opus_multistream.h"
#include "opus_projection.h"

#include "rei/core/error.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/audio/opus.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    namespace {
        constexpr auto rate = 48'000;
        constexpr auto frame = 960uz;
        constexpr auto longest = 5'760;
        constexpr auto most_channels = 8U;
        constexpr auto head_length = 19uz;
        constexpr auto projection_family = std::uint8_t{3};
        constexpr auto largest_packet = 4'000uz;
        constexpr auto least_bitrate = 6'000U;
        constexpr auto most_bitrate = 510'000U;
        constexpr auto stream_bitrate = 64'000U;
        constexpr auto coupled_bitrate = 32'000U;

        constexpr auto vorbis_positions = std::to_array<std::array<std::uint8_t, most_channels>>({
            {},
            {0},
            {0, 1},
            {0, 2, 1},
            {0, 1, 2, 3},
            {0, 2, 1, 3, 4},
            {0, 2, 1, 5, 3, 4},
            {0, 2, 1, 6, 5, 3, 4},
            {0, 2, 1, 7, 5, 6, 3, 4},
        });

        auto refused(std::string_view what, std::int32_t code) -> std::unexpected<rei::error> {
            return std::unexpected(rei::error{
                code == OPUS_BAD_ARG ? media::error_code::invalid_argument : media::error_code::invalid_data,
                std::format("{}: {}", what, opus_strerror(code)),
            });
        }

        auto ambisonic(std::uint32_t channels) noexcept -> bool {
            for (auto order = 1U; order <= 15; order++) {
                if (channels == order * order || channels == (order * order) + 2) {
                    return true;
                }
            }

            return false;
        }
    } // namespace

    opus::decoder::decoder(std::variant<multistream, projection> decoder, std::uint32_t channels) noexcept
        : m_decoder(std::move(decoder)), m_channels(channels) {}

    auto opus::decoder::make(const media::audio_stream& stream) -> std::expected<decoder, rei::error> {
        if (stream.codec != opus::name()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a {} stream isn't Opus", stream.codec),
            });
        }
        if (stream.sound.rate != rate) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("Opus decodes at 48000 Hz, but the stream says {} Hz", stream.sound.rate),
            });
        }

        const auto head = detail::read_opus_head(stream.config);
        if (!head) {
            return std::unexpected(head.error());
        }
        if (head->family == 1 && head->channels > most_channels) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("Opus's mapping family 1 holds 1 to 8 channels, not {}", head->channels),
            });
        }
        if ((head->family == 2 || head->family == projection_family) && !ambisonic(head->channels)) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("ambisonics of mapping family {} can't have {} channels", head->family,
                            head->channels),
            });
        }

        const auto layout = detail::opus_layout(*head);
        if (stream.sound.channels != layout) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the stream's channels are {} with speakers 0x{:x}, but its OpusHead's are {} "
                            "with 0x{:x}",
                            stream.sound.channels.count, stream.sound.channels.speakers, layout.count,
                            layout.speakers),
            });
        }

        auto error = std::int32_t{OPUS_OK};
        auto made =
            std::variant<multistream, projection>{multistream{nullptr, &opus_multistream_decoder_destroy}};
        if (head->family == projection_family) {
            const auto stored = std::span{stream.config}.subspan(
                head_length + 2, 2uz * head->channels * (head->streams + head->coupled));
            auto matrix = std::vector<unsigned char>(stored.size());
            std::ranges::transform(stored, matrix.begin(), [](std::byte value) -> unsigned char {
                return std::to_integer<unsigned char>(value);
            });
            made = projection{opus_projection_decoder_create(
                                  rate, head->channels, head->streams, head->coupled, matrix.data(),
                                  static_cast<std::int32_t>(matrix.size()), &error),
                              &opus_projection_decoder_destroy};
        } else {
            auto mapping = std::array<unsigned char, 255>{};
            for (auto i = 0uz; i < head->channels; i++) {
                mapping[i] = head->mapping[head->family == 1 ? vorbis_positions[head->channels][i] : i];
            }

            made = multistream{opus_multistream_decoder_create(rate, head->channels, head->streams,
                                                               head->coupled, mapping.data(), &error),
                               &opus_multistream_decoder_destroy};
        }
        if (error != OPUS_OK) {
            return refused("libopus refuses the OpusHead record", error);
        }

        auto made_decoder = decoder{std::move(made), head->channels};
        if (head->gain != 0) {
            const auto set =
                std::holds_alternative<multistream>(made_decoder.m_decoder)
                    ? opus_multistream_decoder_ctl(std::get<multistream>(made_decoder.m_decoder).get(),
                                                   OPUS_SET_GAIN(head->gain))
                    : opus_projection_decoder_ctl(std::get<projection>(made_decoder.m_decoder).get(),
                                                  OPUS_SET_GAIN(head->gain));
            if (set != OPUS_OK) {
                return refused(std::format("libopus refuses the output gain of {} dB", head->gain / 256.0),
                               set);
            }
        }

        return made_decoder;
    }

    auto opus::decoder::decode(std::span<const std::byte> data, std::vector<float>& into)
        -> std::expected<void, rei::error> {
        into.clear();
        if (data.empty()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the Opus packet is empty",
            });
        }
        if (data.size() > std::numeric_limits<std::int32_t>::max()) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format("the Opus packet holds {} bytes, more than libopus takes", data.size()),
            });
        }

        const auto* const bytes = reinterpret_cast<const unsigned char*>(data.data());
        const auto byte_count = static_cast<std::int32_t>(data.size());
        const auto samples = opus_packet_get_nb_samples(bytes, byte_count, rate);
        if (samples < 0) {
            return refused("the Opus packet's table of contents is damaged", samples);
        }
        if (samples == 0 || samples > longest) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the Opus packet says it lasts {} samples", samples),
            });
        }

        into.resize(static_cast<std::size_t>(samples) * m_channels);
        const auto decoded = std::holds_alternative<multistream>(m_decoder)
                                 ? opus_multistream_decode_float(std::get<multistream>(m_decoder).get(),
                                                                 bytes, byte_count, into.data(), samples, 0)
                                 : opus_projection_decode_float(std::get<projection>(m_decoder).get(), bytes,
                                                                byte_count, into.data(), samples, 0);
        if (decoded != samples) {
            into.clear();
            return decoded < 0
                       ? refused("libopus can't decode the packet", decoded)
                       : std::unexpected(rei::error{
                             media::error_code::invalid_data,
                             std::format("the Opus packet decodes to {} samples, its table of contents "
                                         "says {}",
                                         decoded, samples),
                         });
        }

        return {};
    }

    auto opus::decoder::reset() noexcept -> void {
        if (const auto* const multi = std::get_if<multistream>(&m_decoder)) {
            opus_multistream_decoder_ctl(multi->get(), OPUS_RESET_STATE);
        } else {
            opus_projection_decoder_ctl(std::get<projection>(m_decoder).get(), OPUS_RESET_STATE);
        }
    }

    opus::encoder::encoder(multistream encoder, media::audio_stream stream, std::uint32_t streams,
                           bool reordered)
        : m_encoder(std::move(encoder)), m_stream(std::move(stream)), m_streams(streams),
          m_reordered(reordered) {}

    auto opus::encoder::make(const media::sound_info& info, const opus& settings)
        -> std::expected<encoder, rei::error> {
        if (info.rate != rate) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format(
                    "Opus encodes sound at 48000 Hz only, and this sound is at {} Hz; sound::convert() "
                    "converts a whole sound, audio_options::rate a file as it is read, media::resampler a "
                    "stream",
                    info.rate),
            });
        }

        const auto channels = info.channels.count;
        if (channels == 0 || channels > most_channels) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("rei encodes Opus with 1 to 8 channels, and this sound has {}", channels),
            });
        }

        const auto named = detail::named_layout(channels);
        if (info.channels.speakers != 0 && info.channels != named) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format(
                    "Opus holds {} channels as the speakers 0x{:x} or as channels without speakers, not as "
                    "0x{:x}",
                    channels, named.speakers, info.channels.speakers),
            });
        }

        auto family = channels > 2 ? 1 : 0;
        if (info.channels.speakers == 0) {
            family = 255;
        }

        auto streams = 0;
        auto coupled = 0;
        auto mapping = std::array<unsigned char, 255>{};
        auto error = std::int32_t{OPUS_OK};
        auto made = multistream{
            opus_multistream_surround_encoder_create(
                rate, static_cast<std::int32_t>(channels), family, &streams, &coupled, mapping.data(),
                settings.voice ? OPUS_APPLICATION_VOIP : OPUS_APPLICATION_AUDIO, &error),
            &opus_multistream_encoder_destroy,
        };
        if (error != OPUS_OK || !made) {
            return refused("libopus can't make an encoder", error);
        }

        const auto stream_count = static_cast<std::uint32_t>(streams);
        const auto coupled_count = static_cast<std::uint32_t>(coupled);
        const auto bitrate =
            settings.bitrate.value_or((stream_bitrate * stream_count) + (coupled_bitrate * coupled_count));
        if (bitrate < least_bitrate * stream_count || bitrate > most_bitrate * stream_count) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "Opus codes 6 to 510 kb/s for each of the {} streams of {} channels, so {} to {} b/s, "
                    "and {} b/s was asked",
                    stream_count, channels, least_bitrate * stream_count, most_bitrate * stream_count,
                    bitrate),
            });
        }
        if (const auto set = opus_multistream_encoder_ctl(
                made.get(), OPUS_SET_BITRATE(static_cast<std::int32_t>(bitrate)));
            set != OPUS_OK) {
            return refused(std::format("libopus refuses a bitrate of {} b/s", bitrate), set);
        }

        auto lookahead = std::int32_t{};
        if (const auto got = opus_multistream_encoder_ctl(made.get(), OPUS_GET_LOOKAHEAD(&lookahead));
            got != OPUS_OK) {
            return refused("libopus doesn't say its lookahead", got);
        }

        auto head = detail::opus_head{
            .channels = static_cast<std::uint8_t>(channels),
            .pre_skip = static_cast<std::uint16_t>(lookahead),
            .input_rate = rate,
            .gain = 0,
            .family = static_cast<std::uint8_t>(family),
            .streams = static_cast<std::uint8_t>(stream_count),
            .coupled = static_cast<std::uint8_t>(coupled_count),
        };
        std::ranges::copy(std::span{mapping}.first(channels), head.mapping.begin());

        auto stream = media::audio_stream{
            .codec = std::string{opus::name()},
            .config = detail::write_opus_head(head),
            .sound = info,
            .time_base = {.numerator = 1, .denominator = rate},
            .priming = lookahead,
        };
        stream.preroll = detail::preroll_of(stream);
        return encoder{std::move(made), std::move(stream), stream_count, family == 1};
    }

    auto opus::encoder::stream() const noexcept -> const media::audio_stream& {
        return m_stream;
    }

    auto opus::encoder::block() noexcept -> media::ticks {
        return static_cast<media::ticks>(frame);
    }

    auto opus::encoder::encode(std::span<const float> block, std::vector<std::byte>& into)
        -> std::expected<void, rei::error> {
        const auto channels = std::size_t{m_stream.sound.channels.count};
        if (block.size() != frame * channels) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("an Opus block holds 960 samples of {} channels, {} floats, and this one {}",
                            channels, frame * channels, block.size()),
            });
        }

        auto input = block;
        if (m_reordered) {
            const auto& positions = vorbis_positions[channels];
            m_block.resize(block.size());
            for (auto i = 0uz; i < block.size(); i += channels) {
                for (auto channel = 0uz; channel < channels; channel++) {
                    m_block[i + positions[channel]] = block[i + channel];
                }
            }

            input = m_block;
        }

        into.resize(largest_packet * m_streams);
        const auto written = opus_multistream_encode_float(
            m_encoder.get(), input.data(), static_cast<std::int32_t>(frame),
            reinterpret_cast<unsigned char*>(into.data()), static_cast<std::int32_t>(into.size()));
        if (written < 0) {
            into.clear();
            return refused("libopus can't encode the block", written);
        }

        into.resize(static_cast<std::size_t>(written));
        return {};
    }

    auto opus::name() noexcept -> std::string_view {
        return "opus";
    }

    auto opus::matches(const media::audio_stream& stream) noexcept -> bool {
        return stream.codec == opus::name();
    }
} // namespace rei::media
