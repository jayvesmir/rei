#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/audio.hpp"
#include "rei/media/audio/core.hpp"
#include "rei/media/audio/pcm.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/tracks.hpp"
#include "rei/media/video/mp4.hpp"

namespace elsewhere {
    namespace media = rei::media;

    auto bytes_of(std::span<const float> values) -> std::vector<std::byte> {
        return std::as_bytes(values) | std::ranges::to<std::vector>();
    }

    auto floats_of(std::span<const std::byte> bytes) -> std::vector<float> {
        auto values = std::vector<float>(bytes.size() / sizeof(float));
        std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
        return values;
    }

    template <bool whole> struct raw {
        media::ticks block{4};
        media::ticks priming{};

        class decoder {
          private:
          public:
            static auto make([[maybe_unused]] const media::audio_stream& stream)
                -> std::expected<decoder, rei::error> {
                return decoder{};
            }

            auto decode(std::span<const std::byte> data, std::vector<float>& into)
                -> std::expected<void, rei::error> {
                if (data.size() % sizeof(float) != 0) {
                    return std::unexpected(
                        rei::error{media::error_code::invalid_data, "a raw packet of odd bytes"});
                }

                into = floats_of(data);
                return {};
            }

            auto reset() noexcept -> void {}
        };

        class encoder {
          private:
            media::audio_stream m_stream;
            media::ticks m_block;
            std::vector<float> m_delay;

            encoder(media::audio_stream stream, media::ticks block, std::size_t delay)
                : m_stream(std::move(stream)), m_block(block), m_delay(delay) {}

          public:
            static constexpr auto whole_blocks = whole;

            static auto make(const media::sound_info& info, const raw& settings)
                -> std::expected<encoder, rei::error> {
                auto stream = media::audio_stream{.codec = "raw", .config = {}, .sound = info};
                stream.time_base = {.numerator = 1, .denominator = info.rate};
                stream.priming = settings.priming;
                return encoder{
                    std::move(stream),
                    settings.block,
                    static_cast<std::size_t>(settings.priming) * info.channels.count,
                };
            }

            [[nodiscard]] auto stream() const noexcept -> const media::audio_stream& { return m_stream; }
            [[nodiscard]] auto block() const noexcept -> media::ticks { return m_block; }

            auto encode(std::span<const float> block, std::vector<std::byte>& into)
                -> std::expected<void, rei::error> {
                m_delay.append_range(block);
                into = bytes_of(std::span{m_delay}.first(block.size()));
                m_delay.erase(m_delay.begin(), m_delay.begin() + static_cast<std::ptrdiff_t>(block.size()));
                return {};
            }

            auto finish() -> void { m_stream.depth = 32; }
        };

        [[nodiscard]] static auto name() noexcept -> std::string_view { return "raw"; }
        [[nodiscard]] static auto matches(const media::audio_stream& stream) noexcept -> bool {
            return stream.codec == "raw";
        }
    };

    struct tape {
        struct contents {
            std::vector<media::track_info> tracks;
            std::vector<media::packet> packets;
        };

        class reader {
          private:
            std::shared_ptr<const contents> m_contents;
            std::size_t m_next{};

          public:
            explicit reader(std::shared_ptr<const contents> held) noexcept : m_contents(std::move(held)) {}

            [[nodiscard]] static auto rounding() noexcept -> media::ticks { return 0; }

            auto read() -> std::expected<std::optional<media::packet>, rei::error> {
                if (m_next == m_contents->packets.size()) {
                    return std::nullopt;
                }

                m_next++;
                return m_contents->packets[m_next - 1];
            }

            auto seek(media::ticks time) -> std::expected<void, rei::error> {
                const auto& packets = m_contents->packets;
                const auto after = std::ranges::upper_bound(packets, time, {}, &media::packet::time);
                m_next = after == packets.begin() ? 0 : static_cast<std::size_t>(after - packets.begin() - 1);
                return {};
            }
        };

        class file {
          private:
            std::shared_ptr<const contents> m_contents;

          public:
            explicit file(std::shared_ptr<const contents> held) noexcept : m_contents(std::move(held)) {}

            [[nodiscard]] auto tracks() const noexcept -> std::span<const media::track_info> {
                return m_contents->tracks;
            }

            [[nodiscard]] auto track([[maybe_unused]] std::size_t track) const
                -> std::expected<reader, rei::error> {
                return reader{m_contents};
            }
        };

        class writer {
          private:
            media::file_sink m_sink;
            std::vector<std::byte> m_bytes;

          public:
            explicit writer(media::file_sink sink, std::vector<std::byte> header) noexcept
                : m_sink(std::move(sink)), m_bytes(std::move(header)) {}

            auto write(const media::packet& packet, [[maybe_unused]] std::size_t track)
                -> std::expected<void, rei::error> {
                const auto fields = std::array{
                    packet.time,
                    packet.duration.value_or(-1),
                    static_cast<media::ticks>(packet.data.size()),
                };
                m_bytes.append_range(std::as_bytes(std::span{fields}));
                m_bytes.append_range(packet.data);
                return {};
            }

            auto describe([[maybe_unused]] std::size_t track, const media::stream& stream) -> void {
                const auto duration = std::get<media::audio_stream>(stream).duration.value_or(-1);
                std::memcpy(m_bytes.data() + 16, &duration, sizeof(duration));
            }

            auto close() -> std::expected<void, rei::error> { return m_sink.write(0, m_bytes); }
        };

        [[nodiscard]] static auto name() noexcept -> std::string_view { return "tape"; }

        [[nodiscard]] static auto matches(std::span<const std::byte> head) noexcept -> bool {
            return head.size() >= 4 && std::ranges::equal(head.first(4), std::as_bytes(std::span{"TAPE", 4}));
        }

        [[nodiscard]] static auto open(media::file_source source) -> std::expected<file, rei::error> {
            auto bytes = std::vector<std::byte>(*source.size());
            if (auto read = source.read(0, bytes); !read) {
                return std::unexpected(std::move(read).error());
            }

            auto header = std::array<std::int64_t, 3>{};
            std::memcpy(header.data(), bytes.data() + 8, sizeof(header));
            auto stream = media::audio_stream{.codec = "raw", .config = {}, .sound = {}};
            std::memcpy(&stream.sound.rate, bytes.data() + 4, sizeof(stream.sound.rate));
            stream.sound.channels = media::channel_layout{
                .count = static_cast<std::uint32_t>(header[0] >> 32),
                .speakers = static_cast<std::uint32_t>(header[0]),
            };
            stream.time_base = {.numerator = 1, .denominator = stream.sound.rate};
            stream.priming = header[2];
            if (header[1] >= 0) {
                stream.duration = header[1];
            }

            auto held = std::make_shared<contents>();
            held->tracks.push_back({.stream = stream});
            for (auto at = 32uz; at + 24 <= bytes.size();) {
                auto fields = std::array<std::int64_t, 3>{};
                std::memcpy(fields.data(), bytes.data() + at, sizeof(fields));
                at += sizeof(fields);
                held->packets.push_back({
                    .data = std::span{bytes}.subspan(at, static_cast<std::size_t>(fields[2])) |
                            std::ranges::to<std::vector>(),
                    .time = fields[0],
                    .duration = fields[1] < 0 ? std::nullopt : std::optional{fields[1]},
                    .key = true,
                });
                at += static_cast<std::size_t>(fields[2]);
            }

            return file{std::move(held)};
        }

        [[nodiscard]] static auto create(media::file_sink sink, std::span<const media::track_info> tracks)
            -> std::expected<writer, rei::error> {
            const auto& stream = std::get<media::audio_stream>(tracks.front().stream);
            const auto& channels = stream.sound.channels;
            return writer{std::move(sink), header_of(stream.sound.rate, channels, stream.priming)};
        }

        static auto header_of(std::uint32_t rate, const media::channel_layout& channels, media::ticks priming)
            -> std::vector<std::byte> {
            auto header = std::vector<std::byte>(32);
            std::memcpy(header.data(), "TAPE", 4);
            std::memcpy(header.data() + 4, &rate, sizeof(rate));
            const auto layout = (static_cast<std::int64_t>(channels.count) << 32) | channels.speakers;
            const auto fields = std::array<std::int64_t, 3>{layout, -1, priming};
            std::memcpy(header.data() + 8, fields.data(), sizeof(fields));
            return header;
        }
    };
} // namespace elsewhere

namespace rei::media::tests {
    namespace {
        using namespace std::chrono_literals;
        using whole_raw = elsewhere::raw<true>;
        using short_raw = elsewhere::raw<false>;
        using decoder = media::basic_audio_decoder<whole_raw>;
        using demuxer = media::basic_demuxer<elsewhere::tape>;
        using audio = media::basic_audio<demuxer, decoder>;

        static_assert(media::encoding_audio_codec<whole_raw> && media::encoding_audio_codec<short_raw>);
        static_assert(media::readable_container<elsewhere::tape> &&
                      media::writable_container<elsewhere::tape>);
        static_assert(media::sound_decoder<decoder> &&
                      media::sound_encoder<media::basic_audio_encoder<whole_raw>>);
        static_assert(std::copyable<media::sound> && std::movable<audio>);
        static_assert(media::encoding_audio_codec<media::pcm> && !media::pcm::encoder::whole_blocks);

        constexpr auto mono_8k = media::sound_info{.rate = 8'000, .channels = media::mono};
        constexpr auto stereo_44k = media::sound_info{.rate = 44'100, .channels = media::stereo};

        struct recorded {
            media::ticks time;
            std::vector<float> values;
            std::optional<media::ticks> duration;
        };

        auto ramp(std::size_t count, float from = 1.0f) -> std::vector<float> {
            auto values = std::vector<float>(count);
            std::ranges::generate(values, [value = from] mutable -> float { return value++; });
            return values;
        }

        auto tape_of(const media::sound_info& info, const std::vector<recorded>& packets,
                     media::ticks duration = -1) -> std::vector<std::byte> {
            auto bytes = elsewhere::tape::header_of(info.rate, info.channels, 0);
            std::memcpy(bytes.data() + 16, &duration, sizeof(duration));
            for (const auto& packet : packets) {
                const auto fields = std::array{
                    packet.time,
                    packet.duration.value_or(-1),
                    static_cast<media::ticks>(packet.values.size() * sizeof(float)),
                };
                bytes.append_range(std::as_bytes(std::span{fields}));
                bytes.append_range(elsewhere::bytes_of(packet.values));
            }

            return bytes;
        }

        auto opened(std::span<const std::byte> bytes, const media::audio_options& options = {}) -> audio {
            auto file = demuxer::open(media::file_source{bytes | std::ranges::to<std::vector>()});
            EXPECT_TRUE(file) << file.error();
            auto made = audio::open(*file, options);
            EXPECT_TRUE(made) << made.error();
            return *std::move(made);
        }

        auto everything(audio& source, std::size_t block) -> std::vector<float> {
            auto values = std::vector<float>{};
            auto buffer = std::vector<float>(block);
            while (true) {
                const auto count = source.read(buffer);
                EXPECT_TRUE(count) << count.error();
                values.append_range(std::span{buffer}.first(count.value_or(0)));
                if (count.value_or(0) < block) {
                    return values;
                }
            }
        }

        auto pcm_encoder(media::pcm_format format) -> media::pcm::encoder {
            auto made = media::pcm::encoder::make(mono_8k, {.format = format});
            EXPECT_TRUE(made) << made.error();
            return *std::move(made);
        }

        auto pcm_decoder(const media::pcm::encoder& encoder) -> media::pcm::decoder {
            auto made = media::pcm::decoder::make(encoder.stream());
            EXPECT_TRUE(made) << made.error();
            return *std::move(made);
        }

        TEST(media_pcm, writes_every_format_clamped_and_rounded_to_nearest_and_reads_it_back) {
            const auto values = std::vector<float>{
                0.5f, -1.0f, 1.0f, -1.5f, 3.0f / 65'536, std::numeric_limits<float>::quiet_NaN()};
            const auto expected = std::to_array<std::pair<media::pcm_format, std::vector<std::uint8_t>>>({
                {media::pcm_format::u8, {0xc0, 0x00, 0xff, 0x00, 0x80, 0x80}},
                {media::pcm_format::s16le,
                 {0x00, 0x40, 0x00, 0x80, 0xff, 0x7f, 0x00, 0x80, 0x02, 0x00, 0x00, 0x00}},
                {media::pcm_format::s24be,
                 {0x40, 0, 0, 0x80, 0, 0, 0x7f, 0xff, 0xff, 0x80, 0, 0, 0x00, 0x01, 0x80, 0, 0, 0}},
                {media::pcm_format::s32le, {0, 0, 0, 0x40, 0, 0,    0,    0x80, 0xff, 0xff, 0xff, 0x7f,
                                            0, 0, 0, 0x80, 0, 0x80, 0x01, 0,    0,    0,    0,    0}},
            });
            for (const auto& [format, bytes] : expected) {
                auto encoder = pcm_encoder(format);
                auto encoded = std::vector<std::byte>{};
                ASSERT_TRUE(encoder.encode(values, encoded));
                EXPECT_TRUE(std::ranges::equal(encoded, std::as_bytes(std::span{bytes})))
                    << encoder.stream().codec;
            }

            auto floats = pcm_encoder(media::pcm_format::f32be);
            auto encoded = std::vector<std::byte>{};
            ASSERT_TRUE(floats.encode(std::span{values}.first(5), encoded));
            const auto big = std::to_array<std::uint8_t>(
                {0x3f, 0, 0, 0, 0xbf, 0x80, 0, 0, 0x3f, 0x80, 0, 0, 0xbf, 0xc0, 0, 0, 0x38, 0x40, 0, 0});
            EXPECT_TRUE(std::ranges::equal(encoded, std::as_bytes(std::span{big})));

            auto decoded = std::vector<float>{};
            ASSERT_TRUE(pcm_decoder(floats).decode(encoded, decoded));
            EXPECT_TRUE(std::ranges::equal(decoded, std::span{values}.first(5)));
            EXPECT_EQ(floats.stream().depth, 32);
            EXPECT_EQ(floats.block(), 1'024);
        }

        TEST(media_pcm, keeps_every_integer_sample_up_to_24_bits_exact_in_both_directions) {
            auto random = std::mt19937{7};
            for (const auto format : {media::pcm_format::u8, media::pcm_format::s8, media::pcm_format::s16be,
                                      media::pcm_format::s24le, media::pcm_format::f32le}) {
                auto encoder = pcm_encoder(format);
                auto decoder = pcm_decoder(encoder);
                auto bytes = std::vector<std::byte>(3 * 4'096);
                std::ranges::generate(bytes, [&] -> std::byte { return static_cast<std::byte>(random()); });
                if (format == media::pcm_format::f32le) {
                    for (auto i = 3uz; i < bytes.size(); i += 4) {
                        bytes[i] &= std::byte{0x3f};
                    }
                }

                auto decoded = std::vector<float>{};
                auto encoded = std::vector<std::byte>{};
                ASSERT_TRUE(decoder.decode(bytes, decoded));
                ASSERT_TRUE(encoder.encode(decoded, encoded));
                EXPECT_EQ(encoded, bytes) << encoder.stream().codec;

                auto again = std::vector<float>{};
                ASSERT_TRUE(decoder.decode(encoded, again));
                EXPECT_EQ(again, decoded) << encoder.stream().codec;
            }
        }

        TEST(media_pcm, refuses_partial_samples_and_names_it_doesnt_have) {
            auto stream = media::audio_stream{.codec = "pcm_s16le", .config = {}, .sound = stereo_44k};
            auto decoder = media::pcm::decoder::make(stream);
            ASSERT_TRUE(decoder) << decoder.error();

            auto into = std::vector<float>{};
            EXPECT_TRUE(has_error(decoder->decode(std::vector<std::byte>(6), into),
                                  media::error_code::invalid_data, "6 bytes"));
            EXPECT_TRUE(decoder->decode(std::vector<std::byte>(8), into));
            EXPECT_EQ(into.size(), 4uz);

            stream.codec = "pcm_s20le";
            EXPECT_TRUE(
                has_error(media::pcm::decoder::make(stream), media::error_code::not_supported, "pcm_s20le"));
            EXPECT_FALSE(media::pcm::matches(stream));
        }

        TEST(media_audio_decoder, cuts_warm_up_before_zero_and_padding_past_the_duration_but_nothing_else) {
            auto made = decoder::make({.codec = "raw", .config = {}, .sound = mono_8k});
            ASSERT_TRUE(made) << made.error();

            const auto decode = [&](media::ticks time, std::optional<media::ticks> duration) -> media::sound {
                auto decoded =
                    made->decode({.data = elsewhere::bytes_of(ramp(8)), .time = time, .duration = duration});
                EXPECT_TRUE(decoded) << decoded.error();
                return *std::move(decoded);
            };

            const auto primed = decode(-3, std::nullopt);
            EXPECT_EQ(primed.time(), 0);
            EXPECT_TRUE(std::ranges::equal(primed.samples().data, std::vector<float>{4, 5, 6, 7, 8}));

            const auto padded = decode(100, 5);
            EXPECT_EQ(padded.time(), 100);
            EXPECT_TRUE(std::ranges::equal(padded.samples().data, std::vector<float>{1, 2, 3, 4, 5}));

            const auto both = decode(-2, 3);
            EXPECT_EQ(both.time(), 0);
            EXPECT_TRUE(std::ranges::equal(both.samples().data, std::vector<float>{3}));

            const auto unheard = decode(-20, std::nullopt);
            EXPECT_EQ(unheard.length(), 0);

            EXPECT_TRUE(has_error(made->decode({.data = std::vector<std::byte>(3)}),
                                  media::error_code::invalid_data));
            EXPECT_EQ(decode(0, std::nullopt).length(), 8);
            EXPECT_TRUE(has_error(decoder::make({.codec = "ac3", .config = {}, .sound = mono_8k}),
                                  media::error_code::not_supported, "'ac3' among raw"));
        }

        TEST(media_audio_encoder, blocks_any_input_starts_at_minus_priming_and_cuts_the_padded_end) {
            auto encoder = media::basic_audio_encoder<whole_raw>::make(mono_8k, {.block = 4, .priming = 3});
            ASSERT_TRUE(encoder) << encoder.error();
            EXPECT_TRUE(has_error(encoder->encode({.info = media::sound_info{}, .data = {}}),
                                  media::error_code::invalid_argument, "48000"));

            auto packets = std::vector<media::packet>{};
            for (const auto& part : {ramp(5, 1), ramp(6, 6)}) {
                auto encoded = encoder->encode({.info = mono_8k, .data = part});
                ASSERT_TRUE(encoded) << encoded.error();
                packets.append_range(*encoded);
            }

            auto flushed = encoder->flush();
            ASSERT_TRUE(flushed) << flushed.error();
            packets.append_range(*flushed);
            EXPECT_TRUE(has_error(encoder->encode({.info = mono_8k}), media::error_code::invalid_argument));

            const auto times =
                packets | std::views::transform(&media::packet::time) | std::ranges::to<std::vector>();
            const auto durations = packets |
                                   std::views::transform([](const media::packet& packet) -> media::ticks {
                                       return *packet.duration;
                                   }) |
                                   std::ranges::to<std::vector>();
            EXPECT_EQ(times, (std::vector<media::ticks>{-3, 1, 5, 9}));
            EXPECT_EQ(durations, (std::vector<media::ticks>{4, 4, 4, 2}));
            EXPECT_EQ(encoder->stream().duration, 11);
            EXPECT_EQ(encoder->stream().depth, 32);

            auto decoded = std::vector<float>{};
            auto made = decoder::make(encoder->stream());
            for (const auto& packet : packets) {
                decoded.append_range(made->decode(packet)->samples().data);
            }

            EXPECT_EQ(decoded, ramp(11));
        }

        TEST(media_audio_encoder, gives_a_short_last_block_without_padding_when_the_codec_takes_one) {
            auto encoder = media::basic_audio_encoder<short_raw>::make(mono_8k, {.block = 4, .priming = 0});
            ASSERT_TRUE(encoder) << encoder.error();
            ASSERT_TRUE(encoder->encode({.info = mono_8k, .data = ramp(6)}));

            const auto flushed = encoder->flush();
            ASSERT_TRUE(flushed) << flushed.error();
            ASSERT_EQ(flushed->size(), 1uz);
            EXPECT_EQ(flushed->front().time, 4);
            EXPECT_EQ(flushed->front().duration, 2);
            EXPECT_EQ(elsewhere::floats_of(flushed->front().data), (std::vector<float>{5, 6}));

            auto empty = media::basic_audio_encoder<whole_raw>::make(mono_8k, {.block = 4, .priming = 3});
            const auto nothing = empty->flush();
            EXPECT_TRUE(nothing && nothing->empty());
            EXPECT_EQ(empty->stream().duration, 0);
        }

        TEST(media_audio, starts_at_zero_fills_gaps_with_silence_and_cuts_overlaps) {
            const auto file = tape_of(mono_8k, {
                                                   {.time = 2, .values = {1, 2}},
                                                   {.time = 4, .values = {3, 4, 5}},
                                                   {.time = 10, .values = {6, 7, 8}},
                                                   {.time = 12, .values = {9, 10, 11}},
                                                   {.time = 15, .values = {12}, .duration = 0},
                                               });

            for (const auto block : {1uz, 3uz, 64uz}) {
                auto source = opened(file);
                EXPECT_EQ(source.position(), 0ns);
                EXPECT_EQ(everything(source, block),
                          (std::vector<float>{0, 0, 1, 2, 3, 4, 5, 0, 0, 0, 6, 7, 8, 10, 11}));
                EXPECT_EQ(source.position(), 15 * 125'000ns);
            }

            auto source = opened(file);
            auto times = std::vector<media::ticks>{};
            while (const auto next = source.next().value_or(std::nullopt)) {
                times.push_back(next->time());
            }

            EXPECT_FALSE(times.empty());
            EXPECT_TRUE(std::ranges::is_sorted(times));
            for (auto i = 0; i < 2; i++) {
                const auto end = source.next();
                EXPECT_TRUE(end && !*end);
            }
        }

        TEST(media_audio, refuses_partial_samples_long_jumps_past_the_end_and_long_silence_in_whole_reads) {
            const auto stereo = media::sound_info{.rate = 8'000, .channels = media::stereo};
            auto source = opened(tape_of(stereo, {{.time = 0, .values = {1, 2}}}));
            auto three = std::array<float, 3>{};
            EXPECT_TRUE(has_error(source.read(three), media::error_code::invalid_argument, "whole samples"));

            auto jumping =
                opened(tape_of(mono_8k, {{.time = 0, .values = {1}}, {.time = 8'000 * 601, .values = {2}}}));
            auto buffer = std::array<float, 4>{};
            EXPECT_TRUE(has_error(jumping.read(buffer), media::error_code::invalid_data, "600 s"));
            EXPECT_EQ(jumping.read(buffer).value_or(9), 1uz);
            EXPECT_EQ(jumping.read(buffer).value_or(9), 0uz);

            const auto late = media::ticks{8'000 * 601};
            const auto within =
                tape_of(mono_8k, {{.time = 0, .values = {1}}, {.time = late, .values = {2}}}, late + 1);
            auto filled = opened(within);
            const auto read = everything(filled, 8'192);
            ASSERT_EQ(read.size(), static_cast<std::size_t>(late + 1));
            EXPECT_EQ(read.front(), 1);
            EXPECT_EQ(read.back(), 2);
            EXPECT_EQ(std::ranges::count(read, 0.0f), late - 1);

            EXPECT_TRUE(has_error(media::sound::decode<demuxer, decoder>(within),
                                  media::error_code::limit_exceeded, "600 s"));
            const auto loaded = media::sound::decode<demuxer, decoder>(
                tape_of(mono_8k, {{.time = 3, .values = {1, 2}}, {.time = 9, .values = {3}}}));
            ASSERT_TRUE(loaded) << loaded.error();
            EXPECT_EQ(loaded->time(), 0);
            EXPECT_TRUE(
                std::ranges::equal(loaded->samples().data, std::vector<float>{0, 0, 0, 1, 2, 0, 0, 0, 0, 3}));
        }

        TEST(media_audio, seeks_to_any_sample_with_the_samples_a_read_from_the_start_gives) {
            auto packets = std::vector<recorded>{};
            for (auto i = 0; i < 40; i++) {
                auto values = std::vector<float>(2 * 50);
                for (auto j = 0uz; j < values.size(); j++) {
                    values[j] = static_cast<float>(
                        std::sin(0.01 * static_cast<double>((i * 100) + j) * (1 + (j % 2))));
                }

                packets.push_back({.time = i * 50, .values = std::move(values)});
            }

            const auto bytes = tape_of(stereo_44k, packets);
            for (const auto& options :
                 {media::audio_options{}, media::audio_options{.rate = 48'000, .channels = media::mono}}) {
                auto whole = opened(bytes, options);
                const auto expected = everything(whole, 78);
                const auto channels = std::size_t{whole.info().channels.count};
                for (const auto target :
                     {0uz, 1uz, 49uz, 50uz, 333uz, 1'000uz, (expected.size() / channels) - 1}) {
                    auto source = opened(bytes, options);
                    const auto time =
                        media::time_base{.numerator = 1, .denominator = whole.info().rate}.to_duration(
                            static_cast<media::ticks>(target));
                    ASSERT_TRUE(source.seek(time));
                    EXPECT_EQ(source.position(), time);
                    const auto read = everything(source, 64);
                    EXPECT_TRUE(std::ranges::equal(read, std::span{expected}.subspan(target * channels)))
                        << "at " << target;
                }
            }
        }

        TEST(media_audio, seeks_to_the_sample_in_a_file_that_times_its_packets_in_milliseconds) {
            const auto info = media::sound_info{.rate = 44'100, .channels = media::mono};
            auto values = std::vector<float>(50'001);
            for (auto i = 0uz; i < values.size(); i++) {
                values[i] = static_cast<float>(i) / 65'536.0f;
            }

            const auto path = scratch() / "ramp.mka";
            const auto sound = media::sound::make(info, values);
            ASSERT_TRUE(sound) << sound.error();
            const auto saved = sound->save(path, media::flac{});
            ASSERT_TRUE(saved) << saved.error();
            auto source = media::audio::open(path);
            ASSERT_TRUE(source) << source.error();
            ASSERT_TRUE(source->seek(std::chrono::seconds{-1}));
            EXPECT_EQ(source->position(), std::chrono::nanoseconds{});

            for (auto target = 0uz; target < values.size(); target += 997) {
                const auto time = media::time_base{.numerator = 1, .denominator = info.rate}.to_duration(
                    static_cast<media::ticks>(target));
                ASSERT_TRUE(source->seek(time));
                auto heard = std::vector<float>(std::min(values.size() - target, 1'500uz));
                EXPECT_EQ(source->read(heard), heard.size());
                EXPECT_TRUE(std::ranges::equal(heard, std::span{values}.subspan(target, heard.size())))
                    << "at " << target;
            }
        }

        TEST(media_audio_writer, encodes_into_its_muxer_and_hands_over_the_final_stream_at_close) {
            using writer = media::basic_audio_writer<media::basic_muxer<elsewhere::tape>,
                                                     media::basic_audio_encoder<whole_raw>>;

            const auto path = scratch() / "writer.tape";
            auto output = writer::create(path, mono_8k, {.block = 4, .priming = 3});
            ASSERT_TRUE(output) << output.error();
            ASSERT_TRUE(output->write({.info = mono_8k, .data = ramp(7)}));
            EXPECT_TRUE(has_error(output->write({.info = stereo_44k}), media::error_code::invalid_argument));
            ASSERT_TRUE(output->close());
            EXPECT_TRUE(
                has_error(output->write({.info = mono_8k}), media::error_code::invalid_argument, "closed"));

            auto file = demuxer::open(path);
            ASSERT_TRUE(file) << file.error();
            const auto tracks = file->tracks();
            const auto& stream = std::get<media::audio_stream>(tracks.front().stream);
            EXPECT_EQ(stream.priming, 3);
            EXPECT_EQ(stream.duration, 7);

            auto source = audio::open(path);
            ASSERT_TRUE(source) << source.error();
            EXPECT_EQ(everything(*source, 16), ramp(7));
        }

        TEST(media_sound, saves_to_every_extension_and_loads_back_the_same_length_with_nothing_moved) {
            const auto info = media::sound_info{.rate = 48'000, .channels = media::stereo};
            auto values = std::vector<float>(2 * 20'000);
            for (auto i = 0uz; i < values.size(); i++) {
                values[i] = static_cast<float>(0.4 * std::sin(0.05 * static_cast<double>(i / 2)));
            }

            const auto sound = media::sound::make(info, values);
            ASSERT_TRUE(sound) << sound.error();
            for (const auto extension : std::to_array<std::string_view>({
                     ".wav",
                     ".flac",
                     ".mp3",
                     ".m4a",
                     ".mp4",
                     ".mka",
                     ".mkv",
                     ".opus",
                     ".ogg",
                     ".oga",
                 })) {
                SCOPED_TRACE(extension);
                const auto path = scratch() / std::format("every{}", extension);
                const auto saved = sound->save(path);
                ASSERT_TRUE(saved) << saved.error();
                const auto loaded = media::sound::load(path);
                ASSERT_TRUE(loaded) << loaded.error();
                EXPECT_EQ(loaded->info(), info);

                const auto heard = loaded->samples().data;
                ASSERT_EQ(heard.size(), values.size());
                for (auto i = 2'000uz; i < values.size() - 2'000; i++) {
                    ASSERT_NEAR(heard[i], values[i], 0.02) << i;
                }
            }
        }

        TEST(media_sound, leaves_the_file_that_was_there_when_its_container_refuses_the_track) {
            const auto path = scratch() / "kept.mp3";
            const auto kept = elsewhere::bytes_of(ramp(4));
            ASSERT_TRUE(media::file_sink::create(path)->write(0, kept));

            const auto sound = media::sound::make(mono_8k, ramp(4));
            ASSERT_TRUE(sound) << sound.error();
            EXPECT_TRUE(has_error(sound->save(path, media::flac{}), media::error_code::not_supported,
                                  "kept.mp3: an MP3 file holds MP3, not flac"));
            const auto video = media::video_stream{.codec = "vp9", .config = {}, .frames = {}};
            EXPECT_TRUE(has_error(media::basic_muxer<media::mp4>::create(path, video),
                                  media::error_code::not_supported, "vp9"));

            auto found = std::vector<std::byte>(kept.size() + 1);
            EXPECT_EQ(media::file_source::open(path)->read(0, found), kept.size());
            found.resize(kept.size());
            EXPECT_EQ(found, kept);
        }
    } // namespace
} // namespace rei::media::tests
