#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/audio/core.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/audio/opus.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    namespace {
        constexpr auto block = 960uz;

        auto pitch(std::size_t channel) -> double {
            return channel == 3 ? 70.0 : 300.0 + (250.0 * static_cast<double>(channel));
        }

        auto tones(std::uint32_t channels, std::size_t length) -> std::vector<float> {
            auto samples = std::vector<float>(length * channels);
            for (auto i = 0uz; i < length; i++) {
                for (auto channel = 0uz; channel < channels; channel++) {
                    const auto frequency = pitch(channel);
                    samples[(i * channels) + channel] = static_cast<float>(
                        0.4 * std::sin(2 * std::numbers::pi * frequency * static_cast<double>(i) / 48'000.0));
                }
            }

            return samples;
        }

        auto strength(std::span<const float> samples, std::uint32_t channels, std::uint32_t channel,
                      std::uint32_t other) -> double {
            const auto frequency = pitch(other);
            auto real = 0.0;
            auto imaginary = 0.0;
            for (auto i = channel; i < samples.size(); i += channels) {
                const auto phase =
                    2 * std::numbers::pi * frequency * static_cast<double>(i / channels) / 48'000.0;
                real += samples[i] * std::cos(phase);
                imaginary += samples[i] * std::sin(phase);
            }

            return std::hypot(real, imaginary);
        }

        auto encoded(media::opus::encoder& encoder, std::span<const float> samples)
            -> std::vector<std::vector<std::byte>> {
            const auto channels = encoder.stream().sound.channels.count;
            const auto length =
                (samples.size() / channels) + static_cast<std::size_t>(encoder.stream().priming);
            auto padded = std::vector<float>(((length + block - 1) / block) * block * channels);
            std::ranges::copy(samples, padded.begin());

            auto packets = std::vector<std::vector<std::byte>>{};
            for (auto at = 0uz; at < padded.size(); at += block * channels) {
                auto packet = std::vector<std::byte>{};
                const auto done = encoder.encode(std::span{padded}.subspan(at, block * channels), packet);
                EXPECT_TRUE(done) << done.error();
                packets.push_back(std::move(packet));
            }

            return packets;
        }

        auto decoded(media::opus::decoder& decoder, const std::vector<std::vector<std::byte>>& packets)
            -> std::vector<float> {
            auto samples = std::vector<float>{};
            auto one = std::vector<float>{};
            for (const auto& packet : packets) {
                const auto done = decoder.decode(packet, one);
                EXPECT_TRUE(done) << done.error();
                samples.append_range(one);
            }

            return samples;
        }

        auto stream_with(const detail::opus_head& head, std::uint32_t speakers = 0) -> media::audio_stream {
            return {
                .codec = "opus",
                .config = detail::write_opus_head(head),
                .sound = {.rate = 48'000, .channels = {.count = head.channels, .speakers = speakers}},
                .time_base = {.numerator = 1, .denominator = 48'000},
            };
        }
    } // namespace

    TEST(media_opus, encodes_blocks_whose_priming_is_the_pre_skip_and_decodes_them_back_in_place) {
        auto encoder = media::opus::encoder::make({.rate = 48'000, .channels = media::stereo}, {});
        ASSERT_TRUE(encoder) << encoder.error();

        const auto& stream = encoder->stream();
        const auto head = detail::read_opus_head(stream.config);
        ASSERT_TRUE(head) << head.error();
        EXPECT_EQ(stream.codec, "opus");
        EXPECT_EQ(stream.time_base.denominator, 48'000U);
        EXPECT_EQ(stream.priming, 312);
        EXPECT_EQ(head->pre_skip, stream.priming);
        EXPECT_EQ(head->family, 0);
        EXPECT_EQ(stream.preroll, 3'840);
        EXPECT_EQ(encoder->block(), 960);

        const auto input = tones(2, 24'000);
        const auto packets = encoded(*encoder, input);
        EXPECT_EQ(packets.size(), 26uz);
        EXPECT_TRUE(std::ranges::all_of(packets, [&](const std::vector<std::byte>& packet) -> bool {
            return detail::packet_length(stream, packet) == 960;
        }));

        auto decoder = media::opus::decoder::make(stream);
        ASSERT_TRUE(decoder) << decoder.error();
        const auto output = decoded(*decoder, packets);
        ASSERT_EQ(output.size(), packets.size() * 960 * 2);

        auto error_at = [&](std::size_t skip) -> double {
            auto sum = 0.0;
            for (auto i = 4'000uz * 2; i < input.size() - 4'000; i++) {
                const auto difference = output[i + (skip * 2)] - input[i];
                sum += difference * difference;
            }

            return sum;
        };
        const auto aligned = error_at(312);
        for (const auto skip : {306uz, 309uz, 311uz, 313uz, 315uz, 318uz}) {
            EXPECT_LT(aligned * 4, error_at(skip)) << skip;
        }

        auto signal = 0.0;
        for (auto i = 4'000uz * 2; i < input.size() - 4'000; i++) {
            signal += input[i] * input[i];
        }
        EXPECT_GT(10 * std::log10(signal / aligned), 20.0);
    }

    TEST(media_opus, puts_each_channel_of_every_layout_back_where_it_was) {
        auto layouts = std::vector<media::channel_layout>{};
        for (auto count = 1U; count <= 8; count++) {
            layouts.push_back(detail::named_layout(count));
        }
        layouts.push_back({.count = 3, .speakers = 0});

        for (const auto& layout : layouts) {
            auto encoder = media::opus::encoder::make({.rate = 48'000, .channels = layout}, {});
            ASSERT_TRUE(encoder) << encoder.error();

            const auto head = detail::read_opus_head(encoder->stream().config);
            ASSERT_TRUE(head) << head.error();
            EXPECT_EQ(head->family, layout.speakers == 0 ? 255 : layout.count > 2 ? 1 : 0) << layout.count;

            auto decoder = media::opus::decoder::make(encoder->stream());
            ASSERT_TRUE(decoder) << decoder.error();
            const auto output = decoded(*decoder, encoded(*encoder, tones(layout.count, 9'600)));
            for (auto channel = 0U; channel < layout.count; channel++) {
                for (auto other = 0U; other < layout.count; other++) {
                    if (other != channel) {
                        EXPECT_GT(strength(output, layout.count, channel, channel),
                                  10 * strength(output, layout.count, channel, other))
                            << layout.count << " channels, channel " << channel << " against " << other;
                    }
                }
            }
        }
    }

    TEST(media_opus, refuses_what_it_cant_encode_or_decode_and_says_why) {
        EXPECT_TRUE(has_error(media::opus::encoder::make({.rate = 44'100}, {}),
                              media::error_code::not_supported, "sound::convert()"));
        EXPECT_TRUE(has_error(media::opus::encoder::make({.channels = {.count = 9, .speakers = 0}}, {}),
                              media::error_code::not_supported, "1 to 8 channels"));
        EXPECT_TRUE(has_error(media::opus::encoder::make({.channels = {.count = 4, .speakers = 0x107}}, {}),
                              media::error_code::not_supported, "0x107"));
        EXPECT_TRUE(
            has_error(media::opus::encoder::make({.channels = media::surround_5_1}, {.bitrate = 20'000}),
                      media::error_code::invalid_argument, "4 streams"));

        auto stereo = stream_with({}, 0x3);
        EXPECT_TRUE(media::opus::decoder::make(stereo));

        auto other_rate = stereo;
        other_rate.sound.rate = 44'100;
        EXPECT_TRUE(
            has_error(media::opus::decoder::make(other_rate), media::error_code::invalid_argument, "44100"));

        auto mono_said = stereo;
        mono_said.sound.channels = media::mono;
        EXPECT_TRUE(has_error(media::opus::decoder::make(mono_said), media::error_code::invalid_argument,
                              "are 1 with speakers 0x4"));

        auto short_head = stereo;
        short_head.config.resize(12);
        EXPECT_TRUE(
            has_error(media::opus::decoder::make(short_head), media::error_code::invalid_data, "OpusHead"));

        auto later_version = stereo;
        later_version.config[8] = std::byte{16};
        EXPECT_TRUE(has_error(media::opus::decoder::make(later_version), media::error_code::not_supported,
                              "version 16"));

        auto nine = detail::opus_head{.channels = 9, .family = 1, .streams = 9, .coupled = 0};
        std::ranges::copy(std::array<std::uint8_t, 9>{0, 1, 2, 3, 4, 5, 6, 7, 8}, nine.mapping.begin());
        EXPECT_TRUE(has_error(media::opus::decoder::make(stream_with(nine, 0)),
                              media::error_code::invalid_data, "family 1 holds 1 to 8"));

        auto five = detail::opus_head{.channels = 5, .family = 2, .streams = 5, .coupled = 0};
        std::ranges::copy(std::array<std::uint8_t, 5>{0, 1, 2, 3, 4}, five.mapping.begin());
        EXPECT_TRUE(has_error(media::opus::decoder::make(stream_with(five)), media::error_code::invalid_data,
                              "can't have 5 channels"));

        auto matrix = stream_with({.channels = 4, .family = 3, .streams = 4, .coupled = 0});
        matrix.config.resize(21 + 31);
        EXPECT_TRUE(has_error(media::opus::decoder::make(matrix), media::error_code::invalid_data,
                              "demixing matrix"));
    }

    TEST(media_opus, applies_the_output_gain_reads_on_after_a_damaged_packet_and_forgets_on_reset) {
        auto encoder = media::opus::encoder::make({.rate = 48'000, .channels = media::stereo}, {});
        ASSERT_TRUE(encoder) << encoder.error();
        const auto packets = encoded(*encoder, tones(2, 9'600));

        auto decoder = media::opus::decoder::make(encoder->stream());
        ASSERT_TRUE(decoder) << decoder.error();
        const auto plain = decoded(*decoder, packets);

        auto louder = encoder->stream();
        auto head = *detail::read_opus_head(louder.config);
        head.gain = 1'541;
        louder.config = detail::write_opus_head(head);
        auto amplified = media::opus::decoder::make(louder);
        ASSERT_TRUE(amplified) << amplified.error();
        const auto doubled = decoded(*amplified, packets);
        auto plain_energy = 0.0;
        auto doubled_energy = 0.0;
        for (auto i = 0uz; i < plain.size(); i++) {
            plain_energy += plain[i] * plain[i];
            doubled_energy += doubled[i] * doubled[i];
        }
        EXPECT_NEAR(std::sqrt(doubled_energy / plain_energy), 2.0, 0.01);

        decoder->reset();
        auto one = std::vector<float>{1.0F};
        EXPECT_TRUE(has_error(decoder->decode({}, one), media::error_code::invalid_data, "empty"));
        EXPECT_TRUE(one.empty());
        const auto broken = std::array{std::byte{0x03}, std::byte{0x00}};
        EXPECT_TRUE(has_error(decoder->decode(broken, one), media::error_code::invalid_data));
        EXPECT_EQ(decoded(*decoder, packets), plain);
    }

    TEST(media_opus, starts_afresh_at_a_packet_that_begins_before_the_last_one_ended) {
        auto encoder = media::opus::encoder::make({.rate = 48'000, .channels = media::stereo}, {});
        ASSERT_TRUE(encoder) << encoder.error();
        const auto packets = encoded(*encoder, tones(2, 9'600));
        const auto priming = encoder->stream().priming;

        auto decoder = media::basic_audio_decoder<media::opus>::make(encoder->stream());
        ASSERT_TRUE(decoder) << decoder.error();
        const auto played_from = [&](media::ticks start) -> std::vector<float> {
            auto samples = std::vector<float>{};
            for (auto i = 0uz; i < packets.size(); i++) {
                const auto heard = decoder->decode({
                    .data = packets[i],
                    .time = start + static_cast<media::ticks>(i * block),
                    .duration = static_cast<media::ticks>(block),
                });
                EXPECT_TRUE(heard) << heard.error();
                if (i > 0) {
                    samples.append_range(heard->samples().data);
                }
            }

            return samples;
        };

        const auto first = played_from(-priming);
        const auto end = static_cast<media::ticks>(packets.size() * block) - priming;
        EXPECT_EQ(played_from(end - priming), first);
        EXPECT_NE(played_from((2 * end) - priming + static_cast<media::ticks>(block)), first);
    }

    TEST(media_opus, decodes_the_ambisonics_of_families_2_and_3) {
        auto encoder =
            media::opus::encoder::make({.rate = 48'000, .channels = {.count = 4, .speakers = 0}}, {});
        ASSERT_TRUE(encoder) << encoder.error();
        const auto packets = encoded(*encoder, tones(4, 4'800));

        auto head = *detail::read_opus_head(encoder->stream().config);
        ASSERT_EQ(head.family, 255);
        ASSERT_EQ(head.streams, 4);
        ASSERT_EQ(head.coupled, 0);

        auto unnamed = media::opus::decoder::make(encoder->stream());
        ASSERT_TRUE(unnamed) << unnamed.error();
        const auto expected = decoded(*unnamed, packets);

        head.family = 2;
        auto first_order = media::opus::decoder::make(stream_with(head));
        ASSERT_TRUE(first_order) << first_order.error();
        EXPECT_EQ(decoded(*first_order, packets), expected);

        auto projected = stream_with({.channels = 4, .family = 3, .streams = 4, .coupled = 0});
        projected.config.resize(21);
        for (auto column = 0uz; column < 4; column++) {
            for (auto row = 0uz; row < 4; row++) {
                const auto value = row == column ? std::uint16_t{32'767} : std::uint16_t{0};
                projected.config.push_back(static_cast<std::byte>(value & 0xff));
                projected.config.push_back(static_cast<std::byte>(value >> 8));
            }
        }
        auto demixed = media::opus::decoder::make(projected);
        ASSERT_TRUE(demixed) << demixed.error();
        const auto output = decoded(*demixed, packets);
        ASSERT_EQ(output.size(), expected.size());
        for (auto i = 0uz; i < output.size(); i++) {
            EXPECT_NEAR(output[i], expected[i], 1e-3) << i;
        }
    }
} // namespace rei::media::tests
