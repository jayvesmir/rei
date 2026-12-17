#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/audio/core.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/audio/mp3.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    namespace {
        static_assert(media::audio_codec<media::mp3>);

        auto read_file(const std::filesystem::path& path) -> std::vector<std::byte> {
            auto file = std::ifstream{path, std::ios::binary};
            const auto chars = std::vector<char>{std::istreambuf_iterator<char>{file}, {}};
            return std::as_bytes(std::span{chars}) | std::ranges::to<std::vector>();
        }

        auto frames_of(std::span<const std::byte> bytes) -> std::vector<std::vector<std::byte>> {
            auto frames = std::vector<std::vector<std::byte>>{};
            while (const auto header = detail::read_mp3_header(bytes)) {
                if (header->size > bytes.size()) {
                    break;
                }

                frames.push_back(bytes.first(header->size) | std::ranges::to<std::vector>());
                bytes = bytes.subspan(header->size);
            }

            return frames;
        }

        auto stream_of(std::span<const std::byte> frame) -> media::audio_stream {
            const auto header = detail::read_mp3_header(frame);
            EXPECT_TRUE(header);
            return {
                .codec = "mp3",
                .sound = {.rate = header->rate, .channels = detail::named_layout(header->channels)},
                .time_base = {.numerator = 1, .denominator = header->rate},
            };
        }

        auto decoder_for(const media::audio_stream& stream) -> media::mp3::decoder {
            auto made = media::mp3::decoder::make(stream);
            EXPECT_TRUE(made) << made.error();
            return *std::move(made);
        }

        auto silent(std::span<const float> samples) -> bool {
            return std::ranges::all_of(samples, [](float value) -> bool { return value == 0.0F; });
        }
    } // namespace

    TEST(media_mp3, decodes_lame_streams_of_every_mpeg_version_to_the_samples_ffmpeg_gives) {
        for (const auto* const name : {"mp3_joint", "mp3_mono", "mp3_low"}) {
            const auto frames = frames_of(read_file(sound_fixture(std::string{name} + ".mp3")));
            ASSERT_GT(frames.size(), 5uz) << name;

            const auto stream = stream_of(frames.front());
            auto decoder = decoder_for(stream);
            auto decoded = std::vector<float>{};
            auto packet = std::vector<float>{};
            for (const auto& frame : frames) {
                const auto result = decoder.decode(frame, packet);
                ASSERT_TRUE(result) << name << ": " << result.error();
                EXPECT_EQ(packet.size(), *detail::packet_length(stream, frame) * stream.sound.channels.count);
                decoded.append_range(packet);
            }

            const auto reference =
                samples<std::int16_t>(read_file(sound_fixture(std::string{name} + ".s16")));
            ASSERT_EQ(reference.size(), decoded.size()) << name;
            auto furthest = 0.0F;
            for (auto i = 0uz; i < decoded.size(); i++) {
                const auto expected = static_cast<float>(reference[i]) / 32'768.0F;
                furthest = std::max(furthest, std::abs(std::clamp(decoded[i], -1.0F, 1.0F) - expected));
            }

            EXPECT_LE(furthest, 1.0F / 32'768.0F) << name;
        }
    }

    TEST(media_mp3, gives_a_whole_packet_of_silence_when_the_reservoir_reaches_back_before_a_reset) {
        const auto frames = frames_of(read_file(sound_fixture("mp3_joint.mp3")));
        const auto stream = stream_of(frames.front());
        auto decoder = decoder_for(stream);
        auto packet = std::vector<float>{};
        for (const auto& frame : std::span{frames}.first(6)) {
            ASSERT_TRUE(decoder.decode(frame, packet));
        }
        ASSERT_FALSE(silent(packet));

        decoder.reset();
        auto silences = 0;
        for (const auto& frame : std::span{frames}.subspan(6)) {
            ASSERT_TRUE(decoder.decode(frame, packet));
            ASSERT_EQ(packet.size(), *detail::packet_length(stream, frame) * 2);
            if (!silent(packet)) {
                break;
            }

            silences++;
        }

        EXPECT_GE(silences, 1);
        EXPECT_LE(silences, 3);
    }

    TEST(media_mp3, refuses_a_damaged_packet_by_name_and_decodes_the_next_one) {
        const auto frames = frames_of(read_file(sound_fixture("mp3_joint.mp3")));
        auto decoder = decoder_for(stream_of(frames.front()));
        auto packet = std::vector<float>{};
        const auto& sound = frames[3];
        const auto next = [&] -> bool { return decoder.decode(sound, packet).has_value(); };

        const auto cut = std::span{sound}.first(sound.size() - 10);
        EXPECT_TRUE(has_error(decoder.decode(cut, packet), media::error_code::truncated, "frame"));
        EXPECT_TRUE(next());

        auto bent = sound;
        bent[9] ^= std::byte{0x10};
        EXPECT_TRUE(has_error(decoder.decode(bent, packet), media::error_code::invalid_data, "checksum"));
        EXPECT_TRUE(next());

        EXPECT_TRUE(has_error(decoder.decode(std::span{sound}.subspan(1), packet),
                              media::error_code::invalid_data, "header"));
        EXPECT_TRUE(next());

        auto layer2 = sound;
        layer2[1] = std::byte{0xfc};
        EXPECT_TRUE(has_error(decoder.decode(layer2, packet), media::error_code::not_supported, "layer II"));

        auto halved = sound;
        halved[1] = std::byte{0xf2};
        EXPECT_TRUE(has_error(decoder.decode(halved, packet), media::error_code::not_supported, "22050 Hz"));
        EXPECT_TRUE(next());
    }

    TEST(media_mp3, makes_a_decoder_only_for_what_it_decodes_and_says_why) {
        auto stream = media::audio_stream{.codec = "mp2", .sound = {.rate = 44'100}};
        EXPECT_TRUE(
            has_error(media::mp3::decoder::make(stream), media::error_code::not_supported, "layer II"));

        stream.codec = "mp3";
        stream.sound.channels = media::surround_5_1;
        EXPECT_TRUE(has_error(media::mp3::decoder::make(stream), media::error_code::not_supported, "6"));

        stream.sound = {.rate = 44'000, .channels = media::mono};
        EXPECT_TRUE(
            has_error(media::mp3::decoder::make(stream), media::error_code::not_supported, "44000 Hz"));

        stream.sound.rate = 11'025;
        EXPECT_TRUE(media::mp3::decoder::make(stream));
    }
} // namespace rei::media::tests
