#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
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
        static_assert(media::readable_container<media::mp3>);

        struct read_back {
            std::vector<media::packet> packets;
            std::vector<rei::error> errors;
        };

        auto read_file(const std::filesystem::path& path) -> std::vector<std::byte> {
            auto file = std::ifstream{path, std::ios::binary};
            const auto chars = std::vector<char>{std::istreambuf_iterator<char>{file}, {}};
            return std::as_bytes(std::span{chars}) | std::ranges::to<std::vector>();
        }

        auto frames_of(std::span<const std::byte> bytes) -> std::vector<std::vector<std::byte>> {
            auto frames = std::vector<std::vector<std::byte>>{};
            while (const auto header = detail::read_mp3_header(bytes)) {
                if (header->size == 0 || header->size > bytes.size()) {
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

        auto bytes_of(std::initializer_list<std::uint8_t> values) -> std::vector<std::byte> {
            return std::as_bytes(std::span{values.begin(), values.size()}) | std::ranges::to<std::vector>();
        }

        auto id3v2(std::uint8_t length, bool footed) -> std::vector<std::byte> {
            const auto flags = static_cast<std::uint8_t>(footed ? 0x10 : 0);
            auto tag = bytes_of({'I', 'D', '3', 4, 0, flags, 0, 0, 0, length});
            tag.resize(tag.size() + length);
            if (footed) {
                tag.append_range(bytes_of({'3', 'D', 'I', 4, 0, flags, 0, 0, 0, length}));
            }

            return tag;
        }

        auto ape_tag() -> std::vector<std::byte> {
            auto tag = std::vector<std::byte>{};
            for (const auto flags : {std::uint8_t{0xa0}, std::uint8_t{0x80}}) {
                tag.append_range(
                    bytes_of({'A', 'P', 'E', 'T', 'A', 'G', 'E', 'X', 0xd0, 0x07, 0, 0, 32, 0, 0, 0}));
                tag.append_range(bytes_of({0, 0, 0, 0, 0, 0, 0, flags, 0, 0, 0, 0, 0, 0, 0, 0}));
            }

            return tag;
        }

        auto read_all(media::mp3::reader& reader) -> read_back {
            auto made = read_back{};
            while (made.errors.size() < 10) {
                auto packet = reader.read();
                if (!packet) {
                    made.errors.push_back(std::move(packet).error());
                    continue;
                }
                if (!*packet) {
                    break;
                }

                made.packets.push_back(**std::move(packet));
            }

            return made;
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

    TEST(media_mp3, trims_what_the_lame_tag_says_and_reads_through_tags_at_both_ends) {
        const auto tagged = read_file(sound_fixture("mp3_tagged.mp3"));
        auto wrapped = id3v2(100, true);
        wrapped.append_range(std::span{tagged}.first(tagged.size() - 128));
        wrapped.append_range(ape_tag());
        wrapped.append_range(std::span{tagged}.last(128));

        for (const auto& bytes : {tagged, wrapped}) {
            const auto file = media::mp3::open(media::file_source{bytes});
            ASSERT_TRUE(file) << file.error();
            const auto& stream = std::get<media::audio_stream>(file->tracks()[0].stream);
            EXPECT_EQ(stream.codec, "mp3");
            EXPECT_EQ(stream.sound.rate, 32'000);
            EXPECT_EQ(stream.priming, 576 + 529);
            EXPECT_EQ(stream.duration, 9'600);

            auto reader = file->track(0);
            ASSERT_TRUE(reader) << reader.error();
            const auto read = read_all(*reader);
            EXPECT_TRUE(read.errors.empty());
            ASSERT_EQ(read.packets.size(), 10uz);
            for (auto i = 0uz; i < read.packets.size(); i++) {
                EXPECT_EQ(read.packets[i].time, (static_cast<media::ticks>(i) * 1'152) - 1'105);
            }

            EXPECT_EQ(read.packets.back().duration, 9'600 - ((9 * 1'152) - 1'105));
        }

        const auto sound =
            media::sound::decode<media::basic_demuxer<media::mp3>, media::basic_audio_decoder<media::mp3>>(
                wrapped);
        ASSERT_TRUE(sound) << sound.error();
        const auto decoded = sound->samples().data;
        const auto reference = samples<std::int16_t>(read_file(sound_fixture("mp3_tagged.s16")));
        ASSERT_EQ(decoded.size(), reference.size());
        for (auto i = 0uz; i < decoded.size(); i++) {
            ASSERT_NEAR(std::clamp(decoded[i], -1.0F, 1.0F), static_cast<float>(reference[i]) / 32'768.0F,
                        1.0F / 32'768.0F);
        }
    }

    TEST(media_mp3, names_garbage_between_frames_and_a_cut_last_frame_once_a_pass_and_reads_on) {
        const auto frames = frames_of(read_file(sound_fixture("mp3_joint.mp3")));
        auto bytes = std::vector<std::byte>{};
        auto garbage_at = 0uz;
        for (auto i = 0uz; i < frames.size(); i++) {
            if (i == 4) {
                garbage_at = bytes.size();
                bytes.resize(bytes.size() + 100, std::byte{0x55});
            }

            bytes.append_range(frames[i]);
        }
        bytes.resize(bytes.size() - 50);

        const auto file = media::mp3::open(media::file_source{bytes});
        ASSERT_TRUE(file) << file.error();
        const auto& stream = std::get<media::audio_stream>(file->tracks()[0].stream);
        EXPECT_EQ(stream.duration, static_cast<media::ticks>(frames.size() - 1) * 1'152);

        auto reader = file->track(0);
        ASSERT_TRUE(reader) << reader.error();
        for (auto pass = 0; pass < 2; pass++) {
            const auto read = read_all(*reader);
            ASSERT_EQ(read.errors.size(), 2uz);
            EXPECT_EQ(read.errors[0].code(), media::error_code::invalid_data);
            EXPECT_TRUE(read.errors[0].detail().contains(std::format("100 bytes at offset {}", garbage_at)))
                << read.errors[0];
            EXPECT_EQ(read.errors[1].code(), media::error_code::truncated);
            EXPECT_TRUE(read.errors[1].detail().contains(std::format("ends at offset {}", bytes.size())))
                << read.errors[1];

            ASSERT_EQ(read.packets.size(), frames.size() - 1);
            for (auto i = 0uz; i < read.packets.size(); i++) {
                EXPECT_EQ(read.packets[i].time, static_cast<media::ticks>(i) * 1'152);
                EXPECT_EQ(read.packets[i].data, frames[i]);
            }

            ASSERT_TRUE(reader->seek(std::numeric_limits<media::ticks>::min()));
        }
    }

    TEST(media_mp3, seeks_to_the_packet_that_holds_the_time_asked_for) {
        const auto file = media::mp3::open(media::file_source{read_file(sound_fixture("mp3_tagged.mp3"))});
        ASSERT_TRUE(file) << file.error();
        auto reader = file->track(0);
        ASSERT_TRUE(reader) << reader.error();

        const auto first_after = [&](media::ticks time) -> std::optional<media::ticks> {
            EXPECT_TRUE(reader->seek(time));
            const auto packet = reader->read();
            EXPECT_TRUE(packet) << packet.error();
            return packet && *packet ? std::optional{(*packet)->time} : std::nullopt;
        };
        EXPECT_EQ(first_after(std::numeric_limits<media::ticks>::min()), -1'105);
        EXPECT_EQ(first_after(-1'105), -1'105);
        EXPECT_EQ(first_after(46), -1'105);
        EXPECT_EQ(first_after(47), 47);
        EXPECT_EQ(first_after(5'000), 4'655);
        EXPECT_EQ(first_after(9'599), 9'263);
        EXPECT_EQ(first_after(std::numeric_limits<media::ticks>::max()), std::nullopt);
    }

    TEST(media_mp3, recognises_a_whole_frame_header_and_lists_layer_ii_and_free_format_streams) {
        const auto joint = read_file(sound_fixture("mp3_joint.mp3"));
        EXPECT_TRUE(media::mp3::matches(std::span{joint}.first(64)));
        EXPECT_FALSE(media::mp3::matches(id3v2(20, false)));
        auto reserved = std::vector<std::byte>{joint.begin(), joint.begin() + 64};
        reserved[3] = (reserved[3] & std::byte{0xfc}) | std::byte{0x02};
        EXPECT_FALSE(media::mp3::matches(reserved));

        auto lone = std::vector<std::byte>{joint.begin(), joint.begin() + 4};
        lone.resize(2'000, std::byte{0x55});
        EXPECT_TRUE(has_error(media::mp3::open(media::file_source{lone}), media::error_code::unknown_format,
                              "in a row"));

        auto layer2 = std::vector<std::byte>{};
        for (auto i = 0; i < 6; i++) {
            layer2.append_range(bytes_of({0xff, 0xfd, 0x80, 0x04}));
            layer2.resize(layer2.size() + 413);
        }

        const auto copied = media::mp3::open(media::file_source{layer2});
        ASSERT_TRUE(copied) << copied.error();
        const auto& stream = std::get<media::audio_stream>(copied->tracks()[0].stream);
        EXPECT_EQ(stream.codec, "mp2");
        EXPECT_EQ(stream.duration, 6 * 1'152);
        auto reader = copied->track(0);
        ASSERT_TRUE(reader) << reader.error();
        EXPECT_EQ(read_all(*reader).packets.size(), 6uz);

        const auto free = media::mp3::open(media::file_source{read_file(sound_fixture("mp3_free.mp3"))});
        ASSERT_TRUE(free) << free.error();
        const auto& free_stream = std::get<media::audio_stream>(free->tracks()[0].stream);
        auto free_reader = free->track(0);
        ASSERT_TRUE(free_reader) << free_reader.error();
        const auto read = read_all(*free_reader);
        EXPECT_TRUE(read.errors.empty());
        ASSERT_EQ(read.packets.size(), 5uz);

        auto decoder = decoder_for(free_stream);
        auto samples = std::vector<float>{};
        for (const auto& packet : read.packets) {
            EXPECT_EQ(detail::packet_length(free_stream, packet.data), 1'152);
            const auto decoded = decoder.decode(packet.data, samples);
            ASSERT_TRUE(decoded) << decoded.error();
            EXPECT_EQ(samples.size(), 2 * 1'152uz);
        }
    }
} // namespace rei::media::tests
