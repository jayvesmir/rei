#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <numbers>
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
#include "rei/media/detail/targets.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/tracks.hpp"

#include "hwy/targets.h"

namespace rei::media::tests {
    namespace {
        static_assert(media::audio_codec<media::mp3>);
        static_assert(media::readable_container<media::mp3>);
        static_assert(media::writable_container<media::mp3>);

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
                .config = {},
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

        auto tones(std::uint32_t rate, std::uint32_t channels, std::size_t length) -> std::vector<float> {
            auto samples = std::vector<float>{};
            for (auto i = 0uz; i < length; i++) {
                const auto time = static_cast<double>(i) / rate;
                for (auto channel = 0U; channel < channels; channel++) {
                    const auto low = std::sin(2 * std::numbers::pi * (300.0 + (100.0 * channel)) * time);
                    const auto high = std::sin(2 * std::numbers::pi * 1'250.0 * time);
                    samples.push_back(static_cast<float>((0.4 * low) + (0.2 * high)));
                }
            }

            return samples;
        }

        auto encoded(media::mp3::encoder& encoder, std::span<const float> samples)
            -> std::vector<std::vector<std::byte>> {
            const auto channels = std::size_t{encoder.stream().sound.channels.count};
            const auto block = static_cast<std::size_t>(encoder.block()) * channels;
            auto padded = samples | std::ranges::to<std::vector>();
            padded.resize(padded.size() + (static_cast<std::size_t>(encoder.stream().priming) * channels));
            padded.resize((padded.size() + block - 1) / block * block);

            auto packets = std::vector<std::vector<std::byte>>{};
            for (auto at = 0uz; at < padded.size(); at += block) {
                auto packet = std::vector<std::byte>{};
                const auto done = encoder.encode(std::span{padded}.subspan(at, block), packet);
                EXPECT_TRUE(done) << done.error();
                packets.push_back(std::move(packet));
            }

            return packets;
        }

        auto decoded(const media::audio_stream& stream, const std::vector<std::vector<std::byte>>& packets)
            -> std::vector<float> {
            auto decoder = decoder_for(stream);
            auto samples = std::vector<float>{};
            auto one = std::vector<float>{};
            for (const auto& packet : packets) {
                const auto done = decoder.decode(packet, one);
                EXPECT_TRUE(done) << done.error();
                samples.append_range(one);
            }

            return samples;
        }

        auto timed(const std::vector<std::vector<std::byte>>& frames, media::ticks block, media::ticks start,
                   media::ticks end) -> std::vector<media::packet> {
            auto packets = std::vector<media::packet>{};
            for (auto i = 0uz; i < frames.size(); i++) {
                const auto time = start + (static_cast<media::ticks>(i) * block);
                packets.push_back({
                    .data = frames[i],
                    .time = time,
                    .duration = std::clamp<media::ticks>(end - time, 0, block),
                    .key = true,
                });
            }

            return packets;
        }

        auto write_all(const std::filesystem::path& path, const media::audio_stream& stream,
                       std::span<const media::packet> packets, bool close) -> void {
            auto sink = media::file_sink::create(path);
            ASSERT_TRUE(sink) << sink.error();
            const auto track = media::track_info{.stream = stream};
            auto writer = media::mp3::create(*std::move(sink), std::span{&track, 1});
            ASSERT_TRUE(writer) << writer.error();
            for (const auto& packet : packets) {
                const auto written = writer->write(packet, 0);
                ASSERT_TRUE(written) << written.error();
            }
            if (close) {
                const auto closed = writer->close();
                ASSERT_TRUE(closed) << closed.error();
            }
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

        class media_mp3_decoder : public testing::Test {
          protected:
            auto TearDown() -> void override { hwy::SetSupportedTargetsForTest(0); }
        };
    } // namespace

    TEST_F(media_mp3_decoder, decodes_lame_streams_of_every_mpeg_version_to_the_samples_ffmpeg_gives) {
        for (const auto unit : hwy::SupportedAndGeneratedTargets()) {
            hwy::SetSupportedTargetsForTest(unit);
            SCOPED_TRACE(hwy::TargetName(unit));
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
                    EXPECT_TRUE(std::cmp_equal(packet.size(), *detail::packet_length(stream, frame) *
                                                                  stream.sound.channels.count));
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
            ASSERT_TRUE(std::cmp_equal(packet.size(), *detail::packet_length(stream, frame) * 2));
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
        auto stream = media::audio_stream{.codec = "mp2", .config = {}, .sound = {.rate = 44'100}};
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

    TEST(media_mp3, encodes_every_mpeg_version_at_its_exact_bitrate_and_decodes_back_in_place) {
        struct setting {
            std::uint32_t rate;
            std::uint32_t channels;
            std::uint32_t bitrate;
            media::ticks block;
        };

        for (const auto [rate, channels, bitrate, block] : {
                 setting{.rate = 44'100, .channels = 2, .bitrate = 128'000, .block = 1'152},
                 setting{.rate = 22'050, .channels = 2, .bitrate = 64'000, .block = 576},
                 setting{.rate = 8'000, .channels = 1, .bitrate = 16'000, .block = 576},
             }) {
            const auto info = media::sound_info{.rate = rate, .channels = detail::named_layout(channels)};
            auto encoder = media::mp3::encoder::make(info, {.bitrate = bitrate});
            ASSERT_TRUE(encoder) << encoder.error();
            const auto stream = encoder->stream();
            EXPECT_EQ(stream.codec, "mp3");
            EXPECT_EQ(stream.sound, info);
            EXPECT_EQ(stream.priming, 1'633);
            EXPECT_EQ(encoder->block(), block);

            const auto input = tones(rate, channels, rate);
            const auto packets = encoded(*encoder, input);
            auto bytes = 0uz;
            for (const auto& packet : packets) {
                const auto header = detail::read_mp3_header(packet);
                ASSERT_TRUE(header) << rate;
                EXPECT_EQ(header->size, packet.size());
                EXPECT_EQ(header->bitrate, bitrate);
                bytes += packet.size();
            }
            EXPECT_EQ(bytes, packets.size() * static_cast<std::size_t>(block) * bitrate / 8 / rate) << rate;

            const auto output = decoded(stream, packets);
            ASSERT_EQ(output.size(), packets.size() * static_cast<std::size_t>(block) * channels);
            const auto error_at = [&](std::size_t skip) -> double {
                auto sum = 0.0;
                for (auto i = rate / 10 * channels; i < input.size(); i++) {
                    const auto difference = output[i + (skip * channels)] - input[i];
                    sum += difference * difference;
                }

                return sum;
            };
            const auto aligned = error_at(1'633);
            for (const auto skip : {1'631uz, 1'632uz, 1'634uz, 1'635uz}) {
                EXPECT_LT(aligned * 2, error_at(skip)) << rate << ", " << skip;
            }

            auto signal = 0.0;
            for (const auto value : std::span{input}.subspan(rate / 10 * channels)) {
                signal += value * value;
            }
            EXPECT_GT(10 * std::log10(signal / aligned), 30.0) << rate;
        }
    }

    TEST(media_mp3, makes_an_encoder_only_for_rates_bitrates_and_layouts_mp3_carries_and_names_them) {
        const auto make =
            [](std::uint32_t rate, media::channel_layout channels,
               std::optional<std::uint32_t> bitrate) -> std::expected<media::mp3::encoder, rei::error> {
            return media::mp3::encoder::make({.rate = rate, .channels = channels}, {.bitrate = bitrate});
        };

        EXPECT_TRUE(make(44'100, media::stereo, 320'000));
        EXPECT_TRUE(make(11'025, media::mono, 8'000));
        for (const auto rate :
             {8'000U, 11'025U, 12'000U, 16'000U, 22'050U, 24'000U, 32'000U, 44'100U, 48'000U}) {
            EXPECT_TRUE(make(rate, media::stereo, std::nullopt)) << rate;
            EXPECT_TRUE(make(rate, media::mono, std::nullopt)) << rate;
        }
        EXPECT_TRUE(
            has_error(make(96'000, media::stereo, 128'000), media::error_code::not_supported,
                      "8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100 and 48000 Hz, not 96000"));
        EXPECT_TRUE(
            has_error(make(22'050, media::stereo, 192'000), media::error_code::invalid_argument,
                      "8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160 kbit/s, not 192000"));
        EXPECT_TRUE(has_error(make(48'000, media::stereo, 128'500), media::error_code::invalid_argument,
                              "not 128500 bit/s"));
        EXPECT_TRUE(has_error(make(48'000, detail::named_layout(3), 128'000),
                              media::error_code::not_supported, "mono or stereo, not 3 channels"));
        EXPECT_TRUE(has_error(make(48'000, {.count = 2, .speakers = 0}, 128'000),
                              media::error_code::not_supported, "speakers 0x0"));
    }

    TEST(media_mp3,
         encodes_silence_full_scale_squares_clicks_and_non_finite_samples_into_packets_that_decode) {
        const auto rate = 44'100uz;
        auto square = std::vector<float>(rate * 2);
        auto clicks = std::vector<float>(rate * 2);
        auto broken = tones(44'100, 2, rate);
        for (auto i = 0uz; i < square.size(); i++) {
            square[i] = (i / 2 / 100) % 2 == 0 ? 1.0F : -1.0F;
            clicks[i] = i % 4'410 == 0 ? 1.0F : 0.0F;
        }
        for (auto i = 1'000uz; i < 1'400uz; i++) {
            broken[i] = std::numeric_limits<float>::quiet_NaN();
            broken[i + 4'000] =
                i % 2 == 0 ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity();
            broken[i + 8'000] = 1e30F;
        }

        for (const auto& [name, input] : {
                 std::pair{"silence", std::vector<float>(rate * 2)},
                 std::pair{"square", square},
                 std::pair{"clicks", clicks},
                 std::pair{"non-finite", broken},
             }) {
            auto encoder = media::mp3::encoder::make({.rate = 44'100, .channels = media::stereo}, {});
            ASSERT_TRUE(encoder) << encoder.error();
            const auto output = decoded(encoder->stream(), encoded(*encoder, input));
            EXPECT_TRUE(std::ranges::all_of(output, [](float value) -> bool { return std::isfinite(value); }))
                << name;
            if (std::string_view{name} == "silence") {
                EXPECT_TRUE(silent(output));
            }
        }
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
            EXPECT_EQ(stream.sound.rate, 32'000U);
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

        for (const auto kept : {2uz, 50uz}) {
            auto short_bytes = std::vector<std::byte>{};
            short_bytes.append_range(frames[0]);
            short_bytes.append_range(frames[1]);
            short_bytes.append_range(std::span{frames[2]}.first(kept));

            const auto short_file = media::mp3::open(media::file_source{short_bytes});
            ASSERT_TRUE(short_file) << short_file.error();
            auto short_reader = short_file->track(0);
            ASSERT_TRUE(short_reader) << short_reader.error();
            const auto short_read = read_all(*short_reader);
            ASSERT_EQ(short_read.packets.size(), 2uz);
            EXPECT_EQ(short_read.packets[0].data, frames[0]);
            EXPECT_EQ(short_read.packets[1].data, frames[1]);
            EXPECT_EQ(short_read.errors.size(), 1uz);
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

    TEST(media_mp3, writes_a_sound_that_reads_back_at_its_length_and_in_place_at_every_mpeg_version) {
        using writer =
            media::basic_audio_writer<media::basic_muxer<media::mp3>, media::basic_audio_encoder<media::mp3>>;
        using demuxer = media::basic_demuxer<media::mp3>;
        using decoder = media::basic_audio_decoder<media::mp3>;
        struct setting {
            std::uint32_t rate;
            std::uint32_t channels;
            std::size_t length;
        };

        for (const auto [rate, channels, length] : {
                 setting{.rate = 44'100, .channels = 2, .length = 20'000},
                 setting{.rate = 22'050, .channels = 2, .length = 1},
                 setting{.rate = 8'000, .channels = 1, .length = 1'153},
             }) {
            const auto info = media::sound_info{.rate = rate, .channels = detail::named_layout(channels)};
            const auto input = tones(rate, channels, length);
            const auto path = scratch() / "mp3_sound.mp3";
            auto output = writer::create(path, info);
            ASSERT_TRUE(output) << output.error();
            const auto half = length / 2 * channels;
            ASSERT_TRUE(output->write({.info = info, .data = std::span{input}.first(half)}));
            ASSERT_TRUE(output->write({.info = info, .data = std::span{input}.subspan(half)}));
            ASSERT_TRUE(output->close());

            const auto sound = media::sound::load<demuxer, decoder>(path);
            ASSERT_TRUE(sound) << sound.error();
            const auto heard = sound->samples().data;
            ASSERT_EQ(heard.size(), input.size()) << rate;
            if (length < 20'000) {
                continue;
            }

            auto signal = 0.0;
            auto noise = 0.0;
            for (auto i = 2'000uz * channels; i < input.size(); i++) {
                signal += input[i] * input[i];
                noise += (heard[i] - input[i]) * (heard[i] - input[i]);
            }
            EXPECT_GT(10 * std::log10(signal / noise), 30.0);
        }
    }

    TEST(media_mp3, names_its_lame_tag_lame_so_ffmpeg_trims_the_exact_delay_and_padding_the_tag_holds) {
        using writer =
            media::basic_audio_writer<media::basic_muxer<media::mp3>, media::basic_audio_encoder<media::mp3>>;
        const auto info = media::sound_info{.rate = 44'100, .channels = media::stereo};
        const auto length = 10'000uz;
        const auto path = scratch() / "mp3_tagged_by_rei.mp3";
        auto output = writer::create(path, info);
        ASSERT_TRUE(output) << output.error();
        ASSERT_TRUE(output->write({.info = info, .data = tones(44'100, 2, length)}));
        ASSERT_TRUE(output->close());

        const auto bytes = read_file(path);
        const auto value = [&](std::size_t offset, std::size_t width) -> std::uint32_t {
            auto read = std::uint32_t{};
            for (const auto byte : std::span{bytes}.subspan(offset, width)) {
                read = (read << 8) | std::to_integer<std::uint32_t>(byte);
            }

            return read;
        };
        const auto fields = 4uz + 32;
        const auto tag = fields + 120;
        const auto frames = (length + 1'633 + 1'151) / 1'152;
        const auto cut = (frames * 1'152) - 1'633 - length;
        EXPECT_TRUE(
            std::ranges::equal(std::span{bytes}.subspan(fields, 4), std::as_bytes(std::span{"Info", 4})));
        EXPECT_EQ(value(fields + 8, 4), frames);
        EXPECT_TRUE(
            std::ranges::equal(std::span{bytes}.subspan(tag, 4), std::as_bytes(std::span{"LAME", 4})));
        EXPECT_EQ(value(tag + 21, 3) >> 12, 1'633U - 529);
        EXPECT_EQ(value(tag + 21, 3) & 0xfff, cut + 529);

        auto checksum = std::uint32_t{};
        for (const auto byte : std::span{bytes}.first(tag + 34)) {
            checksum ^= std::to_integer<std::uint32_t>(byte);
            for (auto i = 0; i < 8; i++) {
                checksum = (checksum & 1) != 0 ? (checksum >> 1) ^ 0xa001 : checksum >> 1;
            }
        }
        EXPECT_EQ(value(tag + 34, 2), checksum);

        const auto file = media::mp3::open(media::file_source{bytes});
        ASSERT_TRUE(file) << file.error();
        const auto& stream = std::get<media::audio_stream>(file->tracks()[0].stream);
        EXPECT_EQ(stream.priming, 1'633);
        EXPECT_EQ(stream.duration, length);
    }

    TEST(media_mp3, ends_with_the_last_packet_heard_when_the_padding_is_longer_than_a_frame) {
        const auto info = media::sound_info{.rate = 44'100, .channels = media::stereo};
        auto encoder = media::mp3::encoder::make(info, {});
        ASSERT_TRUE(encoder) << encoder.error();
        const auto length = 10'000;
        const auto packets = timed(encoded(*encoder, tones(44'100, 2, length)), 1'152, -1'633, length);
        const auto path = scratch() / "mp3_padded.mp3";
        write_all(path, encoder->stream(), packets, true);

        auto bytes = read_file(path);
        const auto padding_at = 4uz + 32 + 120 + 22;
        const auto cut = 1'152 - *packets.back().duration;
        const auto padding = static_cast<std::uint32_t>(cut + 529 + 1'152);
        bytes[padding_at] = (bytes[padding_at] & std::byte{0xf0}) | static_cast<std::byte>(padding >> 8);
        bytes[padding_at + 1] = static_cast<std::byte>(padding);

        const auto file = media::mp3::open(media::file_source{bytes});
        ASSERT_TRUE(file) << file.error();
        const auto& stream = std::get<media::audio_stream>(file->tracks()[0].stream);
        EXPECT_EQ(stream.duration, length - 1'152);
        auto reader = file->track(0);
        ASSERT_TRUE(reader) << reader.error();
        const auto read = read_all(*reader);
        EXPECT_TRUE(read.errors.empty());
        ASSERT_EQ(read.packets.size(), packets.size() - 1);
        EXPECT_EQ(read.packets.back().duration, packets.back().duration);
        write_all(scratch() / "mp3_padded_copy.mp3", stream, read.packets, true);
    }

    TEST(media_mp3,
         writes_packets_as_they_come_with_a_xing_frame_for_a_varying_bitrate_and_an_unclosed_file_reads) {
        const auto info = media::sound_info{.rate = 44'100, .channels = media::stereo};
        auto low = media::mp3::encoder::make(info, {.bitrate = 96'000});
        auto high = media::mp3::encoder::make(info, {.bitrate = 192'000});
        ASSERT_TRUE(low && high);
        const auto length = 10'000;
        const auto input = tones(44'100, 2, length);
        auto frames = encoded(*low, input);
        const auto others = encoded(*high, input);
        for (auto i = 1uz; i < frames.size(); i += 2) {
            frames[i] = others[i];
        }
        const auto packets = timed(frames, 1'152, -1'633, length);

        const auto path = scratch() / "mp3_varying.mp3";
        write_all(path, low->stream(), packets, true);
        const auto bytes = read_file(path);
        EXPECT_TRUE(
            std::ranges::equal(std::span{bytes}.subspan(4 + 32, 4), std::as_bytes(std::span{"Xing", 4})));
        const auto file = media::mp3::open(media::file_source{bytes});
        ASSERT_TRUE(file) << file.error();
        const auto& stream = std::get<media::audio_stream>(file->tracks()[0].stream);
        EXPECT_EQ(stream.priming, 1'633);
        EXPECT_EQ(stream.duration, length);

        auto reader = file->track(0);
        ASSERT_TRUE(reader) << reader.error();
        const auto read = read_all(*reader);
        EXPECT_TRUE(read.errors.empty());
        ASSERT_EQ(read.packets.size(), packets.size());
        for (auto i = 0uz; i < packets.size(); i++) {
            EXPECT_EQ(read.packets[i].data, packets[i].data);
            EXPECT_EQ(read.packets[i].time, packets[i].time);
        }
        EXPECT_EQ(read.packets.back().duration, packets.back().duration);

        const auto copy = scratch() / "mp3_copy.mp3";
        write_all(copy, stream, read.packets, true);
        EXPECT_EQ(read_file(copy), bytes);

        const auto unclosed = scratch() / "mp3_unclosed.mp3";
        write_all(unclosed, low->stream(), std::span{packets}.first(3), false);
        const auto partial = media::mp3::open(media::file_source{read_file(unclosed)});
        ASSERT_TRUE(partial) << partial.error();
        const auto& partial_stream = std::get<media::audio_stream>(partial->tracks()[0].stream);
        EXPECT_EQ(partial_stream.priming, 1'633);
        EXPECT_EQ(partial_stream.duration, (3 * 1'152) - 1'633);
    }

    TEST(media_mp3,
         refuses_what_an_mp3_file_cant_hold_and_drops_packets_only_before_the_longest_delay_it_states) {
        const auto info = media::sound_info{.rate = 44'100, .channels = media::stereo};
        auto encoder = media::mp3::encoder::make(info, {});
        ASSERT_TRUE(encoder) << encoder.error();
        const auto path = scratch() / "mp3_refused.mp3";
        const auto create = [&](const std::vector<media::track_info>& tracks)
            -> std::expected<media::mp3::writer, rei::error> {
            return media::file_sink::create(path).and_then(
                [&](media::file_sink sink) -> std::expected<media::mp3::writer, rei::error> {
                    return media::mp3::create(std::move(sink), tracks);
                });
        };
        auto aac = encoder->stream();
        aac.codec = "aac";
        auto fast = encoder->stream();
        fast.sound.rate = 96'000;
        auto wide = encoder->stream();
        wide.sound.channels = detail::named_layout(3);
        EXPECT_TRUE(has_error(create({{.stream = encoder->stream()}, {.stream = encoder->stream()}}),
                              media::error_code::not_supported, "one sound track"));
        EXPECT_TRUE(
            has_error(create({{.stream = aac}}), media::error_code::not_supported, "holds MP3, not aac"));
        EXPECT_TRUE(has_error(create({{.stream = fast}}), media::error_code::not_supported,
                              "no sample rate of 96000"));
        EXPECT_TRUE(
            has_error(create({{.stream = wide}}), media::error_code::not_supported, "not 3 channels"));

        const auto length = 5'000;
        const auto start = -1'633 - (4 * 1'152);
        const auto packets =
            timed(encoded(*encoder, tones(44'100, 2, length - start - 1'633)), 1'152, start, length);
        auto other = media::mp3::encoder::make({.rate = 22'050, .channels = media::stereo}, {});
        ASSERT_TRUE(other) << other.error();
        const auto slow = encoded(*other, tones(22'050, 2, 100));
        auto free = media::mp3::open(media::file_source{read_file(sound_fixture("mp3_free.mp3"))});
        ASSERT_TRUE(free) << free.error();
        auto free_reader = free->track(0);
        ASSERT_TRUE(free_reader) << free_reader.error();
        const auto free_frame = read_all(*free_reader).packets.front();

        auto writer = create({{.stream = encoder->stream()}});
        ASSERT_TRUE(writer) << writer.error();
        EXPECT_TRUE(
            has_error(writer->write(packets[0], 1), media::error_code::invalid_argument, "for track 1"));
        EXPECT_TRUE(has_error(writer->write({.data = bytes_of({1, 2, 3, 4, 5})}, 0),
                              media::error_code::invalid_argument, "isn't an MPEG audio layer III frame"));
        EXPECT_TRUE(has_error(
            writer->write({.data = std::span{packets[0].data}.first(100) | std::ranges::to<std::vector>()},
                          0),
            media::error_code::invalid_argument, "isn't one whole MP3 frame of"));
        EXPECT_TRUE(has_error(writer->write({.data = slow[0]}, 0), media::error_code::invalid_argument,
                              "2 channels at 22050 Hz, the stream 2 at 44100 Hz"));
        EXPECT_TRUE(has_error(writer->write(free_frame, 0), media::error_code::not_supported, "free format"));
        for (const auto& packet : std::span{packets}.first(3)) {
            ASSERT_TRUE(writer->write(packet, 0));
        }

        auto late = packets[3];
        late.time++;
        EXPECT_TRUE(
            has_error(writer->write(late, 0), media::error_code::invalid_argument, "no gaps or overlaps"));
        auto longer = packets[3];
        longer.duration = 2'000;
        EXPECT_TRUE(
            has_error(writer->write(longer, 0), media::error_code::invalid_argument, "duration is 2000"));
        for (const auto& packet : std::span{packets}.subspan(3)) {
            ASSERT_TRUE(writer->write(packet, 0));
        }

        auto after = packets.back();
        after.time += 1'152;
        EXPECT_TRUE(has_error(writer->write(after, 0), media::error_code::invalid_argument, "cut short"));
        ASSERT_TRUE(writer->close());
        EXPECT_TRUE(has_error(writer->write(after, 0), media::error_code::invalid_argument, "closed"));
        EXPECT_TRUE(has_error(writer->close(), media::error_code::invalid_argument, "closed"));

        const auto file = media::mp3::open(media::file_source{read_file(path)});
        ASSERT_TRUE(file) << file.error();
        const auto& stream = std::get<media::audio_stream>(file->tracks()[0].stream);
        EXPECT_EQ(stream.priming, -start - (2 * 1'152));
        EXPECT_EQ(stream.duration, length);
        auto reader = file->track(0);
        ASSERT_TRUE(reader) << reader.error();
        EXPECT_EQ(read_all(*reader).packets.size(), packets.size() - 2);
    }
} // namespace rei::media::tests
