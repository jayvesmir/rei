#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/audio/core.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/audio/flac.hpp"
#include "rei/media/audio/flac_detail.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    namespace {
        static_assert(media::audio_codec<media::flac>);
        static_assert(media::readable_container<media::flac>);
        static_assert(media::encoding_audio_codec<media::flac>);

        struct read_back {
            std::vector<media::packet> packets;
            std::vector<rei::error> errors;
        };

        auto hex(std::string_view text) -> std::vector<std::byte> {
            auto bytes = std::vector<std::byte>{};
            auto digits = text | std::views::filter([](char letter) -> bool { return letter != ' '; }) |
                          std::ranges::to<std::string>();
            for (auto i = 0uz; i + 1 < digits.size(); i += 2) {
                bytes.push_back(static_cast<std::byte>(std::stoi(digits.substr(i, 2), nullptr, 16)));
            }

            return bytes;
        }

        auto append_big(std::vector<std::byte>& into, std::uint64_t value, std::size_t width) -> void {
            for (auto i = width; i > 0; i--) {
                into.push_back(static_cast<std::byte>((value >> (8 * (i - 1))) & 0xff));
            }
        }

        auto frame_of(std::uint64_t number, std::uint32_t block, std::span<const std::int16_t> values,
                      bool variable, bool verbatim = false) -> std::vector<std::byte> {
            auto frame = std::vector<std::byte>{
                std::byte{0xff},
                static_cast<std::byte>(0xf8 | (variable ? 1 : 0)),
                std::byte{0x79},
                static_cast<std::byte>(((values.size() - 1) << 4) | 0x08),
            };
            detail::write_flac_number(number, frame);
            append_big(frame, block - 1, 2);
            frame.push_back(static_cast<std::byte>(detail::flac_crc8(frame)));
            for (const auto value : values) {
                frame.push_back(verbatim ? std::byte{0x02} : std::byte{});
                for (auto i = 0U; i < (verbatim ? block : 1); i++) {
                    append_big(frame, static_cast<std::uint16_t>(value + i), 2);
                }
            }

            append_big(frame, detail::flac_crc16(frame), 2);
            return frame;
        }

        auto flac_file(const detail::flac_info& info, std::span<const std::vector<std::byte>> frames,
                       std::span<const std::byte> between = {}) -> std::vector<std::byte> {
            auto file = hex("664c6143 80000022");
            file.append_range(detail::write_flac_info(info));
            for (auto i = 0uz; i < frames.size(); i++) {
                file.append_range(frames[i]);
                if (i == 0) {
                    file.append_range(between);
                }
            }

            return file;
        }

        auto framed_stream() -> media::audio_stream {
            const auto info = detail::flac_info{
                .smallest_block = 16,
                .largest_block = 4'096,
                .rate = 44'100,
                .channels = 1,
                .depth = 16,
            };

            return {
                .codec = "flac",
                .config = detail::write_flac_info(info),
                .sound = {.rate = 44'100, .channels = media::mono},
            };
        }

        auto opened(std::vector<std::byte> bytes) -> media::flac::file {
            auto file = media::flac::open(media::file_source{std::move(bytes)});
            EXPECT_TRUE(file) << file.error();
            return *std::move(file);
        }

        auto stream_of(const media::flac::file& file) -> const media::audio_stream& {
            return std::get<media::audio_stream>(file.tracks()[0].stream);
        }

        auto read_all(media::flac::reader& reader) -> read_back {
            auto back = read_back{};
            for (auto i = 0; i < 100'000; i++) {
                auto packet = reader.read();
                if (!packet) {
                    back.errors.push_back(packet.error());
                } else if (!*packet) {
                    break;
                } else {
                    back.packets.push_back(**std::move(packet));
                }
            }

            return back;
        }

        auto encoded(media::flac::encoder& encoder, std::span<const float> sound)
            -> std::vector<std::vector<std::byte>> {
            const auto channels = encoder.stream().sound.channels.count;
            const auto block = static_cast<std::size_t>(encoder.block()) * channels;
            auto packets = std::vector<std::vector<std::byte>>{};
            for (auto start = 0uz; start < sound.size(); start += block) {
                auto& packet = packets.emplace_back();
                const auto result =
                    encoder.encode(sound.subspan(start, std::min(block, sound.size() - start)), packet);
                EXPECT_TRUE(result) << result.error();
            }

            encoder.finish();
            return packets;
        }

        auto timed(std::span<const std::vector<std::byte>> frames, media::ticks block, media::ticks length)
            -> std::vector<media::packet> {
            auto packets = std::vector<media::packet>{};
            for (auto i = 0uz; i < frames.size(); i++) {
                const auto time = static_cast<media::ticks>(i) * block;
                packets.push_back({
                    .data = frames[i],
                    .time = time,
                    .duration = std::min(block, length - time),
                    .key = true,
                });
            }

            return packets;
        }

        auto decoded(const media::flac::file& file) -> std::vector<float> {
            auto decoder = media::flac::decoder::make(stream_of(file));
            EXPECT_TRUE(decoder) << decoder.error();

            auto reader = file.track(0);
            auto samples = std::vector<float>{};
            auto block = std::vector<float>{};
            for (const auto& packet : read_all(*reader).packets) {
                const auto result = decoder->decode(packet.data, block);
                EXPECT_TRUE(result) << result.error();
                samples.append_range(block);
            }

            return samples;
        }
    } // namespace

    TEST(media_flac, decodes_the_examples_of_rfc_9639_to_the_samples_it_lists) {
        const auto verbatim_with_wasted_bits = opened(hex("664c614380000022100010000000 0f00000f0ac442f00000"
                                                          "00013e84b41807dc69030758 6a3dad1a2e0ffff86918 0000"
                                                          "bf0358fd03128baa9a"));
        EXPECT_EQ(decoded(verbatim_with_wasted_bits), (std::vector{25'588.0F / 32'768, 10'416.0F / 32'768}));

        const auto linear_predictor =
            opened(hex("664c614380000022100010000000 1f00001f07d000700000 0018f8f9e396"
                       "f5cbcfc6dc80 7f9977906b32 fff86802 0017e944004f6f313d1047d2"
                       "27cb6d0908314 52bdc28222280 57a3"));
        const auto bytes = std::to_array<std::int8_t>({
            0,  79,  111, 78,  8,   -61, -90, -68, -13, 42, 67, 53,
            13, -27, -46, -38, -12, 14,  24,  19,  6,   -4, -5, 0,
        });
        EXPECT_EQ(decoded(linear_predictor), bytes | std::views::transform([](std::int8_t value) -> float {
                                                 return value / 128.0F;
                                             }) | std::ranges::to<std::vector>());
    }

    TEST(media_flac, decodes_every_depth_layout_and_encoder_of_the_fixtures_to_the_md5_they_carry) {
        for (const auto* const name : {
                 "flac_mono8.flac",
                 "flac_stereo16.flac",
                 "flac_surround24.flac",
                 "flac_stereo32.flac",
                 "flac_ffmpeg24.flac",
             }) {
            auto source = media::file_source::open(sound_fixture(name));
            ASSERT_TRUE(source) << source.error();
            const auto file = media::flac::open(*std::move(source));
            ASSERT_TRUE(file) << file.error();

            const auto& stream = stream_of(*file);
            const auto info = detail::read_flac_info(stream.config);
            auto decoder = media::flac::decoder::make(stream);
            ASSERT_TRUE(decoder) << decoder.error();
            EXPECT_EQ(stream.sound.channels, detail::named_layout(info->channels)) << name;
            EXPECT_EQ(stream.time_base.denominator, info->rate) << name;
            EXPECT_EQ(stream.depth, info->depth) << name;

            auto reader = file->track(0);
            auto hash = detail::md5{};
            auto integers = std::vector<std::int64_t>{};
            auto floats = std::vector<float>{};
            auto scratch = std::vector<std::byte>{};
            auto next = media::ticks{};
            for (const auto& packet : read_all(*reader).packets) {
                const auto frame = detail::decode_flac_frame(packet.data, *info, integers);
                ASSERT_TRUE(frame) << frame.error();
                ASSERT_TRUE(decoder->decode(packet.data, floats));
                EXPECT_EQ(packet.time, next) << name;
                EXPECT_TRUE(std::cmp_equal(floats.size(),
                                           *detail::packet_length(stream, packet.data) * info->channels))
                    << name;

                const auto scale = 1.0 / static_cast<double>(std::uint64_t{1} << (frame->depth - 1));
                for (auto i = 0uz; i < floats.size(); i++) {
                    const auto exact = static_cast<double>(
                        integers[((i % frame->channels) * frame->block) + (i / frame->channels)]);
                    EXPECT_EQ(floats[i], static_cast<float>(exact * scale)) << name;
                }

                detail::hash_flac_samples(hash, integers, frame->block, frame->channels, frame->depth,
                                          scratch);
                next += frame->block;
            }

            EXPECT_EQ(next, stream.duration) << name;
            EXPECT_EQ(hash.finish(), info->md5) << name;
        }
    }

    TEST(media_flac, makes_a_damaged_frame_an_error_for_that_packet_alone_and_refuses_what_it_cant_decode) {
        const auto info = detail::flac_info{
            .smallest_block = 16,
            .largest_block = 16,
            .rate = 44'100,
            .channels = 2,
            .depth = 16,
        };
        const auto stream = media::audio_stream{
            .codec = "flac",
            .config = detail::write_flac_info(info),
            .sound = {.rate = 44'100, .channels = media::stereo},
        };
        auto decoder = media::flac::decoder::make(stream);
        ASSERT_TRUE(decoder) << decoder.error();

        const auto values = std::to_array<std::int16_t>({-300, 7});
        auto damaged = frame_of(0, 16, values, false);
        damaged[9] ^= std::byte{0x40};
        auto samples = std::vector<float>{1.0F};
        EXPECT_TRUE(has_error(decoder->decode(damaged, samples), media::error_code::invalid_data, "CRC-16"));
        EXPECT_TRUE(samples.empty());
        EXPECT_TRUE(decoder->decode(frame_of(1, 16, values, false), samples));
        EXPECT_EQ(samples.size(), 32uz);
        EXPECT_EQ(samples[0], -300.0F / 32'768);
        EXPECT_EQ(samples[31], 7.0F / 32'768);

        const auto mono = std::to_array<std::int16_t>({5});
        EXPECT_TRUE(has_error(decoder->decode(frame_of(2, 16, mono, false), samples),
                              media::error_code::not_supported, "1 channels at 44100 Hz in a stream of 2"));

        auto opus = stream;
        opus.codec = "opus";
        EXPECT_TRUE(has_error(media::flac::decoder::make(opus), media::error_code::invalid_argument, "opus"));
        auto short_config = stream;
        short_config.config.resize(20);
        EXPECT_TRUE(
            has_error(media::flac::decoder::make(short_config), media::error_code::invalid_data, "34 bytes"));
        auto surround = stream;
        surround.sound.channels = media::surround_5_1;
        EXPECT_TRUE(has_error(media::flac::decoder::make(surround), media::error_code::invalid_argument,
                              "2 channels at 44100 Hz, the stream 6"));
    }

    TEST(media_flac, reads_frames_from_behind_tags_with_their_times_and_skips_garbage_with_one_error) {
        const auto info = detail::flac_info{
            .smallest_block = 16,
            .largest_block = 1'000,
            .rate = 44'100,
            .channels = 1,
            .depth = 16,
            .samples = 350,
        };
        const auto values = std::to_array<std::int16_t>({1'000});
        const auto frames = std::to_array({
            frame_of(5'000, 100, values, true),
            frame_of(5'100, 200, values, true),
            frame_of(5'300, 50, values, true),
        });
        auto bytes = hex("49443304 00000000 0006 000000000000");
        bytes.append_range(
            flac_file(info, frames, hex("fff8 0102 0304 fff9 aabbccddeeff 0011 2233 4455 6677 8899")));
        bytes.append_range(hex("544147 0000000000000000"));

        const auto path = scratch() / "flac_tagged.flac";
        auto output = std::ofstream{path, std::ios::binary | std::ios::trunc};
        output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        output.close();

        const auto demuxer = media::basic_demuxer<media::flac>::open(path);
        ASSERT_TRUE(demuxer) << demuxer.error();
        EXPECT_EQ(demuxer->format(), "flac");
        auto track = demuxer->audio();
        ASSERT_TRUE(track) << track.error();
        EXPECT_EQ(track->stream().duration, 350);

        auto times = std::vector<std::pair<media::ticks, std::optional<media::ticks>>>{};
        auto errors = std::vector<rei::error>{};
        for (auto i = 0; i < 10; i++) {
            auto packet = track->read();
            if (!packet) {
                errors.push_back(packet.error());
            } else if (!*packet) {
                break;
            } else {
                times.emplace_back((*packet)->time, (*packet)->duration);
            }
        }

        EXPECT_EQ(times, (std::vector<std::pair<media::ticks, std::optional<media::ticks>>>{
                             {0, 100}, {100, 200}, {300, 50}}));
        ASSERT_EQ(errors.size(), 1uz);
        EXPECT_EQ(errors[0].code(), media::error_code::invalid_data);
        EXPECT_TRUE(errors[0].detail().contains("24 bytes at offset")) << errors[0].detail();
    }

    TEST(media_flac, seeks_to_the_frame_that_holds_any_sample_with_or_without_a_seek_table) {
        for (const auto variable : {true, false}) {
            const auto info = detail::flac_info{
                .smallest_block = static_cast<std::uint16_t>(variable ? 1'000 : 2'048),
                .largest_block = static_cast<std::uint16_t>(variable ? 4'000 : 2'048),
                .rate = 44'100,
                .channels = 1,
                .depth = 16,
            };
            auto frames = std::vector<std::vector<std::byte>>{};
            auto starts = std::vector<media::ticks>{};
            auto offsets = std::vector<std::uint64_t>{};
            auto total = media::ticks{};
            auto offset = std::uint64_t{};
            for (auto i = 0U; i < 120; i++) {
                const auto value = std::array{static_cast<std::int16_t>(i * 100)};
                const auto length = variable ? 1'000 + ((i * 7'919) % 3'000) : 2'048;
                frames.push_back(frame_of(variable ? static_cast<std::uint64_t>(total) : i, length, value,
                                          variable, true));
                starts.push_back(total);
                offsets.push_back(offset);
                total += length;
                offset += frames.back().size();
            }

            auto bytes = flac_file(info, frames);
            if (!variable) {
                auto table = hex("83 0000 24");
                for (const auto point : {30uz, 90uz}) {
                    append_big(table, static_cast<std::uint64_t>(starts[point]), 8);
                    append_big(table, offsets[point], 8);
                    append_big(table, 2'048, 2);
                }

                bytes[4] = std::byte{};
                bytes.insert(bytes.begin() + 42, table.begin(), table.end());
            }

            const auto file = opened(std::move(bytes));
            auto reader = file.track(0);
            for (auto target = media::ticks{-3}; target < total + 5'000; target += 523) {
                ASSERT_TRUE(reader->seek(target));
                const auto packet = reader->read();
                ASSERT_TRUE(packet && *packet);

                const auto held =
                    std::ranges::upper_bound(starts, std::clamp<media::ticks>(target, 0, total - 1)) - 1;
                EXPECT_EQ((*packet)->time, *held) << target;
                EXPECT_EQ((*packet)->data, frames[static_cast<std::size_t>(held - starts.begin())]) << target;
            }
        }
    }

    TEST(media_flac, encodes_at_every_level_what_decodes_exactly_and_finishes_the_streaminfo) {
        auto smallest = std::optional<std::size_t>{};
        auto largest = std::optional<std::size_t>{};
        for (const auto& [channels, depth, level] :
             std::to_array<std::tuple<std::uint32_t, std::uint8_t, std::uint8_t>>({
                 {2, 16, 0},
                 {2, 16, 1},
                 {2, 16, 2},
                 {2, 16, 3},
                 {2, 16, 4},
                 {2, 16, 5},
                 {2, 16, 6},
                 {2, 16, 7},
                 {2, 16, 8},
                 {6, 24, 5},
                 {1, 8, 2},
                 {2, 20, 8},
                 {3, 12, 4},
             })) {
            const auto length = (3 * 4'096) + 100;
            const auto scale = static_cast<float>(1 << (depth - 1));
            auto noise = std::uint32_t{12'345};
            auto sound = std::vector<float>(length * channels);
            for (auto i = 0uz; i < length; i++) {
                for (auto channel = 0uz; channel < channels; channel++) {
                    noise = (noise * 1'103'515'245) + 12'345;
                    const auto tone = std::sin(static_cast<float>(i) * (0.01F + (0.003F * channel))) * 0.7F;
                    const auto hiss = static_cast<float>(noise >> 20) / 4'096.0F * 0.01F;
                    sound[(i * channels) + channel] = std::round((tone + hiss) * scale) / scale;
                }
            }

            const auto info = media::sound_info{.rate = 44'100, .channels = detail::named_layout(channels)};
            auto encoder = media::flac::encoder::make(info, media::flac{.level = level, .depth = depth});
            ASSERT_TRUE(encoder) << encoder.error();
            const auto before = encoder->stream();
            const auto packets = encoded(*encoder, sound);

            auto decoder = media::flac::decoder::make(before);
            ASSERT_TRUE(decoder) << decoder.error();
            auto heard = std::vector<float>{};
            auto block = std::vector<float>{};
            for (const auto& packet : packets) {
                ASSERT_TRUE(decoder->decode(packet, block));
                heard.append_range(block);
            }
            EXPECT_EQ(heard, sound) << channels << " channels at level " << int{level};

            const auto after = detail::read_flac_info(encoder->stream().config);
            ASSERT_TRUE(after) << after.error();
            const auto sizes = packets | std::views::transform(&std::vector<std::byte>::size);
            EXPECT_TRUE(std::cmp_equal(after->samples, length));
            EXPECT_EQ(encoder->stream().duration, length);
            EXPECT_EQ(after->smallest_frame, std::ranges::min(sizes));
            EXPECT_EQ(after->largest_frame, std::ranges::max(sizes));
            EXPECT_EQ(after->smallest_block, encoder->block());

            auto hash = detail::md5{};
            auto integers = sound | std::views::transform([&](float value) -> std::int64_t {
                                return static_cast<std::int64_t>(value * scale);
                            }) |
                            std::ranges::to<std::vector>();
            auto planar = std::vector<std::int64_t>(integers.size());
            for (auto i = 0uz; i < integers.size(); i++) {
                planar[((i % channels) * length) + (i / channels)] = integers[i];
            }
            auto scratch = std::vector<std::byte>{};
            detail::hash_flac_samples(hash, planar, length, channels, depth, scratch);
            EXPECT_EQ(after->md5, hash.finish());

            if (channels == 2 && depth == 16) {
                const auto total = std::accumulate(sizes.begin(), sizes.end(), 0uz);
                smallest = std::min(smallest.value_or(total), total);
                largest = std::max(largest.value_or(total), total);
                if (level == 8) {
                    EXPECT_EQ(total, smallest);
                }
            }
        }

        EXPECT_LT(*smallest, *largest);
    }

    TEST(media_flac, rounds_samples_to_its_depth_and_clamps_them_taking_nan_for_silence) {
        const auto infinity = std::numeric_limits<float>::infinity();
        const auto sound = std::to_array<float>({
            0.25F,
            1.4F / 32'768,
            1.6F / 32'768,
            -1.4F / 32'768,
            1.5F,
            -3.0F,
            std::numeric_limits<float>::quiet_NaN(),
            infinity,
            -infinity,
            -1.0F,
            0.99999F,
        });
        const auto expected = std::to_array<float>({
            8'192,
            1,
            2,
            -1,
            32'767,
            -32'768,
            0,
            32'767,
            -32'768,
            -32'768,
            32'767,
        });

        auto encoder =
            media::flac::encoder::make({.rate = 8'000, .channels = media::mono}, media::flac{.depth = 16});
        ASSERT_TRUE(encoder) << encoder.error();
        const auto packets = encoded(*encoder, sound);
        auto decoder = media::flac::decoder::make(encoder->stream());
        ASSERT_TRUE(decoder) << decoder.error();
        auto heard = std::vector<float>{};
        ASSERT_EQ(packets.size(), 1uz);
        ASSERT_TRUE(decoder->decode(packets[0], heard));
        EXPECT_EQ(heard, expected | std::views::transform([](float value) -> float {
                             return value / 32'768;
                         }) | std::ranges::to<std::vector>());
    }

    TEST(media_flac, refuses_settings_layouts_and_blocks_flac_cant_hold_by_name) {
        const auto make = [](std::uint32_t rate, media::channel_layout channels,
                             media::flac settings) -> std::expected<media::flac::encoder, rei::error> {
            return media::flac::encoder::make({.rate = rate, .channels = channels}, settings);
        };
        EXPECT_TRUE(has_error(make(48'000, media::stereo, {.level = 9}), media::error_code::invalid_argument,
                              "levels 0 to 8, and 9"));
        EXPECT_TRUE(has_error(make(48'000, media::stereo, {.depth = 32}), media::error_code::invalid_argument,
                              "8, 12, 16, 20 or 24 bits, and 32"));
        EXPECT_TRUE(has_error(make(0, media::stereo, {}), media::error_code::not_supported, "at 0 Hz"));
        EXPECT_TRUE(
            has_error(make(1 << 20, media::stereo, {}), media::error_code::not_supported, "1048575 Hz"));
        EXPECT_TRUE(has_error(make(48'000, {.count = 9, .speakers = 0}, {}), media::error_code::not_supported,
                              "1 to 8 channels, and this sound has 9"));
        EXPECT_TRUE(has_error(make(48'000, {.count = 2, .speakers = 0x600}, {}),
                              media::error_code::not_supported, "speakers 0x3, not as 0x600"));

        auto encoder = make(48'000, media::stereo, {.level = 0});
        ASSERT_TRUE(encoder) << encoder.error();
        EXPECT_EQ(encoder->block(), 1'152);
        auto packet = std::vector<std::byte>{};
        const auto sound = std::vector<float>(2 * 1'153, 0.1F);
        for (const auto count : {0uz, 3uz, 2uz * 1'153}) {
            EXPECT_TRUE(has_error(encoder->encode(std::span{sound}.first(count), packet),
                                  media::error_code::invalid_argument, "1 to 1152 samples of 2 channels"));
        }
        EXPECT_TRUE(encoder->encode(std::span{sound}.first(2 * 1'000), packet));
        EXPECT_TRUE(has_error(encoder->encode(std::span{sound}.first(2 * 1'152), packet),
                              media::error_code::invalid_argument, "after a shorter one"));
        encoder->finish();
        EXPECT_TRUE(has_error(encoder->encode(std::span{sound}.first(2), packet),
                              media::error_code::invalid_argument, "finished"));
    }

    TEST(media_flac, writes_through_the_sound_writer_what_the_sound_reader_gives_back_sample_for_sample) {
        using writer = media::basic_audio_writer<media::basic_muxer<media::flac>,
                                                 media::basic_audio_encoder<media::flac>>;
        using reader =
            media::basic_audio<media::basic_demuxer<media::flac>, media::basic_audio_decoder<media::flac>>;

        const auto info = media::sound_info{.rate = 22'050, .channels = media::stereo};
        const auto length = 10'000uz;
        auto sound = std::vector<float>(length * 2);
        for (auto i = 0uz; i < sound.size(); i++) {
            sound[i] = std::round(std::sin(static_cast<float>(i) * 0.003F) * 20'000.0F) / 32'768.0F;
        }

        const auto path = scratch() / "flac_written.flac";
        auto output = writer::create(path, info, {.level = 8, .depth = 16});
        ASSERT_TRUE(output) << output.error();
        ASSERT_TRUE(output->write({.info = info, .data = sound}));
        ASSERT_TRUE(output->close());

        auto source = media::file_source::open(path);
        ASSERT_TRUE(source) << source.error();
        const auto file = media::flac::open(*std::move(source));
        ASSERT_TRUE(file) << file.error();
        const auto written = detail::read_flac_info(stream_of(*file).config);
        EXPECT_EQ(stream_of(*file).duration, length);
        EXPECT_EQ(written->samples, length);
        EXPECT_NE(written->md5, decltype(written->md5){});
        EXPECT_GT(written->smallest_frame, 0U);

        auto heard = reader::open(path);
        ASSERT_TRUE(heard) << heard.error();
        auto back = std::vector<float>(sound.size() + 2);
        const auto count = heard->read(back);
        ASSERT_TRUE(count) << count.error();
        back.resize(*count);
        EXPECT_EQ(back, sound);
    }

    TEST(media_flac,
         copies_frames_as_they_are_renumbers_a_copy_from_the_middle_and_leaves_an_unclosed_file_playable) {
        const auto length = (20 * 1'152) + 300;
        auto sound = std::vector<float>(length);
        for (auto i = 0uz; i < sound.size(); i++) {
            sound[i] = std::round(std::sin(static_cast<float>(i) * 0.01F) * 9'000.0F) / 32'768.0F;
        }
        auto encoder = media::flac::encoder::make({.rate = 8'000, .channels = media::mono},
                                                  media::flac{.level = 0, .depth = 16});
        ASSERT_TRUE(encoder) << encoder.error();
        const auto packets = timed(encoded(*encoder, sound), encoder->block(), length);
        const auto& stream = encoder->stream();

        const auto copied = [&](std::string_view name, std::span<const media::packet> taken,
                                bool closed) -> std::filesystem::path {
            const auto path = scratch() / name;
            auto muxer = media::basic_muxer<media::flac>::create(path, stream);
            EXPECT_TRUE(muxer) << muxer.error();
            for (const auto& packet : taken) {
                EXPECT_TRUE(muxer->write(packet));
            }
            if (closed) {
                EXPECT_TRUE(muxer->finish(0, stream));
                EXPECT_TRUE(muxer->close());
            }

            return path;
        };
        const auto reread =
            [](const std::filesystem::path& path) -> std::pair<read_back, media::audio_stream> {
            auto source = media::file_source::open(path);
            EXPECT_TRUE(source) << source.error();
            const auto file = media::flac::open(*std::move(source));
            EXPECT_TRUE(file) << file.error();
            auto reader = file->track(0);
            return {read_all(*reader), stream_of(*file)};
        };

        const auto [whole, whole_stream] = reread(copied("flac_whole.flac", packets, true));
        ASSERT_EQ(whole.packets.size(), packets.size());
        for (auto i = 0uz; i < packets.size(); i++) {
            EXPECT_EQ(whole.packets[i].data, packets[i].data);
            EXPECT_EQ(whole.packets[i].time, packets[i].time);
        }
        EXPECT_EQ(whole_stream.config, stream.config);

        const auto [middle, middle_stream] =
            reread(copied("flac_middle.flac", std::span{packets}.subspan(5), true));
        ASSERT_EQ(middle.packets.size(), packets.size() - 5);
        const auto middle_info = detail::read_flac_info(middle_stream.config);
        EXPECT_TRUE(std::cmp_equal(middle_info->samples, length - (5 * 1'152)));
        EXPECT_EQ(middle_info->md5, decltype(middle_info->md5){});
        auto decoder = media::flac::decoder::make(stream);
        auto copy = std::vector<float>{};
        auto original = std::vector<float>{};
        for (auto i = 0uz; i < middle.packets.size(); i++) {
            const auto header = detail::read_flac_header(middle.packets[i].data);
            ASSERT_TRUE(header);
            EXPECT_EQ(header->number, i);
            EXPECT_EQ(middle.packets[i].time, static_cast<media::ticks>(i) * 1'152);
            ASSERT_TRUE(decoder->decode(middle.packets[i].data, copy));
            ASSERT_TRUE(decoder->decode(packets[i + 5].data, original));
            EXPECT_EQ(copy, original);
        }

        const auto [open, open_stream] = reread(copied("flac_open.flac", std::span{packets}.first(3), false));
        EXPECT_EQ(open.packets.size(), 3uz);
        EXPECT_TRUE(open.errors.empty());
        EXPECT_EQ(open_stream.duration, std::nullopt);

        const auto values = std::array<std::int16_t, 1>{7};
        const auto even = std::array{
            media::packet{.data = frame_of(0, 100, values, true), .time = 0, .key = true},
            media::packet{.data = frame_of(100, 100, values, true), .time = 100, .key = true},
        };
        const auto even_path = scratch() / "flac_even.flac";
        auto muxer = media::basic_muxer<media::flac>::create(even_path, framed_stream());
        ASSERT_TRUE(muxer) << muxer.error();
        for (const auto& packet : even) {
            EXPECT_TRUE(muxer->write(packet));
        }
        EXPECT_TRUE(muxer->close());
        const auto [variable, variable_stream] = reread(even_path);
        const auto variable_info = detail::read_flac_info(variable_stream.config);
        EXPECT_LT(variable_info->smallest_block, variable_info->largest_block);
        ASSERT_EQ(variable.packets.size(), 2uz);
        EXPECT_EQ(variable.packets[1].time, 100);
    }

    TEST(media_flac, refuses_tracks_and_packets_a_flac_file_cant_hold_by_name) {
        const auto sink = [] -> media::file_sink {
            auto made = media::file_sink::create(scratch() / "flac_refused.flac");
            EXPECT_TRUE(made) << made.error();
            return *std::move(made);
        };
        auto encoder = media::flac::encoder::make({.rate = 8'000, .channels = media::stereo},
                                                  media::flac{.level = 0, .depth = 16});
        ASSERT_TRUE(encoder) << encoder.error();
        const auto sound = std::vector<float>(2 * 3'000, 0.25F);
        const auto packets = timed(encoded(*encoder, sound), encoder->block(), 3'000);

        auto opus = encoder->stream();
        opus.codec = "opus";
        const auto two = std::array{
            media::track_info{.stream = encoder->stream()},
            media::track_info{.stream = encoder->stream()},
        };
        EXPECT_TRUE(
            has_error(media::flac::create(sink(), two), media::error_code::not_supported, "one sound track"));
        EXPECT_TRUE(has_error(media::flac::create(sink(), std::array{media::track_info{.stream = opus}}),
                              media::error_code::not_supported, "not opus"));

        auto mono = encoder->stream();
        mono.config =
            media::flac::encoder::make({.rate = 8'000, .channels = media::mono}, {})->stream().config;
        mono.sound.channels = media::mono;
        auto writer = media::flac::create(sink(), std::array{media::track_info{.stream = encoder->stream()}});
        ASSERT_TRUE(writer) << writer.error();
        EXPECT_TRUE(has_error(writer->write(packets[0], 1), media::error_code::invalid_argument, "track 1"));
        auto damaged = packets[0];
        damaged.data[damaged.data.size() - 3] ^= std::byte{1};
        EXPECT_TRUE(
            has_error(writer->write(damaged, 0), media::error_code::invalid_argument, "whole FLAC frame"));
        auto hollow = packets[0];
        hollow.data.resize(detail::read_flac_header(hollow.data)->length);
        append_big(hollow.data, detail::flac_crc16(hollow.data), 2);
        EXPECT_TRUE(
            has_error(writer->write(hollow, 0), media::error_code::invalid_argument, "whole FLAC frame"));
        auto swollen = packets[0];
        swollen.data.resize(detail::read_flac_header(swollen.data)->length + 20'000);
        append_big(swollen.data, detail::flac_crc16(swollen.data), 2);
        EXPECT_TRUE(has_error(writer->write(swollen, 0), media::error_code::invalid_argument,
                              "longer than any frame of 1152 samples"));
        auto distant = packets[0];
        distant.time = std::numeric_limits<media::ticks>::max();
        EXPECT_TRUE(has_error(writer->write(distant, 0), media::error_code::invalid_argument, "292 years"));
        auto cut = packets[0];
        cut.duration = 1'000;
        EXPECT_TRUE(has_error(writer->write(cut, 0), media::error_code::not_supported, "can't end a frame"));

        EXPECT_TRUE(writer->write(packets[0], 0));
        auto late = packets[1];
        late.time++;
        EXPECT_TRUE(
            has_error(writer->write(late, 0), media::error_code::invalid_argument, "no gaps or overlaps"));
        EXPECT_TRUE(writer->write(packets[1], 0));
        EXPECT_TRUE(writer->write(packets[2], 0));
        auto after_last = packets[0];
        after_last.time = 3'000;
        EXPECT_TRUE(has_error(writer->write(after_last, 0), media::error_code::invalid_argument,
                              "only the last may be shorter"));
        EXPECT_TRUE(writer->close());
        EXPECT_TRUE(has_error(writer->write(packets[1], 0), media::error_code::invalid_argument, "closed"));

        auto other = media::flac::create(sink(), std::array{media::track_info{.stream = mono}});
        ASSERT_TRUE(other) << other.error();
        EXPECT_TRUE(has_error(other->write(packets[0], 0), media::error_code::invalid_argument,
                              "2 channels at 8000 Hz and 16 bits, the stream 1"));

        const auto values = std::array<std::int16_t, 1>{7};
        auto small = media::flac::create(sink(), std::array{media::track_info{.stream = framed_stream()}});
        ASSERT_TRUE(small) << small.error();
        EXPECT_TRUE(small->write({.data = frame_of(0, 10, values, true), .time = 0, .key = true}, 0));
        EXPECT_TRUE(
            has_error(small->write({.data = frame_of(10, 10, values, true), .time = 10, .key = true}, 0),
                      media::error_code::invalid_argument, "only the last may hold fewer than 16"));
    }

    TEST(media_flac, refuses_what_isnt_a_flac_file_by_name) {
        const auto info = detail::flac_info{
            .smallest_block = 16,
            .largest_block = 16,
            .rate = 8'000,
            .channels = 1,
            .depth = 16,
        };
        auto file = flac_file(info, {});
        EXPECT_TRUE(
            has_error(media::flac::open(media::file_source{std::vector(file.begin() + 1, file.end())}),
                      media::error_code::unknown_format, "fLaC"));

        auto padding_first = file;
        padding_first[4] = std::byte{0x01};
        EXPECT_TRUE(has_error(media::flac::open(media::file_source{padding_first}),
                              media::error_code::invalid_data, "STREAMINFO"));

        auto too_long = file;
        too_long[7] = std::byte{0x40};
        EXPECT_TRUE(has_error(media::flac::open(media::file_source{too_long}), media::error_code::truncated,
                              "past the end"));

        auto bad_rate = file;
        bad_rate[18] = std::byte{};
        bad_rate[19] = std::byte{};
        bad_rate[20] = std::byte{};
        EXPECT_TRUE(has_error(media::flac::open(media::file_source{bad_rate}),
                              media::error_code::invalid_data, "rate"));
    }
} // namespace rei::media::tests
