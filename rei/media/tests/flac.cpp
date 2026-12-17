#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <ios>
#include <optional>
#include <ranges>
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
#include "rei/media/audio/flac.hpp"
#include "rei/media/audio/flac_detail.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    namespace {
        static_assert(media::audio_codec<media::flac>);
        static_assert(media::readable_container<media::flac>);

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
                EXPECT_EQ(floats.size(), *detail::packet_length(stream, packet.data) * info->channels)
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
