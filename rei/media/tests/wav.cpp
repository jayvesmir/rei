#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/audio.hpp"
#include "rei/media/audio/core.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/audio/pcm.hpp"
#include "rei/media/audio/wav.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    namespace {
        using demuxer = media::basic_demuxer<media::wav>;
        using decoder = media::basic_audio_decoder<media::pcm>;
        using audio = media::basic_audio<demuxer, decoder>;
        using writer =
            media::basic_audio_writer<media::basic_muxer<media::wav>, media::basic_audio_encoder<media::pcm>>;

        static_assert(media::readable_container<media::wav> && media::writable_container<media::wav>);

        struct riff {
            std::vector<std::byte> bytes;
            bool big{};

            auto id(std::string_view text) -> riff& {
                bytes.append_range(std::as_bytes(std::span{text}));
                return *this;
            }

            auto number(std::uint64_t value, std::size_t width) -> riff& {
                for (auto i = 0uz; i < width; i++) {
                    const auto shift = 8 * (big ? width - 1 - i : i);
                    bytes.push_back(static_cast<std::byte>((value >> shift) & 0xff));
                }

                return *this;
            }

            auto format(std::uint64_t tag, std::uint64_t channels, std::uint64_t bits,
                        std::size_t length = 16) -> riff& {
                const auto block = channels * ((bits + 7) / 8);
                id("fmt ").number(length, 4).number(tag, 2).number(channels, 2).number(8'000, 4);
                number(8'000 * block, 4).number(block, 2).number(bits, 2);
                if (length > 16) {
                    number(length - 18, 2);
                }

                return *this;
            }

            auto extensible(std::uint64_t channels, std::uint64_t mask, std::uint64_t tail = 0x10) -> riff& {
                format(0xfffe, channels, 16, 40).number(16, 2).number(mask, 4).number(1, 4).number(0, 2);
                number(tail, 2).number(0x719b'3800'aa00'0080, 8);
                return *this;
            }

            auto data(std::span<const std::int16_t> samples, std::optional<std::uint64_t> size = {})
                -> riff& {
                id("data").number(size.value_or(samples.size() * 2), 4);
                for (const auto sample : samples) {
                    number(static_cast<std::uint16_t>(sample), 2);
                }

                return *this;
            }

            auto chunk(std::string_view name, std::size_t length) -> riff& {
                id(name).number(length, 4);
                bytes.resize(bytes.size() + length + (length % 2), std::byte{0x5a});
                return *this;
            }
        };

        auto header(std::string_view magic = "RIFF", std::uint64_t size = 0, bool big = false) -> riff {
            auto file = riff{.bytes = {}, .big = big};
            file.id(magic).number(size, 4).id("WAVE");
            return file;
        }

        auto sized(riff file) -> std::vector<std::byte> {
            auto size = riff{};
            size.number(file.bytes.size() - 8, 4);
            std::ranges::copy(size.bytes, file.bytes.begin() + 4);
            return std::move(file.bytes);
        }

        auto floats(std::span<const std::int16_t> samples) -> std::vector<float> {
            return samples |
                   std::views::transform([](std::int16_t sample) -> float { return sample / 32'768.0f; }) |
                   std::ranges::to<std::vector>();
        }

        auto decoded(std::span<const std::byte> file) -> std::vector<float> {
            const auto sound = media::sound::decode<demuxer, decoder>(file);
            EXPECT_TRUE(sound) << sound.error();
            return sound ? std::vector<float>{std::from_range, sound->samples().data} : std::vector<float>{};
        }

        auto info_of(std::span<const std::byte> file) -> media::audio_stream {
            auto opened = media::wav::open(media::file_source{{file.begin(), file.end()}});
            EXPECT_TRUE(opened) << opened.error();
            return opened ? std::get<media::audio_stream>(opened->tracks().front().stream)
                          : media::audio_stream{};
        }

        auto contents(const std::filesystem::path& path) -> std::vector<std::byte> {
            auto source = media::file_source::open(path);
            EXPECT_TRUE(source) << source.error();
            auto bytes = std::vector<std::byte>(source ? source->size().value_or(0) : 0);
            EXPECT_TRUE(!source || source->read(0, bytes).value_or(0) == bytes.size());
            return bytes;
        }

        const auto pair = std::vector<std::int16_t>{1'000, -1'000, 16'384, -32'768};

        TEST(media_wav, writes_each_format_with_the_header_it_needs_and_reads_back_the_same_samples) {
            struct layout {
                media::pcm_format format;
                media::sound_info info;
                std::uint64_t tag;
                std::uint64_t length;
            };

            const auto speakerless = media::channel_layout{.count = 2, .speakers = 0};
            const auto layouts = std::to_array<layout>({
                {
                    .format = media::pcm_format::u8,
                    .info = {.rate = 8'000, .channels = media::mono},
                    .tag = 1,
                    .length = 16,
                },
                {
                    .format = media::pcm_format::s16le,
                    .info = {.rate = 44'100, .channels = media::stereo},
                    .tag = 1,
                    .length = 16,
                },
                {
                    .format = media::pcm_format::s16le,
                    .info = {.rate = 44'100, .channels = speakerless},
                    .tag = 0xfffe,
                    .length = 40,
                },
                {
                    .format = media::pcm_format::s24le,
                    .info = {.rate = 48'000, .channels = media::stereo},
                    .tag = 0xfffe,
                    .length = 40,
                },
                {
                    .format = media::pcm_format::f32le,
                    .info = {.rate = 48'000, .channels = media::stereo},
                    .tag = 3,
                    .length = 18,
                },
                {
                    .format = media::pcm_format::f64le,
                    .info = {.rate = 96'000, .channels = media::surround_5_1},
                    .tag = 0xfffe,
                    .length = 40,
                },
            });
            for (const auto& [format, info, tag, length] : layouts) {
                const auto count = 3'001uz * info.channels.count;
                auto values = std::vector<float>(count);
                for (auto i = 0uz; i < count; i++) {
                    values[i] = (static_cast<float>((i * 7) % 256) / 128.0f) - 1.0f;
                }

                const auto path = scratch() / "wav_format.wav";
                auto output = writer::create(path, info, {.format = format});
                ASSERT_TRUE(output) << output.error();
                ASSERT_TRUE(output->write({.info = info, .data = values}));
                ASSERT_TRUE(output->close());

                const auto file = contents(path);
                const auto bytes = file.size();
                const auto field = [&](std::size_t offset, std::size_t width) -> std::uint64_t {
                    auto value = std::uint64_t{};
                    for (auto i = width; i > 0; i--) {
                        value = (value << 8) | std::to_integer<std::uint64_t>(file[offset + i - 1]);
                    }

                    return value;
                };
                const auto floating =
                    format == media::pcm_format::f32le || format == media::pcm_format::f64le;
                const auto data = 56 + length + (floating ? 12 : 0);
                const auto sample = detail::pcm_kinds[std::to_underlying(format)].bytes * info.channels.count;
                EXPECT_EQ(field(4, 4), bytes - 8);
                EXPECT_EQ(field(52, 4), length);
                EXPECT_EQ(field(56, 2), tag);
                EXPECT_EQ(field(data + 4, 4), 3'001 * sample);
                EXPECT_EQ(bytes, data + 8 + (3'001 * sample) + (3'001 * sample % 2));

                const auto sound = media::sound::load<demuxer, decoder>(path);
                ASSERT_TRUE(sound) << sound.error();
                EXPECT_EQ(sound->info(), info);
                EXPECT_EQ(sound->samples().data.size(), values.size());
                EXPECT_TRUE(std::ranges::equal(sound->samples().data, values))
                    << detail::pcm_kinds[std::to_underlying(format)].codec;
            }
        }

        TEST(media_wav, reads_chunks_in_any_order_with_odd_sizes_and_fmt_in_its_three_lengths) {
            const auto odd = std::vector<std::int16_t>{1'000, -1'000, 16'384};
            EXPECT_EQ(decoded(sized(header().format(1, 2, 16).chunk("LIST", 3).data(pair))), floats(pair));
            EXPECT_EQ(
                decoded(sized(header().data(pair).chunk("JUNK", 5).format(1, 2, 16, 18).chunk("LIST", 1))),
                floats(pair));
            EXPECT_EQ(decoded(sized(header().format(1, 1, 16).data(odd).chunk("LIST", 3))), floats(odd));

            auto big = header("RIFX", 0, true);
            EXPECT_EQ(decoded(sized(big.format(1, 2, 16).data(pair))), floats(pair));

            const auto wide = header().extensible(2, 0x3).data(pair);
            EXPECT_EQ(decoded(sized(wide)), floats(pair));
            EXPECT_EQ(info_of(sized(header().extensible(2, 0x33).data(pair))).sound.channels, media::stereo);
            EXPECT_EQ(info_of(sized(header().extensible(2, 0x0).data(pair))).sound.channels,
                      (media::channel_layout{.count = 2, .speakers = 0}));
            EXPECT_EQ(info_of(sized(header().extensible(2, 0x4).data(pair))).sound.channels,
                      (media::channel_layout{.count = 2, .speakers = 0}));

            auto rf64 =
                header("RF64", 0xffff'ffff).id("ds64").number(28, 4).number(0, 8).number(4, 8).number(1, 8);
            rf64.number(0, 4).format(1, 2, 16).data(pair, 0xffff'ffff);
            EXPECT_EQ(decoded(rf64.bytes), floats(std::span{pair}.first(2)));
        }

        TEST(media_wav, reads_unended_and_cut_files_to_their_last_whole_sample) {
            EXPECT_EQ(decoded(header("RIFF", 0).format(1, 2, 16).data(pair, 0).bytes), floats(pair));
            EXPECT_EQ(decoded(header("RIFF", 0xffff'ffff).format(1, 2, 16).data(pair, 0xffff'ffff).bytes),
                      floats(pair));
            EXPECT_EQ(decoded(sized(header().format(1, 2, 16).data(pair, 1'000))), floats(pair));
            EXPECT_EQ(decoded(sized(header().format(1, 2, 16).data(pair, 0).chunk("LIST", 4))),
                      std::vector<float>{});

            auto cut = sized(header().format(1, 2, 16).data(pair));
            cut.resize(cut.size() - 3);
            EXPECT_EQ(decoded(cut), floats(std::span{pair}.first(2)));
            EXPECT_EQ(info_of(cut).duration, 1);

            const auto info = media::sound_info{.rate = 8'000, .channels = media::stereo};
            const auto path = scratch() / "wav_unended.wav";
            const auto values = std::vector<float>(2 * 3'000, 0.25f);
            {
                auto output = writer::create(path, info, {.format = media::pcm_format::s16le});
                ASSERT_TRUE(output) << output.error();
                ASSERT_TRUE(output->write({.info = info, .data = values}));
            }

            const auto sound = media::sound::load<demuxer, decoder>(path);
            ASSERT_TRUE(sound) << sound.error();
            EXPECT_EQ(sound->length(), 2'048);
            EXPECT_TRUE(std::ranges::all_of(sound->samples().data,
                                            [](float value) -> bool { return value == 0.25f; }));
        }

        TEST(media_wav, seeks_to_any_sample_with_the_samples_a_read_from_the_start_gives) {
            const auto info = media::sound_info{.rate = 8'000, .channels = media::stereo};
            auto values = std::vector<float>(2 * 5'000);
            for (auto i = 0uz; i < values.size(); i++) {
                values[i] = static_cast<float>(i % 1'000) / 1'000.0f;
            }

            const auto path = scratch() / "wav_seek.wav";
            auto output = writer::create(path, info, {.format = media::pcm_format::f32le});
            ASSERT_TRUE(output) << output.error();
            ASSERT_TRUE(output->write({.info = info, .data = values}));
            ASSERT_TRUE(output->close());

            auto file = audio::open(path);
            ASSERT_TRUE(file) << file.error();
            for (const auto target : {4'999, 1'024, 0, 1'023, 3'333}) {
                ASSERT_TRUE(
                    file->seek(media::time_base{.numerator = 1, .denominator = 8'000}.to_duration(target)));
                auto block = std::vector<float>(2 * 10);
                const auto count = file->read(block);
                ASSERT_TRUE(count) << count.error();
                const auto expected = std::span{values}
                                          .subspan(2uz * target)
                                          .first(std::min(block.size(), 2uz * (5'000 - target)));
                EXPECT_TRUE(std::ranges::equal(std::span{block}.first(*count), expected)) << target;
            }
        }

        TEST(media_wav, runs_the_notes_example_program_with_wav_files) {
            const auto info = media::sound_info{.rate = 44'100, .channels = media::stereo};
            auto values = std::vector<float>(2 * 44'100);
            for (auto i = 0uz; i < values.size(); i++) {
                values[i] = (static_cast<float>((i * 13) % 256) / 128.0f) - 1.0f;
            }

            const auto original = media::sound::make(info, values);
            ASSERT_TRUE(original) << original.error();
            const auto ding_path = scratch() / "ding.wav";
            ASSERT_TRUE(original->save(ding_path));

            const auto ding = media::sound::load(ding_path);
            ASSERT_TRUE(ding) << ding.error();
            EXPECT_EQ(ding->info(), info);
            EXPECT_TRUE(std::ranges::equal(ding->samples().data, values));
            EXPECT_EQ(info_of(contents(ding_path)).codec, "pcm_s24le");

            const auto song_path = scratch() / "song.wav";
            ASSERT_TRUE(ding->save(song_path, media::pcm{.format = media::pcm_format::f32le}));
            auto song = media::audio::open(song_path, {.rate = 48'000, .channels = media::stereo});
            ASSERT_TRUE(song) << song.error();
            ASSERT_TRUE(song->seek(std::chrono::milliseconds{250}));

            auto block = std::array<float, 2'048>{};
            auto total = 0uz;
            while (true) {
                const auto count = song->read(block);
                ASSERT_TRUE(count) << count.error();
                if (*count == 0) {
                    break;
                }

                total += *count;
            }
            EXPECT_EQ(total, 2uz * 36'000);

            EXPECT_TRUE(
                has_error(ding->save(scratch() / "ding.aiff"), media::error_code::unknown_format, ".wav"));
            EXPECT_TRUE(has_error(ding->save(scratch() / "ding.wav", media::opus{}),
                                  media::error_code::not_supported));
        }

        TEST(media_wav, refuses_what_it_cant_read_or_write_by_name) {
            auto open = [](std::vector<std::byte> bytes) -> std::expected<media::wav::file, rei::error> {
                return media::wav::open(media::file_source{std::move(bytes)});
            };
            EXPECT_TRUE(has_error(open(sized(header().format(6, 1, 8).data(pair))),
                                  media::error_code::not_supported, "0x0006"));
            EXPECT_TRUE(has_error(open(sized(header().extensible(2, 0x3, 0x11).data(pair))),
                                  media::error_code::not_supported, "subformat"));
            EXPECT_TRUE(has_error(open(sized(header().format(3, 2, 16).data(pair))),
                                  media::error_code::invalid_data, "16-bit float"));
            EXPECT_TRUE(has_error(open(sized(header().data(pair))), media::error_code::truncated, "fmt"));
            EXPECT_TRUE(has_error(open(header("RF64").format(1, 2, 16).data(pair).bytes),
                                  media::error_code::invalid_data, "ds64"));
            EXPECT_TRUE(has_error(
                open(sized(
                    header().id("fmt ").number(14, 4).number(1, 2).number(0, 8).number(0, 4).data(pair))),
                media::error_code::invalid_data, "fewer than 16"));
            EXPECT_TRUE(has_error(open(header("RIFF").bytes), media::error_code::truncated, "fmt"));

            const auto path = scratch() / "wav_refused.wav";
            auto stream = media::audio_stream{.codec = "pcm_s16be", .config = {}, .sound = {}};
            EXPECT_TRUE(has_error(media::basic_muxer<media::wav>::create(path, media::stream{stream}),
                                  media::error_code::not_supported, "pcm_s16be"));

            stream.codec = "pcm_s16le";
            const auto tracks = std::vector<media::track_info>(2, {.stream = stream});
            EXPECT_TRUE(has_error(media::basic_muxer<media::wav>::create(path, tracks),
                                  media::error_code::invalid_argument, "one sound track"));

            auto muxer = media::basic_muxer<media::wav>::create(path, media::stream{stream});
            ASSERT_TRUE(muxer) << muxer.error();
            EXPECT_TRUE(
                muxer->write({.data = std::vector<std::byte>(8), .time = 0, .duration = 2, .key = true}, 0));
            EXPECT_TRUE(has_error(
                muxer->write({.data = std::vector<std::byte>(8), .time = 5, .duration = 2, .key = true}, 0),
                media::error_code::invalid_argument, "gaps"));
        }
    } // namespace
} // namespace rei::media::tests
