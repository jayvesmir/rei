#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <map>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/audio/ogg.hpp"
#include "rei/media/audio/opus.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    namespace {
        constexpr auto begins = std::uint8_t{0x02};
        constexpr auto ends = std::uint8_t{0x04};
        constexpr auto continues = std::uint8_t{0x01};
        constexpr auto no_granule = std::int64_t{-1};

        struct piece {
            std::vector<std::byte> bytes;
            bool last{true};
        };

        auto bytes_of(std::string_view text) -> std::vector<std::byte> {
            const auto bytes = std::as_bytes(std::span{text});
            return {bytes.begin(), bytes.end()};
        }

        auto put(std::vector<std::byte>& into, std::uint64_t value, std::size_t width) -> void {
            for (auto i = 0uz; i < width; i++) {
                into.push_back(static_cast<std::byte>((value >> (8 * i)) & 0xff));
            }
        }

        class ogg_pages {
          private:
            std::map<std::uint32_t, std::uint32_t> m_sequences{};

          public:
            std::vector<std::byte> bytes{};

            auto add(std::uint32_t serial, std::uint8_t flags, std::int64_t granule,
                     const std::vector<piece>& pieces) -> std::size_t {
                const auto offset = bytes.size();
                auto lacing = std::vector<std::byte>{};
                auto body = std::vector<std::byte>{};
                for (const auto& each : pieces) {
                    lacing.append_range(std::vector<std::byte>(each.bytes.size() / 255, std::byte{0xff}));
                    if (each.last) {
                        lacing.push_back(static_cast<std::byte>(each.bytes.size() % 255));
                    }
                    body.append_range(each.bytes);
                }

                auto page = bytes_of("OggS");
                page.push_back(std::byte{});
                page.push_back(static_cast<std::byte>(flags));
                put(page, static_cast<std::uint64_t>(granule), 8);
                put(page, serial, 4);
                put(page, m_sequences[serial]++, 4);
                put(page, 0, 4);
                page.push_back(static_cast<std::byte>(lacing.size()));
                page.append_range(lacing);
                page.append_range(body);

                auto crc = std::uint32_t{};
                for (const auto byte : page) {
                    crc ^= std::to_integer<std::uint32_t>(byte) << 24;
                    for (auto bit = 0; bit < 8; bit++) {
                        crc = (crc & 0x8000'0000U) != 0 ? (crc << 1) ^ 0x04c1'1db7U : crc << 1;
                    }
                }
                for (auto i = 0uz; i < 4; i++) {
                    page[22 + i] = static_cast<std::byte>((crc >> (8 * i)) & 0xff);
                }

                bytes.append_range(page);
                return offset;
            }
        };

        auto whole(std::vector<std::byte> bytes) -> piece {
            return {.bytes = std::move(bytes)};
        }

        auto slice(const std::vector<std::byte>& packet, std::ptrdiff_t from, std::ptrdiff_t until) -> piece {
            return {
                .bytes = {packet.begin() + from, packet.begin() + until},
                .last = std::cmp_equal(until, packet.size()),
            };
        }

        auto opus_packet(std::size_t length, std::uint8_t mark) -> std::vector<std::byte> {
            auto packet = std::vector<std::byte>(length, static_cast<std::byte>(mark));
            packet[0] = std::byte{0xf8};
            return packet;
        }

        auto opus_head(std::uint8_t channels = 2) -> std::vector<std::byte> {
            return detail::write_opus_head({
                .channels = channels,
                .pre_skip = 312,
                .streams = 1,
                .coupled = static_cast<std::uint8_t>(channels - 1),
            });
        }

        auto opus_tags() -> std::vector<std::byte> {
            auto tags = bytes_of("OpusTagstest");
            tags.insert(tags.begin() + 8, {std::byte{4}, std::byte{}, std::byte{}, std::byte{}});
            put(tags, 0, 4);
            return tags;
        }

        auto opus_link(ogg_pages& file, std::uint32_t serial, std::uint8_t channels = 2) -> void {
            file.add(serial, begins, 0, {whole(opus_head(channels))});
            file.add(serial, 0, 0, {whole(opus_tags())});
        }

        auto all_packets(ogg::reader& reader) -> std::vector<std::expected<media::packet, rei::error>> {
            auto read = std::vector<std::expected<media::packet, rei::error>>{};
            for (auto i = 0; i < 100'000; i++) {
                auto next = reader.read();
                if (next && !*next) {
                    break;
                }

                read.push_back(next ? std::expected<media::packet, rei::error>{**std::move(next)}
                                    : std::unexpected(next.error()));
            }

            return read;
        }

        auto times_of(const std::vector<std::expected<media::packet, rei::error>>& packets)
            -> std::vector<media::ticks> {
            auto times = std::vector<media::ticks>{};
            for (const auto& packet : packets) {
                times.push_back(packet ? packet->time : -1'000'000);
            }

            return times;
        }

        auto opened(std::vector<std::byte> bytes) -> ogg::file {
            auto file = ogg::open(media::file_source{std::move(bytes)});
            EXPECT_TRUE(file) << file.error();
            return *std::move(file);
        }

        auto first_track(const ogg::file& file) -> ogg::reader {
            auto reader = file.track(0);
            EXPECT_TRUE(reader) << reader.error();
            return *std::move(reader);
        }

        auto duration_of(const ogg::file& file, std::size_t track) -> std::optional<media::ticks> {
            return std::get<media::audio_stream>(file.tracks()[track].stream).duration;
        }

        struct page_header {
            std::uint8_t flags;
            std::int64_t granule;
            std::uint32_t serial;
            std::size_t size;
            std::vector<std::byte> body;
        };

        auto contents(const std::filesystem::path& path) -> std::vector<std::byte> {
            auto source = media::file_source::open(path);
            EXPECT_TRUE(source) << source.error();
            auto bytes = std::vector<std::byte>(*source->size());
            EXPECT_EQ(source->read(0, bytes), bytes.size());
            return bytes;
        }

        auto pages_of(std::span<const std::byte> bytes) -> std::vector<page_header> {
            auto pages = std::vector<page_header>{};
            const auto number = [&](std::size_t offset, std::size_t width) -> std::uint64_t {
                auto value = std::uint64_t{};
                for (auto i = width; i > 0; i--) {
                    value = (value << 8) | std::to_integer<std::uint64_t>(bytes[offset + i - 1]);
                }

                return value;
            };
            for (auto offset = 0uz; offset + 27 <= bytes.size();) {
                const auto segments = std::to_integer<std::size_t>(bytes[offset + 26]);
                auto length = 0uz;
                for (auto i = 0uz; i < segments; i++) {
                    length += std::to_integer<std::size_t>(bytes[offset + 27 + i]);
                }

                const auto body = bytes.subspan(offset + 27 + segments, length);
                pages.push_back({
                    .flags = std::to_integer<std::uint8_t>(bytes[offset + 5]),
                    .granule = static_cast<std::int64_t>(number(offset + 6, 8)),
                    .serial = static_cast<std::uint32_t>(number(offset + 14, 4)),
                    .size = 27 + segments + length,
                    .body = {body.begin(), body.end()},
                });
                offset += pages.back().size;
            }

            return pages;
        }

        auto flac_frame() -> std::vector<std::byte> {
            auto frame = std::vector<std::byte>(50, std::byte{0x11});
            std::ranges::copy(std::vector{std::byte{0xff}, std::byte{0xf8}, std::byte{0xc9}, std::byte{0x88}},
                              frame.begin());
            return frame;
        }
    } // namespace

    TEST(media_ogg, reads_opus_packets_that_span_pages_and_trims_the_end_by_the_last_granule) {
        constexpr auto lengths = std::to_array<std::size_t>({40, 41, 700, 43, 600, 45, 46, 47});
        auto packets = std::vector<std::vector<std::byte>>{};
        for (auto i = 0uz; i < lengths.size(); i++) {
            packets.push_back(opus_packet(lengths[i], static_cast<std::uint8_t>(i)));
        }

        auto file = ogg_pages{};
        opus_link(file, 7);
        file.add(7, 0, 1920, {whole(packets[0]), whole(packets[1]), slice(packets[2], 0, 510)});
        file.add(7, continues, 3840,
                 {slice(packets[2], 510, 700), whole(packets[3]), slice(packets[4], 0, 255)});
        file.add(7, continues, no_granule, {slice(packets[4], 255, 510)});
        file.add(7, continues | ends, 7180,
                 {slice(packets[4], 510, 600), whole(packets[5]), whole(packets[6]), whole(packets[7])});

        const auto opened_file = opened(file.bytes);
        ASSERT_EQ(opened_file.tracks().size(), 1uz);
        const auto& stream = std::get<media::audio_stream>(opened_file.tracks()[0].stream);
        EXPECT_EQ(stream.codec, "opus");
        EXPECT_EQ(stream.config, opus_head());
        EXPECT_EQ(stream.sound, (media::sound_info{.rate = 48'000, .channels = media::stereo}));
        EXPECT_EQ(stream.time_base.denominator, 48'000U);
        EXPECT_EQ(stream.priming, 312);
        EXPECT_EQ(stream.preroll, 3840);
        EXPECT_EQ(stream.duration, 7180 - 312);

        auto reader = first_track(opened_file);
        EXPECT_EQ(reader.rounding(), 0);
        const auto read = all_packets(reader);
        ASSERT_EQ(read.size(), packets.size());
        for (auto i = 0uz; i < read.size(); i++) {
            ASSERT_TRUE(read[i]) << read[i].error();
            EXPECT_EQ(read[i]->data, packets[i]);
            EXPECT_EQ(read[i]->time, (static_cast<media::ticks>(i) * 960) - 312);
            EXPECT_TRUE(read[i]->key);
            EXPECT_EQ(read[i]->duration,
                      i + 1 == read.size() ? std::optional<media::ticks>{460} : std::nullopt);
        }
    }

    TEST(media_ogg, starts_a_cut_stream_at_zero_and_takes_an_end_page_that_holds_less_than_its_packets) {
        auto cut = ogg_pages{};
        opus_link(cut, 1);
        cut.add(1, 0, 100'000 + 1920, {whole(opus_packet(30, 0)), whole(opus_packet(30, 1))});
        cut.add(1, ends, 100'000 + 2880, {whole(opus_packet(30, 2))});

        const auto cut_file = opened(cut.bytes);
        EXPECT_EQ(duration_of(cut_file, 0), 2880 - 312);
        auto reader = first_track(cut_file);
        EXPECT_EQ(times_of(all_packets(reader)), (std::vector<media::ticks>{-312, 648, 1608}));

        auto shortened = ogg_pages{};
        opus_link(shortened, 2);
        shortened.add(2, ends, 2000,
                      {whole(opus_packet(30, 0)), whole(opus_packet(30, 1)), whole(opus_packet(30, 2))});

        const auto short_file = opened(shortened.bytes);
        EXPECT_EQ(duration_of(short_file, 0), 2000 - 312);
        auto short_reader = first_track(short_file);
        const auto read = all_packets(short_reader);
        EXPECT_EQ(times_of(read), (std::vector<media::ticks>{-312, 648, 1608}));
        EXPECT_EQ(read.back()->duration, 80);
    }

    TEST(media_ogg, skips_damage_and_holes_with_one_error_each_and_keeps_the_times_after_them) {
        auto file = ogg_pages{};
        file.bytes = bytes_of("ID3 and other bytes before the first page");
        opus_link(file, 3);
        const auto big = opus_packet(300, 2);
        file.add(3, 0, 960, {whole(opus_packet(20, 0))});
        file.add(3, 0, 1920, {whole(opus_packet(20, 1))});
        const auto damaged = file.add(3, 0, no_granule, {slice(big, 0, 255)});
        file.add(3, continues, 3840, {slice(big, 255, 300), whole(opus_packet(20, 3))});
        file.add(3, 0, 4800, {whole(opus_packet(20, 4))});
        const auto lost = file.add(3, 0, 5760, {whole(opus_packet(20, 5))});
        const auto kept = file.add(3, 0, 6720, {whole(opus_packet(20, 6))});
        const auto cut = file.add(3, ends, 7680, {whole(opus_packet(20, 7))});
        file.bytes[damaged + 40] ^= std::byte{0x10};
        file.bytes.resize(cut + 20);
        file.bytes.erase(file.bytes.begin() + static_cast<std::ptrdiff_t>(lost),
                         file.bytes.begin() + static_cast<std::ptrdiff_t>(kept));

        const auto opened_file = opened(file.bytes);
        EXPECT_EQ(duration_of(opened_file, 0), 6720 - 312);

        auto reader = first_track(opened_file);
        const auto read = all_packets(reader);
        ASSERT_EQ(read.size(), 8uz);
        EXPECT_EQ(read[0]->time, -312);
        EXPECT_EQ(read[1]->time, 648);
        EXPECT_TRUE(has_error(read[2], media::error_code::invalid_data, "damaged"));
        EXPECT_EQ(read[3]->time, 2568);
        EXPECT_EQ(read[3]->data, opus_packet(20, 3));
        EXPECT_EQ(read[4]->time, 3528);
        EXPECT_TRUE(has_error(read[5], media::error_code::invalid_data, "jumps from page 6 to page 8"));
        EXPECT_EQ(read[6]->time, 5448);
        EXPECT_TRUE(has_error(read[7], media::error_code::invalid_data, "damaged"));
    }

    TEST(media_ogg, plays_a_chained_file_as_one_track_until_a_link_changes_its_channels) {
        auto file = ogg_pages{};
        opus_link(file, 1);
        for (auto i = 0; i < 3; i++) {
            file.add(1, i == 2 ? ends : 0, i == 2 ? 2780 : 960 * (i + 1), {whole(opus_packet(20'000, 1))});
        }
        opus_link(file, 2);
        for (auto i = 0; i < 2; i++) {
            file.add(2, i == 1 ? ends : 0, 960 * (i + 1), {whole(opus_packet(20'000, 2))});
        }
        opus_link(file, 3, 1);
        file.add(3, ends, 960, {whole(opus_packet(20'000, 3))});

        const auto chained = opened(file.bytes);
        ASSERT_EQ(chained.tracks().size(), 1uz);
        EXPECT_EQ(duration_of(chained, 0), (2780 - 312) + (1920 - 312));

        auto reader = first_track(chained);
        const auto read = all_packets(reader);
        ASSERT_EQ(read.size(), 6uz);
        EXPECT_EQ(times_of(read).front(), -312);
        EXPECT_EQ(read[2]->duration, 860);
        EXPECT_EQ(read[3]->time, 2468 - 312);
        EXPECT_EQ(read[3]->data, opus_packet(20'000, 2));
        EXPECT_EQ(read[4]->time, 2468 + 648);
        EXPECT_TRUE(has_error(read[5], media::error_code::not_supported, "link 3"));

        auto twice = ogg_pages{};
        for (auto copy = 0; copy < 2; copy++) {
            opus_link(twice, 9);
            twice.add(9, ends, 960, {whole(opus_packet(20, 0))});
        }

        auto reused = first_track(opened(twice.bytes));
        const auto again = all_packets(reused);
        ASSERT_EQ(again.size(), 2uz);
        EXPECT_TRUE(has_error(again[1], media::error_code::invalid_data, "reuses its serial number"));
    }

    TEST(media_ogg, reads_flac_and_lists_vorbis_in_a_grouped_file) {
        const auto info = detail::write_flac_info({
            .smallest_block = 4096,
            .largest_block = 4096,
            .rate = 44'100,
            .channels = 2,
            .depth = 16,
            .samples = 10'000,
        });
        auto flac_first = bytes_of("\x7f"
                                   "FLAC");
        flac_first.append_range(std::vector{std::byte{1}, std::byte{0}, std::byte{0}, std::byte{1}});
        flac_first.append_range(bytes_of("fLaC"));
        flac_first.append_range(std::vector{std::byte{0}, std::byte{0}, std::byte{0}, std::byte{34}});
        flac_first.append_range(info);
        auto flac_comment = std::vector{std::byte{0x84}, std::byte{0}, std::byte{0}, std::byte{8}};
        flac_comment.append_range(std::vector<std::byte>(8));
        auto frame = std::vector<std::byte>(50, std::byte{0x11});
        std::ranges::copy(std::vector{std::byte{0xff}, std::byte{0xf8}, std::byte{0xc9}, std::byte{0x88}},
                          frame.begin());

        auto vorbis_identity = bytes_of("\x01vorbis");
        put(vorbis_identity, 0, 4);
        vorbis_identity.push_back(std::byte{1});
        put(vorbis_identity, 22'050, 4);
        vorbis_identity.append_range(std::vector<std::byte>(12));
        vorbis_identity.append_range(std::vector{std::byte{0xb8}, std::byte{1}});
        const auto vorbis_comment = bytes_of("\x03vorbis comment");
        const auto vorbis_setup = bytes_of("\x05vorbis setup");

        auto file = ogg_pages{};
        file.add(10, begins, 0, {whole(flac_first)});
        file.add(20, begins, 0, {whole(vorbis_identity)});
        file.add(10, 0, 0, {whole(flac_comment)});
        file.add(20, 0, 0, {whole(vorbis_comment), whole(vorbis_setup)});
        file.add(10, 0, 8192, {whole(frame), whole(frame)});
        file.add(20, ends, 4000, {whole(bytes_of("vorbis audio"))});
        file.add(10, ends, 10'000, {whole(frame)});

        const auto grouped = opened(file.bytes);
        ASSERT_EQ(grouped.tracks().size(), 2uz);
        const auto& flac = std::get<media::audio_stream>(grouped.tracks()[0].stream);
        EXPECT_EQ(flac.codec, "flac");
        EXPECT_EQ(flac.config, info);
        EXPECT_EQ(flac.sound, (media::sound_info{.rate = 44'100, .channels = media::stereo}));
        EXPECT_EQ(flac.depth, 16);
        EXPECT_EQ(flac.time_base.denominator, 44'100U);
        EXPECT_EQ(flac.duration, 10'000);

        const auto& vorbis = std::get<media::audio_stream>(grouped.tracks()[1].stream);
        EXPECT_EQ(vorbis.codec, "vorbis");
        EXPECT_EQ(vorbis.sound, (media::sound_info{.rate = 22'050, .channels = media::mono}));
        auto laced = std::vector{std::byte{2}, std::byte{30}, std::byte{15}};
        laced.append_range(vorbis_identity);
        laced.append_range(vorbis_comment);
        laced.append_range(vorbis_setup);
        EXPECT_EQ(vorbis.config, laced);
        EXPECT_TRUE(has_error(grouped.track(1), media::error_code::not_supported, "Vorbis"));

        auto reader = first_track(grouped);
        const auto read = all_packets(reader);
        EXPECT_EQ(times_of(read), (std::vector<media::ticks>{0, 4096, 8192}));
        EXPECT_EQ(read.back()->duration, 10'000 - 8192);
        EXPECT_EQ(read.back()->data, frame);
    }

    TEST(media_ogg, seeks_by_halves_to_the_packet_that_holds_a_time) {
        auto file = ogg_pages{};
        opus_link(file, 5);
        constexpr auto count = 3000;
        for (auto i = 0; i < count; i += 10) {
            auto page = std::vector<piece>{};
            for (auto j = i; j < i + 10; j++) {
                page.push_back(whole(opus_packet(20 + ((j * 37) % 200), static_cast<std::uint8_t>(j))));
            }
            file.add(5, i + 10 == count ? ends : 0, (i + 10) * 960, page);
        }

        const auto opened_file = opened(file.bytes);
        auto reader = first_track(opened_file);
        const auto end = (count * 960) - 312;
        for (const auto time : {
                 media::ticks{-5000},
                 media::ticks{-312},
                 media::ticks{0},
                 media::ticks{647},
                 media::ticks{648},
                 media::ticks{1'000'000},
                 media::ticks{end - 1000},
             }) {
            ASSERT_TRUE(reader.seek(time));
            const auto first = reader.read();
            ASSERT_TRUE(first && *first) << time;
            EXPECT_LE((*first)->time, std::max<media::ticks>(time, -312)) << time;
            EXPECT_GT((*first)->time + 960, time) << time;
            const auto index = ((*first)->time + 312) / 960;
            EXPECT_EQ((*first)->data,
                      opus_packet(20 + ((index * 37) % 200), static_cast<std::uint8_t>(index)));

            const auto second = reader.read();
            ASSERT_TRUE(second && *second) << time;
            EXPECT_EQ((*second)->time, (*first)->time + 960);
        }

        ASSERT_TRUE(reader.seek(end));
        EXPECT_EQ(reader.read(), std::nullopt);
    }

    TEST(media_ogg, decodes_the_same_samples_after_a_seek_as_from_the_start) {
        auto encoder = media::opus::encoder::make({.rate = 48'000, .channels = media::mono}, {});
        ASSERT_TRUE(encoder) << encoder.error();

        auto file = ogg_pages{};
        file.add(4, begins, 0, {whole(encoder->stream().config)});
        file.add(4, 0, 0, {whole(opus_tags())});
        constexpr auto blocks = 150;
        auto block = std::vector<float>(960);
        auto packet = std::vector<std::byte>{};
        for (auto i = 0; i < blocks; i++) {
            for (auto j = 0uz; j < block.size(); j++) {
                const auto sample = static_cast<double>((i * 960) + static_cast<int>(j));
                block[j] = static_cast<float>(
                    0.3 * std::sin(2 * std::numbers::pi * (300 + (sample / 100)) * sample / 48'000));
            }

            ASSERT_TRUE(encoder->encode(block, packet));
            file.add(4, i + 1 == blocks ? ends : 0, (i + 1) * 960, {whole(packet)});
        }

        const auto demuxer = media::basic_demuxer<media::ogg>::open(media::file_source{file.bytes});
        ASSERT_TRUE(demuxer) << demuxer.error();
        auto decoder = media::opus::decoder::make(encoder->stream());
        ASSERT_TRUE(decoder);

        const auto decode_from = [&](std::optional<media::ticks> sought) -> std::map<media::ticks, float> {
            auto track = demuxer->audio();
            EXPECT_TRUE(track);
            if (sought) {
                EXPECT_TRUE(track->seek(*sought));
            }

            decoder->reset();
            auto samples = std::map<media::ticks, float>{};
            auto decoded = std::vector<float>{};
            while (auto next = track->read()) {
                if (!*next) {
                    break;
                }

                EXPECT_TRUE(decoder->decode((*next)->data, decoded));
                for (auto i = 0uz; i < decoded.size(); i++) {
                    samples[(*next)->time + static_cast<media::ticks>(i)] = decoded[i];
                }
            }

            return samples;
        };

        const auto linear = decode_from(std::nullopt);
        const auto difference = [&](const std::map<media::ticks, float>& sought, media::ticks from) -> float {
            auto furthest = 0.0F;
            for (auto at = from; at < from + 960; at++) {
                furthest = std::max(furthest, std::abs(sought.at(at) - linear.at(at)));
            }

            return furthest;
        };
        for (const auto time : {media::ticks{3840}, media::ticks{50'000}, media::ticks{100'001}}) {
            const auto sought = decode_from(time);
            ASSERT_LE(sought.begin()->first, time - 3840) << time;
            EXPECT_LT(difference(sought, time), 0.05F) << time;
            EXPECT_LT(difference(sought, time + 9600), 5e-5F) << time;
        }
    }

    TEST(media_ogg, writes_opus_in_pages_of_at_most_a_second_that_read_back_as_written) {
        auto encoder = media::opus::encoder::make({.rate = 48'000, .channels = media::stereo}, {});
        ASSERT_TRUE(encoder) << encoder.error();

        auto block = std::vector<float>(960 * 2);
        auto packets = std::vector<media::packet>{};
        for (auto i = 0; i < 130; i++) {
            for (auto j = 0uz; j < block.size(); j++) {
                block[j] = static_cast<float>(
                    0.3 * std::sin(static_cast<double>((i * 1920) + static_cast<int>(j)) / 9));
            }

            auto data = std::vector<std::byte>{};
            ASSERT_TRUE(encoder->encode(block, data));
            if (i != 70) {
                packets.push_back(
                    {.data = std::move(data), .time = (i * 960) - 312, .duration = 960, .key = true});
            }
        }
        packets.back().duration = 500;

        const auto write = [&](const std::filesystem::path& path) -> void {
            auto muxer = media::basic_muxer<media::ogg>::create(path, encoder->stream());
            ASSERT_TRUE(muxer) << muxer.error();
            for (const auto& packet : packets) {
                ASSERT_TRUE(muxer->write(packet)) << packet.time;
            }
            ASSERT_TRUE(muxer->close());
        };
        const auto path = scratch() / "ogg_written.opus";
        const auto again = scratch() / "ogg_written_again.opus";
        write(path);
        write(again);
        const auto bytes = contents(path);
        EXPECT_EQ(bytes, contents(again));

        const auto pages = pages_of(bytes);
        ASSERT_GE(pages.size(), 5uz);
        EXPECT_EQ(pages[0].flags, begins);
        EXPECT_EQ(pages[0].body, encoder->stream().config);
        auto tags = bytes_of("OpusTags");
        put(tags, 3, 4);
        tags.append_range(bytes_of("rei"));
        put(tags, 0, 4);
        EXPECT_EQ(pages[1].body, tags);
        EXPECT_EQ(pages.back().flags, ends);
        EXPECT_EQ(pages.back().granule, (129 * 960) - 312 + 500 + 312);
        for (auto i = 3uz; i < pages.size(); i++) {
            EXPECT_EQ(pages[i].serial, pages[0].serial);
            EXPECT_LE(pages[i].granule - pages[i - 1].granule, 48'000 + 960) << i;
        }

        const auto opened_file = opened(bytes);
        const auto& stream = std::get<media::audio_stream>(opened_file.tracks()[0].stream);
        EXPECT_EQ(stream.config, encoder->stream().config);
        EXPECT_EQ(stream.priming, 312);
        EXPECT_EQ(stream.duration, (129 * 960) - 312 + 500);

        auto reader = first_track(opened_file);
        const auto read = all_packets(reader);
        ASSERT_EQ(read.size(), packets.size());
        for (auto i = 0uz; i < read.size(); i++) {
            ASSERT_TRUE(read[i]) << read[i].error();
            EXPECT_EQ(read[i]->data, packets[i].data);
            EXPECT_EQ(read[i]->time, packets[i].time);
        }
        EXPECT_EQ(read.back()->duration, 500);
    }

    TEST(media_ogg, writes_flac_and_patches_its_streaminfo_with_the_stream_finished_with) {
        auto info = detail::flac_info{
            .smallest_block = 4096,
            .largest_block = 4096,
            .rate = 44'100,
            .channels = 2,
            .depth = 16,
        };
        const auto stream = media::audio_stream{
            .codec = "flac",
            .config = detail::write_flac_info(info),
            .sound = {.rate = 44'100, .channels = media::stereo},
            .depth = 16,
            .time_base = {.numerator = 1, .denominator = 44'100},
        };
        info.samples = 10'000;
        auto finished = stream;
        finished.config = detail::write_flac_info(info);

        const auto path = scratch() / "ogg_written.oga";
        auto muxer = media::basic_muxer<media::ogg>::create(path, stream);
        ASSERT_TRUE(muxer) << muxer.error();
        for (auto i = 0; i < 3; i++) {
            ASSERT_TRUE(muxer->write(
                {.data = flac_frame(), .time = i * 4096, .duration = i == 2 ? 1808 : 4096, .key = true}));
        }
        ASSERT_TRUE(muxer->finish(0, finished));
        ASSERT_TRUE(muxer->close());

        const auto bytes = contents(path);
        const auto pages = pages_of(bytes);
        EXPECT_EQ(pages[0].size, 79uz);
        EXPECT_EQ(pages.back().granule, 10'000);

        const auto opened_file = opened(bytes);
        const auto& read_stream = std::get<media::audio_stream>(opened_file.tracks()[0].stream);
        EXPECT_EQ(read_stream.config, finished.config);
        EXPECT_EQ(read_stream.duration, 10'000);
        auto reader = first_track(opened_file);
        EXPECT_EQ(times_of(all_packets(reader)), (std::vector<media::ticks>{0, 4096, 8192}));
    }

    TEST(media_ogg, refuses_what_an_ogg_file_cant_hold_and_says_why) {
        auto encoder = media::opus::encoder::make({.rate = 48'000, .channels = media::mono}, {});
        ASSERT_TRUE(encoder);
        const auto opus = encoder->stream();
        const auto path = scratch() / "ogg_refused.opus";
        const auto create =
            [&](std::span<const media::track_info> tracks) -> std::expected<ogg::writer, rei::error> {
            auto sink = media::file_sink::create(path);
            EXPECT_TRUE(sink);
            return ogg::create(*std::move(sink), tracks);
        };

        const auto two = std::vector<media::track_info>{{.stream = opus}, {.stream = opus}};
        EXPECT_TRUE(has_error(create(two), media::error_code::not_supported, "one track"));
        auto vorbis = opus;
        vorbis.codec = "vorbis";
        EXPECT_TRUE(has_error(create(std::vector<media::track_info>{{.stream = vorbis}}),
                              media::error_code::not_supported, "not vorbis"));
        auto slow = opus;
        slow.time_base = {.numerator = 1, .denominator = 1000};
        EXPECT_TRUE(has_error(create(std::vector<media::track_info>{{.stream = slow}}),
                              media::error_code::invalid_argument, "1/1000"));

        auto block = std::vector<float>(960);
        auto data = std::vector<std::byte>{};
        ASSERT_TRUE(encoder->encode(block, data));
        auto writer = create(std::vector<media::track_info>{{.stream = opus}});
        ASSERT_TRUE(writer) << writer.error();
        EXPECT_TRUE(has_error(writer->write({.data = data, .time = 0}, 0),
                              media::error_code::invalid_argument, "puts it at -312"));
        ASSERT_TRUE(writer->write({.data = data, .time = -312}, 0));
        EXPECT_TRUE(has_error(writer->write({.data = data, .time = 0}, 0),
                              media::error_code::invalid_argument,
                              "overlaps the one before it, which ends at 648"));
        ASSERT_TRUE(writer->write({.data = data, .time = 648, .duration = 900}, 0));
        EXPECT_TRUE(has_error(writer->write({.data = data, .time = 1608}, 0),
                              media::error_code::invalid_argument, "last packet"));
        auto changed = opus;
        changed.config[18] = std::byte{1};
        writer->describe(0, changed);
        EXPECT_TRUE(has_error(writer->close(), media::error_code::not_supported, "OpusHead"));
        EXPECT_TRUE(has_error(writer->write({.data = data, .time = 648}, 0),
                              media::error_code::invalid_argument, "closed"));
    }
} // namespace rei::media::tests
