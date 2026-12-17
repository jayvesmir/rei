#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/tracks.hpp"
#include "rei/media/video/mp4.hpp"

namespace rei::media::tests {
    namespace {
        using demuxer = media::basic_demuxer<media::mp4>;

        struct sound_trak {
            std::string handler{"soun"};
            std::vector<std::byte> entry;
            std::uint32_t timescale{48'000};
            std::vector<std::uint32_t> stts{4, 1024};
            std::uint32_t count{4};
            std::uint32_t size{10};
            std::uint32_t chunks{1};
            std::vector<std::byte> edts;
        };

        auto field(std::uint64_t value, std::size_t width) -> std::vector<std::byte> {
            auto bytes = std::vector<std::byte>(width);
            for (auto i = 0uz; i < width; i++) {
                bytes[width - 1 - i] = static_cast<std::byte>(value >> (8 * i));
            }

            return bytes;
        }

        auto words(std::initializer_list<std::uint32_t> values) -> std::vector<std::byte> {
            auto bytes = std::vector<std::byte>{};
            for (const auto value : values) {
                bytes.append_range(field(value, 4));
            }

            return bytes;
        }

        auto text(std::string_view value) -> std::vector<std::byte> {
            return std::as_bytes(std::span{value}) | std::ranges::to<std::vector>();
        }

        auto joined(std::initializer_list<std::vector<std::byte>> parts) -> std::vector<std::byte> {
            auto bytes = std::vector<std::byte>{};
            for (const auto& part : parts) {
                bytes.append_range(part);
            }

            return bytes;
        }

        auto box(std::string_view type, std::initializer_list<std::vector<std::byte>> parts)
            -> std::vector<std::byte> {
            const auto payload = joined(parts);
            return joined({field(payload.size() + 8, 4), text(type), payload});
        }

        auto descriptor(std::uint8_t tag, std::initializer_list<std::vector<std::byte>> parts)
            -> std::vector<std::byte> {
            const auto payload = joined(parts);
            return joined({field(tag, 1), field(payload.size(), 1), payload});
        }

        auto sound_fields(std::uint32_t channels, std::uint32_t bits, std::uint32_t rate)
            -> std::vector<std::byte> {
            const auto reference = joined({field(0, 6), field(1, 2), field(0, 8)});
            const auto format = joined({field(channels, 2), field(bits, 2), field(0, 4)});
            return joined({reference, format, field(std::uint64_t{rate} << 16, 4)});
        }

        auto aac_entry() -> std::vector<std::byte> {
            const auto specific = descriptor(5, {field(0x1190, 2)});
            const auto rates = joined({field(0, 3), words({0, 0})});
            const auto config = descriptor(4, {field(0x40, 1), field(0x15, 1), rates, specific});
            const auto stream =
                descriptor(3, {field(1, 2), field(0, 1), config, descriptor(6, {field(2, 1)})});
            return box("mp4a", {sound_fields(2, 16, 48'000), box("esds", {words({0}), stream})});
        }

        auto edits(std::initializer_list<std::array<std::uint32_t, 3>> entries) -> std::vector<std::byte> {
            auto table = words({0, static_cast<std::uint32_t>(entries.size())});
            for (const auto& entry : entries) {
                table.append_range(words({entry[0], entry[1], entry[2]}));
            }

            return box("edts", {box("elst", {table})});
        }

        auto movie(std::uint32_t movie_timescale, std::span<const sound_trak> traks,
                   const std::vector<std::byte>& mvex = {}) -> std::vector<std::byte> {
            auto largest = std::uint64_t{};
            for (const auto& trak : traks) {
                largest = std::max(largest, std::uint64_t{trak.count} * trak.size);
            }

            auto bytes = box("ftyp", {text("isom"), words({0x200}), text("isom")});
            bytes.append_range(box("mdat", {std::vector<std::byte>(largest, std::byte{0x5a})}));

            auto moov = box("mvhd", {words({0, 0, 0, movie_timescale, 0})});
            for (auto i = 0uz; i < traks.size(); i++) {
                const auto& trak = traks[i];
                auto stts = words({0, static_cast<std::uint32_t>(trak.stts.size() / 2)});
                for (const auto value : trak.stts) {
                    stts.append_range(field(value, 4));
                }

                auto offsets = words({0, trak.chunks});
                const auto per_chunk = trak.count / trak.chunks;
                for (auto chunk = 0U; chunk < trak.chunks; chunk++) {
                    offsets.append_range(field(28 + (std::uint64_t{chunk} * per_chunk * trak.size), 4));
                }

                const auto stbl = box("stbl", {
                                                  box("stsd", {words({0, 1}), trak.entry}),
                                                  box("stts", {stts}),
                                                  box("stsz", {words({0, trak.size, trak.count})}),
                                                  box("stsc", {words({0, 1, 1, per_chunk, 1})}),
                                                  box("stco", {offsets}),
                                              });
                const auto mdhd = box("mdhd", {words({0, 0, 0, trak.timescale, 0, 0x55c40000})});
                const auto name = joined({text("named"), field(0, 1)});
                const auto hdlr = box("hdlr", {words({0, 0}), text(trak.handler), words({0, 0, 0}), name});
                const auto mdia = box("mdia", {mdhd, hdlr, box("minf", {stbl})});
                const auto tkhd = box("tkhd", {words({3, 0, 0, static_cast<std::uint32_t>(i + 1), 0})});
                moov.append_range(box("trak", {tkhd, trak.edts, mdia}));
            }

            moov.append_range(mvex);
            bytes.append_range(box("moov", {moov}));
            return bytes;
        }

        auto pcm_entry(std::uint32_t rate) -> std::vector<std::byte> {
            return box("ipcm",
                       {sound_fields(1, 16, rate), box("pcmC", {words({0}), field(1, 1), field(16, 1)})});
        }

        auto written(std::string_view name, std::span<const std::byte> bytes) -> std::filesystem::path {
            const auto path = scratch() / name;
            auto out = std::ofstream{path, std::ios::binary};
            out.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
            return path;
        }

        auto drained(demuxer::audio_track& track) -> std::vector<media::packet> {
            auto packets = std::vector<media::packet>{};
            while (true) {
                auto packet = track.read();
                EXPECT_TRUE(packet) << packet.error();
                if (!packet || !*packet) {
                    return packets;
                }

                packets.push_back(**std::move(packet));
            }
        }

        auto drained(demuxer::video_track& track) -> std::vector<media::packet> {
            auto packets = std::vector<media::packet>{};
            while (true) {
                auto packet = track.read();
                EXPECT_TRUE(packet) << packet.error();
                if (!packet || !*packet) {
                    return packets;
                }

                packets.push_back(**std::move(packet));
            }
        }

        auto sound_of(const std::filesystem::path& file, std::size_t track) -> std::vector<media::packet> {
            auto opened = demuxer::open(file);
            EXPECT_TRUE(opened) << opened.error();
            auto sound = opened->audio(track);
            EXPECT_TRUE(sound) << sound.error();
            return sound ? drained(*sound) : std::vector<media::packet>{};
        }

        auto bytes_of(std::span<const media::packet> packets) -> std::vector<std::byte> {
            auto bytes = std::vector<std::byte>{};
            for (const auto& packet : packets) {
                bytes.append_range(packet.data);
            }

            return bytes;
        }

        auto packets_of(const demuxer& file, std::size_t track) -> std::vector<media::packet> {
            if (std::holds_alternative<media::video_stream>(file.tracks()[track].stream)) {
                auto picture = file.video(track);
                EXPECT_TRUE(picture) << picture.error();
                return picture ? drained(*picture) : std::vector<media::packet>{};
            }

            auto sound = file.audio(track);
            EXPECT_TRUE(sound) << sound.error();
            return sound ? drained(*sound) : std::vector<media::packet>{};
        }

        template <typename ContainerType>
        auto copied(const std::filesystem::path& source, std::string_view name) -> std::filesystem::path {
            const auto path = scratch() / name;
            auto opened = demuxer::open(source);
            EXPECT_TRUE(opened) << opened.error();
            if (!opened) {
                return path;
            }

            auto muxer = media::basic_muxer<ContainerType>::create(path, opened->tracks());
            EXPECT_TRUE(muxer) << muxer.error();
            for (auto i = 0uz; muxer && i < opened->tracks().size(); i++) {
                for (const auto& packet : packets_of(*opened, i)) {
                    const auto put = muxer->write(packet, i);
                    EXPECT_TRUE(put) << put.error();
                }
            }
            if (muxer) {
                const auto closed = muxer->close();
                EXPECT_TRUE(closed) << closed.error();
            }

            return path;
        }

        auto expect_same_track(const demuxer& before, std::size_t source, const demuxer& after,
                               std::size_t copy) -> void {
            const auto& left = before.tracks()[source];
            const auto& right = after.tracks()[copy];
            EXPECT_EQ(left.name, right.name);
            EXPECT_EQ(left.language, right.language);
            EXPECT_EQ(left.preferred, right.preferred);
            ASSERT_EQ(left.stream.index(), right.stream.index());
            if (std::holds_alternative<media::audio_stream>(left.stream)) {
                const auto& sound = std::get<media::audio_stream>(left.stream);
                const auto& copied_sound = std::get<media::audio_stream>(right.stream);
                EXPECT_EQ(sound.codec, copied_sound.codec);
                EXPECT_EQ(sound.config, copied_sound.config);
                EXPECT_EQ(sound.sound, copied_sound.sound);
                EXPECT_EQ(sound.depth, copied_sound.depth);
                EXPECT_EQ(sound.priming, copied_sound.priming);
                EXPECT_EQ(sound.preroll, copied_sound.preroll);
                EXPECT_EQ(sound.duration, copied_sound.duration);
            }

            const auto expected = packets_of(before, source);
            const auto actual = packets_of(after, copy);
            ASSERT_EQ(expected.size(), actual.size());
            for (auto k = 0uz; k < expected.size(); k++) {
                SCOPED_TRACE(k);
                EXPECT_EQ(expected[k].time, actual[k].time);
                EXPECT_EQ(expected[k].decode_time, actual[k].decode_time);
                EXPECT_EQ(expected[k].duration, actual[k].duration);
                EXPECT_EQ(expected[k].key, actual[k].key);
                EXPECT_EQ(expected[k].data, actual[k].data);
            }
        }

        auto expect_same(const std::filesystem::path& source, const std::filesystem::path& copy) -> void {
            auto before = demuxer::open(source);
            auto after = demuxer::open(copy);
            ASSERT_TRUE(before) << before.error();
            ASSERT_TRUE(after) << after.error();
            ASSERT_EQ(before->tracks().size(), after->tracks().size());
            for (auto i = 0uz; i < before->tracks().size(); i++) {
                SCOPED_TRACE(i);
                expect_same_track(*before, i, *after, i);
            }
        }

        template <typename ContainerType>
        auto expect_kept_beside_a_picture(const std::filesystem::path& source, std::string_view name)
            -> void {
            auto picture = demuxer::open(sound_fixture("mp4_picture_and_sound.mp4"));
            auto sound = demuxer::open(source);
            ASSERT_TRUE(picture) << picture.error();
            ASSERT_TRUE(sound) << sound.error();

            const auto path = scratch() / name;
            const auto tracks = std::vector<media::track_info>{picture->tracks()[0], sound->tracks()[0]};
            auto muxer = media::basic_muxer<ContainerType>::create(path, tracks);
            ASSERT_TRUE(muxer) << muxer.error();
            for (const auto& packet : packets_of(*picture, 0)) {
                ASSERT_TRUE(muxer->write(packet, 0));
            }
            for (const auto& packet : packets_of(*sound, 0)) {
                ASSERT_TRUE(muxer->write(packet, 1));
            }
            ASSERT_TRUE(muxer->close());

            auto both = demuxer::open(path);
            ASSERT_TRUE(both) << both.error();
            ASSERT_EQ(both->tracks().size(), 2uz);
            expect_same_track(*picture, 0, *both, 0);
            expect_same_track(*sound, 0, *both, 1);
        }

        auto file_bytes(const std::filesystem::path& file) -> std::vector<std::byte> {
            auto stream = std::ifstream{file, std::ios::binary};
            const auto bytes = std::vector<char>{std::istreambuf_iterator<char>{stream}, {}};
            return std::as_bytes(std::span{bytes}) | std::ranges::to<std::vector>();
        }

        auto boxes_in(std::span<const std::byte> data)
            -> std::vector<std::pair<std::string, std::span<const std::byte>>> {
            auto found = std::vector<std::pair<std::string, std::span<const std::byte>>>{};
            for (auto at = 0uz; at + 8 <= data.size();) {
                const auto size =
                    static_cast<std::size_t>((std::to_integer<std::uint32_t>(data[at]) << 24) |
                                             (std::to_integer<std::uint32_t>(data[at + 1]) << 16) |
                                             (std::to_integer<std::uint32_t>(data[at + 2]) << 8) |
                                             std::to_integer<std::uint32_t>(data[at + 3]));
                if (size < 8 || size > data.size() - at) {
                    break;
                }

                const auto type = data.subspan(at + 4, 4);
                found.emplace_back(std::string{reinterpret_cast<const char*>(type.data()), 4},
                                   data.subspan(at + 8, size - 8));
                at += size;
            }

            return found;
        }

        auto named(std::span<const std::pair<std::string, std::span<const std::byte>>> boxes,
                   std::string_view type) -> std::vector<std::span<const std::byte>> {
            return boxes |
                   std::views::filter([&](const auto& found) -> bool { return found.first == type; }) |
                   std::views::values | std::ranges::to<std::vector>();
        }

        auto track_headers(const std::filesystem::path& file)
            -> std::vector<std::pair<std::uint32_t, std::uint32_t>> {
            auto stream = std::ifstream{file, std::ios::binary};
            const auto bytes = std::vector<char>{std::istreambuf_iterator<char>{stream}, {}};
            const auto type = std::string_view{"tkhd"};
            auto headers = std::vector<std::pair<std::uint32_t, std::uint32_t>>{};
            for (auto at = std::ranges::search(bytes, type).begin(); at != bytes.end();
                 at = std::ranges::search(std::ranges::subrange(at + 1, bytes.end()), type).begin()) {
                const auto start = static_cast<std::size_t>(at - bytes.begin()) + 4;
                const auto byte = [&](std::size_t offset) -> std::uint32_t {
                    return static_cast<std::uint8_t>(bytes[start + offset]);
                };
                headers.emplace_back(byte(3), (byte(34) << 8) | byte(35));
            }

            return headers;
        }

        template <typename ContainerType> auto expect_edits_kept(std::string_view name) -> void {
            auto opened = demuxer::open(sound_fixture("mp4_aac.m4a"));
            ASSERT_TRUE(opened) << opened.error();
            const auto packets = packets_of(*opened, 0);
            auto tracks = std::vector<media::track_info>(2, opened->tracks()[0]);
            tracks[0].name = "Main";
            tracks[0].language = "en-US";
            tracks[1].name = "Late";
            tracks[1].language = "deu";
            tracks[1].preferred = false;

            const auto path = scratch() / name;
            auto muxer = media::basic_muxer<ContainerType>::create(path, tracks);
            ASSERT_TRUE(muxer) << muxer.error();
            for (auto i = 0uz; i < packets.size(); i++) {
                auto late = packets[i];
                late.time += 2000;
                if (i + 1 == packets.size()) {
                    late.duration = 100;
                }

                ASSERT_TRUE(muxer->write(packets[i], 0));
                ASSERT_TRUE(muxer->write(late, 1));
            }
            ASSERT_TRUE(muxer->close());

            auto reopened = demuxer::open(path);
            ASSERT_TRUE(reopened) << reopened.error();
            ASSERT_EQ(reopened->tracks().size(), 2uz);
            EXPECT_EQ(reopened->tracks()[0].name, "Main");
            EXPECT_EQ(reopened->tracks()[0].language, "en-US");
            EXPECT_TRUE(reopened->tracks()[0].preferred);
            EXPECT_EQ(reopened->tracks()[1].name, "Late");
            EXPECT_EQ(reopened->tracks()[1].language, "deu");
            EXPECT_FALSE(reopened->tracks()[1].preferred);

            const auto first = packets_of(*reopened, 0);
            ASSERT_EQ(first.size(), packets.size());
            EXPECT_EQ(first.front().time, -1024);
            EXPECT_EQ(first.back().duration, packets.back().duration);

            const auto& late = std::get<media::audio_stream>(reopened->tracks()[1].stream);
            EXPECT_EQ(late.priming, 0);
            EXPECT_EQ(late.duration, packets.back().time + 2000 + 100);
            const auto second = packets_of(*reopened, 1);
            ASSERT_EQ(second.size(), packets.size());
            for (auto i = 0uz; i < packets.size(); i++) {
                EXPECT_EQ(second[i].time, packets[i].time + 2000);
                EXPECT_EQ(second[i].data, packets[i].data);
            }
            EXPECT_EQ(second.back().duration, 100);
        }
    } // namespace

    TEST(media_mp4_sound, reads_every_codec_in_mp4_and_quicktime_with_the_times_ffmpeg_gives) {
        using expected_track =
            std::tuple<std::string_view, std::string_view, std::uint32_t, media::channel_layout,
                       std::optional<std::uint8_t>, std::size_t, media::ticks, media::ticks, std::size_t>;
        constexpr auto hexagonal = media::channel_layout{.count = 6, .speakers = 0x137};
        const auto expected = std::to_array<expected_track>({
            {"mp4_aac.m4a", "aac", 48'000, media::stereo, std::nullopt, 5, 1024, 4800, 6},
            {"mp4_aac_program.m4a", "aac", 48'000, hexagonal, std::nullopt, 26, 1024, 4800, 6},
            {"mp4_aac.mov", "aac", 48'000, media::stereo, std::nullopt, 5, 1024, 4800, 6},
            {"mp4_opus.mp4", "opus", 48'000, media::stereo, std::nullopt, 19, 312, 4800, 6},
            {"mp4_flac.mp4", "flac", 48'000, media::stereo, 16, 34, 0, 4800, 5},
            {"mp4_mp3.mp4", "mp3", 44'100, media::stereo, std::nullopt, 0, 1105, 4410, 5},
            {"mp4_mp2.mp4", "mp2", 48'000, media::stereo, std::nullopt, 0, 481, 4800, 5},
            {"mp4_ac3.mp4", "ac3", 48'000, {.count = 6, .speakers = 0x60f}, std::nullopt, 3, 256, 4800, 4},
            {"mp4_eac3.mp4", "eac3", 48'000, media::stereo, std::nullopt, 5, 256, 4800, 4},
            {"mp4_alac.m4a", "alac", 48'000, media::stereo, 16, 24, 0, 4800, 2},
            {"mp4_ipcm.mp4", "pcm_s24le", 48'000, {.count = 6, .speakers = 0x3f}, 24, 0, 0, 2400, 3},
            {"mp4_fpcm.mp4", "pcm_f32le", 96'000, media::mono, 32, 0, 0, 4800, 5},
            {"mp4_sowt.mov", "pcm_s16le", 48'000, media::stereo, 16, 0, 0, 4800, 5},
            {"mp4_in24.mov", "pcm_s24le", 48'000, media::mono, 24, 0, 0, 4800, 5},
            {"mp4_raw.mov", "pcm_u8", 48'000, media::mono, 8, 0, 0, 4800, 5},
            {"mp4_lpcm.mov", "pcm_s16le", 48'000, {.count = 6, .speakers = 0x3f}, 16, 0, 0, 2400, 3},
        });
        for (const auto& [file, codec, rate, channels, depth, config, priming, duration, count] : expected) {
            SCOPED_TRACE(file);
            auto opened = demuxer::open(sound_fixture(file));
            ASSERT_TRUE(opened) << opened.error();
            ASSERT_EQ(opened->tracks().size(), 1uz);

            auto track = opened->audio();
            ASSERT_TRUE(track) << track.error();
            const auto& stream = track->stream();
            EXPECT_EQ(stream.codec, codec);
            EXPECT_EQ(stream.sound.rate, rate);
            EXPECT_EQ(stream.sound.channels, channels);
            EXPECT_EQ(stream.depth, depth);
            EXPECT_EQ(stream.config.size(), config);
            EXPECT_EQ(stream.time_base.denominator, rate);
            EXPECT_EQ(stream.priming, priming);
            EXPECT_EQ(stream.duration, duration);

            const auto packets = drained(*track);
            ASSERT_EQ(packets.size(), count);
            EXPECT_EQ(packets.front().time, -priming);
            EXPECT_EQ(packets.back().time + packets.back().duration.value_or(0), duration);
            for (auto i = 0uz; i < packets.size(); i++) {
                EXPECT_TRUE(packets[i].key);
                EXPECT_FALSE(packets[i].decode_time);
                if (i > 0) {
                    EXPECT_EQ(packets[i].time, packets[i - 1].time + *packets[i - 1].duration);
                }
            }
        }

        auto pcm = demuxer::open(sound_fixture("mp4_sowt.mov"));
        ASSERT_TRUE(pcm) << pcm.error();
        auto track = pcm->audio();
        ASSERT_TRUE(track) << track.error();
        ASSERT_TRUE(track->seek(2000));
        const auto landed = track->read();
        ASSERT_TRUE(landed && *landed);
        EXPECT_EQ((*landed)->time, 1024);
        EXPECT_EQ((*landed)->data.size(), 4096uz);
    }

    TEST(media_mp4_sound,
         lists_picture_and_sound_tracks_in_file_order_with_their_names_languages_and_choice) {
        auto opened = demuxer::open(sound_fixture("mp4_picture_and_sound.mp4"));
        ASSERT_TRUE(opened) << opened.error();

        const auto tracks = opened->tracks();
        ASSERT_EQ(tracks.size(), 3uz);
        EXPECT_TRUE(std::holds_alternative<media::video_stream>(tracks[0].stream));
        EXPECT_EQ(std::get<media::audio_stream>(tracks[1].stream).codec, "aac");
        EXPECT_EQ(tracks[1].name, "Main");
        EXPECT_EQ(tracks[1].language, "eng");
        EXPECT_TRUE(tracks[1].preferred);
        EXPECT_EQ(std::get<media::audio_stream>(tracks[2].stream).codec, "opus");
        EXPECT_EQ(tracks[2].name, "Commentary");
        EXPECT_EQ(tracks[2].language, "deu");
        EXPECT_FALSE(tracks[2].preferred);

        auto chosen = opened->audio();
        ASSERT_TRUE(chosen) << chosen.error();
        EXPECT_EQ(chosen->stream().codec, "aac");
        ASSERT_TRUE(chosen->seek(5000));
        const auto landed = chosen->read();
        ASSERT_TRUE(landed && *landed);
        EXPECT_EQ((*landed)->time, 3072);

        auto picture = opened->video();
        ASSERT_TRUE(picture) << picture.error();
        EXPECT_EQ(drained(*picture).size(), 5uz);
        EXPECT_EQ(sound_of(sound_fixture("mp4_picture_and_sound.mp4"), 2).size(), 11uz);
    }

    TEST(media_mp4_sound,
         reads_fragments_of_several_tracks_whether_a_traf_names_its_data_or_follows_the_one_before) {
        const auto plain = sound_fixture("mp4_picture_and_sound.mp4");
        for (const auto* const name : {"mp4_fragments.mp4", "mp4_fragments_in_a_row.mp4"}) {
            SCOPED_TRACE(name);
            auto fragmented = demuxer::open(sound_fixture(name));
            ASSERT_TRUE(fragmented) << fragmented.error();
            ASSERT_EQ(fragmented->tracks().size(), 3uz);
            EXPECT_EQ(fragmented->tracks()[2].language, "deu");

            auto picture = fragmented->video();
            auto original = demuxer::open(plain).and_then(
                [](const demuxer& file) -> std::expected<demuxer::video_track, rei::error> {
                    return file.video();
                });
            ASSERT_TRUE(picture && original);
            const auto pictures = drained(*picture);
            const auto originals = drained(*original);
            EXPECT_EQ(pictures.size(), originals.size());
            EXPECT_EQ(bytes_of(pictures), bytes_of(originals));

            for (const auto track : {1uz, 2uz}) {
                const auto sounds = sound_of(sound_fixture(name), track);
                EXPECT_EQ(bytes_of(sounds), bytes_of(sound_of(plain, track)));
                EXPECT_EQ(sounds.front().time, 0);
            }
        }

        EXPECT_EQ(bytes_of(sound_of(sound_fixture("mp4_pcm_fragments.mp4"), 0)),
                  bytes_of(sound_of(sound_fixture("mp4_sowt.mov"), 0)));
    }

    TEST(media_mp4_sound,
         follows_an_edit_list_from_its_delay_to_its_end_and_refuses_what_it_cant_follow_by_name) {
        const auto aac_with = [](std::vector<std::byte> edts) -> std::filesystem::path {
            const auto traks = std::array{sound_trak{.entry = aac_entry(), .edts = std::move(edts)}};
            return written("edited.mp4", movie(1000, traks));
        };

        const auto whole = edits({{1000, 0xffffffff, 0x10000}, {50, 1024, 0x10000}});
        const auto split = edits({{1000, 0xffffffff, 0x10000}, {25, 1024, 0x10000}, {25, 2224, 0x10000}});
        for (const auto& edited : {whole, split}) {
            auto opened = demuxer::open(aac_with(edited));
            ASSERT_TRUE(opened) << opened.error();
            auto track = opened->audio();
            ASSERT_TRUE(track) << track.error();
            EXPECT_EQ(track->stream().priming, 0);
            EXPECT_EQ(track->stream().duration, 50'400);

            const auto packets = drained(*track);
            ASSERT_EQ(packets.size(), 3uz);
            EXPECT_EQ(packets.front().time, 48'000);
            EXPECT_EQ(packets.front().duration, 1024);
            EXPECT_EQ(packets.back().time, 50'048);
            EXPECT_EQ(packets.back().duration, 352);
        }

        EXPECT_TRUE(has_error(
            demuxer::open(aac_with(edits({{50, 1024, 0x10000}, {50, 9000, 0x10000}})))
                .and_then([](const demuxer& file) -> std::expected<demuxer::audio_track, rei::error> {
                    return file.audio();
                }),
            media::error_code::not_supported, "the elst box jumps from media time 3424 to 9000"));
        EXPECT_TRUE(has_error(
            demuxer::open(aac_with(edits({{50, 1024, 0x20000}})))
                .and_then([](const demuxer& file) -> std::expected<demuxer::audio_track, rei::error> {
                    return file.audio();
                }),
            media::error_code::not_supported, "plays the sound at 131072/65536 of its speed"));
    }

    TEST(media_mp4_sound, converts_another_timescale_to_the_sample_rate_and_says_by_how_much) {
        const auto traks =
            std::array{sound_trak{.entry = aac_entry(), .timescale = 1000, .stts = {3, 21, 1, 22}}};
        const auto file = written("milliseconds.mp4", movie(1000, traks));

        auto source = media::file_source::open(file);
        ASSERT_TRUE(source) << source.error();
        auto opened = media::mp4::open(*std::move(source));
        ASSERT_TRUE(opened) << opened.error();
        auto reader = opened->track(0);
        ASSERT_TRUE(reader) << reader.error();
        EXPECT_EQ(reader->rounding(), 48);

        const auto packets = sound_of(file, 0);
        EXPECT_EQ(packets | std::views::transform(&media::packet::time) | std::ranges::to<std::vector>(),
                  (std::vector<media::ticks>{0, 1024, 2048, 3072}));
    }

    TEST(media_mp4_sound, lists_a_sound_track_it_cant_read_and_says_why_when_it_is_asked_for) {
        const auto traks = std::array{
            sound_trak{.entry = box("samr", {sound_fields(1, 16, 8000)}), .timescale = 8000},
            sound_trak{.handler = "text", .entry = box("tx3g", {field(0, 8)})},
            sound_trak{.entry = aac_entry()},
        };
        auto opened = demuxer::open(written("unknown.mp4", movie(1000, traks)));
        ASSERT_TRUE(opened) << opened.error();
        ASSERT_EQ(opened->tracks().size(), 2uz);
        EXPECT_EQ(std::get<media::audio_stream>(opened->tracks()[0].stream).codec, "samr");
        EXPECT_EQ(opened->tracks()[0].name, "named");
        EXPECT_TRUE(has_error(opened->audio(0), media::error_code::not_supported,
                              "in track 0, the sound track's sample entry is samr, which rei doesn't read"));

        auto readable = opened->audio();
        ASSERT_TRUE(readable) << readable.error();
        EXPECT_EQ(readable->stream().codec, "aac");
        EXPECT_EQ(drained(*readable).size(), 4uz);
    }

    TEST(media_mp4_sound, indexes_pcm_by_chunk_so_more_frames_than_rei_indexes_samples_open) {
        constexpr auto frames = 5'000'000U;
        const auto long_trak = sound_trak{
            .entry = box("raw ", {sound_fields(1, 8, 48'000)}),
            .stts = {frames, 1},
            .count = frames,
            .size = 1,
            .chunks = 5,
        };
        const auto traks = std::array{long_trak};
        auto opened = demuxer::open(written("long.mov", movie(48'000, traks)));
        ASSERT_TRUE(opened) << opened.error();
        auto track = opened->audio();
        ASSERT_TRUE(track) << track.error();
        EXPECT_EQ(track->stream().codec, "pcm_u8");
        EXPECT_EQ(track->stream().duration, media::ticks{frames});

        ASSERT_TRUE(track->seek(media::ticks{frames} - 10));
        const auto packets = drained(*track);
        ASSERT_EQ(packets.size(), 1uz);
        EXPECT_EQ(packets.front().time, 4'999'424);
        EXPECT_EQ(packets.front().data.size(), 576uz);
    }

    TEST(media_mp4_sound, copies_every_codec_sample_exact_alone_and_beside_a_picture) {
        const auto names = std::to_array<std::string_view>({
            "mp4_aac.m4a",
            "mp4_aac_program.m4a",
            "mp4_aac.mov",
            "mp4_opus.mp4",
            "mp4_flac.mp4",
            "mp4_mp3.mp4",
            "mp4_mp2.mp4",
            "mp4_ac3.mp4",
            "mp4_eac3.mp4",
            "mp4_alac.m4a",
            "mp4_ipcm.mp4",
            "mp4_fpcm.mp4",
            "mp4_sowt.mov",
            "mp4_in24.mov",
            "mp4_lpcm.mov",
            "mp4_picture_and_sound.mp4",
            "mp4_pcm_fragments.mp4",
        });
        for (const auto name : names) {
            SCOPED_TRACE(name);
            const auto source = sound_fixture(name);
            expect_same(source, copied<media::mp4>(source, "copy.mp4"));
            expect_same(source, copied<media::fragmented_mp4>(source, "fragments.mp4"));
            expect_same(source, copied<media::hybrid_mp4>(source, "hybrid.mp4"));
            expect_kept_beside_a_picture<media::mp4>(source, "beside.mp4");
            expect_kept_beside_a_picture<media::fragmented_mp4>(source, "beside_fragments.mp4");
            expect_kept_beside_a_picture<media::hybrid_mp4>(source, "beside_hybrid.mp4");
        }

        const auto both = sound_fixture("mp4_picture_and_sound.mp4");
        const auto expected = std::vector<std::pair<std::uint32_t, std::uint32_t>>{{3, 0}, {3, 2}, {2, 2}};
        EXPECT_EQ(track_headers(copied<media::mp4>(both, "copy.mp4")), expected)
            << "the two sound tracks share a group, and only the preferred one is enabled";
        EXPECT_EQ(track_headers(copied<media::fragmented_mp4>(both, "fragments.mp4")), expected);
        const auto hybrid = std::vector<std::pair<std::uint32_t, std::uint32_t>>{
            {3, 0}, {3, 2}, {2, 2}, {3, 0}, {3, 2}, {2, 2},
        };
        EXPECT_EQ(track_headers(copied<media::hybrid_mp4>(both, "hybrid.mp4")), hybrid);
    }

    TEST(media_mp4_sound, writes_warm_up_a_late_start_and_a_cut_end_and_names_as_given_in_every_layout) {
        expect_edits_kept<media::mp4>("edits.mp4");
        expect_edits_kept<media::fragmented_mp4>("edits_fragments.mp4");
        expect_edits_kept<media::hybrid_mp4>("edits_hybrid.mp4");
    }

    TEST(media_mp4_sound, refuses_streams_and_packets_mp4_cant_hold_by_name) {
        const auto aac = media::audio_stream{
            .codec = "aac",
            .config = field(0x1190, 2),
            .sound = {.rate = 48'000},
            .time_base = {.numerator = 1, .denominator = 48'000},
        };
        const auto changed = [&](auto change) -> media::audio_stream {
            auto altered = aac;
            change(altered);
            return altered;
        };
        const auto family_3 = joined({
            text("OpusHead"),
            field(0x0104, 2),
            field(0, 2),
            field(0x80bb0000, 4),
            field(0, 2),
            field(0x030202, 3),
            std::vector<std::byte>(32),
        });

        const auto refusals =
            std::to_array<std::tuple<media::audio_stream, media::error_code, std::string_view>>({
                {
                    changed([](media::audio_stream& altered) -> void {
                        altered.codec = "pcm_u8";
                        altered.config.clear();
                    }),
                    media::error_code::not_supported,
                    "the stream's codec is pcm_u8, and MP4's ipcm holds signed samples of 16, 24 or 32 bits",
                },
                {
                    changed([](media::audio_stream& altered) -> void { altered.codec = "vorbis"; }),
                    media::error_code::not_supported,
                    "the stream's codec is \"vorbis\", rei writes aac, mp3, mp2, mp1, opus, flac, ac3, eac3, "
                    "alac and PCM into MP4",
                },
                {
                    changed(
                        [](media::audio_stream& altered) -> void { altered.time_base.denominator = 1000; }),
                    media::error_code::invalid_argument,
                    "the stream's time base is 1/1000, and a sound stream counts its samples, 1/48000",
                },
                {
                    changed([&](media::audio_stream& altered) -> void {
                        altered.codec = "opus";
                        altered.config = family_3;
                        altered.sound.channels = {.count = 4, .speakers = 0};
                    }),
                    media::error_code::not_supported,
                    "the opus stream's channel mapping family is 3, and a dOps box has no room for its "
                    "demixing matrix",
                },
                {
                    changed([](media::audio_stream& altered) -> void { altered.codec = "ac3"; }),
                    media::error_code::invalid_argument,
                    "the ac3 stream's config is 2 bytes, and a dac3 box holds 3",
                },
            });
        const auto path = scratch() / "refused.mp4";
        for (const auto& [refused, code, mentioned] : refusals) {
            EXPECT_TRUE(has_error(media::basic_muxer<media::mp4>::create(path, refused), code, mentioned))
                << mentioned;
        }

        auto named =
            std::vector<media::track_info>{{.stream = aac}, {.stream = aac, .name = std::string{"a\0b", 3}}};
        EXPECT_TRUE(has_error(
            media::basic_muxer<media::mp4>::create(path, named), media::error_code::invalid_argument,
            "in track 1, the track's name holds a NUL byte, which ends an MP4 handler's name"));
        named[1] = {.stream = aac, .language = "en US"};
        EXPECT_TRUE(has_error(media::basic_muxer<media::mp4>::create(path, named),
                              media::error_code::invalid_argument,
                              "in track 1, the track's language \"en US\" isn't a tag"));
        EXPECT_TRUE(
            has_error(media::basic_muxer<media::mp4>::create(path, std::span<const media::track_info>{}),
                      media::error_code::invalid_argument, "an MP4 file needs a track"));

        const auto pcm = changed([](media::audio_stream& altered) -> void {
            altered.codec = "pcm_s16le";
            altered.config.clear();
        });
        const auto tracks = std::vector<media::track_info>{{.stream = aac}, {.stream = pcm}};
        auto sink = media::file_sink::create(path);
        ASSERT_TRUE(sink) << sink.error();
        auto writer = media::mp4::create(*std::move(sink), tracks);
        ASSERT_TRUE(writer) << writer.error();
        const auto packet_refusals = std::to_array<std::tuple<media::packet, std::size_t, std::string_view>>({
            {{.data = std::vector<std::byte>(8)}, 2, "the packet is for track 2, and the file has 2"},
            {
                {.data = std::vector<std::byte>(6)},
                1,
                "in track 1, the packet holds 6 bytes, not a whole number of 4-byte",
            },
            {
                {.data = std::vector<std::byte>(8), .duration = 2000},
                0,
                "in track 0, the packet lasts 2000 samples, more than the 1024 it decodes to",
            },
        });
        for (const auto& [packet, track, mentioned] : packet_refusals) {
            EXPECT_TRUE(
                has_error(writer->write(packet, track), media::error_code::invalid_argument, mentioned))
                << mentioned;
        }

        ASSERT_TRUE(writer->write({.data = std::vector<std::byte>(1024), .time = 0}, 1));
        EXPECT_TRUE(
            has_error(writer->write({.data = std::vector<std::byte>(1024), .time = 300}, 1),
                      media::error_code::invalid_argument,
                      "in track 1, the packet starts at 300 samples, where the PCM packet before it ends at "
                      "256, and MP4 holds PCM frames back to back"));
        ASSERT_TRUE(writer->write({.data = std::vector<std::byte>(8), .time = 0, .duration = 500}, 0));
        EXPECT_TRUE(has_error(
            writer->write({.data = std::vector<std::byte>(8), .time = 1024}, 0),
            media::error_code::invalid_argument,
            "in track 0, the packet before it, at 0 samples, is heard for less than it decodes to"));
        ASSERT_TRUE(writer->write({.data = std::vector<std::byte>(1024), .time = 256}, 1));
        ASSERT_TRUE(writer->close());

        auto reopened = demuxer::open(path);
        ASSERT_TRUE(reopened) << reopened.error();
        const auto cut = packets_of(*reopened, 0);
        ASSERT_EQ(cut.size(), 1uz);
        EXPECT_EQ(cut.front().duration, 500);
        EXPECT_EQ(bytes_of(packets_of(*reopened, 1)).size(), 2048uz);
    }

    TEST(media_mp4_sound, puts_flac_s_final_streaminfo_into_the_dfla_box_also_where_it_is_written_already) {
        auto opened = demuxer::open(sound_fixture("mp4_flac.mp4"));
        ASSERT_TRUE(opened) << opened.error();
        const auto final = std::get<media::audio_stream>(opened->tracks()[0].stream);
        auto early = final;
        std::ranges::fill(std::span{early.config}.subspan(13), std::byte{});
        const auto packets = packets_of(*opened, 0);

        const auto described = [&]<typename ContainerType>(std::string_view name) -> void {
            SCOPED_TRACE(name);
            const auto path = scratch() / name;
            auto muxer = media::basic_muxer<ContainerType>::create(path, early);
            ASSERT_TRUE(muxer) << muxer.error();
            for (const auto offset : {media::ticks{}, media::ticks{96'000}}) {
                for (auto packet : packets) {
                    packet.time += offset;
                    ASSERT_TRUE(muxer->write(packet));
                }
            }
            ASSERT_TRUE(muxer->finish(0, final));
            ASSERT_TRUE(muxer->close());

            auto reopened = demuxer::open(path);
            ASSERT_TRUE(reopened) << reopened.error();
            EXPECT_EQ(std::get<media::audio_stream>(reopened->tracks()[0].stream).config, final.config);
            EXPECT_EQ(packets_of(*reopened, 0).size(), 2 * packets.size());
        };
        described.operator()<media::mp4>("described.mp4");
        described.operator()<media::fragmented_mp4>("described_fragments.mp4");
        described.operator()<media::hybrid_mp4>("described_hybrid.mp4");

        auto fragments = media::basic_muxer<media::fragmented_mp4>::create(scratch() / "early.mp4", early);
        ASSERT_TRUE(fragments) << fragments.error();
        for (const auto offset : {media::ticks{}, media::ticks{96'000}}) {
            for (auto packet : packets) {
                packet.time += offset;
                ASSERT_TRUE(fragments->write(packet));
            }
        }
        ASSERT_TRUE(fragments->close());
        auto unfinished = demuxer::open(scratch() / "early.mp4");
        ASSERT_TRUE(unfinished) << unfinished.error();
        EXPECT_EQ(std::get<media::audio_stream>(unfinished->tracks()[0].stream).config, early.config)
            << "without finish, the STREAMINFO given at create stays";
    }

    TEST(media_mp4_sound, makes_the_dac3_record_of_an_ac3_stream_without_one_from_its_first_packet) {
        auto ac3 = demuxer::open(sound_fixture("mp4_ac3.mp4"));
        auto aac = demuxer::open(sound_fixture("mp4_aac.m4a"));
        ASSERT_TRUE(ac3) << ac3.error();
        ASSERT_TRUE(aac) << aac.error();
        const auto& given = std::get<media::audio_stream>(ac3->tracks()[0].stream);
        auto blank = given;
        blank.config.clear();
        const auto tracks = std::vector<media::track_info>{aac->tracks()[0], {.stream = blank}};
        const auto frames = packets_of(*ac3, 0);
        const auto sound = packets_of(*aac, 0);

        const auto recorded = [&]<typename ContainerType>(std::string_view name) -> void {
            SCOPED_TRACE(name);
            const auto path = scratch() / name;
            auto muxer = media::basic_muxer<ContainerType>::create(path, tracks);
            ASSERT_TRUE(muxer) << muxer.error();
            for (const auto& packet : sound) {
                ASSERT_TRUE(muxer->write(packet, 0));
            }
            for (auto packet : frames) {
                packet.time += 96'000;
                ASSERT_TRUE(muxer->write(packet, 1));
            }
            ASSERT_TRUE(muxer->close());

            auto reopened = demuxer::open(path);
            ASSERT_TRUE(reopened) << reopened.error();
            EXPECT_EQ(std::get<media::audio_stream>(reopened->tracks()[1].stream).config, given.config);
            const auto read = packets_of(*reopened, 1);
            ASSERT_EQ(read.size(), frames.size());
            EXPECT_EQ(read.front().time, frames.front().time + 96'000);
            EXPECT_EQ(read.back().duration, frames.back().duration);
        };
        recorded.operator()<media::mp4>("recorded.mp4");
        recorded.operator()<media::fragmented_mp4>("recorded_fragments.mp4");
        recorded.operator()<media::hybrid_mp4>("recorded_hybrid.mp4");

        const auto path = scratch() / "unrecorded.mp4";
        auto sink = media::file_sink::create(path);
        ASSERT_TRUE(sink) << sink.error();
        auto fragments = media::fragmented_mp4::create(*std::move(sink), std::span{tracks}.subspan(1));
        ASSERT_TRUE(fragments) << fragments.error();
        EXPECT_TRUE(
            has_error(fragments->write({.data = std::vector<std::byte>(8), .time = 0, .duration = 1536}, 0),
                      media::error_code::invalid_argument,
                      "the ac3 stream has no config, and its first packet isn't an AC-3 frame to make "
                      "the dac3 record from"));
        EXPECT_TRUE(
            has_error(fragments->close(), media::error_code::invalid_argument,
                      "the ac3 track has no config and no packet, and its dac3 record is made from the "
                      "first packet"));
        EXPECT_TRUE(has_error(
            media::basic_muxer<media::mp4>::create(path, blank)
                .and_then([](auto&& muxer) -> std::expected<void, rei::error> { return muxer.close(); }),
            media::error_code::invalid_argument, "the ac3 track has no config and no packet"));
    }

    TEST(media_mp4_sound, takes_what_other_writers_leave_out_of_a_sample_entry_from_the_track) {
        const auto fast = std::array{
            sound_trak{.entry = pcm_entry(0), .timescale = 96'000, .stts = {4, 1}, .size = 2},
        };
        auto opened = demuxer::open(written("rate.mp4", movie(1000, fast)));
        ASSERT_TRUE(opened) << opened.error();
        EXPECT_EQ(std::get<media::audio_stream>(opened->tracks()[0].stream).sound.rate, 96'000U);

        auto bytes = file_bytes(sound_fixture("mp4_mp3.mp4"));
        const auto entry = std::ranges::search(bytes, text("mp4a"));
        ASSERT_FALSE(entry.empty());
        const auto channels = entry.begin() + 4 + 16 + 1;
        ASSERT_EQ(*channels, std::byte{2});
        *channels = std::byte{1};
        auto stereo = demuxer::open(written("channels.mp4", bytes));
        ASSERT_TRUE(stereo) << stereo.error();
        EXPECT_EQ(std::get<media::audio_stream>(stereo->tracks()[0].stream).sound.channels, media::stereo);
    }

    TEST(media_mp4_sound, reads_fragmented_pcm_whose_samples_last_longer_than_their_frames) {
        const auto traks = std::array{
            sound_trak{.entry = pcm_entry(48'000), .stts = {5, 1}, .count = 0, .size = 0},
        };
        auto bytes = movie(1000, traks, box("mvex", {box("trex", {words({0, 1, 1, 0, 0, 0})})}));
        const auto traf = [](const std::vector<std::byte>& tfhd,
                             const std::vector<std::byte>& trun) -> std::vector<std::byte> {
            return box("moof", {
                                   box("mfhd", {words({0, 1})}),
                                   box("traf", {box("tfhd", {tfhd}), box("trun", {trun})}),
                               });
        };
        bytes.append_range(traf(words({0x20000, 1}), words({0x300, 2, 150, 200, 50, 100})));
        bytes.append_range(traf(words({0x20018, 1, 80, 60}), words({0, 1})));
        bytes.append_range(box("mdat", {std::vector<std::byte>(500)}));

        const auto file = written("stretched.mp4", bytes);
        const auto packets = sound_of(file, 0);
        ASSERT_EQ(packets.size(), 3uz);
        EXPECT_EQ(packets |
                      std::views::transform(
                          [](const media::packet& packet) -> std::pair<media::ticks, std::size_t> {
                              return {packet.time, packet.data.size()};
                          }) |
                      std::ranges::to<std::vector>(),
                  (std::vector<std::pair<media::ticks, std::size_t>>{{0, 200}, {150, 100}, {200, 60}}));
    }

    TEST(media_mp4_sound, damage_in_one_tracks_fragment_stops_that_track_alone) {
        const auto fixture = sound_fixture("mp4_fragments.mp4");
        auto bytes = file_bytes(fixture);
        auto sound = std::ranges::subrange{std::ranges::find_end(bytes, text("moof")).begin(), bytes.end()};
        for (const auto* const type : {"traf", "traf", "trun"}) {
            sound = {std::ranges::search(sound, text(type)).end(), bytes.end()};
        }
        ASSERT_GT(sound.size(), 8uz);
        std::ranges::fill_n(sound.begin() + 4, 4, std::byte{0xff});

        auto whole = demuxer::open(fixture);
        auto damaged = demuxer::open(written("one_track.mp4", bytes));
        ASSERT_TRUE(whole) << whole.error();
        ASSERT_TRUE(damaged) << damaged.error();
        EXPECT_EQ(bytes_of(packets_of(*damaged, 0)), bytes_of(packets_of(*whole, 0)));
        EXPECT_EQ(bytes_of(packets_of(*damaged, 2)), bytes_of(packets_of(*whole, 2)));

        auto track = damaged->audio(1);
        ASSERT_TRUE(track) << track.error();
        auto before = 0uz;
        auto packet = track->read();
        for (; packet && *packet; packet = track->read()) {
            before++;
        }
        EXPECT_LT(before, packets_of(*whole, 1).size());
        EXPECT_TRUE(
            has_error(packet, media::error_code::invalid_data, "the trun box lists 4294967295 samples"));
    }

    TEST(media_mp4_sound, keeps_the_pictures_of_a_file_whose_sound_ended_before_it_was_heard) {
        auto source = demuxer::open(sound_fixture("mp4_picture_and_sound.mp4"));
        ASSERT_TRUE(source) << source.error();
        const auto pictures = packets_of(*source, 0);
        auto first = packets_of(*source, 1).front();
        ASSERT_LT(first.time, 0);

        const auto path = scratch() / "unheard.mp4";
        auto muxer = media::basic_muxer<media::mp4>::create(path, source->tracks().first(2));
        ASSERT_TRUE(muxer) << muxer.error();
        for (const auto& packet : pictures) {
            ASSERT_TRUE(muxer->write(packet, 0));
        }
        ASSERT_TRUE(muxer->write(first, 1));
        const auto closed = muxer->close();
        ASSERT_TRUE(closed) << closed.error();

        auto copy = demuxer::open(path);
        ASSERT_TRUE(copy) << copy.error();
        EXPECT_EQ(bytes_of(packets_of(*copy, 0)), bytes_of(pictures));
        EXPECT_EQ(std::get<media::audio_stream>(copy->tracks()[1].stream).duration, 0);
    }

    TEST(media_mp4_sound, names_an_mpeg_audio_track_by_its_first_whole_packet) {
        auto opened = demuxer::open(sound_fixture("mp4_mp3.mp4"));
        ASSERT_TRUE(opened) << opened.error();
        auto packets = packets_of(*opened, 0);
        std::ranges::fill(packets.front().data, std::byte{});

        const auto path = scratch() / "damaged_start.mp4";
        auto muxer = media::basic_muxer<media::mp4>::create(path, opened->tracks());
        ASSERT_TRUE(muxer) << muxer.error();
        for (const auto& packet : packets) {
            ASSERT_TRUE(muxer->write(packet));
        }
        ASSERT_TRUE(muxer->close());

        auto reopened = demuxer::open(path);
        ASSERT_TRUE(reopened) << reopened.error();
        EXPECT_EQ(std::get<media::audio_stream>(reopened->tracks()[0].stream).codec, "mp3");
        EXPECT_EQ(packets_of(*reopened, 0).size(), packets.size());
    }

    TEST(media_mp4_sound, fragments_sound_a_second_at_a_time_with_a_traf_for_each_track_and_roll_groups) {
        auto opened = demuxer::open(sound_fixture("mp4_opus.mp4"));
        ASSERT_TRUE(opened) << opened.error();
        const auto opus = packets_of(*opened, 0);
        const auto pcm = media::audio_stream{
            .codec = "pcm_s16le",
            .sound = {.rate = 48'000, .channels = media::mono},
            .depth = 16,
            .time_base = {.numerator = 1, .denominator = 48'000},
        };
        const auto tracks = std::vector<media::track_info>{opened->tracks()[0], {.stream = pcm}};

        auto voice = std::vector<media::packet>{};
        for (auto i = 0uz; i < 125; i++) {
            auto packet = opus[i % (opus.size() - 1)];
            packet.time = opus.front().time + static_cast<media::ticks>(i * 960);
            packet.duration = std::nullopt;
            voice.push_back(std::move(packet));
        }
        auto tone = std::vector<media::packet>{};
        for (auto i = 0uz; i < 117; i++) {
            tone.push_back({
                .data = std::vector<std::byte>(2048, std::byte{static_cast<unsigned char>(i)}),
                .time = static_cast<media::ticks>(i * 1024),
                .key = true,
            });
        }

        const auto path = scratch() / "seconds.mp4";
        auto muxer = media::basic_muxer<media::fragmented_mp4>::create(path, tracks);
        ASSERT_TRUE(muxer) << muxer.error();
        for (const auto& packet : voice) {
            ASSERT_TRUE(muxer->write(packet, 0));
        }
        for (const auto& packet : tone) {
            ASSERT_TRUE(muxer->write(packet, 1));
        }
        ASSERT_TRUE(muxer->close());

        const auto bytes = file_bytes(path);
        const auto top = boxes_in(bytes);
        const auto moofs = named(top, "moof");
        ASSERT_EQ(moofs.size(), 3uz) << "a fragment without a picture is cut a second after its first packet";
        for (const auto moof : moofs) {
            const auto trafs = named(boxes_in(moof), "traf");
            ASSERT_EQ(trafs.size(), 2uz);
            const auto voice_traf = boxes_in(trafs[0]);
            ASSERT_EQ(named(voice_traf, "sgpd").size(), 1uz);
            const auto grouping = named(voice_traf, "sbgp");
            ASSERT_EQ(grouping.size(), 1uz);
            EXPECT_FALSE(std::ranges::search(grouping.front(), field(0x10001, 4)).empty())
                << "the group refers to the traf's own description";
            EXPECT_TRUE(named(boxes_in(trafs[1]), "sgpd").empty());
        }
        const auto mfra = named(top, "mfra");
        ASSERT_EQ(mfra.size(), 1uz);
        EXPECT_EQ(named(boxes_in(mfra.front()), "tfra").size(), 2uz);

        auto reopened = demuxer::open(path);
        ASSERT_TRUE(reopened) << reopened.error();
        const auto read = packets_of(*reopened, 0);
        ASSERT_EQ(read.size(), voice.size());
        for (auto i = 0uz; i < read.size(); i++) {
            EXPECT_EQ(read[i].time, voice[i].time);
            EXPECT_EQ(read[i].data, voice[i].data);
        }
        EXPECT_EQ(bytes_of(packets_of(*reopened, 1)), bytes_of(tone));
        EXPECT_EQ(std::get<media::audio_stream>(reopened->tracks()[1].stream).duration, 117 * 1024);
    }
} // namespace rei::media::tests
