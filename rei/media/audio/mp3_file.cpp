#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/audio/mp3.hpp"
#include "rei/media/audio/mp3_detail.hpp"
#include "rei/media/bytes.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    namespace {
        namespace layer3 = detail::layer3;

        constexpr auto chunk_length = 1uz << 16;
        constexpr auto search_length = std::uint64_t{1} << 16;
        constexpr auto confirming_frames = 4uz;
        constexpr auto resync_frames = 3uz;
        constexpr auto largest_free_frame = 8'192uz;
        constexpr auto most_tags = 16uz;
        constexpr auto id3v1_length = 128uz;
        constexpr auto ape_footer_length = 32uz;
        constexpr auto vbri_offset = 36uz;
        constexpr auto lame_tag_length = 36uz;
        constexpr auto lame_checksum_offset = 34uz;
        constexpr auto lame_name_length = 9uz;
        constexpr auto encoder_name = std::string_view{"LAMErei"};
        constexpr auto most_delay = media::ticks{4'095};
        constexpr auto info_flags = std::uint32_t{0x0f};
        constexpr auto table_entries = 100uz;
        constexpr auto info_fields_length = 4uz + 4 + 4 + 4 + table_entries + 4;
        constexpr auto table_points = 1'024uz;
        constexpr auto most_file_bytes = std::uint64_t{std::numeric_limits<std::uint32_t>::max()};

        struct frame_place {
            std::uint64_t offset;
            std::uint32_t length;
        };

        struct gap {
            std::size_t frame;
            std::uint64_t offset;
            std::uint64_t length;
        };

        struct lame_tag {
            std::uint32_t delay;
            std::uint32_t padding;
        };

        struct info_frame {
            std::optional<std::uint32_t> frames;
            std::optional<lame_tag> lame;
        };

        struct stream_start {
            detail::mp3_header header;
            std::uint32_t free_length{};
        };

        auto tag_checksum(std::span<const std::byte> bytes, std::uint16_t from) noexcept -> std::uint16_t {
            auto crc = std::uint32_t{from};
            for (const auto byte : bytes) {
                crc ^= std::to_integer<std::uint32_t>(byte);
                for (auto i = 0; i < 8; i++) {
                    crc = (crc & 1) != 0 ? (crc >> 1) ^ 0xa001 : crc >> 1;
                }
            }

            return static_cast<std::uint16_t>(crc);
        }

        auto frame_length(const detail::mp3_header& header, std::uint32_t free_length) noexcept
            -> std::uint32_t {
            if (header.size != 0) {
                return header.size;
            }

            if (!header.padding) {
                return free_length;
            }

            return free_length + (header.layer == 1 ? 4U : 1U);
        }

        class window {
          private:
            const media::file_source& m_source;
            std::uint64_t m_end;
            std::uint64_t m_start{};
            std::vector<std::byte> m_bytes;
            std::optional<rei::error> m_failure;

          public:
            window(const media::file_source& source, std::uint64_t end) : m_source(source), m_end(end) {}

            [[nodiscard]] auto end() const noexcept -> std::uint64_t { return m_end; }
            [[nodiscard]] auto failure() const noexcept -> const std::optional<rei::error>& {
                return m_failure;
            }

            auto at(std::uint64_t offset, std::size_t count) -> std::span<const std::byte> {
                if (offset >= m_end || m_failure) {
                    return {};
                }

                const auto wanted = static_cast<std::size_t>(std::min<std::uint64_t>(count, m_end - offset));
                if (offset < m_start || offset + wanted > m_start + m_bytes.size()) {
                    m_bytes.resize(static_cast<std::size_t>(
                        std::min<std::uint64_t>(std::max(chunk_length, wanted), m_end - offset)));
                    const auto read = m_source.read(offset, m_bytes);
                    if (!read) {
                        m_failure = read.error();
                        m_bytes.clear();
                        return {};
                    }

                    m_bytes.resize(*read);
                    m_start = offset;
                }

                const auto from = static_cast<std::size_t>(offset - m_start);
                return std::span{m_bytes}.subspan(from, std::min(wanted, m_bytes.size() - from));
            }

            auto header(std::uint64_t offset) -> std::optional<detail::mp3_header> {
                return detail::read_mp3_header(at(offset, 4));
            }
        };

        enum class file_end : std::uint8_t { after_a_frame, inside_a_frame };

        auto follows(window& bytes, std::uint64_t offset, const stream_start& start, std::size_t wanted,
                     file_end ending) -> bool {
            for (auto i = 0uz; i < wanted; i++) {
                if (offset == bytes.end() ||
                    (ending == file_end::inside_a_frame && offset + 4 > bytes.end())) {
                    return i > 0;
                }

                const auto header = bytes.header(offset);
                if (!header || !layer3::same_stream(start.header, *header)) {
                    return false;
                }

                const auto length = frame_length(*header, start.free_length);
                if (length < layer3::data_offset(*header)) {
                    return false;
                }
                if (offset + length > bytes.end()) {
                    return ending == file_end::inside_a_frame && i > 0;
                }

                offset += length;
            }

            return true;
        }

        auto chain(window& bytes, std::uint64_t offset, std::size_t wanted) -> std::optional<stream_start> {
            const auto header = bytes.header(offset);
            if (!header) {
                return std::nullopt;
            }
            if (header->size != 0) {
                const auto start = stream_start{.header = *header};
                return follows(bytes, offset, start, wanted, file_end::inside_a_frame) ? std::optional{start}
                                                                                       : std::nullopt;
            }

            const auto padding = frame_length(*header, 0);
            for (auto next = offset + layer3::data_offset(*header) + padding;
                 next < offset + largest_free_frame && next < bytes.end(); next++) {
                const auto other = bytes.header(next);
                if (!other || !layer3::same_stream(*header, *other)) {
                    continue;
                }

                const auto start = stream_start{
                    .header = *header,
                    .free_length = static_cast<std::uint32_t>(next - offset - padding),
                };
                if (follows(bytes, offset, start, wanted, file_end::inside_a_frame)) {
                    return start;
                }
            }

            return std::nullopt;
        }

        auto resync(window& bytes, std::uint64_t offset, const stream_start& start) -> std::uint64_t {
            for (; offset + 4 <= bytes.end(); offset++) {
                const auto head = bytes.at(offset, 1);
                if (head.empty()) {
                    return bytes.end();
                }
                if (head[0] == std::byte{0xff} &&
                    follows(bytes, offset, start, resync_frames, file_end::after_a_frame)) {
                    return offset;
                }
            }

            return bytes.end();
        }

        auto carries_tag(const detail::mp3_header& header, std::span<const std::byte> frame) noexcept
            -> bool {
            if (header.layer != 3) {
                return false;
            }

            const auto tag =
                frame.subspan(std::min<std::size_t>(4uz + layer3::side_size(header), frame.size()));
            return detail::begins_with(tag, "Xing") || detail::begins_with(tag, "Info") ||
                   detail::begins_with(frame.subspan(std::min(vbri_offset, frame.size())), "VBRI");
        }

        auto read_info(const detail::mp3_header& header, std::span<const std::byte> frame) -> info_frame {
            const auto vbri = frame.subspan(std::min(vbri_offset, frame.size()));
            if (detail::begins_with(vbri, "VBRI")) {
                return {
                    .frames = vbri.size() >= 18 ? std::optional{detail::big_endian<std::uint32_t>(vbri, 14)}
                                                : std::nullopt,
                    .lame = std::nullopt,
                };
            }

            auto position = 4uz + layer3::side_size(header);
            if (position + 8 > frame.size()) {
                return {};
            }

            const auto flags = detail::big_endian<std::uint32_t>(frame, position + 4);
            position += 8;
            auto read = info_frame{};
            for (const auto [flag, length] : std::to_array<std::pair<std::uint32_t, std::size_t>>({
                     {1, 4},
                     {2, 4},
                     {4, 100},
                     {8, 4},
                 })) {
                if ((flags & flag) == 0) {
                    continue;
                }
                if (position + length > frame.size()) {
                    return read;
                }
                if (flag == 1) {
                    read.frames = detail::big_endian<std::uint32_t>(frame, position);
                }

                position += length;
            }
            if (position + lame_tag_length > frame.size()) {
                return read;
            }

            const auto tag = frame.subspan(position, lame_tag_length);
            const auto stored = detail::big_endian<std::uint16_t>(tag, lame_checksum_offset);
            const auto known = std::ranges::any_of(
                std::to_array<std::string_view>({"LAME", "Lavc", "Lavf"}),
                [&](std::string_view name) -> bool { return detail::begins_with(tag, name); });
            if (!known && (tag[0] == std::byte{} ||
                           tag_checksum(frame.first(position + lame_checksum_offset), 0) != stored)) {
                return read;
            }

            const auto delay_and_padding = static_cast<std::uint32_t>(detail::big_endian(tag.subspan(21, 3)));
            read.lame = lame_tag{.delay = delay_and_padding >> 12, .padding = delay_and_padding & 0xfff};
            return read;
        }

        struct walked {
            std::vector<frame_place> frames;
            std::vector<gap> gaps;
            std::optional<frame_place> cut;
            std::optional<info_frame> info;
        };

        auto walk(window& bytes, std::uint64_t offset, const stream_start& first) -> walked {
            auto made = walked{};
            while (offset < bytes.end()) {
                const auto header = bytes.header(offset);
                const auto length = header ? frame_length(*header, first.free_length) : 0;
                if (header && layer3::same_stream(first.header, *header) &&
                    length >= layer3::data_offset(*header)) {
                    if (offset + length > bytes.end()) {
                        made.cut = frame_place{.offset = offset, .length = length};
                        break;
                    }

                    const auto frame = bytes.at(offset, length);
                    if (frame.size() < length) {
                        break;
                    }
                    if (!carries_tag(*header, frame)) {
                        made.frames.push_back({.offset = offset, .length = length});
                    } else if (made.frames.empty() && made.gaps.empty() && !made.info) {
                        made.info = read_info(*header, frame);
                    }

                    offset += length;
                    continue;
                }

                const auto next = resync(bytes, offset + 1, first);
                if (!made.gaps.empty() && made.gaps.back().frame == made.frames.size()) {
                    made.gaps.back().length = next - made.gaps.back().offset;
                } else {
                    made.gaps.push_back(
                        {.frame = made.frames.size(), .offset = offset, .length = next - offset});
                }

                offset = next;
            }

            return made;
        }

        auto audio_end(const media::file_source& source, std::uint64_t start, std::uint64_t size)
            -> std::expected<std::uint64_t, rei::error> {
            auto end = size;
            for (auto i = 0uz; i < most_tags && end - start >= ape_footer_length; i++) {
                auto tail = std::array<std::byte, id3v1_length>{};
                const auto length =
                    static_cast<std::size_t>(std::min<std::uint64_t>(id3v1_length, end - start));
                const auto read = source.read(end - length, std::span{tail}.first(length));
                if (!read) {
                    return std::unexpected(read.error());
                }
                if (*read < length) {
                    break;
                }

                const auto bytes = std::span{tail}.first(length);
                if (length == id3v1_length && detail::begins_with(bytes, "TAG")) {
                    end -= id3v1_length;
                    continue;
                }

                const auto footer = bytes.last(ape_footer_length);
                if (!detail::begins_with(footer, "APETAGEX")) {
                    break;
                }

                const auto headed = (detail::little_endian(footer.subspan(20, 4)) & 0x8000'0000U) != 0;
                const auto tag =
                    detail::little_endian(footer.subspan(12, 4)) + (headed ? ape_footer_length : 0);
                if (tag < ape_footer_length || tag > end - start) {
                    break;
                }

                end -= tag;
            }

            return end;
        }

        auto codec_of(const detail::mp3_header& header) -> std::string_view {
            return std::to_array<std::string_view>({"mp1", "mp2", "mp3"})[header.layer - 1];
        }
    } // namespace

    struct mp3::file::state {
        media::file_source source;
        std::vector<media::track_info> tracks;
        std::vector<frame_place> frames;
        std::vector<gap> gaps;
        std::optional<frame_place> cut;
        std::uint64_t end;
        media::ticks samples;
        media::ticks priming;
        media::ticks duration;

        [[nodiscard]] auto gap_before(std::size_t frame) const noexcept -> std::optional<gap> {
            const auto found = std::ranges::lower_bound(gaps, frame, {}, &gap::frame);
            return found != gaps.end() && found->frame == frame ? std::optional{*found} : std::nullopt;
        }
    };

    struct mp3::reader::state {
        std::shared_ptr<const mp3::file::state> file;
        std::size_t position{};
        std::optional<std::size_t> reported{};
        bool reported_cut{};
    };

    mp3::reader::reader(std::unique_ptr<reader::state> state) noexcept : m_state(std::move(state)) {}
    mp3::reader::reader(reader&& other) noexcept = default;
    auto mp3::reader::operator=(reader&& other) noexcept -> reader& = default;
    mp3::reader::~reader() = default;

    auto mp3::reader::rounding() noexcept -> media::ticks {
        return 0;
    }

    auto mp3::reader::read() -> std::expected<std::optional<media::packet>, rei::error> {
        auto& state = *m_state;
        const auto& file = *state.file;
        if (const auto skipped = file.gap_before(state.position);
            skipped && state.reported != state.position) {
            state.reported = state.position;
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("{} bytes at offset {} aren't MPEG audio and were skipped", skipped->length,
                            skipped->offset),
            });
        }
        if (state.position == file.frames.size()) {
            if (file.cut && !state.reported_cut) {
                state.reported_cut = true;
                return std::unexpected(rei::error{
                    media::error_code::truncated,
                    std::format("the file ends at offset {}, inside the {}-byte frame at offset {}", file.end,
                                file.cut->length, file.cut->offset),
                });
            }

            return std::optional<media::packet>{};
        }

        const auto place = file.frames[state.position];
        auto data = std::vector<std::byte>(place.length);
        const auto read = file.source.read(place.offset, data);
        if (!read) {
            return std::unexpected(read.error());
        }
        if (*read < data.size()) {
            return std::unexpected(rei::error{
                media::error_code::truncated,
                std::format("the file ends inside the {}-byte frame at offset {}", place.length,
                            place.offset),
            });
        }

        const auto time = (static_cast<media::ticks>(state.position) * file.samples) - file.priming;
        auto packet = media::packet{.data = std::move(data), .time = time, .key = true};
        if (time + file.samples > file.duration) {
            packet.duration = std::clamp<media::ticks>(file.duration - time, 0, file.samples);
        }

        state.position++;
        return packet;
    }

    auto mp3::reader::seek(media::ticks time) -> std::expected<void, rei::error> {
        auto& state = *m_state;
        const auto& file = *state.file;
        const auto count = static_cast<media::ticks>(file.frames.size());
        const auto from_start = std::clamp(time, -file.priming, (count * file.samples) - file.priming);
        state.position =
            static_cast<std::size_t>(std::min((from_start + file.priming) / file.samples, count));
        state.reported.reset();
        state.reported_cut = false;
        return {};
    }

    mp3::file::file(std::shared_ptr<const file::state> state) noexcept : m_state(std::move(state)) {}

    auto mp3::file::tracks() const noexcept -> std::span<const media::track_info> {
        return m_state->tracks;
    }

    auto mp3::file::track(std::size_t track) const -> std::expected<mp3::reader, rei::error> {
        if (track >= m_state->tracks.size()) {
            return std::unexpected(detail::wrong_track("audio", track, m_state->tracks));
        }

        return mp3::reader{std::make_unique<reader::state>(reader::state{.file = m_state})};
    }

    auto mp3::matches(std::span<const std::byte> head) noexcept -> bool {
        return detail::read_mp3_header(head).has_value();
    }

    auto mp3::open(media::file_source source) -> std::expected<mp3::file, rei::error> {
        const auto size = source.size();
        if (!size) {
            return std::unexpected(size.error());
        }

        const auto tagged = detail::behind_tags(source);
        if (!tagged) {
            return std::unexpected(tagged.error());
        }

        const auto start = std::min(*tagged, *size);
        const auto end = audio_end(source, start, *size);
        if (!end) {
            return std::unexpected(end.error());
        }

        auto bytes = window{source, *end};
        auto first = std::optional<stream_start>{};
        auto offset = start;
        for (; offset < *end && offset < start + search_length && !bytes.failure(); offset++) {
            first = chain(bytes, offset, confirming_frames);
            if (first) {
                break;
            }
        }
        if (bytes.failure()) {
            return std::unexpected(*bytes.failure());
        }
        if (!first) {
            return std::unexpected(rei::error{
                media::error_code::unknown_format,
                std::format("there are no {} MPEG audio frames in a row in the {} bytes after offset {}",
                            confirming_frames, search_length, start),
            });
        }

        auto walked = walk(bytes, offset, *first);
        if (bytes.failure()) {
            return std::unexpected(*bytes.failure());
        }

        const auto samples = media::ticks{first->header.samples};
        const auto total = static_cast<media::ticks>(walked.frames.size()) * samples;
        auto priming = media::ticks{};
        auto duration = total;
        if (walked.info && walked.info->lame) {
            const auto [delay, padding] = *walked.info->lame;
            priming = media::ticks{delay} + layer3::decoder_delay;
            duration = total - priming;
            if (walked.info->frames == walked.frames.size()) {
                duration = std::min(duration, total - delay - padding);
            }

            duration = std::max<media::ticks>(duration, 0);
        }

        const auto heard = static_cast<std::size_t>((priming + duration + samples - 1) / samples);
        walked.frames.resize(std::min(heard, walked.frames.size()));

        auto stream = media::audio_stream{
            .codec = std::string{codec_of(first->header)},
            .config = {},
            .sound = {.rate = first->header.rate, .channels = detail::named_layout(first->header.channels)},
            .depth = std::nullopt,
            .time_base = {.numerator = 1, .denominator = first->header.rate},
            .priming = priming,
            .preroll = 0,
            .duration = duration,
        };
        stream.preroll = detail::preroll_of(stream);
        return mp3::file{std::make_shared<const mp3::file::state>(mp3::file::state{
            .source = std::move(source),
            .tracks = {media::track_info{.stream = std::move(stream)}},
            .frames = std::move(walked.frames),
            .gaps = std::move(walked.gaps),
            .cut = walked.cut,
            .end = *end,
            .samples = samples,
            .priming = priming,
            .duration = duration,
        })};
    }

    namespace {
        struct info_record {
            std::uint32_t frames{};
            std::uint32_t bytes{};
            std::array<std::uint8_t, table_entries> table{};
            bool constant{true};
            std::optional<lame_tag> lame{};
            std::uint32_t least_bitrate{};
            std::uint16_t music_checksum{};
        };

        auto info_header(detail::mp3_header header) -> detail::mp3_header {
            const auto bitrates = detail::mp3_bitrates(header.version, 3);
            const auto needed = 4 + layer3::side_size(header) + info_fields_length + lame_tag_length;
            const auto size_at = [&](std::size_t index) -> std::uint32_t {
                return header.samples / 8 * bitrates[index] * 1'000 / header.rate;
            };

            auto index = std::max<std::size_t>(header.bitrate_index, 1);
            while (index + 1 < bitrates.size() && size_at(index) < needed) {
                index++;
            }

            header.checksum = false;
            header.padding = false;
            header.mode_extension = 0;
            header.bitrate_index = static_cast<std::uint8_t>(index);
            header.bitrate = bitrates[index] * 1'000;
            header.size = size_at(index);
            return header;
        }

        auto info_bytes(const detail::mp3_header& header, const info_record& record)
            -> std::vector<std::byte> {
            auto frame = std::vector<std::byte>{};
            frame.reserve(header.size);
            frame.append_range(layer3::write_header(header));
            frame.resize(frame.size() + layer3::side_size(header));
            frame.append_range(std::as_bytes(
                std::span{record.constant ? std::string_view{"Info"} : std::string_view{"Xing"}}));
            detail::append_big_endian(frame, info_flags, 4);
            detail::append_big_endian(frame, record.frames, 4);
            detail::append_big_endian(frame, record.bytes, 4);
            frame.append_range(record.table | std::views::transform([](std::uint8_t entry) -> std::byte {
                                   return std::byte{entry};
                               }));
            detail::append_big_endian(frame, 0, 4);

            if (record.lame) {
                const auto start = frame.size();
                frame.append_range(std::as_bytes(std::span{encoder_name}));
                frame.resize(start + lame_name_length);
                frame.push_back(static_cast<std::byte>(record.constant ? 1 : 0));
                frame.resize(frame.size() + 1 + 4 + 2 + 2 + 1);
                frame.push_back(static_cast<std::byte>(std::min(record.least_bitrate / 1'000, 255U)));
                detail::append_big_endian(frame, (record.lame->delay << 12) | record.lame->padding, 3);
                frame.resize(frame.size() + 1 + 1 + 2);
                detail::append_big_endian(frame, record.bytes, 4);
                detail::append_big_endian(frame, record.music_checksum, 2);
                detail::append_big_endian(frame, tag_checksum(frame, 0), 2);
            }

            frame.resize(header.size);
            return frame;
        }
    } // namespace

    struct mp3::writer::state {
        media::file_sink sink;
        std::uint32_t rate;
        std::uint32_t channels;
        std::optional<detail::mp3_header> info{};
        std::optional<lame_tag> lame{};
        std::uint64_t end{};
        std::uint32_t frames{};
        media::ticks next{};
        std::optional<media::ticks> cut{};
        std::uint8_t bitrate_index{};
        bool constant{true};
        std::uint32_t least_bitrate{};
        std::uint16_t music_checksum{};
        std::vector<std::uint64_t> points{};
        std::uint64_t spacing{1};
        bool closed{};
    };

    mp3::writer::writer(std::unique_ptr<writer::state> state) noexcept : m_state(std::move(state)) {}
    mp3::writer::writer(writer&& other) noexcept = default;
    auto mp3::writer::operator=(writer&& other) noexcept -> writer& = default;
    mp3::writer::~writer() = default;

    auto mp3::writer::write(const media::packet& packet, std::size_t track)
        -> std::expected<void, rei::error> {
        auto& current = *m_state;
        if (current.closed) {
            return std::unexpected(
                rei::error{media::error_code::invalid_argument, "the MP3 writer is closed"});
        }
        if (track != 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("an MP3 file holds one track, and the packet is for track {}", track),
            });
        }

        const auto header = detail::read_mp3_header(packet.data);
        if (!header || header->layer != 3) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the packet of {} bytes isn't an MPEG audio layer III frame", packet.data.size()),
            });
        }
        if (header->size == 0) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                "rei writes MP3 frames at the format's bitrates, and the packet is free format",
            });
        }
        if (header->size != packet.data.size()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the packet of {} bytes isn't one whole MP3 frame of {} bytes",
                            packet.data.size(), header->size),
            });
        }
        if (header->rate != current.rate || header->channels != current.channels) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the MP3 frame has {} channels at {} Hz, the stream {} at {} Hz",
                            header->channels, header->rate, current.channels, current.rate),
            });
        }
        if (current.cut) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "an MP3 frame came after one that was cut short, and only the last may be",
            });
        }

        const auto samples = media::ticks{header->samples};
        const auto duration = packet.duration.value_or(samples);
        if (duration < 0 || duration > samples) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the packet's duration is {} ticks, and an MP3 frame holds {} samples", duration,
                            samples),
            });
        }
        if (current.info && packet.time != current.next) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the packet starts at tick {} and the MP3 stream is at {}; MP3 holds no gaps or "
                            "overlaps",
                            packet.time, current.next),
            });
        }
        if (!current.info && packet.time < -(most_delay + layer3::decoder_delay)) {
            return {};
        }

        const auto base = media::time_base{.numerator = 1, .denominator = current.rate};
        if (!current.info && base.to_duration(packet.time) == std::chrono::nanoseconds::max()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the packet starts {} ticks into the stream, past the 292 years rei's times hold",
                            packet.time),
            });
        }

        if (!current.info) {
            const auto info = info_header(*header);
            auto lame = std::optional<lame_tag>{};
            if (packet.time <= -layer3::decoder_delay) {
                lame = lame_tag{
                    .delay = static_cast<std::uint32_t>(-packet.time - layer3::decoder_delay),
                    .padding = 0,
                };
            }

            const auto first = info_bytes(info, {.lame = lame});
            if (auto written = current.sink.write(0, first); !written) {
                return written;
            }

            current.info = info;
            current.lame = lame;
            current.end = first.size();
            current.next = packet.time;
            current.bitrate_index = header->bitrate_index;
            current.least_bitrate = header->bitrate;
        }
        if (current.end + packet.data.size() > most_file_bytes) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format("an MP3 file's Info frame counts at most {} bytes", most_file_bytes),
            });
        }
        if (auto written = current.sink.write(current.end, packet.data); !written) {
            return written;
        }

        if (current.frames % current.spacing == 0) {
            if (current.points.size() == table_points) {
                for (auto i = 0uz; i < table_points / 2; i++) {
                    current.points[i] = current.points[2 * i];
                }

                current.points.resize(table_points / 2);
                current.spacing *= 2;
            }
            if (current.frames % current.spacing == 0) {
                current.points.push_back(current.end);
            }
        }

        current.end += packet.data.size();
        current.frames++;
        current.next = packet.time + samples;
        current.constant = current.constant && header->bitrate_index == current.bitrate_index;
        current.least_bitrate = std::min(current.least_bitrate, header->bitrate);
        current.music_checksum = tag_checksum(packet.data, current.music_checksum);
        if (duration < samples) {
            current.cut = samples - duration;
        }

        return {};
    }

    auto mp3::writer::close() -> std::expected<void, rei::error> {
        auto& current = *m_state;
        if (current.closed) {
            return std::unexpected(
                rei::error{media::error_code::invalid_argument, "the MP3 writer is closed"});
        }

        current.closed = true;
        if (auto synced = current.sink.sync(); !synced) {
            return synced;
        }

        auto record = info_record{};
        if (current.info) {
            record.frames = current.frames;
            record.bytes = static_cast<std::uint32_t>(current.end);
            for (auto i = 0uz; i < table_entries && !current.points.empty(); i++) {
                const auto frame = i * current.frames / table_entries;
                const auto offset =
                    current.points[std::min<std::size_t>(frame / current.spacing, current.points.size() - 1)];
                record.table[i] =
                    static_cast<std::uint8_t>(std::min<std::uint64_t>(offset * 256 / current.end, 255));
            }

            record.constant = current.constant;
            if (current.lame) {
                record.lame = lame_tag{
                    .delay = current.lame->delay,
                    .padding = static_cast<std::uint32_t>(current.cut.value_or(0) + layer3::decoder_delay),
                };
            }

            record.least_bitrate = current.least_bitrate;
            record.music_checksum = current.music_checksum;
        } else {
            const auto index = static_cast<std::size_t>(std::ranges::find(layer3::rates, current.rate) -
                                                        layer3::rates.begin());
            const auto version = static_cast<std::uint8_t>((index / 3) + 1);
            current.info = info_header({
                .version = version,
                .layer = 3,
                .checksum = false,
                .bitrate_index = 1,
                .rate_index = static_cast<std::uint8_t>(index % 3),
                .bitrate = 0,
                .rate = current.rate,
                .padding = false,
                .private_bit = false,
                .mode = static_cast<std::uint8_t>(current.channels == 1 ? 3 : 1),
                .mode_extension = 0,
                .copyright = false,
                .original = false,
                .emphasis = 0,
                .channels = static_cast<std::uint8_t>(current.channels),
                .samples = version == 1 ? 1'152U : 576U,
                .size = 0,
            });
            record.bytes = current.info->size;
        }

        if (auto written = current.sink.write(0, info_bytes(*current.info, record)); !written) {
            return written;
        }

        return current.sink.sync();
    }

    auto mp3::create(media::file_sink sink, std::span<const media::track_info> tracks)
        -> std::expected<mp3::writer, rei::error> {
        if (tracks.size() != 1 || !std::holds_alternative<media::audio_stream>(tracks[0].stream)) {
            return std::unexpected(
                rei::error{media::error_code::not_supported, "rei writes one sound track in an MP3 file"});
        }

        const auto& stream = std::get<media::audio_stream>(tracks[0].stream);
        if (!mp3::matches(stream)) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("an MP3 file holds MP3, not {}", stream.codec),
            });
        }
        if (std::ranges::find(layer3::rates, stream.sound.rate) == layer3::rates.end()) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("MP3 has no sample rate of {} Hz", stream.sound.rate),
            });
        }

        const auto& channels = stream.sound.channels;
        if (channels.count < 1 || channels.count > 2 || channels != detail::named_layout(channels.count)) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("MP3 carries mono or stereo, not {} channels with speakers 0x{:x}",
                            channels.count, channels.speakers),
            });
        }

        return mp3::writer{std::make_unique<writer::state>(writer::state{
            .sink = std::move(sink),
            .rate = stream.sound.rate,
            .channels = channels.count,
        })};
    }
} // namespace rei::media
