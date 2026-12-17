#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/audio/mp3.hpp"
#include "rei/media/audio/mp3_detail.hpp"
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
        constexpr auto id3v2_header_length = 10uz;
        constexpr auto id3v1_length = 128uz;
        constexpr auto ape_footer_length = 32uz;
        constexpr auto vbri_offset = 36uz;
        constexpr auto lame_tag_length = 36uz;
        constexpr auto lame_checksum_offset = 34uz;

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

        auto starts_with(std::span<const std::byte> bytes, std::string_view value) noexcept -> bool {
            return bytes.size() >= value.size() &&
                   std::ranges::equal(bytes.first(value.size()), std::as_bytes(std::span{value}));
        }

        auto big_endian(std::span<const std::byte> bytes) noexcept -> std::uint32_t {
            auto value = std::uint32_t{};
            for (const auto byte : bytes) {
                value = (value << 8) | std::to_integer<std::uint32_t>(byte);
            }

            return value;
        }

        auto little_endian(std::span<const std::byte> bytes) noexcept -> std::uint32_t {
            auto value = std::uint32_t{};
            for (const auto byte : bytes | std::views::reverse) {
                value = (value << 8) | std::to_integer<std::uint32_t>(byte);
            }

            return value;
        }

        auto tag_checksum(std::span<const std::byte> bytes) noexcept -> std::uint16_t {
            auto crc = std::uint32_t{};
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

            return free_length + (header.padding ? (header.layer == 1 ? 4U : 1U) : 0U);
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

        auto follows(window& bytes, std::uint64_t offset, const stream_start& start, std::size_t wanted)
            -> bool {
            for (auto i = 0uz; i < wanted; i++) {
                if (offset == bytes.end()) {
                    return i > 0;
                }

                const auto header = bytes.header(offset);
                if (!header || !layer3::same_stream(start.header, *header)) {
                    return false;
                }

                const auto length = frame_length(*header, start.free_length);
                if (length < layer3::data_offset(*header) || offset + length > bytes.end()) {
                    return false;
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
                return follows(bytes, offset, start, wanted) ? std::optional{start} : std::nullopt;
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
                if (follows(bytes, offset, start, wanted)) {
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
                if (head[0] == std::byte{0xff} && follows(bytes, offset, start, resync_frames)) {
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
            return starts_with(tag, "Xing") || starts_with(tag, "Info") ||
                   starts_with(frame.subspan(std::min(vbri_offset, frame.size())), "VBRI");
        }

        auto read_info(const detail::mp3_header& header, std::span<const std::byte> frame) -> info_frame {
            const auto vbri = frame.subspan(std::min(vbri_offset, frame.size()));
            if (starts_with(vbri, "VBRI")) {
                return {
                    .frames =
                        vbri.size() >= 18 ? std::optional{big_endian(vbri.subspan(14, 4))} : std::nullopt,
                    .lame = std::nullopt,
                };
            }

            auto at = 4uz + layer3::side_size(header);
            if (at + 8 > frame.size()) {
                return {};
            }

            const auto flags = big_endian(frame.subspan(at + 4, 4));
            at += 8;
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
                if (at + length > frame.size()) {
                    return read;
                }
                if (flag == 1) {
                    read.frames = big_endian(frame.subspan(at, 4));
                }

                at += length;
            }
            if (at + lame_tag_length > frame.size()) {
                return read;
            }

            const auto tag = frame.subspan(at, lame_tag_length);
            const auto stored = big_endian(tag.subspan(lame_checksum_offset, 2));
            const auto known =
                std::ranges::any_of(std::to_array<std::string_view>({"LAME", "Lavc", "Lavf"}),
                                    [&](std::string_view name) -> bool { return starts_with(tag, name); });
            if (!known && tag_checksum(frame.first(at + lame_checksum_offset)) != stored) {
                return read;
            }

            const auto delay_and_padding = big_endian(tag.subspan(21, 3));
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

        auto audio_start(const media::file_source& source, std::uint64_t size)
            -> std::expected<std::uint64_t, rei::error> {
            auto offset = std::uint64_t{};
            for (auto i = 0uz; i < most_tags && offset + id3v2_header_length <= size; i++) {
                auto head = std::array<std::byte, id3v2_header_length>{};
                const auto read = source.read(offset, head);
                if (!read) {
                    return std::unexpected(read.error());
                }

                const auto sizes = std::span{head}.subspan(6, 4);
                const auto untagged = !starts_with(head, "ID3") || head[3] == std::byte{0xff} ||
                                      std::ranges::any_of(sizes, [](std::byte byte) -> bool {
                                          return (byte & std::byte{0x80}) != std::byte{};
                                      });
                if (*read < head.size() || untagged) {
                    break;
                }

                auto length = std::uint64_t{};
                for (const auto byte : sizes) {
                    length = (length << 7) | std::to_integer<std::uint64_t>(byte);
                }

                const auto footed = (head[5] & std::byte{0x10}) != std::byte{};
                offset += length + (id3v2_header_length * (footed ? 2 : 1));
            }

            return std::min(offset, size);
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
                if (length == id3v1_length && starts_with(bytes, "TAG")) {
                    end -= id3v1_length;
                    continue;
                }

                const auto footer = bytes.last(ape_footer_length);
                if (!starts_with(footer, "APETAGEX")) {
                    break;
                }

                const auto headed = (little_endian(footer.subspan(20, 4)) & 0x8000'0000U) != 0;
                const auto tag =
                    std::uint64_t{little_endian(footer.subspan(12, 4))} + (headed ? ape_footer_length : 0);
                if (tag < ape_footer_length || tag > end - start) {
                    break;
                }

                end -= tag;
            }

            return end;
        }

        auto codec_of(const detail::mp3_header& header) -> std::string_view {
            return header.layer == 3 ? "mp3" : header.layer == 2 ? "mp2" : "mp1";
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

        const auto start = audio_start(source, *size);
        if (!start) {
            return std::unexpected(start.error());
        }

        const auto end = audio_end(source, *start, *size);
        if (!end) {
            return std::unexpected(end.error());
        }

        auto bytes = window{source, *end};
        auto first = std::optional<stream_start>{};
        auto offset = *start;
        for (; offset < *end && offset < *start + search_length && !bytes.failure(); offset++) {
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
                            confirming_frames, search_length, *start),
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
} // namespace rei::media
