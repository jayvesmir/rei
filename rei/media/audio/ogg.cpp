#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/audio/ogg.hpp"
#include "rei/media/bytes.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    namespace {
        constexpr auto page_magic = std::string_view{"OggS"};
        constexpr auto header_length = 27uz;
        constexpr auto most_segments = 255uz;
        constexpr auto scan_length = std::size_t{1} << 16;
        constexpr auto most_wasted = std::size_t{1} << 24;
        constexpr auto largest_packet = std::size_t{1} << 24;
        constexpr auto continued_flag = std::byte{0x01};
        constexpr auto first_flag = std::byte{0x02};
        constexpr auto last_flag = std::byte{0x04};
        constexpr auto opus_magic = std::string_view{"OpusHead"};
        constexpr auto flac_magic = std::string_view{"\x7f"
                                                     "FLAC"};
        constexpr auto flac_signature = std::string_view{"fLaC"};
        constexpr auto flac_first_length = 51uz;
        constexpr auto flac_info_offset = 17uz;
        constexpr auto flac_info_length = 34uz;
        constexpr auto vorbis_magic = std::string_view{"\x01vorbis"};
        constexpr auto vorbis_identity_length = 30uz;
        constexpr auto vorbis_headers = 3uz;
        constexpr auto speex_magic = std::string_view{"Speex   "};
        constexpr auto speex_header_length = 52uz;
        constexpr auto opus_rate = 48'000U;
        constexpr auto most_streams = 64uz;
        constexpr auto latest_granule = std::int64_t{1} << 60;

        constexpr auto checksums = [] -> std::array<std::uint32_t, 256> {
            auto table = std::array<std::uint32_t, 256>{};
            for (auto i = 0uz; i < table.size(); i++) {
                auto value = static_cast<std::uint32_t>(i) << 24;
                for (auto bit = 0; bit < 8; bit++) {
                    value = (value & 0x8000'0000U) != 0 ? (value << 1) ^ 0x04c1'1db7U : value << 1;
                }

                table[i] = value;
            }

            return table;
        }();

        auto checksum(std::span<const std::byte> bytes, std::uint32_t value) noexcept -> std::uint32_t {
            for (const auto byte : bytes) {
                value =
                    (value << 8) ^ checksums[((value >> 24) ^ std::to_integer<std::uint32_t>(byte)) & 0xff];
            }

            return value;
        }

        struct page {
            std::uint64_t offset{};
            std::byte flags{};
            std::optional<std::int64_t> granule{};
            std::uint32_t serial{};
            std::uint32_t sequence{};
            std::vector<std::uint8_t> lacing{};
            std::vector<std::byte> body{};

            [[nodiscard]] auto end() const noexcept -> std::uint64_t {
                return offset + header_length + lacing.size() + body.size();
            }

            [[nodiscard]] auto has(std::byte flag) const noexcept -> bool {
                return (flags & flag) != std::byte{};
            }
        };

        auto read_page(const media::file_source& source, std::uint64_t offset, std::uint64_t limit,
                       page& into) -> std::expected<bool, rei::error> {
            auto header = std::array<std::byte, header_length + most_segments>{};
            const auto got = source.read(offset, header);
            if (!got) {
                return std::unexpected(got.error());
            }

            const auto head = std::span{header}.first(*got);
            if (head.size() < header_length || !detail::begins_with(head, page_magic) ||
                head[4] != std::byte{}) {
                return false;
            }

            const auto segments = std::to_integer<std::size_t>(head[26]);
            if (head.size() < header_length + segments) {
                return false;
            }

            into.lacing.resize(segments);
            std::ranges::transform(
                head.subspan(header_length, segments), into.lacing.begin(),
                [](std::byte value) -> std::uint8_t { return std::to_integer<std::uint8_t>(value); });
            auto length = 0uz;
            for (const auto value : into.lacing) {
                length += value;
            }
            if (offset + header_length + segments + length > limit) {
                return false;
            }

            into.body.resize(length);
            const auto body = source.read(offset + header_length + segments, into.body);
            if (!body) {
                return std::unexpected(body.error());
            }
            if (*body < length) {
                return false;
            }

            auto value = checksum(head.first(22), 0);
            value = checksum(std::array<std::byte, 4>{}, value);
            value = checksum(head.subspan(26, 1 + segments), value);
            value = checksum(into.body, value);
            if (value != detail::little_endian(head.subspan(22, 4))) {
                return false;
            }

            const auto granule = static_cast<std::int64_t>(detail::little_endian(head.subspan(6, 8)));
            into.offset = offset;
            into.flags = head[5];
            into.granule = granule >= 0 && granule < latest_granule ? std::optional{granule} : std::nullopt;
            into.serial = static_cast<std::uint32_t>(detail::little_endian(head.subspan(14, 4)));
            into.sequence = static_cast<std::uint32_t>(detail::little_endian(head.subspan(18, 4)));
            return true;
        }

        auto find_page(const media::file_source& source, std::uint64_t offset, std::uint64_t until,
                       std::uint64_t limit, page& into) -> std::expected<bool, rei::error> {
            if (offset >= until) {
                return false;
            }

            const auto here = read_page(source, offset, limit, into);
            if (!here || *here) {
                return here;
            }

            auto wasted = 0uz;
            auto chunk = std::vector<std::byte>(scan_length + page_magic.size() - 1);
            for (auto from = offset + 1; from < until; from += scan_length) {
                const auto got = source.read(from, chunk);
                if (!got) {
                    return std::unexpected(got.error());
                }

                const auto seen = std::span{chunk}.first(*got);
                for (auto i = 0uz;
                     i < scan_length && from + i < until && i + page_magic.size() <= seen.size(); i++) {
                    if (seen[i] != std::byte{'O'} || !detail::begins_with(seen.subspan(i), page_magic)) {
                        continue;
                    }

                    into.body.clear();
                    const auto valid = read_page(source, from + i, limit, into);
                    if (!valid || *valid) {
                        return valid;
                    }

                    wasted += into.body.size();
                    if (wasted > most_wasted) {
                        return false;
                    }
                }
                if (seen.size() < chunk.size()) {
                    return false;
                }
            }

            return false;
        }

        template <typename VisitorType>
        auto walk_back(const media::file_source& source, std::uint64_t begin, std::uint64_t end,
                       VisitorType visit) -> std::expected<void, rei::error> {
            auto wasted = 0uz;
            auto chunk = std::vector<std::byte>{};
            auto starts = std::vector<std::uint64_t>{};
            auto current = page{};
            for (auto stop = end; stop > begin;) {
                const auto from = stop - std::min<std::uint64_t>(stop - begin, scan_length);
                chunk.resize(static_cast<std::size_t>(stop - from) + page_magic.size() - 1);
                const auto got = source.read(from, chunk);
                if (!got) {
                    return std::unexpected(got.error());
                }

                const auto seen = std::span{chunk}.first(*got);
                starts.clear();
                for (auto i = 0uz; from + i < stop && i + page_magic.size() <= seen.size(); i++) {
                    if (seen[i] == std::byte{'O'} && detail::begins_with(seen.subspan(i), page_magic)) {
                        starts.push_back(from + i);
                    }
                }
                for (auto i = starts.size(); i > 0; i--) {
                    current.body.clear();
                    const auto valid = read_page(source, starts[i - 1], end, current);
                    if (!valid) {
                        return std::unexpected(valid.error());
                    }
                    if (*valid && visit(current)) {
                        return {};
                    }

                    wasted += *valid ? 0 : current.body.size();
                    if (wasted > most_wasted) {
                        return {};
                    }
                }

                stop = from;
            }

            return {};
        }

        struct assembled {
            std::optional<std::uint32_t> missing{};
            bool unfinished{};
            bool overflowed{};
        };

        class assembler {
          private:
            std::vector<std::byte> m_partial{};
            bool m_broken{};
            std::optional<std::uint32_t> m_sequence{};

          public:
            auto add(const page& from, std::vector<std::vector<std::byte>>& completed) -> assembled {
                const auto gap = m_sequence && from.sequence != *m_sequence + 1;
                const auto continued = from.has(continued_flag);
                auto skipping = continued && (gap || m_broken || m_partial.empty());
                auto result = assembled{
                    .missing = gap ? std::optional{from.sequence - *m_sequence - 1} : std::nullopt,
                    .unfinished = !gap && !continued && !m_partial.empty(),
                };
                if (gap || !continued) {
                    m_partial.clear();
                }

                m_sequence = from.sequence;
                auto offset = 0uz;
                for (const auto value : from.lacing) {
                    const auto piece = std::span{from.body}.subspan(offset, value);
                    offset += value;
                    if (skipping) {
                        skipping = value == most_segments;
                        continue;
                    }
                    if (m_partial.size() + value > largest_packet) {
                        m_partial.clear();
                        skipping = value == most_segments;
                        result.overflowed = true;
                        continue;
                    }

                    m_partial.append_range(piece);
                    if (value < most_segments) {
                        completed.push_back(std::exchange(m_partial, {}));
                    }
                }

                m_broken = skipping;
                return result;
            }

            auto reset() noexcept -> void {
                m_partial.clear();
                m_broken = false;
                m_sequence.reset();
            }
        };

        struct stream_entry {
            std::uint32_t serial{};
            std::optional<media::stream> stream{};
            std::optional<rei::error> problem{};
            std::size_t headers{};
            bool until_last{};
            bool vorbis{};
            std::vector<std::vector<std::byte>> header_packets{};
            assembler packets{};
            bool in_data{};
            std::optional<std::uint64_t> data{};
            std::int64_t counted{};
            std::optional<std::int64_t> start{};
            std::optional<std::int64_t> last{};
            std::int64_t pre_skip{};
            bool ended{};

            [[nodiscard]] auto readable() const noexcept -> bool {
                return stream && std::holds_alternative<media::audio_stream>(*stream) && !problem;
            }

            [[nodiscard]] auto wanting() const noexcept -> bool {
                return !ended && (!in_data || (readable() && !start));
            }
        };

        struct link {
            std::uint64_t start{};
            std::uint64_t end{};
            std::vector<stream_entry> streams{};
        };

        struct segment {
            std::uint32_t serial{};
            std::uint64_t data{};
            std::uint64_t end{};
            std::int64_t start{};
            std::int64_t last{};
            std::int64_t pre_skip{};
            media::ticks offset{};
        };

        struct track_parts {
            std::vector<segment> segments{};
            std::optional<rei::error> problem{};
            std::optional<rei::error> after{};
        };

        auto listed_only(std::string_view codec, std::uint32_t serial, std::string_view why) -> rei::error {
            return rei::error{
                media::error_code::not_supported,
                std::format("rei lists the {} stream 0x{:08x} of an Ogg file but doesn't read it{}", codec,
                            serial, why),
            };
        }

        auto xiph_laced(std::span<const std::vector<std::byte>> packets) -> std::vector<std::byte> {
            auto laced = std::vector<std::byte>{static_cast<std::byte>(packets.size() - 1)};
            for (const auto& packet : packets.first(packets.size() - 1)) {
                laced.append_range(std::vector<std::byte>(packet.size() / most_segments, std::byte{0xff}));
                laced.push_back(static_cast<std::byte>(packet.size() % most_segments));
            }
            for (const auto& packet : packets) {
                laced.append_range(packet);
            }

            return laced;
        }

        auto describe_opus(stream_entry& entry, const std::vector<std::byte>& first) -> void {
            auto stream = media::audio_stream{
                .codec = "opus",
                .config = first,
                .sound = {.rate = opus_rate},
                .time_base = {.numerator = 1, .denominator = opus_rate},
            };
            const auto head = detail::read_opus_head(first);
            if (head) {
                stream.sound.channels = detail::opus_layout(*head);
                stream.priming = head->pre_skip;
                entry.pre_skip = head->pre_skip;
            } else {
                entry.problem = head.error();
            }

            stream.preroll = detail::preroll_of(stream);
            entry.headers = 1;
            entry.stream = std::move(stream);
        }

        auto describe_flac(stream_entry& entry, std::span<const std::byte> first) -> void {
            auto stream = media::audio_stream{.codec = "flac"};
            if (first.size() < flac_first_length || !detail::begins_with(first.subspan(9), flac_signature) ||
                (first[13] & std::byte{0x7f}) != std::byte{} ||
                detail::big_endian(first.subspan(14, 3)) != flac_info_length) {
                entry.problem = rei::error{
                    media::error_code::invalid_data,
                    std::format("the first FLAC packet of the Ogg stream 0x{:08x} is damaged", entry.serial),
                };
            } else if (first[5] != std::byte{1}) {
                entry.problem = rei::error{
                    media::error_code::not_supported,
                    std::format("the Ogg stream 0x{:08x} maps FLAC by version {}.{} of the mapping",
                                entry.serial, std::to_integer<std::uint32_t>(first[5]),
                                std::to_integer<std::uint32_t>(first[6])),
                };
            } else if (const auto info =
                           detail::read_flac_info(first.subspan(flac_info_offset, flac_info_length));
                       !info) {
                entry.problem = info.error();
            } else {
                stream.config =
                    first.subspan(flac_info_offset, flac_info_length) | std::ranges::to<std::vector>();
                stream.sound = {.rate = info->rate, .channels = detail::named_layout(info->channels)};
                stream.depth = info->depth;
                stream.time_base = {.numerator = 1, .denominator = info->rate};
                stream.preroll = detail::preroll_of(stream);
            }

            if (first.size() >= flac_first_length) {
                entry.headers = static_cast<std::size_t>(detail::big_endian(first.subspan(7, 2)));
                entry.until_last = entry.headers == 0 && (first[13] & std::byte{0x80}) == std::byte{};
            }
            entry.stream = std::move(stream);
        }

        auto describe_vorbis(stream_entry& entry, std::vector<std::byte> first) -> void {
            auto stream = media::audio_stream{.codec = "vorbis"};
            if (first.size() < vorbis_identity_length || first[11] == std::byte{} ||
                detail::little_endian(std::span{first}.subspan(12, 4)) == 0) {
                entry.problem = rei::error{
                    media::error_code::invalid_data,
                    std::format("the Vorbis header of the Ogg stream 0x{:08x} is damaged", entry.serial),
                };
            } else {
                const auto channels = std::to_integer<std::uint32_t>(first[11]);
                const auto rate =
                    static_cast<std::uint32_t>(detail::little_endian(std::span{first}.subspan(12, 4)));
                stream.sound = {.rate = rate, .channels = detail::named_layout(channels)};
                stream.time_base = {.numerator = 1, .denominator = rate};
                entry.problem = listed_only("Vorbis", entry.serial,
                                            ": a Vorbis packet's length comes from the modes of its setup "
                                            "header and the packet before it");
            }

            entry.vorbis = true;
            entry.headers = vorbis_headers - 1;
            entry.header_packets.push_back(std::move(first));
            entry.stream = std::move(stream);
        }

        auto describe_speex(stream_entry& entry, std::span<const std::byte> first) -> void {
            if (!detail::begins_with(first, speex_magic) || first.size() < speex_header_length) {
                return;
            }

            const auto rate = static_cast<std::uint32_t>(detail::little_endian(first.subspan(36, 4)));
            const auto channels = static_cast<std::uint32_t>(detail::little_endian(first.subspan(48, 4)));
            if (rate != 0) {
                entry.stream = media::audio_stream{
                    .codec = "speex",
                    .sound = {.rate = rate, .channels = detail::named_layout(channels)},
                    .time_base = {.numerator = 1, .denominator = rate},
                };
                entry.problem = listed_only("Speex", entry.serial, "");
            }
        }

        auto identify(const page& first) -> stream_entry {
            auto entry = stream_entry{.serial = first.serial, .in_data = true, .ended = first.has(last_flag)};
            auto completed = std::vector<std::vector<std::byte>>{};
            entry.packets.add(first, completed);
            if (completed.empty()) {
                return entry;
            }

            entry.in_data = false;
            auto& packet = completed.front();
            if (detail::begins_with(packet, opus_magic)) {
                describe_opus(entry, packet);
            } else if (detail::begins_with(packet, flac_magic)) {
                describe_flac(entry, packet);
            } else if (detail::begins_with(packet, vorbis_magic)) {
                describe_vorbis(entry, std::move(packet));
            } else {
                describe_speex(entry, packet);
            }

            entry.in_data = entry.headers == 0 && !entry.until_last;
            return entry;
        }

        auto consume(stream_entry& entry, const page& from, std::vector<std::vector<std::byte>>& completed)
            -> void {
            completed.clear();
            const auto overflowed = entry.packets.add(from, completed).overflowed;
            entry.ended = entry.ended || from.has(last_flag);
            if (!entry.in_data) {
                for (auto& packet : completed) {
                    if (entry.headers == 0 && !entry.until_last) {
                        break;
                    }
                    if (entry.until_last) {
                        entry.until_last = !packet.empty() && (packet[0] & std::byte{0x80}) == std::byte{};
                    } else {
                        entry.headers--;
                    }
                    if (entry.vorbis) {
                        entry.header_packets.push_back(std::move(packet));
                    }
                }
                if (overflowed && entry.headers > 0) {
                    entry.headers--;
                }

                entry.in_data = entry.headers == 0 && !entry.until_last;
                if (entry.in_data && entry.vorbis && entry.header_packets.size() == vorbis_headers) {
                    std::get<media::audio_stream>(*entry.stream).config = xiph_laced(entry.header_packets);
                }
                return;
            }

            entry.data = entry.data.value_or(from.offset);
            if (!entry.readable() || entry.start) {
                return;
            }

            const auto& stream = std::get<media::audio_stream>(*entry.stream);
            for (const auto& packet : completed) {
                entry.counted += detail::packet_length(stream, packet).value_or(0);
            }
            if (from.granule) {
                entry.start = *from.granule < entry.counted ? 0 : *from.granule - entry.counted;
            }
        }

        auto read_link(const media::file_source& source, std::uint64_t size, std::uint64_t start)
            -> std::expected<link, rei::error> {
            auto read = link{.start = start, .end = size};
            auto current = page{};
            auto position = start;
            while (true) {
                const auto found = find_page(source, position, size, size, current);
                if (!found) {
                    return std::unexpected(found.error());
                }
                if (!*found || !current.has(first_flag) ||
                    std::ranges::contains(read.streams, current.serial, &stream_entry::serial)) {
                    break;
                }
                if (read.streams.size() == most_streams) {
                    return std::unexpected(rei::error{
                        media::error_code::limit_exceeded,
                        std::format("the Ogg file begins more than {} streams together, at offset {}",
                                    most_streams, current.offset),
                    });
                }

                read.streams.push_back(identify(current));
                position = current.end();
            }

            auto completed = std::vector<std::vector<std::byte>>{};
            while (std::ranges::any_of(read.streams, &stream_entry::wanting)) {
                const auto found = find_page(source, position, size, size, current);
                if (!found) {
                    return std::unexpected(found.error());
                }
                if (!*found) {
                    break;
                }

                position = current.end();
                const auto entry = std::ranges::find(read.streams, current.serial, &stream_entry::serial);
                if (entry != read.streams.end()) {
                    consume(*entry, current, completed);
                } else if (current.has(first_flag)) {
                    break;
                }
            }

            return read;
        }

        template <typename OursType>
        auto find_boundary(const media::file_source& source, std::uint64_t low, std::uint64_t size,
                           OursType ours) -> std::expected<std::optional<std::uint64_t>, rei::error> {
            auto high = size;
            auto known = std::optional<std::uint64_t>{};
            auto current = page{};
            while (high - low > scan_length) {
                const auto middle = low + ((high - low) / 2);
                const auto found = find_page(source, middle, high, size, current);
                if (!found) {
                    return std::unexpected(found.error());
                }
                if (*found && ours(current.serial)) {
                    low = current.offset;
                } else {
                    known = *found ? std::optional{current.offset} : known;
                    high = middle;
                }
            }

            for (auto from = low;;) {
                const auto found = find_page(source, from, known.value_or(size - 1) + 1, size, current);
                if (!found) {
                    return std::unexpected(found.error());
                }
                if (!*found) {
                    return known;
                }
                if (!ours(current.serial)) {
                    return current.offset;
                }

                from = current.end();
            }
        }

        auto read_links(const media::file_source& source, std::uint64_t size, std::uint64_t first)
            -> std::expected<std::vector<link>, rei::error> {
            auto last_serial = std::optional<std::uint32_t>{};
            const auto walked = walk_back(source, first, size, [&](const page& seen) -> bool {
                last_serial = seen.serial;
                return true;
            });
            if (!walked) {
                return std::unexpected(walked.error());
            }

            auto links = std::vector<link>{};
            auto current = page{};
            for (auto start = first;;) {
                auto read = read_link(source, size, start);
                if (!read) {
                    return std::unexpected(read.error());
                }

                const auto ours = [&](std::uint32_t serial) -> bool {
                    return std::ranges::contains(read->streams, serial, &stream_entry::serial);
                };
                if (!last_serial || ours(*last_serial)) {
                    links.push_back(*std::move(read));
                    break;
                }

                const auto boundary = find_boundary(source, start, size, ours);
                if (!boundary) {
                    return std::unexpected(boundary.error());
                }

                read->end = boundary->value_or(size);
                links.push_back(*std::move(read));
                if (!*boundary) {
                    break;
                }

                const auto next = read_page(source, **boundary, size, current);
                if (!next) {
                    return std::unexpected(next.error());
                }
                if (!*next || !current.has(first_flag)) {
                    links.back().end = size;
                    break;
                }

                start = **boundary;
            }

            for (auto& each : links) {
                const auto walked_link =
                    walk_back(source, each.start, each.end, [&](const page& seen) -> bool {
                        const auto entry =
                            std::ranges::find(each.streams, seen.serial, &stream_entry::serial);
                        if (entry != each.streams.end() && seen.granule && entry->readable() &&
                            entry->start && !entry->last) {
                            entry->last = seen.granule;
                        }

                        return std::ranges::none_of(each.streams, [](const stream_entry& entry) -> bool {
                            return entry.readable() && entry.start && !entry.last;
                        });
                    });
                if (!walked_link) {
                    return std::unexpected(walked_link.error());
                }
            }

            return links;
        }

        auto listed(const link& from) -> std::vector<std::size_t> {
            auto indices = std::vector<std::size_t>{};
            for (auto i = 0uz; i < from.streams.size(); i++) {
                if (from.streams[i].stream) {
                    indices.push_back(i);
                }
            }

            return indices;
        }

        auto change(const media::stream& first, const media::stream& next) -> std::optional<std::string> {
            const auto* const before = std::get_if<media::audio_stream>(&first);
            const auto* const after = std::get_if<media::audio_stream>(&next);
            if (before == nullptr || after == nullptr) {
                return "its kind";
            }
            if (before->codec != after->codec) {
                return std::format("its codec from {} to {}", before->codec, after->codec);
            }
            if (before->sound.rate != after->sound.rate) {
                return std::format("its rate from {} to {} Hz", before->sound.rate, after->sound.rate);
            }
            if (before->sound.channels != after->sound.channels) {
                return std::format("its channels from {} (speakers 0x{:x}) to {} (0x{:x})",
                                   before->sound.channels.count, before->sound.channels.speakers,
                                   after->sound.channels.count, after->sound.channels.speakers);
            }
            if (before->depth != after->depth) {
                return std::format("its depth from {} to {} bits", before->depth.value_or(0),
                                   after->depth.value_or(0));
            }
            if (before->codec == "opus" && !std::ranges::equal(std::span{before->config}.subspan(16),
                                                               std::span{after->config}.subspan(16))) {
                return "its Opus output gain or channel mapping";
            }

            return std::nullopt;
        }

        struct position_state {
            std::size_t segment{};
            std::uint64_t position{};
            assembler packets{};
            std::optional<std::int64_t> next{};
            bool skip_first{};
            bool ended{};
            bool damaged{};
            std::optional<std::int64_t> target{};
            std::deque<media::packet> ready{};
            std::optional<rei::error> failure{};
            bool finished{};
            page current{};
            std::vector<std::vector<std::byte>> completed{};
        };

        auto enter(const track_parts& parts, position_state& cursor, std::size_t index) -> void {
            cursor.segment = index;
            cursor.packets.reset();
            cursor.skip_first = false;
            cursor.ended = false;
            cursor.damaged = false;
            if (index < parts.segments.size()) {
                cursor.position = parts.segments[index].data;
                cursor.next = parts.segments[index].start;
            } else {
                cursor.finished = true;
                cursor.failure = parts.after;
            }
        }

        auto damage(std::uint64_t from, std::uint64_t until) -> rei::error {
            return rei::error{
                media::error_code::invalid_data,
                std::format("the Ogg pages are damaged from offset {} to {}; the {} bytes were skipped", from,
                            until, until - from),
            };
        }

        auto time_packets(const media::audio_stream& stream, const segment& part, position_state& cursor)
            -> void {
            auto sum = std::int64_t{};
            for (const auto& packet : cursor.completed) {
                sum += detail::packet_length(stream, packet).value_or(0);
            }

            const auto granule = cursor.current.granule;
            auto trim = std::optional<std::int64_t>{};
            if (granule && cursor.next && *granule < *cursor.next + sum && cursor.current.has(last_flag)) {
                trim = granule;
            } else if (granule && (!cursor.next || *granule != *cursor.next + sum)) {
                cursor.next = *granule - sum;
            }
            if (!cursor.next) {
                return;
            }

            for (auto& packet : cursor.completed) {
                const auto length = detail::packet_length(stream, packet).value_or(0);
                const auto start = *cursor.next;
                cursor.next = start + length;
                if (cursor.target && start + length <= *cursor.target) {
                    continue;
                }

                cursor.target.reset();
                auto made = media::packet{
                    .data = std::move(packet),
                    .time = part.offset + (start - part.start) - part.pre_skip,
                    .key = true,
                };
                if (trim && start + length > *trim) {
                    made.duration = std::max<std::int64_t>(0, *trim - start);
                }

                cursor.ready.push_back(std::move(made));
            }
        }

        auto step(const media::file_source& source, const media::audio_stream& stream,
                  const track_parts& parts, position_state& cursor) -> void {
            if (cursor.segment >= parts.segments.size()) {
                enter(parts, cursor, cursor.segment);
                return;
            }

            const auto& part = parts.segments[cursor.segment];
            if (cursor.position >= part.end) {
                enter(parts, cursor, cursor.segment + 1);
                return;
            }

            const auto found = find_page(source, cursor.position, part.end, part.end, cursor.current);
            if (!found || !*found || cursor.current.offset != cursor.position) {
                const auto resumed = found && *found ? cursor.current.offset : part.end;
                cursor.failure = found ? damage(cursor.position, resumed) : found.error();
                cursor.position = found ? resumed : part.end;
                cursor.damaged = true;
                return;
            }

            cursor.position = cursor.current.end();
            if (cursor.current.serial != part.serial) {
                return;
            }
            if (cursor.current.has(first_flag)) {
                cursor.failure = rei::error{
                    media::error_code::invalid_data,
                    std::format("the Ogg stream 0x{:08x} begins again at offset {}, as a chained "
                                "link that reuses its serial number",
                                part.serial, cursor.current.offset),
                };
                cursor.position = part.end;
                return;
            }
            if (cursor.ended) {
                cursor.failure = rei::error{
                    media::error_code::invalid_data,
                    std::format("the Ogg stream 0x{:08x} goes on at offset {} after its last page",
                                part.serial, cursor.current.offset),
                };
                cursor.position = part.end;
                return;
            }

            cursor.ended = cursor.current.has(last_flag);

            cursor.completed.clear();
            const auto added = cursor.packets.add(cursor.current, cursor.completed);
            if (added.missing && !cursor.damaged) {
                cursor.failure = rei::error{
                    media::error_code::invalid_data,
                    std::format("the Ogg stream 0x{:08x} jumps from page {} to page {} at offset {}, "
                                "losing the packets between",
                                part.serial, cursor.current.sequence - *added.missing - 1,
                                cursor.current.sequence, cursor.current.offset),
                };
            } else if (added.unfinished) {
                cursor.failure = rei::error{
                    media::error_code::invalid_data,
                    std::format("a packet of the Ogg stream 0x{:08x} that goes on past "
                                "the page before offset {} never ends, and was skipped",
                                part.serial, cursor.current.offset),
                };
            } else if (added.overflowed) {
                cursor.failure = rei::error{
                    media::error_code::limit_exceeded,
                    std::format(
                        "a packet of the Ogg stream 0x{:08x} that ends on the page at offset {} is longer "
                        "than the {} bytes rei reads, and was skipped",
                        part.serial, cursor.current.offset, largest_packet),
                };
            }

            cursor.damaged = false;
            if (cursor.skip_first) {
                cursor.completed.clear();
                cursor.skip_first = false;
            }

            time_packets(stream, part, cursor);
        }

        auto last_page_before(const media::file_source& source, const segment& part, std::int64_t target)
            -> std::expected<std::optional<std::pair<std::uint64_t, std::int64_t>>, rei::error> {
            auto low = part.data;
            auto high = part.end;
            auto best = std::optional<std::pair<std::uint64_t, std::int64_t>>{};
            auto current = page{};
            while (high - low > scan_length) {
                const auto middle = low + ((high - low) / 2);
                auto probe = std::optional<std::pair<std::uint64_t, std::int64_t>>{};
                for (auto from = middle; !probe;) {
                    const auto found = find_page(source, from, high, part.end, current);
                    if (!found) {
                        return std::unexpected(found.error());
                    }
                    if (!*found) {
                        break;
                    }
                    if (current.serial == part.serial && current.granule) {
                        probe = std::pair{current.offset, *current.granule};
                    }

                    from = current.end();
                }
                if (probe && probe->second <= target) {
                    low = probe->first;
                    best = probe;
                } else {
                    high = middle;
                }
            }

            for (auto from = low;;) {
                const auto found = find_page(source, from, part.end, part.end, current);
                if (!found) {
                    return std::unexpected(found.error());
                }
                if (!*found) {
                    break;
                }

                from = current.end();
                if (current.serial != part.serial || !current.granule) {
                    continue;
                }
                if (*current.granule > target) {
                    break;
                }

                best = std::pair{current.offset, *current.granule};
            }

            return best;
        }

        constexpr auto serial_number = std::uint32_t{0x0f0a'5e1d};
        constexpr auto vendor = std::string_view{"rei"};
        constexpr auto flac_header_count = std::uint16_t{1};
        constexpr auto flac_comment_type = std::byte{0x84};
        constexpr auto opus_tags_magic = std::string_view{"OpusTags"};
        constexpr auto pre_skip_offset = 10uz;

        auto append_text(std::vector<std::byte>& into, std::string_view text) -> void {
            into.append_range(std::as_bytes(std::span{text}));
        }

        auto make_page(std::byte flags, std::optional<std::int64_t> granule, std::uint32_t sequence,
                       std::span<const std::uint8_t> lacing, std::span<const std::byte> body)
            -> std::vector<std::byte> {
            auto made = std::vector<std::byte>{};
            append_text(made, page_magic);
            made.push_back(std::byte{});
            made.push_back(flags);
            detail::append_little_endian(made, static_cast<std::uint64_t>(granule.value_or(-1)), 8);
            detail::append_little_endian(made, serial_number, 4);
            detail::append_little_endian(made, sequence, 4);
            detail::append_little_endian(made, 0, 4);
            made.push_back(static_cast<std::byte>(lacing.size()));
            for (const auto value : lacing) {
                made.push_back(static_cast<std::byte>(value));
            }
            made.append_range(body);

            const auto value = checksum(made, 0);
            for (auto i = 0uz; i < 4; i++) {
                made[22 + i] = static_cast<std::byte>((value >> (8 * i)) & 0xff);
            }

            return made;
        }

        auto lacing_of(std::size_t length) -> std::vector<std::uint8_t> {
            auto values =
                std::vector<std::uint8_t>(length / most_segments, static_cast<std::uint8_t>(most_segments));
            values.push_back(static_cast<std::uint8_t>(length % most_segments));
            return values;
        }

        auto flac_first_packet(std::span<const std::byte> info) -> std::vector<std::byte> {
            auto packet = std::vector<std::byte>{};
            append_text(packet, flac_magic);
            packet.push_back(std::byte{1});
            packet.push_back(std::byte{0});
            detail::append_big_endian(packet, flac_header_count, 2);
            append_text(packet, flac_signature);
            packet.push_back(std::byte{});
            detail::append_big_endian(packet, flac_info_length, 3);
            packet.append_range(info);
            return packet;
        }

        auto flac_comment_packet() -> std::vector<std::byte> {
            auto packet = std::vector<std::byte>{flac_comment_type};
            detail::append_big_endian(packet, 4 + vendor.size() + 4, 3);
            detail::append_little_endian(packet, vendor.size(), 4);
            append_text(packet, vendor);
            detail::append_little_endian(packet, 0, 4);
            return packet;
        }

        auto opus_tags_packet() -> std::vector<std::byte> {
            auto packet = std::vector<std::byte>{};
            append_text(packet, opus_tags_magic);
            detail::append_little_endian(packet, vendor.size(), 4);
            append_text(packet, vendor);
            detail::append_little_endian(packet, 0, 4);
            return packet;
        }

        auto with_pre_skip(std::vector<std::byte> head, media::ticks priming) -> std::vector<std::byte> {
            head[pre_skip_offset] = static_cast<std::byte>(priming & 0xff);
            head[pre_skip_offset + 1] = static_cast<std::byte>((priming >> 8) & 0xff);
            return head;
        }

        auto check_writable(const media::track_info& track) -> std::expected<void, rei::error> {
            const auto* const stream = std::get_if<media::audio_stream>(&track.stream);
            if (stream == nullptr) {
                return std::unexpected(
                    rei::error{media::error_code::not_supported, "rei writes sound to Ogg, not video"});
            }
            if (stream->codec != "opus" && stream->codec != "flac") {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("rei writes Opus or FLAC to Ogg, not {}", stream->codec),
                });
            }
            if (stream->sound.rate == 0 || stream->time_base.numerator != 1 ||
                stream->time_base.denominator != stream->sound.rate) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("rei writes Ogg in ticks of 1/{} s, the stream's "
                                "rate, but the stream's time base is {}/{}",
                                stream->sound.rate, stream->time_base.numerator,
                                stream->time_base.denominator),
                });
            }
            if (stream->codec == "opus") {
                const auto head = detail::read_opus_head(stream->config);
                if (!head) {
                    return std::unexpected(head.error());
                }
                if (stream->sound.rate != opus_rate || stream->sound.channels.count != head->channels) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format("the stream says {} Hz and {} channels, but Opus runs at {} Hz and its "
                                    "OpusHead says "
                                    "{}",
                                    stream->sound.rate, stream->sound.channels.count, opus_rate,
                                    head->channels),
                    });
                }
                if (!std::in_range<std::uint16_t>(stream->priming)) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format("the stream's priming of {} samples doesn't fit the OpusHead's pre-skip",
                                    stream->priming),
                    });
                }

                return {};
            }

            const auto info = detail::read_flac_info(stream->config);
            if (!info) {
                return std::unexpected(info.error());
            }
            if (stream->config.size() != flac_info_length || info->rate != stream->sound.rate ||
                info->channels != stream->sound.channels.count ||
                stream->depth.value_or(info->depth) != info->depth) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the stream says {} Hz, {} channels and {} bits, but its {} bytes of "
                                "STREAMINFO say {} "
                                "Hz, {} and {}",
                                stream->sound.rate, stream->sound.channels.count,
                                stream->depth.value_or(info->depth), stream->config.size(), info->rate,
                                info->channels, info->depth),
                });
            }
            if (stream->priming != 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("FLAC has no priming, but the stream says {} samples", stream->priming),
                });
            }

            return {};
        }

        struct shortened_packet {
            media::ticks time;
            media::ticks heard;
            media::ticks length;
        };
    } // namespace

    struct ogg::file::state {
        media::file_source source;
        std::vector<media::track_info> tracks;
        std::vector<track_parts> parts;
    };

    struct ogg::reader::state {
        std::shared_ptr<const file::state> opened;
        std::size_t track;
        position_state cursor;
    };

    ogg::file::file(std::shared_ptr<const file::state> state) noexcept : m_state(std::move(state)) {}

    auto ogg::file::tracks() const noexcept -> std::span<const media::track_info> {
        return m_state->tracks;
    }

    auto ogg::file::track(std::size_t track) const -> std::expected<ogg::reader, rei::error> {
        if (track >= m_state->tracks.size()) {
            return std::unexpected(detail::wrong_track("sound", track, m_state->tracks));
        }

        const auto& parts = m_state->parts[track];
        if (parts.problem) {
            return std::unexpected(*parts.problem);
        }

        auto state =
            std::make_unique<reader::state>(reader::state{.opened = m_state, .track = track, .cursor = {}});
        enter(parts, state->cursor, 0);
        return ogg::reader{std::move(state)};
    }

    ogg::reader::reader(std::unique_ptr<reader::state> state) noexcept : m_state(std::move(state)) {}
    ogg::reader::reader(reader&& other) noexcept = default;
    auto ogg::reader::operator=(reader&& other) noexcept -> reader& = default;
    ogg::reader::~reader() = default;

    auto ogg::reader::rounding() noexcept -> media::ticks {
        return 0;
    }

    auto ogg::reader::read() -> std::expected<std::optional<media::packet>, rei::error> {
        const auto& opened = *m_state->opened;
        const auto& stream = std::get<media::audio_stream>(opened.tracks[m_state->track].stream);
        const auto& parts = opened.parts[m_state->track];
        auto& cursor = m_state->cursor;
        while (true) {
            if (cursor.failure) {
                auto failure = *std::move(cursor.failure);
                cursor.failure.reset();
                return std::unexpected(std::move(failure));
            }
            if (!cursor.ready.empty()) {
                auto packet = std::move(cursor.ready.front());
                cursor.ready.pop_front();
                return packet;
            }
            if (cursor.finished) {
                return std::nullopt;
            }

            step(opened.source, stream, parts, cursor);
        }
    }

    auto ogg::reader::seek(media::ticks time) -> std::expected<void, rei::error> {
        const auto& opened = *m_state->opened;
        const auto& parts = opened.parts[m_state->track];
        auto& cursor = m_state->cursor;
        cursor.ready.clear();
        cursor.failure.reset();
        cursor.finished = false;
        cursor.target.reset();
        if (parts.segments.empty()) {
            enter(parts, cursor, 0);
            return {};
        }

        auto index = 0uz;
        for (auto i = 1uz; i < parts.segments.size(); i++) {
            if (time >= parts.segments[i].offset - parts.segments[i].pre_skip) {
                index = i;
            }
        }

        const auto& part = parts.segments[index];
        enter(parts, cursor, index);
        if (time <= part.offset - part.pre_skip) {
            return {};
        }

        const auto target =
            part.start + part.pre_skip + std::min(time - part.offset, part.last - part.start - part.pre_skip);
        const auto found = last_page_before(opened.source, part, target);
        if (!found) {
            return std::unexpected(found.error());
        }

        cursor.target = target;
        if (*found) {
            cursor.position = (*found)->first;
            cursor.next = (*found)->second;
            cursor.skip_first = true;
        }

        return {};
    }

    struct ogg::writer::state {
        media::file_sink sink;
        media::audio_stream stream;
        std::int64_t pre_skip{};
        std::uint64_t end{};
        std::uint32_t sequence{};
        std::vector<std::uint8_t> lacing{};
        std::vector<std::byte> body{};
        bool continued{};
        std::optional<std::int64_t> granule{};
        std::int64_t page_samples{};
        std::optional<std::int64_t> next{};
        std::optional<shortened_packet> shortened{};
        std::optional<media::stream> described{};
        bool closed{};

        auto emit(std::byte flags, std::optional<std::int64_t> page_granule,
                  std::span<const std::uint8_t> values, std::span<const std::byte> bytes)
            -> std::expected<void, rei::error> {
            const auto made = make_page(flags, page_granule, sequence, values, bytes);
            sequence++;
            if (auto written = sink.write(end, made); !written) {
                return written;
            }

            end += made.size();
            return {};
        }

        auto flush(std::byte flags) -> std::expected<void, rei::error> {
            const auto begun = continued ? continued_flag : std::byte{};
            if (auto written = emit(begun | flags, granule, lacing, body); !written) {
                return written;
            }

            lacing.clear();
            body.clear();
            granule.reset();
            page_samples = 0;
            continued = false;
            return {};
        }

        auto add(std::span<const std::byte> packet, std::int64_t length, std::int64_t ends)
            -> std::expected<void, rei::error> {
            if (!lacing.empty() && page_samples + length > stream.sound.rate) {
                if (auto flushed = flush(std::byte{}); !flushed) {
                    return flushed;
                }
            }

            const auto values = lacing_of(packet.size());
            auto offset = 0uz;
            for (const auto value : values) {
                if (lacing.size() == most_segments) {
                    if (auto flushed = flush(std::byte{}); !flushed) {
                        return flushed;
                    }

                    continued = offset > 0;
                }

                lacing.push_back(value);
                body.append_range(packet.subspan(offset, value));
                offset += value;
            }

            granule = ends;
            page_samples += length;
            return {};
        }

        auto patch_info() -> std::expected<void, rei::error> {
            const auto* const final = std::get_if<media::audio_stream>(&*described);
            if (final == nullptr || final->codec != stream.codec) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    "the stream described at the end isn't the Ogg file's stream",
                });
            }
            if (stream.codec == "opus") {
                if (final->config.size() < pre_skip_offset + 2 ||
                    with_pre_skip(final->config, final->priming) != stream.config) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        "the OpusHead described at the end differs from the one written, which Ogg can't "
                        "take back",
                    });
                }

                return {};
            }

            const auto info = detail::read_flac_info(final->config);
            if (!info) {
                return std::unexpected(info.error());
            }

            const auto before = detail::read_flac_info(stream.config);
            if (final->config.size() != flac_info_length || info->rate != before->rate ||
                info->channels != before->channels || info->depth != before->depth) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the STREAMINFO described at the end says {} Hz, {} channels and {} bits, "
                                "but the frames "
                                "written are {} Hz, {} channels and {} bits",
                                info->rate, info->channels, info->depth, before->rate, before->channels,
                                before->depth),
                });
            }

            const auto packet = flac_first_packet(final->config);
            const auto values = lacing_of(packet.size());
            return sink.write(0, make_page(first_flag, 0, 0, values, packet));
        }
    };

    ogg::writer::writer(std::unique_ptr<writer::state> state) noexcept : m_state(std::move(state)) {}
    ogg::writer::writer(writer&& other) noexcept = default;
    auto ogg::writer::operator=(writer&& other) noexcept -> writer& = default;
    ogg::writer::~writer() = default;

    auto ogg::writer::write(const media::packet& packet, std::size_t track)
        -> std::expected<void, rei::error> {
        auto& current = *m_state;
        if (current.closed) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "the Ogg writer is closed",
            });
        }
        if (track != 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the Ogg file has one track, not track {}", track),
            });
        }

        const auto length = detail::packet_length(current.stream, packet.data);
        if (!length) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("rei can't tell how many samples the {} packet at {} holds", current.stream.codec,
                            packet.time),
            });
        }

        const auto heard = packet.duration.value_or(*length);
        if (heard < 0 || heard > *length) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the packet at {} lasts {} samples, but it holds {}", packet.time, heard,
                            *length),
            });
        }
        if (current.shortened) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("only a track's last packet may be shorter than its "
                            "length, but the packet at {} lasts {} of its "
                            "{} samples and another follows it at {}",
                            current.shortened->time, current.shortened->heard, current.shortened->length,
                            packet.time),
            });
        }

        if (packet.time > latest_granule) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format("the packet at {} lies past the {} samples rei writes", packet.time,
                            latest_granule),
            });
        }

        const auto expected = current.next.value_or(-current.pre_skip);
        if (!current.next && packet.time != expected) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "the first packet starts at {}, but the stream's priming of {} samples puts it at {}",
                    packet.time, current.pre_skip, expected),
            });
        }
        if (packet.time < expected) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the packet at {} overlaps the one before it, which ends at {}", packet.time,
                            expected),
            });
        }
        if (packet.time > expected && !current.lacing.empty()) {
            if (auto flushed = current.flush(std::byte{}); !flushed) {
                return flushed;
            }
        }

        if (auto added = current.add(packet.data, *length, packet.time + heard + current.pre_skip); !added) {
            return added;
        }

        current.next = packet.time + *length;
        if (heard < *length) {
            current.shortened = shortened_packet{.time = packet.time, .heard = heard, .length = *length};
        }

        return {};
    }

    auto ogg::writer::describe(std::size_t track, const media::stream& stream) -> void {
        if (track == 0) {
            m_state->described = stream;
        }
    }

    auto ogg::writer::close() -> std::expected<void, rei::error> {
        auto& current = *m_state;
        if (current.closed) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "the Ogg writer is closed",
            });
        }

        current.closed = true;
        auto patched = current.described ? current.patch_info() : std::expected<void, rei::error>{};
        auto flushed = current.flush(last_flag);
        if (!flushed) {
            return flushed;
        }
        if (!patched) {
            return patched;
        }

        return current.sink.sync();
    }

    auto ogg::name() noexcept -> std::string_view {
        return "ogg";
    }

    auto ogg::matches(std::span<const std::byte> head) noexcept -> bool {
        return detail::begins_with(head, page_magic) && head.size() > 4 && head[4] == std::byte{};
    }

    auto ogg::open(media::file_source source) -> std::expected<ogg::file, rei::error> {
        const auto size = source.size();
        if (!size) {
            return std::unexpected(size.error());
        }

        auto first = page{};
        const auto found = find_page(source, 0, *size, *size, first);
        if (!found) {
            return std::unexpected(found.error());
        }
        if (!*found) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the file holds no Ogg page",
            });
        }
        if (!first.has(first_flag)) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the first Ogg page, at offset {}, doesn't begin a stream", first.offset),
            });
        }

        const auto links = read_links(source, *size, first.offset);
        if (!links) {
            return std::unexpected(links.error());
        }

        auto opened = file::state{.source = std::move(source), .tracks = {}, .parts = {}};
        const auto firsts = listed(links->front());
        for (auto j = 0uz; j < firsts.size(); j++) {
            const auto& entry = links->front().streams[firsts[j]];
            auto stream = *entry.stream;
            auto parts = track_parts{.problem = entry.problem};
            if (!parts.problem) {
                auto offset = media::ticks{};
                for (auto k = 0uz; k < links->size(); k++) {
                    const auto& each = (*links)[k];
                    const auto indices = listed(each);
                    if (j >= indices.size()) {
                        parts.after = rei::error{
                            media::error_code::not_supported,
                            std::format(
                                "link {} of the chained Ogg file, at offset {}, has no stream for track {}",
                                k + 1, each.start, j),
                        };
                        break;
                    }

                    const auto& here = each.streams[indices[j]];
                    if (k > 0) {
                        const auto changed = here.problem ? std::nullopt : change(stream, *here.stream);
                        if (here.problem || changed) {
                            parts.after = rei::error{
                                here.problem ? here.problem->code() : media::error_code::not_supported,
                                std::format("link {} of the chained Ogg file, at offset {}, {}", k + 1,
                                            each.start,
                                            here.problem ? here.problem->detail()
                                                         : std::format("changes track {}: {}", j, *changed)),
                            };
                            break;
                        }
                    }
                    if (!here.start || !here.data || !here.last) {
                        continue;
                    }

                    const auto heard = std::max<std::int64_t>(0, *here.last - *here.start - here.pre_skip);
                    if (heard > latest_granule - offset) {
                        parts.after = rei::error{
                            media::error_code::limit_exceeded,
                            std::format(
                                "link {} of the chained Ogg file, at offset {}, ends past the {} samples "
                                "rei reads",
                                k + 1, each.start, latest_granule),
                        };
                        break;
                    }

                    parts.segments.push_back({
                        .serial = here.serial,
                        .data = *here.data,
                        .end = each.end,
                        .start = *here.start,
                        .last = *here.last,
                        .pre_skip = here.pre_skip,
                        .offset = offset,
                    });
                    offset += heard;
                }

                std::get<media::audio_stream>(stream).duration = offset;
            }

            opened.tracks.push_back({.stream = std::move(stream)});
            opened.parts.push_back(std::move(parts));
        }

        return ogg::file{std::make_shared<const file::state>(std::move(opened))};
    }

    auto ogg::create(media::file_sink sink, std::span<const media::track_info> tracks)
        -> std::expected<ogg::writer, rei::error> {
        if (tracks.size() != 1) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("rei writes one track to an Ogg file, not {}", tracks.size()),
            });
        }
        if (auto writable = check_writable(tracks.front()); !writable) {
            return std::unexpected(writable.error());
        }

        const auto& stream = std::get<media::audio_stream>(tracks.front().stream);
        auto state = std::make_unique<writer::state>(writer::state{
            .sink = std::move(sink),
            .stream = stream,
            .pre_skip = stream.priming,
        });

        auto headers = std::vector<std::vector<std::byte>>{};
        if (stream.codec == "opus") {
            state->stream.config = with_pre_skip(stream.config, stream.priming);
            headers.push_back(state->stream.config);
            headers.push_back(opus_tags_packet());
        } else {
            headers.push_back(flac_first_packet(stream.config));
            headers.push_back(flac_comment_packet());
        }

        for (auto i = 0uz; i < headers.size(); i++) {
            const auto values = lacing_of(headers[i].size());
            if (auto written = state->emit(i == 0 ? first_flag : std::byte{}, 0, values, headers[i]);
                !written) {
                return std::unexpected(written.error());
            }
        }

        return ogg::writer{std::move(state)};
    }
} // namespace rei::media
