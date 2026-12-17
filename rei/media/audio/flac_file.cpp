#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/audio/flac.hpp"
#include "rei/media/audio/flac_detail.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    namespace {
        constexpr auto magic = std::string_view{"fLaC"};
        constexpr auto tag_magic = std::string_view{"ID3"};
        constexpr auto tag_header_length = 10uz;
        constexpr auto most_tags = 8uz;
        constexpr auto most_blocks = 4'096uz;
        constexpr auto block_header_length = 4uz;
        constexpr auto info_length = 34uz;
        constexpr auto seek_point_length = 18uz;
        constexpr auto placeholder = ~std::uint64_t{};
        constexpr auto longest_header = 16uz;
        constexpr auto shortest_frame = 3uz;
        constexpr auto chunk = std::size_t{1} << 18;
        constexpr auto near = std::uint64_t{1} << 16;
        constexpr auto most_wasted = std::uint64_t{1} << 24;
        constexpr auto mask_field = std::string_view{"WAVEFORMATEXTENSIBLE_CHANNEL_MASK="};
        constexpr auto most_speakers = std::uint32_t{1} << 18;

        enum class block_type : std::uint8_t {
            streaminfo = 0,
            seektable = 3,
            vorbis_comment = 4,
            forbidden = 127,
        };

        struct seek_point {
            std::uint64_t sample;
            std::uint64_t offset;
        };

        struct extent {
            std::uint64_t end;
            bool held;
        };

        struct located {
            std::uint64_t offset;
            detail::flac_header header;
        };

        auto big_endian(std::span<const std::byte> bytes) noexcept -> std::uint64_t {
            auto value = std::uint64_t{};
            for (const auto byte : bytes) {
                value = (value << 8) | std::to_integer<std::uint64_t>(byte);
            }

            return value;
        }

        auto little_endian(std::span<const std::byte> bytes) noexcept -> std::uint64_t {
            auto value = std::uint64_t{};
            for (auto i = bytes.size(); i > 0; i--) {
                value = (value << 8) | std::to_integer<std::uint64_t>(bytes[i - 1]);
            }

            return value;
        }

        auto has_magic(std::span<const std::byte> bytes, std::string_view expected) noexcept -> bool {
            return bytes.size() >= expected.size() &&
                   std::ranges::equal(bytes.first(expected.size()), std::as_bytes(std::span{expected}));
        }

        auto read_exactly(const media::file_source& source, std::uint64_t offset, std::size_t count,
                          std::string_view what) -> std::expected<std::vector<std::byte>, rei::error> {
            auto bytes = std::vector<std::byte>(count);
            const auto got = source.read(offset, bytes);
            if (!got) {
                return std::unexpected(got.error());
            }
            if (*got < count) {
                return std::unexpected(rei::error{
                    media::error_code::truncated,
                    std::format("the FLAC file ends inside {} at offset {}", what, offset),
                });
            }

            return bytes;
        }

        auto channel_mask(std::span<const std::byte> block) -> std::optional<std::uint32_t> {
            auto rest = block;
            const auto take = [&] -> std::optional<std::span<const std::byte>> {
                if (rest.size() < 4 || rest.size() - 4 < little_endian(rest.first(4))) {
                    return std::nullopt;
                }

                const auto taken = rest.subspan(4, static_cast<std::size_t>(little_endian(rest.first(4))));
                rest = rest.subspan(4 + taken.size());
                return taken;
            };
            if (!take() || rest.size() < 4) {
                return std::nullopt;
            }

            rest = rest.subspan(4);
            while (const auto field = take()) {
                const auto text =
                    std::string_view{reinterpret_cast<const char*>(field->data()), field->size()};
                if (text.size() <= mask_field.size() ||
                    !std::ranges::equal(text.substr(0, mask_field.size()), mask_field, {},
                                        [](char letter) -> int {
                                            return std::toupper(static_cast<unsigned char>(letter));
                                        })) {
                    continue;
                }

                auto value = text.substr(mask_field.size());
                if (value.size() > 2 && value[0] == '0' && (value[1] == 'x' || value[1] == 'X')) {
                    value.remove_prefix(2);
                }

                auto mask = std::uint32_t{};
                const auto [end, code] = std::from_chars(value.data(), value.data() + value.size(), mask, 16);
                if (code == std::errc{} && end == value.data() + value.size() && mask < most_speakers) {
                    return mask;
                }
            }

            return std::nullopt;
        }

        auto syncs_at(std::span<const std::byte> bytes, std::size_t index) noexcept -> bool {
            return bytes[index] == std::byte{0xff} && (bytes[index + 1] & std::byte{0xfe}) == std::byte{0xf8};
        }

        auto body_bound(const detail::flac_header& header, const detail::flac_info& info) noexcept
            -> std::uint64_t {
            const auto depth = std::uint64_t{header.depth.value_or(info.depth)} + 1;
            const auto bits =
                std::uint64_t{header.channels} * (8 + depth + (std::uint64_t{header.block} * depth));
            return (bits + (bits / 8) + 7) / 8;
        }

        class window {
          private:
            std::vector<std::byte> m_bytes{};
            std::uint64_t m_at{};

          public:
            std::uint64_t wasted{};

            auto view(const media::file_source& source, std::uint64_t size, std::uint64_t offset,
                      std::uint64_t count) -> std::expected<std::span<const std::byte>, rei::error> {
                const auto end = std::min(size, offset + count);
                if (offset >= end) {
                    return std::span<const std::byte>{};
                }
                if (offset < m_at || end > m_at + m_bytes.size()) {
                    m_bytes.resize(static_cast<std::size_t>(
                        std::min(size - offset, std::max<std::uint64_t>(2 * count, chunk))));
                    m_at = offset;
                    const auto got = source.read(offset, m_bytes);
                    if (!got) {
                        m_bytes.clear();
                        return std::unexpected(got.error());
                    }

                    m_bytes.resize(*got);
                }

                return std::span<const std::byte>{m_bytes}.subspan(static_cast<std::size_t>(offset - m_at));
            }
        };

        constexpr auto table_points = 100uz;
        constexpr auto point_spacing = 10U;
        constexpr auto most_samples = std::uint64_t{1} << 36;
        constexpr auto most_frames = std::uint64_t{1} << 31;
        constexpr auto least_block = std::uint16_t{16};
        constexpr auto last_block = std::byte{0x80};

        struct table_point {
            std::uint64_t sample;
            std::uint64_t offset;
            std::uint32_t block;
        };

        auto put_big(std::vector<std::byte>& into, std::uint64_t value, std::size_t width) -> void {
            for (auto i = width; i > 0; i--) {
                into.push_back(static_cast<std::byte>((value >> (8 * (i - 1))) & 0xff));
            }
        }

        auto put_little(std::vector<std::byte>& into, std::uint32_t value) -> void {
            for (auto i = 0U; i < 4; i++) {
                into.push_back(static_cast<std::byte>((value >> (8 * i)) & 0xff));
            }
        }

        auto put_block_header(std::vector<std::byte>& into, block_type type, std::size_t length, bool last)
            -> void {
            into.push_back(static_cast<std::byte>(type) | (last ? last_block : std::byte{}));
            put_big(into, length, 3);
        }

        auto renumber(std::span<const std::byte> frame, const detail::flac_header& header,
                      std::uint64_t number, std::vector<std::byte>& into) -> void {
            into.assign(frame.begin(), frame.begin() + static_cast<std::ptrdiff_t>(header.number_start));
            detail::write_flac_number(number, into);
            into.append_range(frame.subspan(header.number_end, header.length - 1 - header.number_end));
            into.push_back(static_cast<std::byte>(detail::flac_crc8(into)));
            into.append_range(frame.subspan(header.length, frame.size() - header.length - 2));
            put_big(into, detail::flac_crc16(into), 2);
        }
    } // namespace

    struct flac::file::state {
        media::file_source source;
        std::uint64_t size;
        std::uint64_t frames;
        detail::flac_info info;
        std::vector<media::track_info> tracks;
        std::vector<seek_point> points;
        bool variable;
        bool by_sample;
        std::uint32_t nominal;
        std::uint64_t start;

        [[nodiscard]] auto sample_of(const detail::flac_header& header) const noexcept -> std::uint64_t {
            return by_sample ? header.number : header.number * nominal;
        }

        [[nodiscard]] auto follows(const detail::flac_header& previous,
                                   const detail::flac_header& next) const noexcept -> bool {
            return next.variable == variable && sample_of(next) == sample_of(previous) + previous.block;
        }

        auto header_at(window& bytes, std::uint64_t offset) const
            -> std::expected<std::optional<detail::flac_header>, rei::error> {
            const auto view = bytes.view(source, size, offset, longest_header);
            if (!view) {
                return std::unexpected(view.error());
            }

            const auto header = detail::read_flac_header(*view);
            if (!header || header->variable != variable) {
                return std::nullopt;
            }

            return *header;
        }

        auto extent_of(window& bytes, std::uint64_t offset, const detail::flac_header& header) const
            -> std::expected<std::optional<extent>, rei::error> {
            const auto bound = header.length + body_bound(header, info) + 2;
            const auto found = bytes.view(source, size, offset, bound + longest_header);
            if (!found) {
                return std::unexpected(found.error());
            }

            const auto view = *found;
            const auto reaches_end = offset + view.size() == size;
            const auto last = std::min<std::size_t>(view.size(), static_cast<std::size_t>(bound));
            const auto zeros =
                [&](std::size_t end) -> std::pair<std::optional<std::size_t>, std::optional<std::size_t>> {
                auto crc = detail::flac_crc16(view.first(header.length));
                auto first = std::optional<std::size_t>{};
                auto latest = std::optional<std::size_t>{};
                for (auto i = header.length; i < end; i++) {
                    crc = detail::flac_crc16(view.subspan(i, 1), crc);
                    if (crc == 0 && i + 1 >= header.length + shortest_frame) {
                        first = first.value_or(i + 1);
                        latest = i + 1;
                    }
                }

                return {first, latest};
            };

            for (auto cut = header.length + 1; cut + 1 < view.size() && cut <= last; cut++) {
                if (!syncs_at(view, cut)) {
                    continue;
                }

                const auto next = detail::read_flac_header(view.subspan(cut));
                if (!next || !follows(header, *next)) {
                    continue;
                }
                if (detail::flac_crc16(view.first(cut)) == 0) {
                    return extent{.end = offset + cut, .held = true};
                }

                const auto latest = zeros(cut).second;
                return latest ? extent{.end = offset + *latest, .held = true}
                              : extent{.end = offset + cut, .held = false};
            }

            if (reaches_end && view.size() <= bound) {
                if (detail::flac_crc16(view) == 0) {
                    return extent{.end = size, .held = true};
                }

                const auto first = zeros(view.size()).first;
                return first ? extent{.end = offset + *first, .held = true}
                             : extent{.end = size, .held = false};
            }

            const auto first = zeros(last).first;
            if (!first) {
                return std::nullopt;
            }

            return extent{.end = offset + *first, .held = true};
        }

        auto locate(window& bytes, std::uint64_t from, std::uint64_t until) const
            -> std::expected<std::optional<located>, rei::error> {
            auto at = from;
            while (at < until && bytes.wasted <= most_wasted + (4 * size)) {
                const auto view = bytes.view(source, size, at, longest_header);
                if (!view) {
                    return std::unexpected(view.error());
                }
                if (view->size() < 2) {
                    return std::nullopt;
                }

                const auto limit =
                    static_cast<std::size_t>(std::min<std::uint64_t>(view->size() - 1, until - at));
                auto index = 0uz;
                while (index < limit && !syncs_at(*view, index)) {
                    index++;
                }

                at += index;
                if (index == limit) {
                    continue;
                }

                const auto header = header_at(bytes, at);
                if (!header) {
                    return std::unexpected(header.error());
                }
                if (*header) {
                    const auto found = extent_of(bytes, at, **header);
                    if (!found) {
                        return std::unexpected(found.error());
                    }
                    if (*found && (*found)->held) {
                        return located{.offset = at, .header = **header};
                    }

                    bytes.wasted += std::min(size - at, body_bound(**header, info));
                }

                at++;
            }

            return std::nullopt;
        }
    };

    struct flac::reader::state {
        std::shared_ptr<const file::state> opened;
        std::uint64_t position;
        window bytes;
    };

    flac::file::file(std::shared_ptr<const file::state> state) noexcept : m_state(std::move(state)) {}

    auto flac::file::tracks() const noexcept -> std::span<const media::track_info> {
        return m_state->tracks;
    }

    auto flac::file::track(std::size_t track) const -> std::expected<flac::reader, rei::error> {
        if (track >= m_state->tracks.size()) {
            return std::unexpected(detail::wrong_track("audio", track, m_state->tracks));
        }

        return flac::reader{std::make_unique<reader::state>(reader::state{
            .opened = m_state,
            .position = m_state->frames,
            .bytes = {},
        })};
    }

    flac::reader::reader(std::unique_ptr<reader::state> state) noexcept : m_state(std::move(state)) {}
    flac::reader::reader(reader&& other) noexcept = default;
    auto flac::reader::operator=(reader&& other) noexcept -> reader& = default;
    flac::reader::~reader() = default;

    auto flac::reader::read() -> std::expected<std::optional<media::packet>, rei::error> {
        const auto& file = *m_state->opened;
        auto& position = m_state->position;
        if (position >= file.size) {
            return std::nullopt;
        }

        const auto header = file.header_at(m_state->bytes, position);
        if (!header) {
            return std::unexpected(header.error());
        }
        if (*header) {
            const auto found = file.extent_of(m_state->bytes, position, **header);
            if (!found) {
                return std::unexpected(found.error());
            }
            if (*found) {
                const auto length = (*found)->end - position;
                const auto view = m_state->bytes.view(file.source, file.size, position, length);
                if (!view) {
                    return std::unexpected(view.error());
                }

                const auto frame = view->first(std::min(view->size(), static_cast<std::size_t>(length)));
                auto packet = media::packet{
                    .data = {frame.begin(), frame.end()},
                    .time = static_cast<media::ticks>(file.sample_of(**header)) -
                            static_cast<media::ticks>(file.start),
                    .key = true,
                };
                position = (*found)->end;
                return packet;
            }
        }

        const auto next = file.locate(m_state->bytes, position + 1, file.size);
        if (!next) {
            return std::unexpected(next.error());
        }

        const auto from = std::exchange(position, *next ? (*next)->offset : file.size);
        if (!*next) {
            return std::nullopt;
        }

        return std::unexpected(rei::error{
            media::error_code::invalid_data,
            std::format("{} bytes at offset {} of the FLAC file aren't a frame", position - from, from),
        });
    }

    auto flac::reader::seek(media::ticks time) -> std::expected<void, rei::error> {
        const auto& file = *m_state->opened;
        auto& bytes = m_state->bytes;
        const auto target = file.start + static_cast<std::uint64_t>(std::max<media::ticks>(time, 0));
        bytes.wasted = 0;

        auto low = file.frames;
        auto high = file.size;
        for (const auto& point : file.points) {
            if (point.offset >= file.size) {
                break;
            }
            if (point.sample <= target) {
                low = std::max(low, point.offset);
            } else {
                high = std::min(high, point.offset);
                break;
            }
        }

        const auto pointed = file.header_at(bytes, low);
        if (!pointed) {
            return std::unexpected(pointed.error());
        }
        if (!*pointed || file.sample_of(**pointed) > target) {
            low = file.frames;
            high = file.size;
        }

        const auto close_enough = std::max<std::uint64_t>(near, std::uint64_t{file.info.largest_frame} * 4);
        while (high > low && high - low > close_enough) {
            const auto middle = low + ((high - low) / 2);
            const auto found = file.locate(bytes, middle, high);
            if (!found) {
                return std::unexpected(found.error());
            }
            if (*found && file.sample_of((*found)->header) <= target) {
                low = (*found)->offset;
            } else {
                high = middle;
            }
        }

        auto chosen = std::optional<std::uint64_t>{};
        for (auto at = low; at < file.size;) {
            const auto header = file.header_at(bytes, at);
            if (!header) {
                return std::unexpected(header.error());
            }

            auto current = *header ? std::optional{located{.offset = at, .header = **header}} : std::nullopt;
            if (!current) {
                const auto found = file.locate(bytes, at + 1, file.size);
                if (!found) {
                    return std::unexpected(found.error());
                }
                if (!*found) {
                    break;
                }

                current = **found;
            }
            if (file.sample_of(current->header) > target && chosen) {
                break;
            }

            chosen = current->offset;
            if (file.sample_of(current->header) + current->header.block > target) {
                break;
            }

            const auto found = file.extent_of(bytes, current->offset, current->header);
            if (!found) {
                return std::unexpected(found.error());
            }

            at = *found ? (*found)->end : current->offset + 1;
        }

        m_state->position = chosen.value_or(file.size);
        return {};
    }

    auto flac::matches(std::span<const std::byte> head) noexcept -> bool {
        return has_magic(head, magic);
    }

    auto flac::open(media::file_source source) -> std::expected<flac::file, rei::error> {
        const auto size = source.size();
        if (!size) {
            return std::unexpected(size.error());
        }

        auto offset = std::uint64_t{};
        for (auto i = 0uz; i < most_tags; i++) {
            auto head = std::array<std::byte, tag_header_length>{};
            const auto got = source.read(offset, head);
            if (!got) {
                return std::unexpected(got.error());
            }
            if (*got < head.size() || !has_magic(head, tag_magic)) {
                break;
            }

            auto length = std::uint64_t{};
            for (const auto byte : std::span{head}.subspan(6, 4)) {
                length = (length << 7) | std::to_integer<std::uint64_t>(byte & std::byte{0x7f});
            }

            const auto footed = (head[5] & std::byte{0x10}) != std::byte{};
            offset += length + (tag_header_length * (footed ? 2 : 1));
        }

        auto signature = std::array<std::byte, 4>{};
        const auto got = source.read(offset, signature);
        if (!got) {
            return std::unexpected(got.error());
        }
        if (*got < signature.size() || !has_magic(signature, magic)) {
            return std::unexpected(rei::error{
                media::error_code::unknown_format,
                std::format("there is no fLaC signature at offset {}", offset),
            });
        }

        offset += magic.size();
        auto streaminfo = std::optional<std::vector<std::byte>>{};
        auto points = std::vector<seek_point>{};
        auto mask = std::optional<std::uint32_t>{};
        for (auto count = 0uz;; count++) {
            if (count == most_blocks) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the FLAC file has more than {} metadata blocks", most_blocks),
                });
            }

            const auto head = read_exactly(source, offset, block_header_length, "a metadata block header");
            if (!head) {
                return std::unexpected(head.error());
            }

            const auto last = ((*head)[0] & std::byte{0x80}) != std::byte{};
            const auto type =
                static_cast<block_type>(std::to_integer<std::uint8_t>((*head)[0] & std::byte{0x7f}));
            const auto length = big_endian(std::span{*head}.subspan(1));
            const auto body = offset + block_header_length;
            if (type == block_type::forbidden) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the metadata block at offset {} has the forbidden type 127", offset),
                });
            }
            if (length > *size - body) {
                return std::unexpected(rei::error{
                    media::error_code::truncated,
                    std::format("the metadata block at offset {} claims {} bytes, past the end of the file",
                                offset, length),
                });
            }
            if (!streaminfo && (type != block_type::streaminfo || length < info_length)) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the first metadata block at offset {} isn't a STREAMINFO record", offset),
                });
            }

            if (type == block_type::streaminfo && !streaminfo) {
                const auto read = read_exactly(source, body, info_length, "the STREAMINFO record");
                if (!read) {
                    return std::unexpected(read.error());
                }

                streaminfo = *read;
            } else if (type == block_type::seektable || type == block_type::vorbis_comment) {
                const auto read =
                    read_exactly(source, body, static_cast<std::size_t>(length), "a metadata block");
                if (!read) {
                    return std::unexpected(read.error());
                }
                if (type == block_type::vorbis_comment) {
                    mask = mask ? mask : channel_mask(*read);
                } else {
                    for (auto i = 0uz; i + seek_point_length <= read->size(); i += seek_point_length) {
                        const auto point = std::span{*read}.subspan(i, seek_point_length);
                        const auto sample = big_endian(point.first(8));
                        if (sample != placeholder && (points.empty() || sample > points.back().sample)) {
                            points.push_back({.sample = sample, .offset = big_endian(point.subspan(8, 8))});
                        }
                    }
                }
            }

            offset = body + length;
            if (last) {
                break;
            }
        }

        const auto info = detail::read_flac_info(*streaminfo);
        if (!info) {
            return std::unexpected(info.error());
        }
        if (info->depth < 4) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the STREAMINFO record has {} bits per sample, FLAC has 4 to 32", info->depth),
            });
        }

        for (auto& point : points) {
            point.offset = offset + std::min(point.offset, *size);
        }

        auto layout = detail::named_layout(info->channels);
        if (mask) {
            layout.speakers = std::cmp_equal(std::popcount(*mask), layout.count) ? *mask : 0;
        }

        auto opened = file::state{
            .source = std::move(source),
            .size = *size,
            .frames = offset,
            .info = *info,
            .tracks = {},
            .points = std::move(points),
            .variable = info->smallest_block != info->largest_block,
            .by_sample = false,
            .nominal = info->largest_block,
            .start = 0,
        };
        auto bytes = window{};
        for (const auto variable : {opened.variable, !opened.variable}) {
            opened.variable = variable;
            opened.by_sample = variable;
            const auto first = opened.locate(bytes, offset, *size);
            if (!first) {
                return std::unexpected(first.error());
            }
            if (!*first) {
                continue;
            }

            const auto& header = (*first)->header;
            const auto found = opened.extent_of(bytes, (*first)->offset, header);
            const auto next =
                found.and_then([&](const std::optional<extent>& end)
                                   -> std::expected<std::optional<detail::flac_header>, rei::error> {
                    return end ? opened.header_at(bytes, end->end)
                               : std::expected<std::optional<detail::flac_header>, rei::error>{};
                });
            if (!next) {
                return std::unexpected(next.error());
            }

            opened.by_sample =
                variable || (*next && header.block > 1 && (*next)->number == header.number + header.block);
            opened.nominal = header.block;
            opened.start = opened.sample_of(header);
            break;
        }

        auto stream = media::audio_stream{
            .codec = "flac",
            .config = *streaminfo,
            .sound = {.rate = info->rate, .channels = layout},
            .depth = info->depth,
            .time_base = {.numerator = 1, .denominator = info->rate},
            .priming = 0,
            .preroll = 0,
            .duration =
                info->samples != 0 ? std::optional{static_cast<media::ticks>(info->samples)} : std::nullopt,
        };
        opened.tracks.push_back({.stream = std::move(stream)});
        return flac::file{std::make_shared<const file::state>(std::move(opened))};
    }

    struct flac::writer::state {
        media::file_sink sink;
        detail::flac_info base;
        std::optional<detail::flac_info> described{};
        std::uint64_t table_at;
        std::uint64_t frames_at;
        std::uint64_t end;
        std::uint64_t frames{};
        std::uint64_t samples{};
        media::ticks start{};
        bool variable{};
        bool by_sample{};
        std::uint64_t first_number{};
        std::uint32_t first_block{};
        std::uint32_t latest_block{};
        std::optional<std::uint32_t> smallest_block{};
        std::uint32_t largest_block{};
        std::uint32_t smallest_frame{};
        std::uint32_t largest_frame{};
        bool ended{};
        bool closed{};
        std::vector<table_point> points{};
        std::uint64_t spacing;
        std::uint64_t next_point{};
        std::vector<std::byte> scratch{};
    };

    flac::writer::writer(std::unique_ptr<writer::state> state) noexcept : m_state(std::move(state)) {}
    flac::writer::writer(writer&& other) noexcept = default;
    auto flac::writer::operator=(writer&& other) noexcept -> writer& = default;
    flac::writer::~writer() = default;

    auto flac::writer::write(const media::packet& packet, std::size_t track)
        -> std::expected<void, rei::error> {
        auto& current = *m_state;
        if (current.closed) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "the FLAC writer is closed",
            });
        }
        if (track != 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a FLAC file holds one track, and the packet is for track {}", track),
            });
        }

        const auto header = detail::read_flac_header(packet.data);
        if (!header || packet.data.size() < header->length + header->channels + 2 ||
            detail::flac_crc16(packet.data) != 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the packet of {} bytes isn't a whole FLAC frame", packet.data.size()),
            });
        }

        const auto& info = current.base;
        if (header->channels != info.channels || header->rate.value_or(info.rate) != info.rate ||
            header->depth.value_or(info.depth) != info.depth) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the FLAC frame has {} channels at {} Hz and {} bits, the stream {} at {} "
                            "Hz and {} bits",
                            header->channels, header->rate.value_or(info.rate),
                            header->depth.value_or(info.depth), info.channels, info.rate, info.depth),
            });
        }
        if (header->block > info.largest_block) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the FLAC frame holds {} samples, and the stream's STREAMINFO record "
                            "allows {}",
                            header->block, info.largest_block),
            });
        }
        if (packet.data.size() > header->length + body_bound(*header, info) + 2) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the FLAC frame of {} bytes is longer than any frame of {} samples can be",
                            packet.data.size(), header->block),
            });
        }
        if (current.frames > 0 && header->variable != current.variable) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "the FLAC frame's blocking strategy isn't the one of the stream's first frame",
            });
        }
        if (current.frames == 1 && !header->variable) {
            current.by_sample =
                header->number - current.first_number == current.samples && current.samples > 1;
        }
        if (current.frames > 0 && current.latest_block < least_block) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "a FLAC frame came after one of {} samples, and only the last may hold fewer than {}",
                    current.latest_block, least_block),
            });
        }
        if (current.frames > 0 && !header->variable && !current.by_sample &&
            (current.ended || header->block > current.first_block)) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a FLAC frame of {} samples came after one of {} in a stream of fixed "
                            "blocks of {}, where only the last may be shorter",
                            header->block, current.latest_block, current.first_block),
            });
        }
        if (packet.duration && std::cmp_less(*packet.duration, header->block)) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the packet's duration is {} ticks, and FLAC can't end a frame of {} "
                            "samples early",
                            *packet.duration, header->block),
            });
        }

        const auto base = media::time_base{.numerator = 1, .denominator = info.rate};
        if (current.frames == 0 && base.to_duration(packet.time) == std::chrono::nanoseconds::max()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the packet starts {} ticks into the stream, past the 292 years rei's times hold",
                            packet.time),
            });
        }

        const auto expected = current.start + static_cast<media::ticks>(current.samples);
        if (current.frames > 0 && packet.time != expected) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the packet starts at tick {} and the FLAC stream is at {}; FLAC holds no "
                            "gaps or overlaps",
                            packet.time, expected),
            });
        }

        const auto counted = header->variable || current.by_sample;
        const auto number = counted ? current.samples : current.frames;
        if (counted ? current.samples >= most_samples : current.frames >= most_frames) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format("a FLAC stream can't number a frame at sample {}", current.samples),
            });
        }

        auto bytes = std::span<const std::byte>{packet.data};
        if (header->number != number) {
            renumber(bytes, *header, number, current.scratch);
            bytes = current.scratch;
        }
        if (auto written = current.sink.write(current.end, bytes); !written) {
            return written;
        }

        if (current.samples >= current.next_point) {
            if (current.points.size() == table_points) {
                for (auto i = 0uz; i < table_points / 2; i++) {
                    current.points[i] = current.points[2 * i];
                }
                current.points.resize(table_points / 2);
                current.spacing *= 2;
            }

            current.points.push_back({
                .sample = current.samples,
                .offset = current.end - current.frames_at,
                .block = header->block,
            });
            current.next_point = ((current.samples / current.spacing) + 1) * current.spacing;
        }

        const auto size = static_cast<std::uint32_t>(bytes.size());
        if (current.frames == 0) {
            current.start = packet.time;
            current.variable = header->variable;
            current.first_number = header->number;
            current.first_block = header->block;
            current.smallest_frame = size;
        } else {
            current.smallest_block =
                std::min(current.smallest_block.value_or(current.latest_block), current.latest_block);
        }

        current.latest_block = header->block;
        current.largest_block = std::max(current.largest_block, header->block);
        current.smallest_frame = std::min(current.smallest_frame, size);
        current.largest_frame = std::max(current.largest_frame, size);
        current.ended = header->block < current.first_block;
        current.end += bytes.size();
        current.frames++;
        current.samples += header->block;
        return {};
    }

    auto flac::writer::describe(std::size_t track, const media::stream& stream) -> void {
        const auto* const sound = std::get_if<media::audio_stream>(&stream);
        if (track != 0 || sound == nullptr || !flac::matches(*sound)) {
            return;
        }

        if (auto info = detail::read_flac_info(sound->config)) {
            m_state->described = *info;
        }
    }

    auto flac::writer::close() -> std::expected<void, rei::error> {
        auto& current = *m_state;
        if (current.closed) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "the FLAC writer is closed",
            });
        }

        current.closed = true;
        if (auto synced = current.sink.sync(); !synced) {
            return synced;
        }

        auto info = current.base;
        info.samples = current.samples < most_samples ? current.samples : 0;
        info.md5 = {};
        for (const auto& known : {current.described, std::optional{current.base}}) {
            if (known && current.samples > 0 && known->samples == current.samples) {
                info.md5 = known->md5;
                break;
            }
        }
        if (current.frames > 0) {
            const auto largest = std::max<std::uint32_t>(current.largest_block, least_block);
            info.largest_block = static_cast<std::uint16_t>(largest);
            info.smallest_block = static_cast<std::uint16_t>(
                std::clamp<std::uint32_t>(current.smallest_block.value_or(largest), least_block, largest));
            info.smallest_frame = current.smallest_frame;
            info.largest_frame = current.largest_frame;
        }
        if (current.variable && info.smallest_block == info.largest_block) {
            if (info.largest_block > least_block) {
                info.smallest_block--;
            } else {
                info.largest_block++;
            }
        }
        if (auto written =
                current.sink.write(magic.size() + block_header_length, detail::write_flac_info(info));
            !written) {
            return written;
        }

        auto table = std::vector<std::byte>{};
        for (const auto& point : current.points) {
            put_big(table, point.sample, 8);
            put_big(table, point.offset, 8);
            put_big(table, point.block, 2);
        }
        if (auto written = current.sink.write(current.table_at, table); !written) {
            return written;
        }

        return current.sink.sync();
    }

    auto flac::create(media::file_sink sink, std::span<const media::track_info> tracks)
        -> std::expected<flac::writer, rei::error> {
        if (tracks.size() != 1 || !std::holds_alternative<media::audio_stream>(tracks[0].stream)) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                "rei writes one sound track in a FLAC file",
            });
        }

        const auto& stream = std::get<media::audio_stream>(tracks[0].stream);
        if (!flac::matches(stream)) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("a FLAC file holds FLAC, not {}", stream.codec),
            });
        }

        const auto info = detail::read_flac_info(stream.config);
        if (!info) {
            return std::unexpected(info.error());
        }
        if (info->channels != stream.sound.channels.count || info->rate != stream.sound.rate) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the STREAMINFO record has {} channels at {} Hz, the stream {} at {} Hz",
                            info->channels, info->rate, stream.sound.channels.count, stream.sound.rate),
            });
        }

        auto unknown = *info;
        unknown.smallest_frame = 0;
        unknown.largest_frame = 0;
        unknown.samples = 0;
        unknown.md5 = {};

        auto head = std::vector<std::byte>{};
        head.append_range(std::as_bytes(std::span{magic}));
        put_block_header(head, block_type::streaminfo, info_length, false);
        head.append_range(detail::write_flac_info(unknown));
        if (stream.sound.channels != detail::named_layout(info->channels)) {
            const auto field = std::format("{}0x{:X}", mask_field, stream.sound.channels.speakers);
            put_block_header(head, block_type::vorbis_comment, 4 + 4 + 4 + field.size(), false);
            put_little(head, 0);
            put_little(head, 1);
            put_little(head, static_cast<std::uint32_t>(field.size()));
            head.append_range(std::as_bytes(std::span{field}));
        }

        put_block_header(head, block_type::seektable, table_points * seek_point_length, true);
        const auto table_at = head.size();
        for (auto i = 0uz; i < table_points; i++) {
            put_big(head, placeholder, 8);
            put_big(head, 0, 8);
            put_big(head, 0, 2);
        }
        if (auto written = sink.write(0, head); !written) {
            return std::unexpected(written.error());
        }

        return flac::writer{std::make_unique<writer::state>(writer::state{
            .sink = std::move(sink),
            .base = *info,
            .table_at = table_at,
            .frames_at = head.size(),
            .end = head.size(),
            .spacing = std::uint64_t{point_spacing} * info->rate,
        })};
    }
} // namespace rei::media
