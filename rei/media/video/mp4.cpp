#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/mp4.hpp"

namespace rei::media {
    namespace {
        constexpr auto largest_moov = std::uint64_t{1} << 27;
        constexpr auto most_samples = std::size_t{1} << 22;

        struct box {
            std::string type;
            std::span<const std::byte> data;
        };

        struct header {
            std::string type;
            std::uint64_t size;
            std::uint64_t length;
        };

        struct sample_entry {
            std::string_view type;
            std::string_view codec;
            std::string_view config;
        };

        struct sample {
            std::uint64_t offset;
            media::ticks decode_time;
            media::ticks time;
            media::ticks duration;
            std::uint32_t size;
            bool key;
        };

        struct video_track {
            media::video_stream video;
            std::vector<sample> samples;
        };

        constexpr auto sample_entries = std::to_array<sample_entry>({
            {.type = "avc1", .codec = "h264", .config = "avcC"},
            {.type = "avc3", .codec = "h264", .config = "avcC"},
            {.type = "hvc1", .codec = "h265", .config = "hvcC"},
            {.type = "hev1", .codec = "h265", .config = "hvcC"},
            {.type = "av01", .codec = "av1", .config = "av1C"},
        });

        auto name_of(std::span<const std::byte> bytes) -> std::string {
            return bytes.first(4) | std::views::transform([](std::byte value) -> char {
                       const auto code = std::to_integer<std::uint8_t>(value);
                       return code >= 0x20 && code <= 0x7e ? static_cast<char>(code) : '?';
                   }) |
                   std::ranges::to<std::string>();
        }

        template <typename ValueType>
        auto big_endian(std::span<const std::byte> bytes, std::size_t offset) noexcept -> ValueType {
            auto value = ValueType{};
            for (const auto byte : bytes.subspan(offset, sizeof(ValueType))) {
                value = static_cast<ValueType>((value << 8) | std::to_integer<ValueType>(byte));
            }

            return value;
        }

        auto read_header(std::span<const std::byte> bytes, std::uint64_t left, std::string_view where,
                         media::error_code past) -> std::expected<header, rei::error> {
            auto head = header{
                .type = name_of(bytes.subspan(4)),
                .size = big_endian<std::uint32_t>(bytes, 0),
                .length = 8,
            };
            if (head.size == 1 && left < 16) {
                return std::unexpected(rei::error{
                    past,
                    std::format("the {} box {} has a 64-bit size but only {} bytes", head.type, where, left),
                });
            }

            if (head.size == 1) {
                head.size = big_endian<std::uint64_t>(bytes, 8);
                head.length = 16;
            } else if (head.size == 0) {
                head.size = left;
            }

            if (head.size < head.length) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} box {} says it is {} bytes, less than its header", head.type, where,
                                head.size),
                });
            }
            if (head.size > left) {
                return std::unexpected(rei::error{
                    past,
                    std::format("the {} box {} is {} bytes, more than the {} left", head.type, where,
                                head.size, left),
                });
            }

            return head;
        }

        auto fields(const box& item, std::size_t size) -> std::expected<void, rei::error> {
            if (item.data.size() < size) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} box has {} bytes, too few for its fields", item.type,
                                item.data.size()),
                });
            }

            return {};
        }

        auto children(const box& parent, std::size_t skip) -> std::expected<std::vector<box>, rei::error> {
            if (auto checked = fields(parent, skip); !checked) {
                return std::unexpected(checked.error());
            }

            const auto where = std::format("in the {} box", parent.type);
            auto found = std::vector<box>{};
            for (auto rest = parent.data.subspan(skip); rest.size() >= 8;) {
                const auto head = read_header(rest, rest.size(), where, media::error_code::invalid_data);
                if (!head) {
                    return std::unexpected(head.error());
                }

                found.push_back(
                    {.type = head->type, .data = rest.subspan(head->length, head->size - head->length)});
                rest = rest.subspan(head->size);
            }

            return found;
        }

        auto child(std::span<const box> boxes, std::string_view type, std::string_view parent)
            -> std::expected<box, rei::error> {
            const auto found = std::ranges::find(boxes, type, &box::type);
            if (found == boxes.end()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} box has no {} box", parent, type),
                });
            }

            return *found;
        }

        auto entries(const box& table, std::size_t offset, std::size_t width)
            -> std::expected<std::span<const std::byte>, rei::error> {
            if (auto checked = fields(table, offset + 4); !checked) {
                return std::unexpected(checked.error());
            }

            const auto count = std::size_t{big_endian<std::uint32_t>(table.data, offset)};
            const auto rest = table.data.subspan(offset + 4);
            if (count > rest.size() / width) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} box lists {} entries of {} bytes, more than its {} bytes hold",
                                table.type, count, width, rest.size()),
                });
            }

            return rest.first(count * width);
        }

        auto read_moov(media::file_source& source, std::uint64_t size)
            -> std::expected<std::vector<std::byte>, rei::error> {
            auto offset = std::uint64_t{};
            while (size - offset >= 8) {
                auto bytes = std::array<std::byte, 16>{};
                const auto wanted =
                    std::span{bytes}.first(std::min<std::size_t>(bytes.size(), size - offset));
                const auto got = source.read(offset, wanted);
                if (!got) {
                    return std::unexpected(got.error());
                }
                if (*got < wanted.size()) {
                    return std::unexpected(rei::error{
                        media::error_code::truncated,
                        std::format("the file ended at offset {}, before its size of {}", offset + *got,
                                    size),
                    });
                }

                const auto head = read_header(wanted, size - offset, std::format("at offset {}", offset),
                                              media::error_code::truncated);
                if (!head) {
                    return std::unexpected(head.error());
                }
                if (head->type != "moov") {
                    offset += head->size;
                    continue;
                }

                const auto length = head->size - head->length;
                if (length > largest_moov) {
                    return std::unexpected(rei::error{
                        media::error_code::limit_exceeded,
                        std::format("the moov box at offset {} is {} bytes, more than the {} rei reads",
                                    offset, length, largest_moov),
                    });
                }

                auto moov = std::vector<std::byte>(length);
                const auto read = source.read(offset + head->length, moov);
                if (!read) {
                    return std::unexpected(read.error());
                }
                if (*read < moov.size()) {
                    return std::unexpected(rei::error{
                        media::error_code::truncated,
                        std::format("the file ended inside the moov box at offset {}", offset),
                    });
                }

                return moov;
            }

            return std::unexpected(rei::error{media::error_code::invalid_data, "the file has no moov box"});
        }

        auto describe(const box& entry, const sample_entry& kind)
            -> std::expected<media::video_stream, rei::error> {
            const auto boxes = children(entry, 78);
            if (!boxes) {
                return std::unexpected(boxes.error());
            }

            const auto config = child(*boxes, kind.config, entry.type);
            if (!config) {
                return std::unexpected(config.error());
            }

            const auto width = big_endian<std::uint16_t>(entry.data, 24);
            const auto height = big_endian<std::uint16_t>(entry.data, 26);
            if (width == 0 || height == 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} sample entry describes {}x{} frames", entry.type, width, height),
                });
            }

            const auto record = config->data;
            auto chroma_format = std::uint32_t{1};
            auto luma_depth = std::uint32_t{8};
            auto chroma_depth = std::uint32_t{8};
            if (kind.codec == "av1") {
                if (auto checked = fields(*config, 4); !checked) {
                    return std::unexpected(checked.error());
                }

                constexpr auto subsampled = std::to_array<std::uint32_t>({3, 3, 2, 1});
                const auto flags = std::to_integer<std::uint32_t>(record[2]);
                if ((flags & 0x40) != 0) {
                    luma_depth = (flags & 0x20) != 0 ? 12 : 10;
                }

                chroma_depth = luma_depth;
                chroma_format = (flags & 0x10) != 0 ? 0 : subsampled[(flags >> 2) & 0x03];
            } else if (kind.codec == "h265") {
                if (auto checked = fields(*config, 23); !checked) {
                    return std::unexpected(checked.error());
                }

                chroma_format = std::to_integer<std::uint32_t>(record[16]) & 0x03;
                luma_depth = (std::to_integer<std::uint32_t>(record[17]) & 0x07) + 8;
                chroma_depth = (std::to_integer<std::uint32_t>(record[18]) & 0x07) + 8;
            } else {
                if (auto checked = fields(*config, 6); !checked) {
                    return std::unexpected(checked.error());
                }

                auto rest = record.subspan(5);
                for (const auto mask : {std::size_t{0x1f}, std::size_t{0xff}}) {
                    if (rest.empty()) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("the avcC box's parameter sets run past its {} bytes", record.size()),
                        });
                    }

                    const auto count = std::to_integer<std::size_t>(rest[0]) & mask;
                    rest = rest.subspan(1);
                    for (auto i = 0uz; i < count; i++) {
                        if (rest.size() < 2 || rest.size() - 2 < big_endian<std::uint16_t>(rest, 0)) {
                            return std::unexpected(rei::error{
                                media::error_code::invalid_data,
                                std::format("the avcC box's parameter sets run past its {} bytes",
                                            record.size()),
                            });
                        }

                        rest = rest.subspan(2uz + big_endian<std::uint16_t>(rest, 0));
                    }
                }

                const auto profile = std::to_integer<std::uint32_t>(record[1]);
                const auto extended =
                    !std::ranges::contains(std::array<std::uint32_t, 3>{66, 77, 88}, profile);
                if (extended && rest.size() >= 4) {
                    chroma_format = std::to_integer<std::uint32_t>(rest[0]) & 0x03;
                    luma_depth = (std::to_integer<std::uint32_t>(rest[1]) & 0x07) + 8;
                    chroma_depth = (std::to_integer<std::uint32_t>(rest[2]) & 0x07) + 8;
                } else if (extended && profile != 100) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format(
                            "the avcC box of this h264 stream (profile {}) doesn't give its chroma format "
                            "and bit depth",
                            profile),
                    });
                }
            }

            constexpr auto chroma_names =
                std::to_array<std::string_view>({"4:0:0", "4:2:0", "4:2:2", "4:4:4"});
            if (chroma_format != 1) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("the {} stream is {}, rei reads 4:2:0 video only", kind.codec,
                                chroma_names[chroma_format]),
                });
            }
            if (luma_depth != chroma_depth || (luma_depth != 8 && luma_depth != 10 && luma_depth != 12)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("the {} stream has {}-bit luma and {}-bit chroma, rei reads 8, 10 or 12 bits "
                                "for both",
                                kind.codec, luma_depth, chroma_depth),
                });
            }

            constexpr auto formats = std::to_array<media::frame_format>({
                media::frame_format::nv12,
                media::frame_format::p010,
                media::frame_format::p012,
            });
            auto frames = media::frame_info{
                .width = width,
                .height = height,
                .format = formats[(luma_depth - 8) / 2],
                .color =
                    {
                        .primaries = media::primaries::unspecified,
                        .transfer = media::transfer::unspecified,
                    },
                .matrix = media::matrix::unspecified,
                .range = media::range::limited,
            };
            for (const auto& colr : *boxes) {
                if (colr.type != "colr") {
                    continue;
                }
                if (auto checked = fields(colr, 4); !checked) {
                    return std::unexpected(checked.error());
                }

                const auto colour_type = name_of(colr.data);
                if (colour_type != "nclx" && colour_type != "nclc") {
                    continue;
                }
                if (auto checked = fields(colr, colour_type == "nclx" ? 11 : 10); !checked) {
                    return std::unexpected(checked.error());
                }

                const auto points = std::array{
                    big_endian<std::uint16_t>(colr.data, 4),
                    big_endian<std::uint16_t>(colr.data, 6),
                    big_endian<std::uint16_t>(colr.data, 8),
                };
                if (std::ranges::any_of(points, [](std::uint16_t point) -> bool { return point > 0xff; })) {
                    continue;
                }

                const auto full =
                    colour_type == "nclx" && (std::to_integer<std::uint32_t>(colr.data[10]) & 0x80) != 0;
                frames.color = {
                    .primaries = static_cast<media::primaries>(points[0]),
                    .transfer = static_cast<media::transfer>(points[1]),
                };
                frames.matrix = static_cast<media::matrix>(points[2]);
                frames.range = full ? media::range::full : media::range::limited;
                break;
            }

            return media::video_stream{
                .codec = std::string{kind.codec},
                .config = record | std::ranges::to<std::vector>(),
                .frames = frames,
            };
        }

        auto orientation_of(const box& tkhd) -> std::expected<media::orientation, rei::error> {
            const auto wide = !tkhd.data.empty() && tkhd.data[0] == std::byte{1};
            if (auto checked = fields(tkhd, wide ? 88 : 76); !checked) {
                return std::unexpected(checked.error());
            }

            constexpr auto turns = std::to_array<std::pair<std::array<std::int32_t, 4>, media::orientation>>({
                {{1, 0, 0, 1}, media::orientation::upright},
                {{-1, 0, 0, 1}, media::orientation::mirrored},
                {{-1, 0, 0, -1}, media::orientation::rotated_180},
                {{1, 0, 0, -1}, media::orientation::flipped},
                {{0, 1, 1, 0}, media::orientation::transposed},
                {{0, 1, -1, 0}, media::orientation::rotated_90},
                {{0, -1, -1, 0}, media::orientation::transversed},
                {{0, -1, 1, 0}, media::orientation::rotated_270},
            });

            const auto matrix = wide ? 52uz : 40uz;
            const auto positions = std::array{0uz, 1uz, 3uz, 4uz};
            auto signs = std::array<std::int32_t, 4>{};
            for (auto i = 0uz; i < signs.size(); i++) {
                const auto value = static_cast<std::int32_t>(
                    big_endian<std::uint32_t>(tkhd.data, matrix + (positions[i] * 4)));
                signs[i] = (value > 0 ? 1 : 0) - (value < 0 ? 1 : 0);
            }

            for (const auto& [pattern, orientation] : turns) {
                if (pattern == signs) {
                    return orientation;
                }
            }

            return media::orientation::upright;
        }

        auto edit_of(std::span<const box> trak, std::uint32_t movie_scale, std::uint32_t media_scale)
            -> std::expected<media::ticks, rei::error> {
            const auto edts = std::ranges::find(trak, "edts", &box::type);
            if (edts == trak.end()) {
                return 0;
            }

            const auto edits = children(*edts, 0);
            if (!edits) {
                return std::unexpected(edits.error());
            }

            const auto elst = std::ranges::find(*edits, "elst", &box::type);
            if (elst == edits->end()) {
                return 0;
            }

            const auto wide = !elst->data.empty() && elst->data[0] == std::byte{1};
            const auto width = wide ? 20uz : 12uz;
            const auto table = entries(*elst, 4, width);
            if (!table) {
                return std::unexpected(table.error());
            }

            const auto count = table->size() / width;
            const auto duration_of = [&](std::size_t entry) -> std::uint64_t {
                return wide ? big_endian<std::uint64_t>(*table, entry * width)
                            : big_endian<std::uint32_t>(*table, entry * width);
            };
            const auto start_of = [&](std::size_t entry) -> media::ticks {
                return wide
                           ? static_cast<media::ticks>(big_endian<std::uint64_t>(*table, (entry * width) + 8))
                           : static_cast<std::int32_t>(
                                 big_endian<std::uint32_t>(*table, (entry * width) + 4));
            };

            auto empty = media::ticks{};
            auto first = 0uz;
            if (count > 0 && start_of(0) == -1) {
                if (duration_of(0) > std::uint64_t{std::numeric_limits<media::ticks>::max()}) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the elst box has an empty edit of {} ticks", duration_of(0)),
                    });
                }

                const auto movie_base = media::time_base{.numerator = 1, .denominator = movie_scale};
                const auto media_base = media::time_base{.numerator = 1, .denominator = media_scale};
                empty =
                    media_base.to_ticks(movie_base.to_duration(static_cast<media::ticks>(duration_of(0))));
                first = 1;
            }

            const auto start = count > first ? start_of(first) : media::ticks{};
            if (start < -1) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the elst box has an edit at media time {}", start),
                });
            }

            return empty - std::max(start, media::ticks{});
        }

        auto index(std::span<const box> stbl, media::ticks shift)
            -> std::expected<std::vector<sample>, rei::error> {
            const auto stsz = std::ranges::find(stbl, "stsz", &box::type);
            const auto stz2 = std::ranges::find(stbl, "stz2", &box::type);
            const auto sizes = stsz != stbl.end() ? stsz : stz2;
            if (sizes == stbl.end()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    "the stbl box has neither an stsz nor an stz2 box",
                });
            }
            if (auto checked = fields(*sizes, 12); !checked) {
                return std::unexpected(checked.error());
            }

            const auto count = std::size_t{big_endian<std::uint32_t>(sizes->data, 8)};
            if (count > most_samples) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the video track has {} samples, more than the {} rei indexes", count,
                                most_samples),
                });
            }

            const auto constant = big_endian<std::uint32_t>(sizes->data, 4);
            auto bits = std::to_integer<std::size_t>(sizes->data[7]);
            if (sizes != stz2) {
                bits = constant == 0 ? 32 : 0;
            }

            const auto table = sizes->data.subspan(12);
            if (sizes == stz2 && bits != 4 && bits != 8 && bits != 16) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the stz2 box has {}-bit sizes, not 4, 8 or 16", bits),
                });
            }
            if (((count * bits) + 7) / 8 > table.size()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} box lists {} sizes, more than its {} bytes hold", sizes->type, count,
                                sizes->data.size()),
                });
            }

            auto samples = std::vector<sample>(count);
            for (auto i = 0uz; i < count; i++) {
                switch (bits) {
                case 0:
                    samples[i].size = constant;
                    break;
                case 4:
                    samples[i].size =
                        (std::to_integer<std::uint32_t>(table[i / 2]) >> (i % 2 == 0 ? 4 : 0)) & 0x0f;
                    break;
                case 8:
                    samples[i].size = std::to_integer<std::uint32_t>(table[i]);
                    break;
                case 16:
                    samples[i].size = big_endian<std::uint16_t>(table, i * 2);
                    break;
                default:
                    samples[i].size = big_endian<std::uint32_t>(table, i * 4);
                    break;
                }
            }

            const auto stts =
                child(stbl, "stts", "stbl")
                    .and_then([](const box& found) -> std::expected<std::span<const std::byte>, rei::error> {
                        return entries(found, 4, 8);
                    });
            if (!stts) {
                return std::unexpected(stts.error());
            }

            auto next = 0uz;
            auto clock = media::ticks{};
            for (auto run = 0uz; run < stts->size() / 8; run++) {
                const auto length = std::size_t{big_endian<std::uint32_t>(*stts, run * 8)};
                const auto delta = big_endian<std::uint32_t>(*stts, (run * 8) + 4);
                if (length > count - next) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the stts box times more than the {} samples", count),
                    });
                }

                for (auto i = 0uz; i < length; i++) {
                    samples[next].decode_time = clock;
                    samples[next].time = clock;
                    samples[next].duration = delta;
                    clock += delta;
                    next++;
                }
            }
            if (next != count) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the stts box times {} of the {} samples", next, count),
                });
            }

            auto behind = media::ticks{};
            if (const auto ctts = std::ranges::find(stbl, "ctts", &box::type); ctts != stbl.end()) {
                const auto offsets = entries(*ctts, 4, 8);
                if (!offsets) {
                    return std::unexpected(offsets.error());
                }

                next = 0;
                for (auto run = 0uz; run < offsets->size() / 8; run++) {
                    const auto length = std::size_t{big_endian<std::uint32_t>(*offsets, run * 8)};
                    const auto offset =
                        static_cast<std::int32_t>(big_endian<std::uint32_t>(*offsets, (run * 8) + 4));
                    if (length > count - next) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("the ctts box offsets more than the {} samples", count),
                        });
                    }

                    behind = std::max(behind, -media::ticks{offset});
                    for (auto i = 0uz; i < length; i++) {
                        samples[next].time += offset;
                        next++;
                    }
                }
                if (next != count) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the ctts box offsets {} of the {} samples", next, count),
                    });
                }
            }

            const auto stsc =
                child(stbl, "stsc", "stbl")
                    .and_then([](const box& found) -> std::expected<std::span<const std::byte>, rei::error> {
                        return entries(found, 4, 12);
                    });
            if (!stsc) {
                return std::unexpected(stsc.error());
            }

            const auto stco = std::ranges::find(stbl, "stco", &box::type);
            const auto co64 = std::ranges::find(stbl, "co64", &box::type);
            const auto chunks = stco != stbl.end() ? stco : co64;
            if (chunks == stbl.end()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    "the stbl box has neither an stco nor a co64 box",
                });
            }

            const auto width = chunks == co64 ? 8uz : 4uz;
            const auto starts = entries(*chunks, 4, width);
            if (!starts) {
                return std::unexpected(starts.error());
            }

            const auto chunk_count = starts->size() / width;
            const auto run_count = stsc->size() / 12;
            next = 0;
            for (auto run = 0uz; run < run_count; run++) {
                const auto first = std::size_t{big_endian<std::uint32_t>(*stsc, run * 12)};
                const auto per_chunk = std::size_t{big_endian<std::uint32_t>(*stsc, (run * 12) + 4)};
                const auto description = big_endian<std::uint32_t>(*stsc, (run * 12) + 8);
                const auto last = run + 1 < run_count
                                      ? std::size_t{big_endian<std::uint32_t>(*stsc, (run + 1) * 12)}
                                      : chunk_count + 1;
                if ((run == 0 && first != 1) || first >= last || last > chunk_count + 1) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the stsc box's runs don't rise from chunk 1 through the {} chunks",
                                    chunk_count),
                    });
                }
                if (description != 1) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format("samples use sample description {}, rei reads the first only",
                                    description),
                    });
                }

                for (auto chunk = first - 1; chunk < last - 1; chunk++) {
                    auto offset = width == 8 ? big_endian<std::uint64_t>(*starts, chunk * 8)
                                             : big_endian<std::uint32_t>(*starts, chunk * 4);
                    for (auto i = 0uz; i < per_chunk; i++) {
                        if (next == count) {
                            return std::unexpected(rei::error{
                                media::error_code::invalid_data,
                                std::format("the chunks hold more than the {} samples", count),
                            });
                        }
                        if (samples[next].size > std::numeric_limits<std::uint64_t>::max() - offset) {
                            return std::unexpected(rei::error{
                                media::error_code::invalid_data,
                                std::format("sample {} ends past 2^64 bytes", next + 1),
                            });
                        }

                        samples[next].offset = offset;
                        offset += samples[next].size;
                        next++;
                    }
                }
            }
            if (next != count) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the chunks hold {} of the {} samples", next, count),
                });
            }

            const auto stss = std::ranges::find(stbl, "stss", &box::type);
            if (stss == stbl.end()) {
                for (auto& item : samples) {
                    item.key = true;
                }
            } else {
                const auto keys = entries(*stss, 4, 4);
                if (!keys) {
                    return std::unexpected(keys.error());
                }

                for (auto i = 0uz; i < keys->size() / 4; i++) {
                    const auto number = std::size_t{big_endian<std::uint32_t>(*keys, i * 4)};
                    if (number == 0 || number > count) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("the stss box names sample {} of {}", number, count),
                        });
                    }

                    samples[number - 1].key = true;
                }
            }

            auto order = std::views::iota(0uz, count) | std::ranges::to<std::vector>();
            std::ranges::stable_sort(order, {},
                                     [&](std::size_t item) -> media::ticks { return samples[item].time; });
            for (auto i = 0uz; i + 1 < order.size(); i++) {
                samples[order[i]].duration = samples[order[i + 1]].time - samples[order[i]].time;
            }

            auto lowest = media::ticks{};
            auto highest = media::ticks{};
            for (const auto& item : samples) {
                lowest = std::min({lowest, item.time, item.decode_time - behind});
                highest = std::max(highest, item.time + item.duration);
            }
            if ((shift > 0 && highest > std::numeric_limits<media::ticks>::max() - shift) ||
                (shift < 0 && lowest < std::numeric_limits<media::ticks>::min() - shift)) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the edit list moves the track by {} ticks, past what 64 bits hold", shift),
                });
            }

            for (auto& item : samples) {
                item.time += shift;
                item.decode_time = item.decode_time - behind + shift;
            }

            return samples;
        }

        auto parse(std::span<const std::byte> moov) -> std::expected<video_track, rei::error> {
            const auto inside = [](const box& found) -> std::expected<std::vector<box>, rei::error> {
                return children(found, 0);
            };

            const auto movie = inside({.type = "moov", .data = moov});
            if (!movie) {
                return std::unexpected(movie.error());
            }
            if (std::ranges::contains(*movie, "mvex", &box::type)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    "the moov box has an mvex box, and fragmented MP4 isn't supported yet",
                });
            }

            const auto mvhd = child(*movie, "mvhd", "moov");
            if (!mvhd) {
                return std::unexpected(mvhd.error());
            }

            const auto movie_wide = !mvhd->data.empty() && mvhd->data[0] == std::byte{1};
            if (auto checked = fields(*mvhd, movie_wide ? 24 : 16); !checked) {
                return std::unexpected(checked.error());
            }

            const auto movie_scale = big_endian<std::uint32_t>(mvhd->data, movie_wide ? 20 : 12);
            if (movie_scale == 0) {
                return std::unexpected(
                    rei::error{media::error_code::invalid_data, "the mvhd box has a timescale of 0"});
            }

            auto skipped = std::vector<std::string>{};
            for (const auto& track : *movie) {
                if (track.type != "trak") {
                    continue;
                }

                const auto trak = inside(track);
                if (!trak) {
                    return std::unexpected(trak.error());
                }

                const auto mdia = child(*trak, "mdia", "trak").and_then(inside);
                if (!mdia) {
                    return std::unexpected(mdia.error());
                }

                const auto hdlr = child(*mdia, "hdlr", "mdia");
                if (!hdlr) {
                    return std::unexpected(hdlr.error());
                }
                if (auto checked = fields(*hdlr, 12); !checked) {
                    return std::unexpected(checked.error());
                }
                if (name_of(hdlr->data.subspan(8)) != "vide") {
                    continue;
                }

                const auto stbl =
                    child(*mdia, "minf", "mdia")
                        .and_then(inside)
                        .and_then([](const std::vector<box>& minf) -> std::expected<box, rei::error> {
                            return child(minf, "stbl", "minf");
                        })
                        .and_then(inside);
                if (!stbl) {
                    return std::unexpected(stbl.error());
                }

                const auto descriptions =
                    child(*stbl, "stsd", "stbl")
                        .and_then([](const box& stsd) -> std::expected<std::vector<box>, rei::error> {
                            return children(stsd, 8);
                        });
                if (!descriptions) {
                    return std::unexpected(descriptions.error());
                }
                if (descriptions->empty()) {
                    return std::unexpected(
                        rei::error{media::error_code::invalid_data, "the stsd box describes no samples"});
                }

                const auto& entry = descriptions->front();
                const auto kind = std::ranges::find(sample_entries, entry.type, &sample_entry::type);
                if (kind == sample_entries.end()) {
                    skipped.push_back(entry.type);
                    continue;
                }

                const auto mdhd = child(*mdia, "mdhd", "mdia");
                if (!mdhd) {
                    return std::unexpected(mdhd.error());
                }

                const auto media_wide = !mdhd->data.empty() && mdhd->data[0] == std::byte{1};
                if (auto checked = fields(*mdhd, media_wide ? 24 : 16); !checked) {
                    return std::unexpected(checked.error());
                }

                const auto media_scale = big_endian<std::uint32_t>(mdhd->data, media_wide ? 20 : 12);
                if (media_scale == 0) {
                    return std::unexpected(
                        rei::error{media::error_code::invalid_data, "the mdhd box has a timescale of 0"});
                }

                const auto orientation = child(*trak, "tkhd", "trak").and_then(orientation_of);
                if (!orientation) {
                    return std::unexpected(orientation.error());
                }

                auto video = describe(entry, *kind);
                if (!video) {
                    return std::unexpected(video.error());
                }

                const auto shift = edit_of(*trak, movie_scale, media_scale);
                if (!shift) {
                    return std::unexpected(shift.error());
                }

                auto samples = index(*stbl, *shift);
                if (!samples) {
                    return std::unexpected(samples.error());
                }

                auto end = media::ticks{};
                for (const auto& item : *samples) {
                    end = std::max(end, item.time + item.duration);
                }

                video->orientation = *orientation;
                video->time_base = {.numerator = 1, .denominator = media_scale};
                video->duration = end;
                return video_track{.video = std::move(*video), .samples = std::move(*samples)};
            }

            if (skipped.empty()) {
                return std::unexpected(
                    rei::error{media::error_code::not_supported, "the file has no video track"});
            }

            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the file has no video track rei reads, only {}",
                            skipped | std::views::join_with(std::string_view{", "}) |
                                std::ranges::to<std::string>()),
            });
        }
    } // namespace

    struct mp4::reader::state {
        media::file_source source;
        std::uint64_t size;
        media::video_stream video;
        std::vector<sample> samples;
        std::size_t next;
    };

    mp4::reader::reader(std::unique_ptr<reader::state> state) noexcept : m_state(std::move(state)) {}
    mp4::reader::reader(reader&& other) noexcept = default;
    auto mp4::reader::operator=(reader&& other) noexcept -> reader& = default;
    mp4::reader::~reader() = default;

    auto mp4::reader::video() const noexcept -> const media::video_stream& {
        return m_state->video;
    }

    auto mp4::reader::read() -> std::expected<std::optional<media::packet>, rei::error> {
        auto& current = *m_state;
        if (current.next == current.samples.size()) {
            return std::nullopt;
        }

        const auto& item = current.samples[current.next];
        const auto number = current.next + 1;
        current.next++;
        if (item.offset > current.size || item.size > current.size - item.offset) {
            return std::unexpected(rei::error{
                media::error_code::truncated,
                std::format("sample {} at offset {} is {} bytes, past the end of the file at {}", number,
                            item.offset, item.size, current.size),
            });
        }

        auto data = std::vector<std::byte>(item.size);
        const auto got = current.source.read(item.offset, data);
        if (!got) {
            return std::unexpected(got.error());
        }
        if (*got < data.size()) {
            return std::unexpected(rei::error{
                media::error_code::truncated,
                std::format("the file ended inside sample {} at offset {}", number, item.offset),
            });
        }

        return media::packet{
            .data = std::move(data),
            .time = item.time,
            .decode_time = item.decode_time,
            .duration = item.duration,
            .key = item.key,
        };
    }

    auto mp4::reader::seek(media::ticks time) -> std::expected<void, rei::error> {
        auto& current = *m_state;
        auto chosen = std::optional<std::size_t>{};
        for (auto i = 0uz; i < current.samples.size(); i++) {
            const auto& item = current.samples[i];
            if (item.key && item.time <= time && (!chosen || item.time > current.samples[*chosen].time)) {
                chosen = i;
            }
        }

        current.next = chosen.value_or(0);
        return {};
    }

    auto mp4::name() noexcept -> std::string_view {
        return "mp4";
    }

    auto mp4::matches(std::span<const std::byte> head) noexcept -> bool {
        constexpr auto first_boxes =
            std::to_array<std::string_view>({"ftyp", "moov", "mdat", "free", "skip", "wide"});
        return head.size() >= 8 && std::ranges::any_of(first_boxes, [&](std::string_view type) -> bool {
                   return std::ranges::equal(head.subspan(4, 4), std::as_bytes(std::span{type}));
               });
    }

    auto mp4::open(media::file_source source) -> std::expected<mp4::reader, rei::error> {
        const auto size = source.size();
        if (!size) {
            return std::unexpected(size.error());
        }

        auto track = read_moov(source, *size).and_then(parse);
        if (!track) {
            return std::unexpected(track.error());
        }

        return mp4::reader{std::make_unique<mp4::reader::state>(mp4::reader::state{
            .source = std::move(source),
            .size = *size,
            .video = std::move(track->video),
            .samples = std::move(track->samples),
            .next = 0,
        })};
    }
} // namespace rei::media
