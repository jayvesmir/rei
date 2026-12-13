#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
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
#include "rei/media/video/detail.hpp"
#include "rei/media/video/mp4.hpp"

namespace rei::media {
    namespace {
        constexpr auto largest_moov = std::uint64_t{1} << 27;
        constexpr auto most_samples = std::size_t{1} << 22;
        constexpr auto largest_record = largest_moov / 8;
        constexpr auto widest_field = std::uint64_t{std::numeric_limits<std::uint32_t>::max()};
        constexpr auto latest_offset = std::uint64_t{std::numeric_limits<std::int32_t>::max()};
        constexpr auto widest_side = std::uint32_t{std::numeric_limits<std::uint16_t>::max()};
        constexpr auto finest_timescale = std::uint32_t{1'000'000'000};
        constexpr auto front_length = std::uint64_t{16};
        constexpr auto major_brand = std::string_view{"isom"};
        constexpr auto minor_version = std::uint64_t{0x200};
        constexpr auto unity = std::uint64_t{0x10000};
        constexpr auto unity_corner = std::uint64_t{0x40000000};
        constexpr auto unity_volume = std::uint64_t{0x100};
        constexpr auto resolution = std::uint64_t{72} << 16;
        constexpr auto colour_depth = std::uint64_t{24};
        constexpr auto undetermined_language = std::uint64_t{0x55c4};
        constexpr auto track_in_movie = std::uint64_t{3};
        constexpr auto version_1 = std::uint64_t{1} << 24;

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

        struct written_codec {
            std::string_view codec;
            std::string_view entry;
            std::string_view record;
            std::string_view brands;
        };

        struct written_sample {
            std::optional<media::ticks> decode_time;
            media::ticks time;
            std::uint32_t size;
            bool key;
        };

        struct edit {
            std::uint64_t duration;
            std::optional<std::uint64_t> start;
        };

        constexpr auto sample_entries = std::to_array<sample_entry>({
            {.type = "avc1", .codec = "h264", .config = "avcC"},
            {.type = "avc3", .codec = "h264", .config = "avcC"},
            {.type = "hvc1", .codec = "h265", .config = "hvcC"},
            {.type = "hev1", .codec = "h265", .config = "hvcC"},
            {.type = "av01", .codec = "av1", .config = "av1C"},
        });

        constexpr auto written_codecs = std::to_array<written_codec>({
            {.codec = "av1", .entry = "av01", .record = "av1C", .brands = "isomav01iso2mp41"},
            {.codec = "h264", .entry = "avc1", .record = "avcC", .brands = "isomiso2avc1mp41"},
            {.codec = "h265", .entry = "hvc1", .record = "hvcC", .brands = "isomiso2mp41"},
        });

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

        auto read_header(std::span<const std::byte> bytes, std::uint64_t left, std::string_view where,
                         media::error_code past) -> std::expected<header, rei::error> {
            auto head = header{
                .type = detail::printable(bytes.subspan(4, 4)),
                .size = detail::big_endian<std::uint32_t>(bytes, 0),
                .length = 8,
            };
            if (head.size == 1 && left < 16) {
                return std::unexpected(rei::error{
                    past,
                    std::format("the {} box {} has a 64-bit size but only {} bytes", head.type, where, left),
                });
            }

            if (head.size == 1) {
                head.size = detail::big_endian<std::uint64_t>(bytes, 8);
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

            const auto count = std::size_t{detail::big_endian<std::uint32_t>(table.data, offset)};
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

            const auto width = detail::big_endian<std::uint16_t>(entry.data, 24);
            const auto height = detail::big_endian<std::uint16_t>(entry.data, 26);
            if (width == 0 || height == 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} sample entry describes {}x{} frames", entry.type, width, height),
                });
            }

            const auto format = detail::frame_format_of(kind.codec, config->data);
            if (!format) {
                return std::unexpected(format.error());
            }

            auto frames = media::frame_info{
                .width = width,
                .height = height,
                .format = *format,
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

                const auto colour_type = detail::printable(colr.data.first(4));
                if (colour_type != "nclx" && colour_type != "nclc") {
                    continue;
                }
                if (auto checked = fields(colr, colour_type == "nclx" ? 11 : 10); !checked) {
                    return std::unexpected(checked.error());
                }

                const auto full =
                    colour_type == "nclx" && (std::to_integer<std::uint32_t>(colr.data[10]) & 0x80) != 0;
                const auto coloured = detail::with_colour(frames,
                                                          {
                                                              detail::big_endian<std::uint16_t>(colr.data, 4),
                                                              detail::big_endian<std::uint16_t>(colr.data, 6),
                                                              detail::big_endian<std::uint16_t>(colr.data, 8),
                                                          },
                                                          full);
                if (coloured) {
                    frames = *coloured;
                    break;
                }
            }

            return media::video_stream{
                .codec = std::string{kind.codec},
                .config = config->data | std::ranges::to<std::vector>(),
                .frames = frames,
            };
        }

        auto orientation_of(const box& tkhd) -> std::expected<media::orientation, rei::error> {
            const auto wide = !tkhd.data.empty() && tkhd.data[0] == std::byte{1};
            if (auto checked = fields(tkhd, wide ? 88 : 76); !checked) {
                return std::unexpected(checked.error());
            }

            const auto matrix = wide ? 52uz : 40uz;
            const auto positions = std::array{0uz, 1uz, 3uz, 4uz};
            auto signs = std::array<std::int32_t, 4>{};
            for (auto i = 0uz; i < signs.size(); i++) {
                const auto value = static_cast<std::int32_t>(
                    detail::big_endian<std::uint32_t>(tkhd.data, matrix + (positions[i] * 4)));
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
                return wide ? detail::big_endian<std::uint64_t>(*table, entry * width)
                            : detail::big_endian<std::uint32_t>(*table, entry * width);
            };
            const auto start_of = [&](std::size_t entry) -> media::ticks {
                return wide ? static_cast<media::ticks>(
                                  detail::big_endian<std::uint64_t>(*table, (entry * width) + 8))
                            : static_cast<std::int32_t>(
                                  detail::big_endian<std::uint32_t>(*table, (entry * width) + 4));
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

            const auto count = std::size_t{detail::big_endian<std::uint32_t>(sizes->data, 8)};
            if (count > most_samples) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the video track has {} samples, more than the {} rei indexes", count,
                                most_samples),
                });
            }

            const auto constant = detail::big_endian<std::uint32_t>(sizes->data, 4);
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
                    samples[i].size = detail::big_endian<std::uint16_t>(table, i * 2);
                    break;
                default:
                    samples[i].size = detail::big_endian<std::uint32_t>(table, i * 4);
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
                const auto length = std::size_t{detail::big_endian<std::uint32_t>(*stts, run * 8)};
                const auto delta = detail::big_endian<std::uint32_t>(*stts, (run * 8) + 4);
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
                    const auto length = std::size_t{detail::big_endian<std::uint32_t>(*offsets, run * 8)};
                    const auto offset =
                        static_cast<std::int32_t>(detail::big_endian<std::uint32_t>(*offsets, (run * 8) + 4));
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
                const auto first = std::size_t{detail::big_endian<std::uint32_t>(*stsc, run * 12)};
                const auto per_chunk = std::size_t{detail::big_endian<std::uint32_t>(*stsc, (run * 12) + 4)};
                const auto description = detail::big_endian<std::uint32_t>(*stsc, (run * 12) + 8);
                const auto last = run + 1 < run_count
                                      ? std::size_t{detail::big_endian<std::uint32_t>(*stsc, (run + 1) * 12)}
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
                    auto offset = width == 8 ? detail::big_endian<std::uint64_t>(*starts, chunk * 8)
                                             : detail::big_endian<std::uint32_t>(*starts, chunk * 4);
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
                    const auto number = std::size_t{detail::big_endian<std::uint32_t>(*keys, i * 4)};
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

            const auto movie_scale = detail::big_endian<std::uint32_t>(mvhd->data, movie_wide ? 20 : 12);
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
                if (detail::printable(hdlr->data.subspan(8, 4)) != "vide") {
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

                const auto media_scale = detail::big_endian<std::uint32_t>(mdhd->data, media_wide ? 20 : 12);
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

        auto boxed(std::string_view type, std::initializer_list<std::span<const std::byte>> parts)
            -> std::vector<std::byte> {
            auto size = std::uint64_t{8};
            for (const auto part : parts) {
                size += part.size();
            }

            auto bytes = std::vector<std::byte>{};
            detail::append_big_endian(bytes, size, 4);
            bytes.append_range(std::as_bytes(std::span{type}));
            for (const auto part : parts) {
                bytes.append_range(part);
            }

            return bytes;
        }

        auto run_table(std::span<const std::uint64_t> values) -> std::vector<std::byte> {
            auto runs = values | std::views::chunk_by(std::ranges::equal_to{});
            auto table = std::vector<std::byte>{};
            detail::append_big_endian(table, 0, 4);
            detail::append_big_endian(table, static_cast<std::uint64_t>(std::ranges::distance(runs)), 4);
            for (const auto run : runs) {
                detail::append_big_endian(table, std::ranges::size(run), 4);
                detail::append_big_endian(table, run.front(), 4);
            }

            return table;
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

    struct mp4::writer::state {
        media::file_sink sink;
        std::string_view codec;
        media::time_base base;
        std::uint64_t timescale;
        std::uint64_t unit;
        std::uint32_t width;
        std::uint32_t height;
        std::array<std::int32_t, 4> turn;
        std::vector<std::byte> entry;
        std::uint64_t data;
        std::uint64_t end;
        std::vector<written_sample> samples;
        std::optional<media::ticks> last_duration;
        bool closed;
    };

    mp4::writer::writer(std::unique_ptr<writer::state> state) noexcept : m_state(std::move(state)) {}
    mp4::writer::writer(writer&& other) noexcept = default;
    auto mp4::writer::operator=(writer&& other) noexcept -> writer& = default;
    mp4::writer::~writer() = default;

    auto mp4::writer::write(const media::packet& packet) -> std::expected<void, rei::error> {
        auto& current = *m_state;
        if (current.closed) {
            return std::unexpected(
                rei::error{media::error_code::invalid_argument, "the MP4 writer is closed"});
        }
        if (packet.time < 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "the packet's time is {} ticks, before the stream's start, where an MP4 edit list would "
                    "hide it",
                    packet.time),
            });
        }
        if (packet.duration) {
            const auto length = *packet.duration;
            if (length < 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the packet's duration is {} ticks", length),
                });
            }
            if (length > std::numeric_limits<media::ticks>::max() - packet.time ||
                current.base.to_duration(packet.time + length) == std::chrono::nanoseconds::max()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format(
                        "the packet ends {} + {} ticks into the stream, past the 292 years rei's times hold",
                        packet.time, length),
                });
            }
            if (std::cmp_greater(length, widest_field / current.unit)) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the packet lasts {} ticks, more than the {} an MP4 sample's duration holds",
                                length, widest_field / current.unit),
                });
            }
        } else if (current.base.to_duration(packet.time) == std::chrono::nanoseconds::max()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the packet starts {} ticks into the stream, past the 292 years rei's times hold",
                            packet.time),
            });
        }

        auto decode_time = packet.decode_time;
        if (!decode_time && current.codec == "av1") {
            decode_time = packet.time;
        }
        if (!current.samples.empty() &&
            current.samples.back().decode_time.has_value() != decode_time.has_value()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                decode_time
                    ? std::format(
                          "the packet decodes at {} ticks, but the packets before it have no decode time, "
                          "and the writer derives the decode times of a stream whose packets give none",
                          *decode_time)
                    : std::format(
                          "the packet at time {} has no decode time, but the packets before it have one, "
                          "and the writer takes the decode times of a stream whose packets give them",
                          packet.time),
            });
        }

        if (decode_time) {
            const auto decode = *decode_time;
            if (decode > packet.time) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the packet's time of {} ticks is before its decode time of {}", packet.time,
                                decode),
                });
            }

            const auto shown_after =
                static_cast<std::uint64_t>(packet.time) - static_cast<std::uint64_t>(decode);
            if (current.codec == "av1" && shown_after != 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the av1 packet's time of {} ticks isn't its decode time of {}, and AV1 in "
                                "MP4 has no composition offsets",
                                packet.time, decode),
                });
            }
            if (shown_after > latest_offset / current.unit) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the packet is shown {} ticks after it is decoded, more than the {} an MP4 "
                                "composition offset holds",
                                shown_after, latest_offset / current.unit),
                });
            }

            if (!current.samples.empty()) {
                const auto before = *current.samples.back().decode_time;
                if (decode < before) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        packet.decode_time
                            ? std::format("the packet decodes at {} ticks, before the packet before it at {}",
                                          decode, before)
                            : std::format(
                                  "the av1 packet's time of {} ticks is before the time of the packet "
                                  "before it, {}, and AV1 in MP4 has no composition offsets",
                                  decode, before),
                    });
                }

                const auto after = static_cast<std::uint64_t>(decode) - static_cast<std::uint64_t>(before);
                if (after > widest_field / current.unit) {
                    return std::unexpected(rei::error{
                        media::error_code::limit_exceeded,
                        std::format(
                            "the packet decodes {} ticks after the packet before it, more than the {} an MP4 "
                            "sample's duration holds",
                            after, widest_field / current.unit),
                    });
                }
            }
        }

        if (packet.data.size() > widest_field) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format("the packet holds {} bytes, more than the {} an MP4 sample holds",
                            packet.data.size(), widest_field),
            });
        }
        if (current.samples.size() == most_samples) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format("the track holds {} samples already, as many as rei reads", most_samples),
            });
        }

        if (auto written = current.sink.write(current.end, packet.data); !written) {
            return written;
        }

        current.samples.push_back({
            .decode_time = decode_time,
            .time = packet.time,
            .size = static_cast<std::uint32_t>(packet.data.size()),
            .key = packet.key,
        });
        current.last_duration = packet.duration;
        current.end += packet.data.size();
        return {};
    }

    auto mp4::writer::close() -> std::expected<void, rei::error> {
        auto& current = *m_state;
        if (current.closed) {
            return std::unexpected(
                rei::error{media::error_code::invalid_argument, "the MP4 writer is closed"});
        }

        current.closed = true;
        const auto& samples = current.samples;
        const auto unit = current.unit;
        if (samples.size() == 1 && !current.last_duration) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "the track's one sample has no duration, and there is no sample before it to take one from",
            });
        }

        auto decodes = std::vector<media::ticks>{};
        if (samples.empty() || samples.front().decode_time) {
            decodes = samples | std::views::transform([](const written_sample& item) -> media::ticks {
                          return *item.decode_time;
                      }) |
                      std::ranges::to<std::vector>();
        } else {
            auto shown =
                samples | std::views::transform(&written_sample::time) | std::ranges::to<std::vector>();
            std::ranges::sort(shown);
            auto amount = media::ticks{};
            for (auto i = 0uz; i < samples.size(); i++) {
                amount = std::max(amount, shown[i] - samples[i].time);
            }
            decodes =
                shown |
                std::views::transform([&](media::ticks time) -> media::ticks { return time - amount; }) |
                std::ranges::to<std::vector>();
        }

        auto deltas = std::vector<std::uint64_t>{};
        auto offsets = std::vector<std::uint64_t>{};
        auto sizes = std::vector<std::byte>{};
        auto keys = std::vector<std::byte>{};
        auto key_count = 0uz;
        auto latest = 0uz;
        for (auto i = 0uz; i < samples.size(); i++) {
            const auto& item = samples[i];
            if (i + 1 < samples.size()) {
                const auto apart = static_cast<std::uint64_t>(decodes[i + 1] - decodes[i]);
                if (apart > widest_field / unit) {
                    return std::unexpected(rei::error{
                        media::error_code::limit_exceeded,
                        std::format("the decode times derived for samples {} and {} are {} ticks apart, more "
                                    "than the {} an MP4 sample's duration holds",
                                    i + 1, i + 2, apart, widest_field / unit),
                    });
                }

                deltas.push_back(apart * unit);
            } else {
                deltas.push_back(current.last_duration
                                     ? static_cast<std::uint64_t>(*current.last_duration) * unit
                                     : deltas.back());
            }

            const auto shown_after = static_cast<std::uint64_t>(item.time - decodes[i]);
            if (shown_after > latest_offset / unit) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("sample {} is shown {} ticks after the decode time derived for it, more than "
                                "the {} an MP4 composition offset holds",
                                i + 1, shown_after, latest_offset / unit),
                });
            }

            offsets.push_back(shown_after * unit);
            detail::append_big_endian(sizes, item.size, 4);
            if (item.key) {
                detail::append_big_endian(keys, i + 1, 4);
                key_count++;
            }
            if (item.time >= samples[latest].time) {
                latest = i;
            }
        }

        const auto end = samples.empty()
                             ? std::uint64_t{}
                             : (static_cast<std::uint64_t>(samples[latest].time) * unit) + deltas[latest];
        if (end > static_cast<std::uint64_t>(std::numeric_limits<media::ticks>::max()) ||
            media::time_base{.numerator = 1, .denominator = static_cast<std::uint32_t>(current.timescale)}
                    .to_duration(static_cast<media::ticks>(end)) == std::chrono::nanoseconds::max()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "the frame shown last, at {} ticks, lasts {} ticks, past the 292 years rei's times hold",
                    samples[latest].time, deltas[latest] / unit),
            });
        }

        auto edits = std::vector<edit>{};
        auto media_duration = std::uint64_t{};
        if (!samples.empty()) {
            const auto first = decodes.front() * static_cast<media::ticks>(unit);
            media_duration =
                ((static_cast<std::uint64_t>(decodes.back()) - static_cast<std::uint64_t>(decodes.front())) *
                 unit) +
                deltas.back();
            if (first < 0) {
                edits.push_back(
                    {.duration = end, .start = std::uint64_t{} - static_cast<std::uint64_t>(first)});
            } else if (first > 0) {
                edits.push_back({.duration = static_cast<std::uint64_t>(first), .start = std::nullopt});
                edits.push_back({.duration = end - static_cast<std::uint64_t>(first), .start = 0});
            }
        }

        const auto movie_duration = edits.empty() ? media_duration : end;
        const auto movie_width = movie_duration > widest_field ? 8uz : 4uz;
        const auto movie_version = movie_width == 8 ? version_1 : 0;
        const auto append_matrix = [](std::vector<std::byte>& into,
                                      const std::array<std::int32_t, 4>& signs) -> void {
            for (const auto sign : {
                     signs[0],
                     signs[1],
                     std::int32_t{},
                     signs[2],
                     signs[3],
                     std::int32_t{},
                     std::int32_t{},
                     std::int32_t{},
                 }) {
                detail::append_big_endian(
                    into, static_cast<std::uint64_t>(std::int64_t{sign} * static_cast<std::int64_t>(unity)),
                    4);
            }
            detail::append_big_endian(into, unity_corner, 4);
        };

        auto mvhd = std::vector<std::byte>{};
        detail::append_big_endian(mvhd, movie_version, 4);
        mvhd.resize(mvhd.size() + (movie_width * 2));
        detail::append_big_endian(mvhd, current.timescale, 4);
        detail::append_big_endian(mvhd, movie_duration, movie_width);
        detail::append_big_endian(mvhd, unity, 4);
        detail::append_big_endian(mvhd, unity_volume, 2);
        mvhd.resize(mvhd.size() + 10);
        append_matrix(mvhd, turns.front().first);
        mvhd.resize(mvhd.size() + 24);
        detail::append_big_endian(mvhd, 2, 4);

        auto tkhd = std::vector<std::byte>{};
        detail::append_big_endian(tkhd, movie_version | track_in_movie, 4);
        tkhd.resize(tkhd.size() + (movie_width * 2));
        detail::append_big_endian(tkhd, 1, 4);
        detail::append_big_endian(tkhd, 0, 4);
        detail::append_big_endian(tkhd, movie_duration, movie_width);
        tkhd.resize(tkhd.size() + 16);
        append_matrix(tkhd, current.turn);
        detail::append_big_endian(tkhd, std::uint64_t{current.width} << 16, 4);
        detail::append_big_endian(tkhd, std::uint64_t{current.height} << 16, 4);

        const auto edit_wide = std::ranges::any_of(edits, [](const edit& entry) -> bool {
            return entry.duration > widest_field || (entry.start && *entry.start > latest_offset);
        });
        const auto edit_width = edit_wide ? 8uz : 4uz;
        auto elst = std::vector<std::byte>{};
        detail::append_big_endian(elst, edit_width == 8 ? version_1 : 0, 4);
        detail::append_big_endian(elst, edits.size(), 4);
        for (const auto& entry : edits) {
            detail::append_big_endian(elst, entry.duration, edit_width);
            detail::append_big_endian(
                elst, entry.start ? *entry.start : std::numeric_limits<std::uint64_t>::max(), edit_width);
            detail::append_big_endian(elst, unity, 4);
        }

        const auto media_width = media_duration > widest_field ? 8uz : 4uz;
        auto mdhd = std::vector<std::byte>{};
        detail::append_big_endian(mdhd, media_width == 8 ? version_1 : 0, 4);
        mdhd.resize(mdhd.size() + (media_width * 2));
        detail::append_big_endian(mdhd, current.timescale, 4);
        detail::append_big_endian(mdhd, media_duration, media_width);
        detail::append_big_endian(mdhd, undetermined_language, 2);
        detail::append_big_endian(mdhd, 0, 2);

        auto hdlr = std::vector<std::byte>(8);
        hdlr.append_range(std::as_bytes(std::span{std::string_view{"vide"}}));
        hdlr.resize(hdlr.size() + 13);

        auto vmhd = std::vector<std::byte>{};
        detail::append_big_endian(vmhd, 1, 4);
        vmhd.resize(vmhd.size() + 8);

        auto url = std::vector<std::byte>{};
        detail::append_big_endian(url, 1, 4);
        auto dref = std::vector<std::byte>{};
        detail::append_big_endian(dref, 0, 4);
        detail::append_big_endian(dref, 1, 4);

        auto stsd = std::vector<std::byte>{};
        detail::append_big_endian(stsd, 0, 4);
        detail::append_big_endian(stsd, 1, 4);

        auto stss = std::vector<std::byte>{};
        if (key_count != samples.size()) {
            detail::append_big_endian(stss, 0, 4);
            detail::append_big_endian(stss, key_count, 4);
            stss.append_range(keys);
        }

        const auto chunks = samples.empty() ? 0uz : 1uz;
        auto stsc = std::vector<std::byte>{};
        detail::append_big_endian(stsc, 0, 4);
        detail::append_big_endian(stsc, chunks, 4);
        auto stco = std::vector<std::byte>{};
        detail::append_big_endian(stco, 0, 4);
        detail::append_big_endian(stco, chunks, 4);
        if (chunks != 0) {
            detail::append_big_endian(stsc, 1, 4);
            detail::append_big_endian(stsc, samples.size(), 4);
            detail::append_big_endian(stsc, 1, 4);
            detail::append_big_endian(stco, current.data, 4);
        }

        auto stsz = std::vector<std::byte>{};
        detail::append_big_endian(stsz, 0, 8);
        detail::append_big_endian(stsz, samples.size(), 4);
        stsz.append_range(sizes);

        const auto composed =
            std::ranges::any_of(offsets, [](std::uint64_t offset) -> bool { return offset != 0; });
        const auto stbl =
            boxed("stbl", {
                              boxed("stsd", {stsd, current.entry}),
                              boxed("stts", {run_table(deltas)}),
                              stss.empty() ? std::vector<std::byte>{} : boxed("stss", {stss}),
                              composed ? boxed("ctts", {run_table(offsets)}) : std::vector<std::byte>{},
                              boxed("stsc", {stsc}),
                              boxed("stsz", {stsz}),
                              boxed("stco", {stco}),
                          });
        const auto minf = boxed("minf", {
                                            boxed("vmhd", {vmhd}),
                                            boxed("dinf", {boxed("dref", {dref, boxed("url ", {url})})}),
                                            stbl,
                                        });
        const auto trak = boxed(
            "trak", {
                        boxed("tkhd", {tkhd}),
                        edits.empty() ? std::vector<std::byte>{} : boxed("edts", {boxed("elst", {elst})}),
                        boxed("mdia", {boxed("mdhd", {mdhd}), boxed("hdlr", {hdlr}), minf}),
                    });
        const auto moov = boxed("moov", {boxed("mvhd", {mvhd}), trak});
        if (auto written = current.sink.write(current.end, moov); !written) {
            return written;
        }

        return current.sink.write(current.data - front_length,
                                  detail::mdat_front(current.end - current.data));
    }

    auto mp4::create(media::file_sink sink, const media::video_stream& stream)
        -> std::expected<mp4::writer, rei::error> {
        const auto kind = std::ranges::find(written_codecs, stream.codec, &written_codec::codec);
        if (kind == written_codecs.end()) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the stream's codec is \"{}\", rei writes av1, h264 and h265 into MP4",
                            detail::printable(std::as_bytes(std::span{stream.codec}))),
            });
        }

        const auto format = detail::frame_format_of(kind->codec, stream.config);
        if (!format) {
            return std::unexpected(format.error());
        }

        const auto& frames = stream.frames;
        if (*format != frames.format) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the stream's frame format isn't the one its {} record describes", kind->codec),
            });
        }
        if (frames.width == 0 || frames.height == 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the stream's frames are {}x{}", frames.width, frames.height),
            });
        }
        if (frames.width > widest_side || frames.height > widest_side) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format(
                    "the stream's frames are {}x{}, larger than the {} a side an MP4 sample entry holds",
                    frames.width, frames.height, widest_side),
            });
        }

        const auto& base = stream.time_base;
        if (base.numerator == 0 || base.denominator == 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the stream's time base is {}/{}", base.numerator, base.denominator),
            });
        }

        const auto common = std::gcd(base.numerator, base.denominator);
        if (base.denominator / common > finest_timescale) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format(
                    "the stream's time base of {}/{} s needs an MP4 timescale of {} a second, more than "
                    "the {} rei's reader keeps exact",
                    base.numerator, base.denominator, base.denominator / common, finest_timescale),
            });
        }

        const auto turn = std::ranges::find(
            turns, stream.orientation, &std::pair<std::array<std::int32_t, 4>, media::orientation>::second);
        if (turn == turns.end()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the stream's orientation is {}, none of the eight rei names",
                            std::to_underlying(stream.orientation)),
            });
        }
        if (stream.config.size() > largest_record) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format(
                    "the stream's config is {} bytes, more than the {} rei writes into an MP4 sample entry",
                    stream.config.size(), largest_record),
            });
        }

        auto visual = std::vector<std::byte>(6);
        detail::append_big_endian(visual, 1, 2);
        visual.resize(visual.size() + 16);
        detail::append_big_endian(visual, frames.width, 2);
        detail::append_big_endian(visual, frames.height, 2);
        detail::append_big_endian(visual, resolution, 4);
        detail::append_big_endian(visual, resolution, 4);
        detail::append_big_endian(visual, 0, 4);
        detail::append_big_endian(visual, 1, 2);
        visual.resize(visual.size() + 32);
        detail::append_big_endian(visual, colour_depth, 2);
        detail::append_big_endian(visual, std::numeric_limits<std::uint16_t>::max(), 2);

        auto colour = std::vector<std::byte>{};
        if (frames.color.primaries != media::primaries::unspecified ||
            frames.color.transfer != media::transfer::unspecified ||
            frames.matrix != media::matrix::unspecified || frames.range == media::range::full) {
            colour.append_range(std::as_bytes(std::span{std::string_view{"nclx"}}));
            detail::append_big_endian(colour, std::to_underlying(frames.color.primaries), 2);
            detail::append_big_endian(colour, std::to_underlying(frames.color.transfer), 2);
            detail::append_big_endian(colour, std::to_underlying(frames.matrix), 2);
            detail::append_big_endian(colour, frames.range == media::range::full ? 0x80 : 0, 1);
        }

        auto entry =
            boxed(kind->entry, {
                                   visual,
                                   boxed(kind->record, {stream.config}),
                                   colour.empty() ? std::vector<std::byte>{} : boxed("colr", {colour}),
                               });

        auto brands = std::vector<std::byte>{};
        brands.append_range(std::as_bytes(std::span{major_brand}));
        detail::append_big_endian(brands, minor_version, 4);
        brands.append_range(std::as_bytes(std::span{kind->brands}));
        auto head = boxed("ftyp", {brands});
        head.append_range(detail::mdat_front(std::nullopt));
        if (auto written = sink.write(0, head); !written) {
            return std::unexpected(written.error());
        }

        auto state = std::make_unique<mp4::writer::state>(mp4::writer::state{
            .sink = std::move(sink),
            .codec = kind->codec,
            .base = base,
            .timescale = base.denominator / common,
            .unit = base.numerator / common,
            .width = frames.width,
            .height = frames.height,
            .turn = turn->first,
            .entry = std::move(entry),
            .data = head.size(),
            .end = head.size(),
            .samples = {},
            .last_duration = std::nullopt,
            .closed = false,
        });
        return mp4::writer{std::move(state)};
    }
} // namespace rei::media
