#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/detail.hpp"

namespace rei::media::detail {
    namespace {
        constexpr auto most_units = 8192uz;
        constexpr auto widest_box = std::uint64_t{std::numeric_limits<std::uint32_t>::max()};
        constexpr auto short_header = std::uint64_t{8};
        constexpr auto long_header = std::uint64_t{16};
        constexpr auto least_chromaticity = 0.0001;
        constexpr auto most_x = 0.74;
        constexpr auto most_y = 0.84;
    } // namespace

    auto printable(std::span<const std::byte> bytes) -> std::string {
        constexpr auto longest = 32uz;
        return bytes.first(std::min(bytes.size(), longest)) |
               std::views::transform([](std::byte value) -> char {
                   const auto code = std::to_integer<std::uint8_t>(value);
                   return code >= 0x20 && code <= 0x7e ? static_cast<char>(code) : '?';
               }) |
               std::ranges::to<std::string>();
    }

    auto with_colour(const media::frame_info& frames, std::array<std::uint64_t, 3> points, bool full) noexcept
        -> std::optional<media::frame_info> {
        if (std::ranges::any_of(points, [](std::uint64_t point) -> bool { return point > 0xff; })) {
            return std::nullopt;
        }

        auto coloured = frames;
        coloured.color = {
            .primaries = static_cast<media::primaries>(points[0]),
            .transfer = static_cast<media::transfer>(points[1]),
        };
        coloured.matrix = static_cast<media::matrix>(points[2]);
        coloured.range = full ? media::range::full : media::range::limited;
        return coloured;
    }

    auto coded_colour(const media::frame_info& container, std::array<std::uint32_t, 3> points, bool full,
                      media::chroma_siting siting) noexcept -> media::frame_info {
        const auto unspecified_primaries = container.color.primaries == media::primaries::unspecified;
        const auto unspecified_transfer = container.color.transfer == media::transfer::unspecified;
        const auto unspecified_matrix = container.matrix == media::matrix::unspecified;

        auto coloured = container;
        coloured.color = {
            .primaries =
                unspecified_primaries ? static_cast<media::primaries>(points[0]) : container.color.primaries,
            .transfer =
                unspecified_transfer ? static_cast<media::transfer>(points[1]) : container.color.transfer,
        };
        coloured.matrix = unspecified_matrix ? static_cast<media::matrix>(points[2]) : container.matrix;
        if (unspecified_primaries && unspecified_transfer && unspecified_matrix) {
            coloured.range = full ? media::range::full : media::range::limited;
        }
        if (container.siting == media::chroma_siting::unspecified) {
            coloured.siting = siting;
        }

        return coloured;
    }

    auto read_avc_record(std::span<const std::byte> record) -> std::expected<avc_record, rei::error> {
        if (record.size() < 6) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the avcC record has {} bytes, too few for its fields", record.size()),
            });
        }

        auto read = avc_record{
            .profile = std::to_integer<std::uint32_t>(record[1]),
            .length_size = (std::to_integer<std::uint32_t>(record[4]) & 0x03) + 1,
            .sequences = {},
            .pictures = {},
            .rest = record.subspan(5),
        };
        const auto take = [&](std::vector<std::span<const std::byte>>& sets,
                              std::size_t mask) -> std::expected<void, rei::error> {
            const auto overrun = rei::error{
                media::error_code::invalid_data,
                std::format("the avcC record's parameter sets run past its {} bytes", record.size()),
            };
            if (read.rest.empty()) {
                return std::unexpected(overrun);
            }

            const auto count = std::to_integer<std::size_t>(read.rest[0]) & mask;
            read.rest = read.rest.subspan(1);
            for (auto i = 0uz; i < count; i++) {
                const auto size =
                    read.rest.size() < 2 ? 0uz : detail::big_endian<std::uint16_t>(read.rest, 0);
                if (read.rest.size() < 2 || read.rest.size() - 2 < size) {
                    return std::unexpected(overrun);
                }

                sets.push_back(read.rest.subspan(2, size));
                read.rest = read.rest.subspan(2 + size);
            }

            return {};
        };
        if (auto taken = take(read.sequences, 0x1f).and_then([&] -> std::expected<void, rei::error> {
                return take(read.pictures, 0xff);
            });
            !taken) {
            return std::unexpected(taken.error());
        }

        return read;
    }

    auto frame_format_of(std::string_view codec, std::span<const std::byte> record)
        -> std::expected<media::frame_format, rei::error> {
        const auto fields = [&](std::string_view name, std::size_t size) -> std::expected<void, rei::error> {
            if (record.size() < size) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the {} record has {} bytes, too few for its fields", name, record.size()),
                });
            }

            return {};
        };

        auto chroma_format = std::uint32_t{1};
        auto luma_depth = std::uint32_t{8};
        auto chroma_depth = std::uint32_t{8};
        if (codec == "av1") {
            if (auto checked = fields("av1C", 4); !checked) {
                return std::unexpected(checked.error());
            }

            constexpr auto subsampled = std::to_array<std::uint32_t>({3, 3, 2, 1});
            const auto flags = std::to_integer<std::uint32_t>(record[2]);
            if ((flags & 0x40) != 0) {
                luma_depth = (flags & 0x20) != 0 ? 12 : 10;
            }

            chroma_depth = luma_depth;
            chroma_format = (flags & 0x10) != 0 ? 0 : subsampled[(flags >> 2) & 0x03];
        } else if (codec == "h265") {
            if (auto checked = fields("hvcC", 23); !checked) {
                return std::unexpected(checked.error());
            }

            chroma_format = std::to_integer<std::uint32_t>(record[16]) & 0x03;
            luma_depth = (std::to_integer<std::uint32_t>(record[17]) & 0x07) + 8;
            chroma_depth = (std::to_integer<std::uint32_t>(record[18]) & 0x07) + 8;
        } else {
            const auto read = detail::read_avc_record(record);
            if (!read) {
                return std::unexpected(read.error());
            }

            const auto extended =
                !std::ranges::contains(std::array<std::uint32_t, 3>{66, 77, 88}, read->profile);
            if (extended && read->rest.size() >= 4) {
                chroma_format = std::to_integer<std::uint32_t>(read->rest[0]) & 0x03;
                luma_depth = (std::to_integer<std::uint32_t>(read->rest[1]) & 0x07) + 8;
                chroma_depth = (std::to_integer<std::uint32_t>(read->rest[2]) & 0x07) + 8;
            } else if (extended && read->profile != 100) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "the avcC record of this h264 stream (profile {}) doesn't give its chroma format "
                        "and bit depth",
                        read->profile),
                });
            }
        }

        constexpr auto chroma_names = std::to_array<std::string_view>({"4:0:0", "4:2:0", "4:2:2", "4:4:4"});
        if (chroma_format != 1) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the {} stream is {}, rei reads 4:2:0 video only", codec,
                            chroma_names[chroma_format]),
            });
        }
        if (luma_depth != chroma_depth || (luma_depth != 8 && luma_depth != 10 && luma_depth != 12)) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format(
                    "the {} stream has {}-bit luma and {}-bit chroma, rei reads 8, 10 or 12 bits for both",
                    codec, luma_depth, chroma_depth),
            });
        }

        constexpr auto formats = std::to_array<media::frame_format>({
            media::frame_format::nv12,
            media::frame_format::p010,
            media::frame_format::p012,
        });
        return formats[(luma_depth - 8) / 2];
    }

    syntax_reader::syntax_reader(std::span<const std::byte> bytes, std::string where) noexcept
        : m_bits(bytes), m_where(std::move(where)) {}

    auto syntax_reader::bits(std::string_view name, std::uint32_t count, std::uint32_t low,
                             std::uint32_t high) -> std::uint32_t {
        const auto value = m_bits.bits(count);
        if (value >= low && value <= high) {
            return value;
        }

        fail(rei::error{
            media::error_code::invalid_data,
            std::format("{} has {} {}, outside {} to {}", m_where, name, value, low, high),
        });
        return std::clamp(value, low, high);
    }

    auto syntax_reader::golomb(std::string_view name, std::uint32_t high) -> std::uint32_t {
        const auto value = m_bits.golomb();
        if (value <= high) {
            return value;
        }

        fail(rei::error{
            media::error_code::invalid_data,
            std::format("{} has {} {}, more than {}", m_where, name, value, high),
        });
        return high;
    }

    auto syntax_reader::signed_golomb(std::string_view name, std::int32_t low, std::int32_t high)
        -> std::int32_t {
        const auto value = m_bits.signed_golomb();
        if (value >= low && value <= high) {
            return static_cast<std::int32_t>(value);
        }

        fail(rei::error{
            media::error_code::invalid_data,
            std::format("{} has {} {}, outside {} to {}", m_where, name, value, low, high),
        });
        return static_cast<std::int32_t>(std::clamp<std::int64_t>(value, low, high));
    }

    auto syntax_reader::fail(rei::error error) -> void {
        if (!m_error) {
            m_error = std::move(error);
        }
    }

    auto syntax_reader::finish() -> std::expected<void, rei::error> {
        if (m_bits.overran()) {
            return std::unexpected(rei::error{
                media::error_code::truncated,
                std::format("{} ends before its last field", m_where),
            });
        }
        if (m_error) {
            return std::unexpected(*m_error);
        }

        return {};
    }

    auto syntax_reader::finish_trailing() -> std::expected<void, rei::error> {
        return finish().and_then([&] -> std::expected<void, rei::error> {
            if (m_bits.more_data() || !m_bits.flag()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("{} doesn't end in its trailing bits after {} bits", m_where,
                                m_bits.position()),
                });
            }

            return {};
        });
    }

    auto nal_units(std::span<const std::byte> data, std::uint32_t length_size)
        -> std::expected<std::vector<detail::nal_unit>, rei::error> {
        auto units = std::vector<detail::nal_unit>{};
        for (auto offset = 0uz; offset < data.size();) {
            if (units.size() == most_units) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the packet holds more than {} NAL units", most_units),
                });
            }
            if (data.size() - offset < length_size) {
                return std::unexpected(rei::error{
                    media::error_code::truncated,
                    std::format("the packet ends inside the length of the NAL unit at offset {}", offset),
                });
            }

            auto size = 0uz;
            for (const auto byte : data.subspan(offset, length_size)) {
                size = (size << 8) | std::to_integer<std::size_t>(byte);
            }
            offset += length_size;
            if (size == 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the NAL unit at offset {} is empty", offset - length_size),
                });
            }
            if (size > data.size() - offset) {
                return std::unexpected(rei::error{
                    media::error_code::truncated,
                    std::format("the NAL unit at offset {} is {} bytes, more than the {} left in the packet",
                                offset - length_size, size, data.size() - offset),
                });
            }

            units.push_back({.offset = offset, .bytes = data.subspan(offset, size)});
            offset += size;
        }

        return units;
    }

    auto annex_b_units(std::span<const std::byte> data)
        -> std::expected<std::vector<detail::nal_unit>, rei::error> {
        constexpr auto start_code = std::to_array({std::byte{}, std::byte{}, std::byte{1}});
        const auto next_code = [&](std::size_t from) -> std::size_t {
            return static_cast<std::size_t>(std::ranges::search(data.subspan(from), start_code).begin() -
                                            data.begin());
        };

        auto code = next_code(0);
        if (std::ranges::any_of(data.first(code),
                                [](std::byte byte) -> bool { return byte != std::byte{}; })) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the Annex B stream doesn't begin with a start code",
            });
        }

        auto units = std::vector<detail::nal_unit>{};
        while (code < data.size()) {
            if (units.size() == most_units) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the Annex B stream holds more than {} NAL units", most_units),
                });
            }

            const auto begin = code + start_code.size();
            code = next_code(begin);
            auto size = code - begin;
            while (size > 0 && data[begin + size - 1] == std::byte{}) {
                size--;
            }
            if (size == 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the NAL unit at offset {} is empty", begin),
                });
            }

            units.push_back({.offset = begin, .bytes = data.subspan(begin, size)});
        }

        return units;
    }

    auto unescaped(std::span<const std::byte> bytes, std::size_t limit) -> std::vector<std::byte> {
        auto plain = std::vector<std::byte>{};
        plain.reserve(std::min(bytes.size(), limit));

        auto zeros = 0uz;
        for (auto i = 0uz; i < bytes.size() && plain.size() < limit; i++) {
            if (zeros >= 2 && bytes[i] == std::byte{0x03}) {
                zeros = 0;
                continue;
            }

            zeros = bytes[i] == std::byte{} ? zeros + 1 : 0;
            plain.push_back(bytes[i]);
        }

        return plain;
    }

    auto check_records(media::transfer transfer, const std::optional<media::mastering_display>& mastering,
                       const std::optional<media::content_light_level>& light_level)
        -> std::expected<void, rei::error> {
        if (!mastering && !light_level) {
            return {};
        }
        if (transfer != media::transfer::pq) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format(
                    "rei writes a mastering display and a content light level for the PQ transfer (16) "
                    "only, and the stream's transfer is {} in H.273's numbers",
                    std::to_underlying(transfer)),
            });
        }
        if (!mastering) {
            return {};
        }

        constexpr auto x_range = std::string_view{"0.0001 to 0.74"};
        constexpr auto y_range = std::string_view{"0.0001 to 0.84"};
        const auto bounded =
            std::to_array<std::tuple<std::string_view, double, double, double, std::string_view>>({
                {"red x", mastering->red.x, least_chromaticity, most_x, x_range},
                {"red y", mastering->red.y, least_chromaticity, most_y, y_range},
                {"green x", mastering->green.x, least_chromaticity, most_x, x_range},
                {"green y", mastering->green.y, least_chromaticity, most_y, y_range},
                {"blue x", mastering->blue.x, least_chromaticity, most_x, x_range},
                {"blue y", mastering->blue.y, least_chromaticity, most_y, y_range},
                {"white x", mastering->white.x, least_chromaticity, most_x, x_range},
                {"white y", mastering->white.y, least_chromaticity, most_y, y_range},
                {"max_luminance", mastering->max_luminance, 5.0, 10000.0, "5 to 10000 cd/m2"},
                {"min_luminance", mastering->min_luminance, 0.0001, 5.0, "0.0001 to 5 cd/m2"},
            });
        for (const auto& [name, value, low, high, range] : bounded) {
            if (value != 0.0 && (!std::isfinite(value) || value < low || value > high)) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format(
                        "the mastering display's {} is {}, neither 0, which says it is unknown, nor in "
                        "the {} H.265 gives it a meaning in",
                        name, value, range),
                });
            }
        }
        if (mastering->min_luminance != 0.0 && mastering->max_luminance != 0.0 &&
            std::round(mastering->min_luminance * luminance_steps) >=
                std::round(mastering->max_luminance * luminance_steps)) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "the mastering display's min_luminance of {} cd/m2 isn't below its max_luminance of "
                    "{} cd/m2 in H.265's steps of 0.0001",
                    mastering->min_luminance, mastering->max_luminance),
            });
        }

        return {};
    }

    auto mastering_payload(const media::mastering_display& mastering)
        -> std::expected<std::vector<std::byte>, rei::error> {
        const auto fields = std::to_array<std::tuple<std::string_view, double, double, std::size_t>>({
            {"green x", mastering.green.x, chromaticity_steps, 2},
            {"green y", mastering.green.y, chromaticity_steps, 2},
            {"blue x", mastering.blue.x, chromaticity_steps, 2},
            {"blue y", mastering.blue.y, chromaticity_steps, 2},
            {"red x", mastering.red.x, chromaticity_steps, 2},
            {"red y", mastering.red.y, chromaticity_steps, 2},
            {"white x", mastering.white.x, chromaticity_steps, 2},
            {"white y", mastering.white.y, chromaticity_steps, 2},
            {"max_luminance", mastering.max_luminance, luminance_steps, 4},
            {"min_luminance", mastering.min_luminance, luminance_steps, 4},
        });

        auto payload = std::vector<std::byte>{};
        for (const auto& [name, value, steps, width] : fields) {
            const auto code = std::round(value * steps);
            const auto most = static_cast<double>((std::uint64_t{1} << (width * 8)) - 1);
            if (!std::isfinite(code) || code < 0.0 || code > most) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format(
                        "the mastering display's {} of {} doesn't fit the {} bits in steps of 1/{} that "
                        "an mdcv box and an SEI message give it",
                        name, value, width * 8, steps),
                });
            }

            detail::append_big_endian(payload, static_cast<std::uint64_t>(code), width);
        }

        return payload;
    }

    auto frame_rate_of(std::uint64_t ticks_per_second, std::uint64_t frame) noexcept
        -> std::optional<media::frame_rate> {
        constexpr auto most = std::uint64_t{std::numeric_limits<std::uint32_t>::max()};
        const auto common = std::gcd(ticks_per_second, frame);
        if (ticks_per_second == 0 || frame == 0 || ticks_per_second / common > most ||
            frame / common > most) {
            return std::nullopt;
        }

        return media::frame_rate{
            .numerator = static_cast<std::uint32_t>(ticks_per_second / common),
            .denominator = static_cast<std::uint32_t>(frame / common),
        };
    }

    auto mdat_front(std::optional<std::uint64_t> payload) -> std::vector<std::byte> {
        auto front = std::vector<std::byte>{};
        if (payload && *payload > widest_box - short_header) {
            detail::append_big_endian(front, 1, 4);
            front.append_range(std::as_bytes(std::span{std::string_view{"mdat"}}));
            detail::append_big_endian(front, *payload + long_header, 8);
            return front;
        }

        detail::append_big_endian(front, short_header, 4);
        front.append_range(std::as_bytes(std::span{std::string_view{"free"}}));
        detail::append_big_endian(front, payload ? *payload + short_header : 0, 4);
        front.append_range(std::as_bytes(std::span{std::string_view{"mdat"}}));
        return front;
    }

    auto mdat_header(std::uint64_t payload) -> std::vector<std::byte> {
        auto header = std::vector<std::byte>{};
        if (payload > widest_box - short_header) {
            detail::append_big_endian(header, 1, 4);
            header.append_range(std::as_bytes(std::span{std::string_view{"mdat"}}));
            detail::append_big_endian(header, payload + long_header, 8);
            return header;
        }

        detail::append_big_endian(header, payload + short_header, 4);
        header.append_range(std::as_bytes(std::span{std::string_view{"mdat"}}));
        return header;
    }

    auto chunk_offsets(std::span<const std::uint64_t> offsets) -> std::vector<std::byte> {
        const auto wide =
            std::ranges::any_of(offsets, [](std::uint64_t offset) -> bool { return offset > widest_box; });
        const auto width = wide ? 8uz : 4uz;
        auto table = std::vector<std::byte>{};
        detail::append_big_endian(table, short_header + 8 + (offsets.size() * width), 4);
        table.append_range(std::as_bytes(std::span{std::string_view{wide ? "co64" : "stco"}}));
        detail::append_big_endian(table, 0, 4);
        detail::append_big_endian(table, offsets.size(), 4);
        for (const auto offset : offsets) {
            detail::append_big_endian(table, offset, width);
        }

        return table;
    }
} // namespace rei::media::detail
