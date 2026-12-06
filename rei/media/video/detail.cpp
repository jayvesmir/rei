#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/detail.hpp"

namespace rei::media::detail {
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
            if (auto checked = fields("avcC", 6); !checked) {
                return std::unexpected(checked.error());
            }

            auto rest = record.subspan(5);
            for (const auto mask : {std::size_t{0x1f}, std::size_t{0xff}}) {
                if (rest.empty()) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the avcC record's parameter sets run past its {} bytes", record.size()),
                    });
                }

                const auto count = std::to_integer<std::size_t>(rest[0]) & mask;
                rest = rest.subspan(1);
                for (auto i = 0uz; i < count; i++) {
                    if (rest.size() < 2 || rest.size() - 2 < detail::big_endian<std::uint16_t>(rest, 0)) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("the avcC record's parameter sets run past its {} bytes",
                                        record.size()),
                        });
                    }

                    rest = rest.subspan(2uz + detail::big_endian<std::uint16_t>(rest, 0));
                }
            }

            const auto profile = std::to_integer<std::uint32_t>(record[1]);
            const auto extended = !std::ranges::contains(std::array<std::uint32_t, 3>{66, 77, 88}, profile);
            if (extended && rest.size() >= 4) {
                chroma_format = std::to_integer<std::uint32_t>(rest[0]) & 0x03;
                luma_depth = (std::to_integer<std::uint32_t>(rest[1]) & 0x07) + 8;
                chroma_depth = (std::to_integer<std::uint32_t>(rest[2]) & 0x07) + 8;
            } else if (extended && profile != 100) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "the avcC record of this h264 stream (profile {}) doesn't give its chroma format "
                        "and bit depth",
                        profile),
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
} // namespace rei::media::detail
