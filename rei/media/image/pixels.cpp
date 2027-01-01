#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "rei/core/detail/enum_text.hpp"
#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/detail.hpp"

namespace rei::media {
    namespace {
        using samples = std::array<std::uint32_t, 4>;

        auto stored_position(media::orientation orientation, std::uint32_t x, std::uint32_t y,
                             std::uint32_t width, std::uint32_t height) noexcept
            -> std::pair<std::uint32_t, std::uint32_t> {
            switch (orientation) {
            case media::orientation::upright:
                return {x, y};
            case media::orientation::mirrored:
                return {width - 1 - x, y};
            case media::orientation::rotated_180:
                return {width - 1 - x, height - 1 - y};
            case media::orientation::flipped:
                return {x, height - 1 - y};
            case media::orientation::transposed:
                return {y, x};
            case media::orientation::rotated_90:
                return {y, height - 1 - x};
            case media::orientation::transversed:
                return {width - 1 - y, height - 1 - x};
            case media::orientation::rotated_270:
                return {width - 1 - y, x};
            }

            return {x, y};
        }

        template <std::size_t pixel_bytes>
        auto turn(const media::const_pixels& source, const media::pixels& destination,
                  media::orientation orientation) noexcept -> void {
            const auto source_stride = source.stride.value_or(source.info.row_bytes());
            const auto destination_stride = destination.stride.value_or(destination.info.row_bytes());
            const auto stored_offset = [&](std::uint32_t x, std::uint32_t y) -> std::ptrdiff_t {
                const auto [column, line] =
                    stored_position(orientation, x, y, source.info.width, source.info.height);
                return static_cast<std::ptrdiff_t>((line * source_stride) + (column * pixel_bytes));
            };

            for (auto y = std::uint32_t{}; y < destination.info.height; y++) {
                const auto first = stored_offset(0, y);
                const auto step = destination.info.width > 1 ? stored_offset(1, y) - first : 0;
                const auto pixel = source.data.begin() + first;
                const auto row = destination.data.subspan(y * destination_stride);

                for (auto x = std::uint32_t{}; x < destination.info.width; x++) {
                    std::copy_n(pixel + (std::ptrdiff_t{x} * step), pixel_bytes,
                                row.subspan(x * pixel_bytes).begin());
                }
            }
        }

        auto load(const detail::layout& layout, std::span<const std::byte> pixel, std::uint32_t top) noexcept
            -> samples {
            const auto sample = [&](std::size_t channel) -> std::uint32_t {
                if (layout.sample_bytes == 2) {
                    return std::bit_cast<std::uint16_t>(
                        std::array{pixel[channel * 2], pixel[(channel * 2) + 1]});
                }

                const auto value = std::to_integer<std::uint32_t>(pixel[channel]);
                return top == 255 ? value : value * 257;
            };

            if (!layout.color) {
                const auto gray = sample(0);
                return {gray, gray, gray, layout.alpha ? sample(1) : top};
            }

            const auto red = sample(layout.bgr ? 2 : 0);
            const auto blue = sample(layout.bgr ? 0 : 2);
            return {red, sample(1), blue, layout.alpha ? sample(3) : top};
        }

        auto store(const detail::layout& layout, const samples& rgba, std::span<std::byte> pixel,
                   std::uint32_t top) noexcept -> void {
            const auto [red, green, blue, alpha] = rgba;
            const auto luma = ((2126 * red) + (7152 * green) + (722 * blue) + 5000) / 10000;
            auto ordered = samples{red, green, blue, alpha};
            if (!layout.color) {
                ordered = {luma, alpha};
            } else if (layout.bgr) {
                ordered = {blue, green, red, alpha};
            }

            for (auto channel = std::uint8_t{}; channel < layout.channels; channel++) {
                const auto value = ordered[channel];
                if (layout.sample_bytes == 2) {
                    const auto bytes =
                        std::bit_cast<std::array<std::byte, 2>>(static_cast<std::uint16_t>(value));
                    pixel[std::size_t{channel} * 2] = bytes[0];
                    pixel[(std::size_t{channel} * 2) + 1] = bytes[1];
                } else {
                    pixel[channel] = static_cast<std::byte>(top == 255 ? value : (value + 128) / 257);
                }
            }
        }

        auto reweighed(samples rgba, media::alpha_mode mode, std::uint32_t top) noexcept -> samples {
            const auto alpha = std::uint64_t{rgba[3]};
            for (auto channel = 0uz; channel < 3uz; channel++) {
                const auto value = std::uint64_t{rgba[channel]};
                if (mode == media::alpha_mode::premultiplied) {
                    rgba[channel] = static_cast<std::uint32_t>(((value * alpha) + (top / 2)) / top);
                } else if (alpha == 0) {
                    rgba[channel] = 0;
                } else {
                    rgba[channel] = static_cast<std::uint32_t>(
                        std::min<std::uint64_t>(top, ((value * top) + (alpha / 2)) / alpha));
                }
            }

            return rgba;
        }
    } // namespace

    auto to_string(media::pixel_format format) noexcept -> std::string_view {
        switch (format) {
        case media::pixel_format::gray8:
            return "gray8";
        case media::pixel_format::gray_alpha8:
            return "gray_alpha8";
        case media::pixel_format::rgb8:
            return "rgb8";
        case media::pixel_format::rgba8:
            return "rgba8";
        case media::pixel_format::bgra8:
            return "bgra8";
        case media::pixel_format::gray16:
            return "gray16";
        case media::pixel_format::gray_alpha16:
            return "gray_alpha16";
        case media::pixel_format::rgb16:
            return "rgb16";
        case media::pixel_format::rgba16:
            return "rgba16";
        }

        std::unreachable();
    }

    auto image_info::row_bytes() const noexcept -> std::size_t {
        const auto layout = detail::layout_of(format);
        return std::size_t{width} * layout.channels * layout.sample_bytes;
    }

    auto image_info::size_bytes() const noexcept -> std::size_t {
        return row_bytes() * height;
    }

    auto detail::layout_of(media::pixel_format format) noexcept -> detail::layout {
        switch (format) {
        case media::pixel_format::gray8:
            return {.channels = 1, .sample_bytes = 1, .color = false, .alpha = false, .bgr = false};
        case media::pixel_format::gray_alpha8:
            return {.channels = 2, .sample_bytes = 1, .color = false, .alpha = true, .bgr = false};
        case media::pixel_format::rgb8:
            return {.channels = 3, .sample_bytes = 1, .color = true, .alpha = false, .bgr = false};
        case media::pixel_format::rgba8:
            return {.channels = 4, .sample_bytes = 1, .color = true, .alpha = true, .bgr = false};
        case media::pixel_format::bgra8:
            return {.channels = 4, .sample_bytes = 1, .color = true, .alpha = true, .bgr = true};
        case media::pixel_format::gray16:
            return {.channels = 1, .sample_bytes = 2, .color = false, .alpha = false, .bgr = false};
        case media::pixel_format::gray_alpha16:
            return {.channels = 2, .sample_bytes = 2, .color = false, .alpha = true, .bgr = false};
        case media::pixel_format::rgb16:
            return {.channels = 3, .sample_bytes = 2, .color = true, .alpha = false, .bgr = false};
        case media::pixel_format::rgba16:
            return {.channels = 4, .sample_bytes = 2, .color = true, .alpha = true, .bgr = false};
        }

        return {};
    }

    auto detail::required_bytes(const media::image_info& info, std::optional<std::size_t> stride) noexcept
        -> std::optional<std::size_t> {
        if (info.height == 0) {
            return 0;
        }

        const auto row = info.row_bytes();
        const auto pitch = stride.value_or(row);
        const auto rows = std::size_t{info.height} - 1;
        if (pitch != 0 && rows > (std::numeric_limits<std::size_t>::max() - row) / pitch) {
            return std::nullopt;
        }

        return (rows * pitch) + row;
    }

    auto detail::check(const media::const_pixels& view, std::string_view role)
        -> std::expected<void, rei::error> {
        if (detail::layout_of(view.info.format).channels == 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the {}'s pixel format {} isn't one rei knows", role,
                            std::to_underlying(view.info.format)),
            });
        }

        const auto row = view.info.row_bytes();
        if (view.stride && *view.stride < row) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the {}'s stride of {} bytes is shorter than its rows of {} bytes", role,
                            *view.stride, row),
            });
        }

        const auto needed = detail::required_bytes(view.info, view.stride);
        if (!needed) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the {}'s {}x{} pixels don't fit in memory", role, view.info.width,
                            view.info.height),
            });
        }
        if (view.data.size() < *needed) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the {} has {} bytes, its {}x{} pixels need {}", role, view.data.size(),
                            view.info.width, view.info.height, *needed),
            });
        }

        return {};
    }

    auto detail::transfer(const media::const_pixels& source, const media::pixels& destination,
                          media::orientation orientation) noexcept -> void {
        const auto from = detail::layout_of(source.info.format);
        const auto to = detail::layout_of(destination.info.format);
        const auto from_bytes = std::size_t{from.channels} * from.sample_bytes;
        const auto to_bytes = std::size_t{to.channels} * to.sample_bytes;
        const auto row_bytes = destination.info.row_bytes();
        const auto source_stride = source.stride.value_or(source.info.row_bytes());
        const auto destination_stride = destination.stride.value_or(row_bytes);

        const auto reweighs = from.alpha && to.alpha && source.info.alpha != destination.info.alpha;
        const auto copies = source.info.format == destination.info.format && !reweighs;
        const auto top =
            from.sample_bytes == 2 || to.sample_bytes == 2 ? std::uint32_t{65535} : std::uint32_t{255};

        const auto reorders =
            orientation == media::orientation::upright && !reweighs && top == 255 && to.color;
        auto order = std::array{0uz, 0uz, 0uz};
        if (from.color) {
            order = from.bgr == to.bgr ? std::array{0uz, 1uz, 2uz} : std::array{2uz, 1uz, 0uz};
        }

        if (copies && orientation != media::orientation::upright) {
            switch (to_bytes) {
            case 1:
                turn<1>(source, destination, orientation);
                return;
            case 2:
                turn<2>(source, destination, orientation);
                return;
            case 3:
                turn<3>(source, destination, orientation);
                return;
            case 4:
                turn<4>(source, destination, orientation);
                return;
            case 6:
                turn<6>(source, destination, orientation);
                return;
            case 8:
                turn<8>(source, destination, orientation);
                return;
            default:
                break;
            }
        }

        for (auto y = std::uint32_t{}; y < destination.info.height; y++) {
            const auto row = destination.data.subspan(y * destination_stride, row_bytes);
            if (copies && orientation == media::orientation::upright) {
                std::ranges::copy(source.data.subspan(y * source_stride, row_bytes), row.begin());
                continue;
            }

            if (reorders) {
                const auto line = source.data.subspan(y * source_stride, source.info.row_bytes());
                for (auto x = 0uz; x < destination.info.width; x++) {
                    const auto pixel = line.subspan(x * from_bytes, from_bytes);
                    const auto target = row.subspan(x * to_bytes, to_bytes);
                    const auto first = pixel[order[0]];
                    const auto second = pixel[order[1]];
                    const auto third = pixel[order[2]];
                    const auto alpha = from.alpha ? pixel[from_bytes - 1] : std::byte{255};

                    target[0] = first;
                    target[1] = second;
                    target[2] = third;
                    if (to.alpha) {
                        target[3] = alpha;
                    }
                }
                continue;
            }

            for (auto x = std::uint32_t{}; x < destination.info.width; x++) {
                const auto [column, line] =
                    stored_position(orientation, x, y, source.info.width, source.info.height);
                const auto pixel =
                    source.data.subspan((line * source_stride) + (column * from_bytes), from_bytes);
                const auto target = row.subspan(x * to_bytes, to_bytes);

                if (reweighs) {
                    store(to, reweighed(load(from, pixel, top), destination.info.alpha, top), target, top);
                } else {
                    store(to, load(from, pixel, top), target, top);
                }
            }
        }
    }

    auto convert(media::const_pixels source, media::pixels destination) -> std::expected<void, rei::error> {
        if (auto fits = detail::check(source, "source"); !fits) {
            return fits;
        }
        if (auto fits = detail::check(destination, "destination"); !fits) {
            return fits;
        }
        if (source.info.width != destination.info.width || source.info.height != destination.info.height) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the source is {}x{} and the destination {}x{}", source.info.width,
                            source.info.height, destination.info.width, destination.info.height),
            });
        }

        detail::transfer(source, destination, media::orientation::upright);
        return {};
    }
} // namespace rei::media

template auto rei::core::detail::enum_text(rei::media::primaries value) -> std::string;
template auto rei::core::detail::enum_text(rei::media::transfer value) -> std::string;
template auto rei::core::detail::enum_text(rei::media::alpha_mode value) -> std::string;
template auto rei::core::detail::enum_text(rei::media::chroma value) -> std::string;
template auto rei::core::detail::enum_text(rei::media::orientation value) -> std::string;
