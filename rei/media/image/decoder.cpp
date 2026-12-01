#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/detail.hpp"

namespace rei::media {
    namespace {
        auto transposes(media::orientation orientation) noexcept -> bool {
            return orientation == media::orientation::transposed ||
                   orientation == media::orientation::rotated_90 ||
                   orientation == media::orientation::transversed ||
                   orientation == media::orientation::rotated_270;
        }
    } // namespace

    auto detail::described(const media::image_info& stored, media::orientation orientation,
                           std::optional<std::uint64_t> max_pixels)
        -> std::expected<media::image_info, rei::error> {
        const auto count = std::uint64_t{stored.width} * stored.height;
        if (max_pixels && count > *max_pixels) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format("the image is {}x{}, {} pixels against a limit of {}", stored.width,
                            stored.height, count, *max_pixels),
            });
        }

        auto info = stored;
        if (transposes(orientation)) {
            std::swap(info.width, info.height);
        }

        return info;
    }

    auto detail::plan(const media::image_info& stored, media::orientation orientation,
                      const media::pixels& destination, bool accepted)
        -> std::expected<detail::read_plan, rei::error> {
        if (auto fits = detail::check(destination, "destination"); !fits) {
            return std::unexpected(fits.error());
        }

        const auto [width, height] = transposes(orientation) ? std::pair{stored.height, stored.width}
                                                             : std::pair{stored.width, stored.height};
        if (destination.info.width != width || destination.info.height != height) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the destination is {}x{}, the image {}x{}", destination.info.width,
                            destination.info.height, width, height),
            });
        }

        const auto same = destination.info.format == stored.format &&
                          (destination.info.alpha == stored.alpha || !detail::layout_of(stored.format).alpha);
        if (orientation == media::orientation::upright && (same || accepted)) {
            return detail::read_plan{.target = destination, .temporary = std::nullopt};
        }

        auto held = stored;
        if (accepted) {
            held.format = destination.info.format;
            held.alpha = destination.info.alpha;
        }

        const auto size = detail::required_bytes(held, std::nullopt);
        if (!size) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format("the image's {}x{} pixels don't fit in memory", stored.width, stored.height),
            });
        }

        auto temporary = std::vector<std::byte>(*size);
        const auto target = media::pixels{.info = held, .data = temporary};
        return detail::read_plan{.target = target, .temporary = std::move(temporary)};
    }

    auto detail::finish(const detail::read_plan& plan, media::orientation orientation,
                        const media::pixels& destination) noexcept -> void {
        if (plan.temporary) {
            detail::transfer(plan.target, destination, orientation);
        }
    }

    auto detail::unrecognized(std::initializer_list<std::string_view> formats) -> rei::error {
        if (formats.size() == 1) {
            return rei::error{media::error_code::unknown_format, std::format("not a {}", *formats.begin())};
        }

        return rei::error{
            media::error_code::unknown_format,
            std::format("none of {} recognises it", formats | std::views::join_with(std::string_view{", "}) |
                                                        std::ranges::to<std::string>()),
        };
    }
} // namespace rei::media
