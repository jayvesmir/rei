#include <cmath>
#include <cstdint>
#include <format>
#include <numbers>
#include <optional>
#include <ranges>
#include <source_location>
#include <string_view>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/arrays.hpp"
#include "rei/ml/detail/refusals.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml {
    namespace {
        using detail::located;

        struct exponentials {
            located below;
            located powers;
            located total;
        };

        auto refused_along(std::string_view name, const ml::array& value, std::int32_t axis,
                           std::source_location location) -> std::optional<ml::array> {
            if (auto refused = detail::refused_unless_floating(name, {value}, location)) {
                return refused;
            }
            if (!detail::axis_of(axis, value.shape().extents().size())) {
                return detail::refused(name, {value}, ml::error_code::invalid_argument,
                                       detail::missing_axis(axis), location);
            }

            return std::nullopt;
        }

        auto exponentials_of(const ml::array& value, std::int32_t axis, std::source_location location)
            -> exponentials {
            const auto wide = located{detail::widened(value, location), location};
            const auto below = wide - ml::detach(ml::max(wide, {axis}, location), location);
            const auto powers = located{ml::exp(below, ml::precision::full, location), location};

            return {.below = below, .powers = powers, .total = {ml::sum(powers, {axis}, location), location}};
        }
    } // namespace

    auto gelu(const ml::array& value, std::source_location location) -> ml::array {
        if (const auto refused = detail::refused_unless_floating("gelu", {value}, location)) {
            return *refused;
        }

        constexpr auto cubic = 0.044715;
        const auto wide = located{detail::widened(value, location), location};
        const auto bent = (wide * wide * cubic) + 1;
        const auto slope = std::sqrt(2 * std::numbers::inv_pi);
        const auto share =
            located{ml::tanh(wide * bent * slope, ml::precision::full, location), location} + 1;

        return ml::convert(wide * share * 0.5, value.dtype(), location);
    }

    auto softmax(const ml::array& value, std::int32_t axis, std::source_location location) -> ml::array {
        if (const auto refused = refused_along("softmax", value, axis, location)) {
            return *refused;
        }

        const auto found = exponentials_of(value, axis, location);
        return ml::convert(found.powers / found.total, value.dtype(), location);
    }

    auto log_softmax(const ml::array& value, std::int32_t axis, std::source_location location) -> ml::array {
        if (const auto refused = refused_along("log_softmax", value, axis, location)) {
            return *refused;
        }

        const auto found = exponentials_of(value, axis, location);
        return ml::convert(found.below - ml::log(found.total, ml::precision::full, location), value.dtype(),
                           location);
    }

    auto pad(const ml::array& value, std::int32_t axis, ml::margins margins, double number,
             std::source_location location) -> ml::array {
        if (value.error()) {
            return value;
        }

        auto extents = std::ranges::to<std::vector>(value.shape().extents());
        const auto along = detail::axis_of(axis, extents.size());
        if (!along) {
            return detail::refused("pad", {value}, ml::error_code::invalid_argument,
                                   detail::missing_axis(axis), location);
        }

        const auto is_wider = margins.before != 0 || margins.after != 0;
        if (is_wider && ml::full({}, number, value.dtype(), location).error()) {
            return detail::refused("pad", {value, number}, ml::error_code::invalid_argument,
                                   detail::missing_number(value.dtype()), location);
        }

        const auto filled = [&](std::uint64_t count) -> ml::array {
            extents[*along] = count;
            return ml::full(ml::shape{extents}, number, value.dtype(), location);
        };
        auto parts = std::vector<ml::array>{};
        if (margins.before != 0) {
            parts.push_back(filled(margins.before));
        }
        parts.push_back(value);
        if (margins.after != 0) {
            parts.push_back(filled(margins.after));
        }

        return ml::concatenate(parts, axis, location);
    }

    auto pixel_shuffle(const ml::array& value, std::uint64_t factor, std::source_location location)
        -> ml::array {
        if (value.error()) {
            return value;
        }

        const auto extents = value.shape().extents();
        if (extents.size() != 4 || factor == 0 || extents[1] % factor != 0 ||
            (extents[1] / factor) % factor != 0) {
            return detail::refused(
                "pixel_shuffle", {value}, ml::error_code::shape_mismatch,
                std::format("it takes a batch of pictures with a multiple of {} times {} channels", factor,
                            factor),
                location);
        }

        const auto channels = extents[1] / factor / factor;
        const auto parted =
            ml::reshape(value, {extents[0], channels, factor, factor, extents[2], extents[3]}, location);
        return ml::reshape(ml::transpose(parted, {0, 1, 4, 2, 5, 3}, location),
                           {extents[0], channels, factor * extents[2], factor * extents[3]}, location);
    }
} // namespace rei::ml
