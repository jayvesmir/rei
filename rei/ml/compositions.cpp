#include <cmath>
#include <cstdint>
#include <format>
#include <numbers>
#include <ranges>
#include <source_location>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/compositions.hpp"
#include "rei/ml/detail/refusals.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml {
    auto gelu(const ml::array& value, std::source_location location) -> ml::array {
        if (const auto refused = detail::refused_unless_floating("gelu", {value}, location)) {
            return *refused;
        }

        constexpr auto cubic = 0.044715;
        const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
        const auto wide = here(detail::widened(value, location));
        const auto bent = here(here(wide * wide) * cubic) + 1;
        const auto slope = std::sqrt(2 * std::numbers::inv_pi);
        const auto share = here(ml::tanh(here(wide * here(bent)) * slope, ml::precision::full, location)) + 1;

        return ml::convert(here(wide * here(share)) * 0.5, value.dtype(), location);
    }

    auto softmax(const ml::array& value, std::int32_t axis, std::source_location location) -> ml::array {
        if (const auto refused = detail::refused_unless_floating("softmax", {value}, location)) {
            return *refused;
        }
        if (!detail::axis_of(axis, value.shape().extents().size())) {
            return detail::refused("softmax", {value}, ml::error_code::invalid_argument,
                                   detail::missing_axis(axis), location);
        }

        const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
        const auto wide = detail::widened(value, location);
        const auto largest = ml::detach(ml::max(wide, {axis}, location), location);
        const auto powers = ml::exp(here(wide) - here(largest), ml::precision::full, location);

        return ml::convert(here(powers) / here(ml::sum(powers, {axis}, location)), value.dtype(), location);
    }

    auto log_softmax(const ml::array& value, std::int32_t axis, std::source_location location) -> ml::array {
        if (const auto refused = detail::refused_unless_floating("log_softmax", {value}, location)) {
            return *refused;
        }
        if (!detail::axis_of(axis, value.shape().extents().size())) {
            return detail::refused("log_softmax", {value}, ml::error_code::invalid_argument,
                                   detail::missing_axis(axis), location);
        }

        const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
        const auto wide = detail::widened(value, location);
        const auto largest = ml::detach(ml::max(wide, {axis}, location), location);
        const auto below = here(wide) - here(largest);
        const auto powers = ml::exp(below, ml::precision::full, location);
        const auto total = ml::log(ml::sum(powers, {axis}, location), ml::precision::full, location);

        return ml::convert(here(below) - here(total), value.dtype(), location);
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
