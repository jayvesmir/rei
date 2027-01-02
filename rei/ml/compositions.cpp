#include <algorithm>
#include <cmath>
#include <cstdint>
#include <expected>
#include <format>
#include <numbers>
#include <numeric>
#include <optional>
#include <ranges>
#include <source_location>
#include <string_view>
#include <utility>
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

        auto exponentials_of(std::string_view name, const ml::array& value, std::int32_t axis,
                             std::source_location location) -> std::expected<exponentials, ml::array> {
            if (auto refused = detail::refused_unless_floating(name, {value}, location)) {
                return std::unexpected(std::move(*refused));
            }
            if (const auto along = detail::axis_in(name, value, axis, location); !along) {
                return std::unexpected(along.error());
            }

            const auto wide = located{detail::widened(value, location), location};
            const auto below =
                wide - ml::detach(ml::max(wide, {axis}, ml::reduced_axes::keep, location), location);
            const auto powers = located{ml::exp(below, ml::precision::full, location), location};

            return exponentials{
                .below = below,
                .powers = powers,
                .total = {ml::sum(powers, {axis}, ml::reduced_axes::keep, location), location},
            };
        }

        auto first_place_of(std::string_view name, const ml::array& value, std::int32_t axis,
                            ml::reduced_axes reduced, std::source_location location, const auto& best_along)
            -> ml::array {
            const auto along = detail::ordered_axis_in(name, value, axis, location);
            if (!along) {
                return along.error();
            }

            const auto count = value.shape().extents()[*along];
            auto places_behind = std::vector<std::int32_t>(count);
            std::ranges::iota(places_behind | std::views::reverse, 0);
            auto extents = std::vector<std::uint64_t>(value.shape().extents().size(), 1);
            extents[*along] = count;

            const auto is_best = ml::equal(ml::operand{value, location}, best_along({axis}));
            const auto behind =
                ml::operand{ml::array::make(ml::shape{extents}, places_behind, location), location};
            const auto most_behind = ml::max(ml::select(is_best, behind, 0), {axis}, reduced, location);

            return ml::operand{count - 1, location} - most_behind;
        }
    } // namespace

    auto ceil(const ml::array& value, std::source_location location) -> ml::array {
        if (const auto refused = detail::refused_unless_floating("ceil", {value}, location)) {
            return *refused;
        }

        return -located{ml::floor(-located{value, location}, location), location};
    }

    auto trunc(const ml::array& value, std::source_location location) -> ml::array {
        if (const auto refused = detail::refused_unless_floating("trunc", {value}, location)) {
            return *refused;
        }

        const auto is_below_zero = located{value, location} < 0;
        return ml::select(is_below_zero, located{ml::ceil(value, location), location},
                          ml::floor(value, location));
    }

    auto gelu(const ml::array& value, std::source_location location) -> ml::array {
        if (const auto refused = detail::refused_unless_floating("gelu", {value}, location)) {
            return *refused;
        }

        const auto wide = located{detail::widened(value, location), location};
        const auto share = located{ml::erf(wide * (std::numbers::sqrt2 / 2), location), location} + 1;

        return ml::convert(wide * (share * 0.5), value.dtype(), location);
    }

    auto gelu_tanh(const ml::array& value, std::source_location location) -> ml::array {
        if (const auto refused = detail::refused_unless_floating("gelu_tanh", {value}, location)) {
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

    auto silu(const ml::array& value, std::source_location location) -> ml::array {
        if (const auto refused = detail::refused_unless_floating("silu", {value}, location)) {
            return *refused;
        }

        const auto wide = located{detail::widened(value, location), location};
        return ml::convert(wide * ml::sigmoid(wide, ml::precision::full, location), value.dtype(), location);
    }

    auto cumsum(const ml::array& value, std::int32_t axis, std::source_location location) -> ml::array {
        const auto along = detail::ordered_axis_in("cumsum", value, axis, location);
        if (!along) {
            return along.error();
        }

        const auto count = value.shape().extents()[*along];
        const auto is_floating = std::ranges::contains(detail::floating_dtypes, value.dtype());
        auto total = located{is_floating ? detail::widened(value, location) : value, location};
        for (auto reach = std::uint64_t{1}; reach < count; reach *= 2) {
            const auto earlier = ml::slice(total, axis, {.begin = 0, .end = count - reach}, location);
            total = total + ml::pad(earlier, axis, {.before = reach}, 0, location);
        }

        return ml::convert(total, value.dtype(), location);
    }

    auto argmax(const ml::array& value, std::int32_t axis, ml::reduced_axes reduced,
                std::source_location location) -> ml::array {
        return first_place_of("argmax", value, axis, reduced, location,
                              [&](const ml::axes& along) -> ml::array {
                                  return ml::max(value, along, ml::reduced_axes::keep, location);
                              });
    }

    auto argmin(const ml::array& value, std::int32_t axis, ml::reduced_axes reduced,
                std::source_location location) -> ml::array {
        return first_place_of("argmin", value, axis, reduced, location,
                              [&](const ml::axes& along) -> ml::array {
                                  return ml::min(value, along, ml::reduced_axes::keep, location);
                              });
    }

    auto softmax(const ml::array& value, std::int32_t axis, std::source_location location) -> ml::array {
        const auto found = exponentials_of("softmax", value, axis, location);
        if (!found) {
            return found.error();
        }

        return ml::convert(found->powers / found->total, value.dtype(), location);
    }

    auto log_softmax(const ml::array& value, std::int32_t axis, std::source_location location) -> ml::array {
        const auto found = exponentials_of("log_softmax", value, axis, location);
        if (!found) {
            return found.error();
        }

        return ml::convert(found->below - ml::log(found->total, ml::precision::full, location), value.dtype(),
                           location);
    }

    auto pad(const ml::array& value, std::int32_t axis, ml::margins margins, double number,
             std::source_location location) -> ml::array {
        const auto along = detail::axis_in("pad", value, axis, location);
        if (!along) {
            return along.error();
        }

        const auto is_wider = margins.before != 0 || margins.after != 0;
        if (is_wider && ml::full({}, number, value.dtype(), location).error()) {
            return detail::refused("pad", {value, number}, ml::error_code::invalid_argument,
                                   detail::missing_number(value.dtype()), location);
        }

        auto extents = std::ranges::to<std::vector>(value.shape().extents());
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
