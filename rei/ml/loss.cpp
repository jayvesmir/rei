#include <algorithm>
#include <cstdint>
#include <format>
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
#include "rei/ml/loss.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml {
    namespace {
        using detail::located;

        auto cross_entropy_without(std::optional<std::int64_t> ignored, const ml::array& scores,
                                   const ml::array& targets, std::source_location location) -> ml::array {
            if (const auto refused = detail::refused_unless_floating("cross_entropy", {scores}, location)) {
                return *refused;
            }
            if (targets.error()) {
                return targets;
            }

            const auto refuse = [&](ml::error_code code, std::string_view reason) -> ml::array {
                return detail::refused("cross_entropy", {scores, targets}, code, reason, location);
            };
            if (!std::ranges::contains(detail::index_dtypes, targets.dtype())) {
                return refuse(ml::error_code::no_kernel,
                              "a target is the number of its class, int32 or uint32");
            }

            auto extents = std::ranges::to<std::vector>(scores.shape().extents());
            if (extents.empty() || !std::ranges::equal(extents | std::views::take(extents.size() - 1),
                                                       targets.shape().extents())) {
                return refuse(ml::error_code::shape_mismatch, "it takes a target for each row of scores");
            }
            const auto classes = extents.back();
            if (const auto outside = detail::check_indices(targets, classes, ignored).outside) {
                return refuse(ml::error_code::invalid_argument,
                              std::format("the target {} is outside the {} classes", *outside, classes));
            }

            extents.back() = 1;
            const auto rows =
                located{ml::reshape(targets, ml::shape{std::move(extents)}, location), location};
            const auto wanted = ml::equal(rows, detail::counted(targets.dtype(), classes, location));
            const auto shares = ml::log_softmax(detail::widened(scores, location), -1, location);
            const auto chosen =
                ml::sum(ml::select(wanted, {shares, location}, 0), {-1}, ml::reduced_axes::keep, location);
            if (!ignored) {
                return ml::convert(-located{ml::mean(chosen, ml::reduced_axes::drop, location), location},
                                   scores.dtype(), location);
            }

            const auto is_kept = ml::not_equal(rows, {*ignored, location});
            if (is_kept.error()) {
                return refuse(ml::error_code::invalid_argument, detail::missing_number(targets.dtype()));
            }

            const auto total =
                located{ml::sum(ml::select(is_kept, {chosen, location}, 0), ml::reduced_axes::drop, location),
                        location};
            const auto count = located{
                ml::sum(ml::convert(is_kept, shares.dtype(), location), ml::reduced_axes::drop, location),
                location};
            return ml::convert(-total / ml::maximum(count, 1), scores.dtype(), location);
        }
    } // namespace

    auto cross_entropy(const ml::array& scores, const ml::array& targets, std::source_location location)
        -> ml::array {
        return cross_entropy_without(std::nullopt, scores, targets, location);
    }

    auto cross_entropy(const ml::array& scores, const ml::array& targets, std::int64_t ignored,
                       std::source_location location) -> ml::array {
        return cross_entropy_without(ignored, scores, targets, location);
    }

    auto binary_cross_entropy(const ml::array& scores, const ml::array& targets,
                              std::source_location location) -> ml::array {
        if (const auto refused =
                detail::refused_unless_floating("binary_cross_entropy", {scores, targets}, location)) {
            return *refused;
        }
        if (scores.shape() != targets.shape()) {
            return detail::refused("binary_cross_entropy", {scores, targets}, ml::error_code::shape_mismatch,
                                   "it takes a target for each score", location);
        }

        const auto wide = located{detail::widened(scores, location), location};
        const auto top = located{ml::detach(ml::maximum(wide, 0), location), location};
        const auto low = located{ml::exp(-top, ml::precision::full, location), location};
        const auto high = located{ml::exp(wide - top, ml::precision::full, location), location};
        const auto above = top + ml::log(low + high, ml::precision::full, location);
        const auto losses = above - (wide * detail::widened(targets, location));

        return ml::convert(ml::mean(losses, ml::reduced_axes::drop, location), scores.dtype(), location);
    }

    auto mean_squared_error(const ml::array& values, const ml::array& targets, std::source_location location)
        -> ml::array {
        if (const auto refused =
                detail::refused_unless_floating("mean_squared_error", {values, targets}, location)) {
            return *refused;
        }
        if (values.shape() != targets.shape()) {
            return detail::refused("mean_squared_error", {values, targets}, ml::error_code::shape_mismatch,
                                   "it takes a target for each value", location);
        }

        const auto distance =
            located{detail::widened(values, location), location} - detail::widened(targets, location);
        return ml::convert(ml::mean(distance * distance, ml::reduced_axes::drop, location), values.dtype(),
                           location);
    }
} // namespace rei::ml
