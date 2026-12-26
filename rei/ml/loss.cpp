#include <algorithm>
#include <cstdint>
#include <format>
#include <numeric>
#include <ranges>
#include <source_location>
#include <utility>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/composition.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/loss.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml {
    auto cross_entropy(const ml::array& scores, const ml::array& targets, std::source_location location)
        -> ml::array {
        if (const auto refused = detail::refused_unless_floating("cross_entropy", {scores}, location)) {
            return *refused;
        }
        if (targets.error()) {
            return targets;
        }

        const auto refuse = [&](ml::error_code code, std::string_view reason) -> ml::array {
            return detail::refused("cross_entropy", {scores, targets}, code, reason, location);
        };
        if (targets.dtype() != ml::dtype::int32 && targets.dtype() != ml::dtype::uint32) {
            return refuse(ml::error_code::no_kernel, "a target is the number of its class, int32 or uint32");
        }

        auto extents = std::ranges::to<std::vector>(scores.shape().extents());
        if (extents.empty() ||
            !std::ranges::equal(extents | std::views::take(extents.size() - 1), targets.shape().extents())) {
            return refuse(ml::error_code::shape_mismatch, "it takes a target for each row of scores");
        }
        const auto classes = extents.back();
        if (const auto outside = detail::check_indices(targets, classes).outside) {
            return refuse(ml::error_code::invalid_argument,
                          std::format("the target {} is outside the {} classes", *outside, classes));
        }

        auto numbers = ml::tensor::make(targets.dtype(), {classes});
        if (!numbers) {
            return refuse(ml::error_code::too_large, numbers.error().detail());
        }
        std::ranges::iota(*numbers->values<std::uint32_t>(), 0U);
        extents.back() = 1;

        const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
        const auto rows = ml::reshape(targets, ml::shape{std::move(extents)}, location);
        const auto wanted = ml::equal(here(rows), here(ml::array{std::move(*numbers), location}));
        const auto shares = ml::log_softmax(detail::widened(scores, location), -1, location);
        const auto chosen = ml::sum(ml::select(wanted, here(shares), 0), {-1}, location);

        return ml::convert(-here(ml::mean(chosen, location)), scores.dtype(), location);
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

        const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
        const auto wide = here(detail::widened(scores, location));
        const auto top = here(ml::detach(ml::maximum(wide, 0), location));
        const auto low = here(ml::exp(-top, ml::precision::full, location));
        const auto high = here(ml::exp(wide - top, ml::precision::full, location));
        const auto above = here(top + here(ml::log(low + high, ml::precision::full, location)));
        const auto losses = above - here(wide * here(detail::widened(targets, location)));

        return ml::convert(ml::mean(losses, location), scores.dtype(), location);
    }
} // namespace rei::ml
