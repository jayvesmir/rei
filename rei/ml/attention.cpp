#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <source_location>

#include "rei/ml/array.hpp"
#include "rei/ml/attention.hpp"
#include "rei/ml/detail/compositions.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/detail/refusals.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"

namespace rei::ml {
    auto causal_mask(std::uint64_t count, std::source_location location) -> ml::array {
        const auto places = detail::counted(ml::dtype::uint32, count, location);
        const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
        return here(places) <= here(ml::reshape(places, {count, 1}, location));
    }

    auto attention(const ml::array& query, const ml::array& key, const ml::array& value,
                   const std::optional<ml::array>& mask, std::source_location location) -> ml::array {
        if (const auto refused =
                detail::refused_unless_floating("attention", {query, key, value}, location)) {
            return *refused;
        }

        const auto asked = query.shape().extents();
        const auto keys = key.shape().extents();
        const auto values = value.shape().extents();
        const auto rank = keys.size();
        if (std::min({asked.size(), rank, values.size()}) < 2 || asked.back() != keys.back() ||
            values[values.size() - 2] != keys[rank - 2]) {
            return detail::refused("attention", {query, key, value}, ml::error_code::shape_mismatch,
                                   "it takes queries as wide as the keys, and a value for each key",
                                   location);
        }

        const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
        const auto scale = 1 / std::sqrt(static_cast<double>(keys.back()));
        const auto scores = ml::matmul(here(query) * scale, detail::turned(key, location), location);
        if (!mask || scores.error()) {
            return ml::matmul(ml::softmax(scores, -1, location), value, location);
        }
        if (mask->error()) {
            return *mask;
        }

        const auto visible = ml::broadcast(*mask, scores.shape(), location);
        if (visible.error()) {
            return detail::refused(
                "attention", {query, key, *mask}, ml::error_code::shape_mismatch,
                std::format("the mask does not broadcast to the scores, {}", scores.shape()), location);
        }

        const auto seen = ml::select(visible, here(scores), -std::numeric_limits<double>::infinity());
        const auto shares = ml::select(visible, here(ml::softmax(seen, -1, location)), 0);
        return ml::matmul(shares, value, location);
    }
} // namespace rei::ml
