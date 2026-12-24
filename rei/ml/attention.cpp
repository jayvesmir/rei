#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <source_location>
#include <utility>

#include "rei/ml/array.hpp"
#include "rei/ml/attention.hpp"
#include "rei/ml/detail/composition.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml {
    auto causal_mask(std::uint64_t count, std::source_location location) -> ml::array {
        auto numbers = ml::tensor::make(ml::dtype::uint32, {count});
        if (!numbers) {
            return detail::operation::failed(rei::error{
                numbers.error().code(),
                numbers.error().detail(),
                location,
            });
        }
        std::ranges::iota(*numbers->values<std::uint32_t>(), 0U);

        const auto places = ml::array{std::move(*numbers), location};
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

        auto order = std::views::iota(0, static_cast<std::int32_t>(rank)) | std::ranges::to<ml::axes>();
        std::swap(order[rank - 2], order[rank - 1]);
        const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
        const auto scale = 1 / std::sqrt(static_cast<double>(keys.back()));
        const auto scores = ml::matmul(here(query) * scale, ml::transpose(key, order, location), location);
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
