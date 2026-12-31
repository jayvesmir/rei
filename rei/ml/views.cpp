#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/arrays.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/detail/refusals.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml {
    namespace {
        using detail::operation;
        using detail::refused;
        namespace nodes = detail::nodes;

        auto moved_to_the_front(const ml::array& value, std::size_t axis, std::size_t count,
                                std::source_location location) -> ml::array {
            auto order = detail::every_axis(value);
            const auto moved = std::span{order}.first(axis + count);
            std::ranges::rotate(moved, std::next(moved.begin(), static_cast<std::ptrdiff_t>(axis)));

            return ml::transpose(value, order, location);
        }
    } // namespace

    auto take(const ml::array& table, const ml::array& indices, std::source_location location) -> ml::array {
        return ml::take(table, indices, 0, location);
    }

    auto take(const ml::array& table, const ml::array& indices, std::int32_t axis,
              std::source_location location) -> ml::array {
        if (const auto failed = detail::first_failed(std::array{table, indices})) {
            return *failed;
        }

        const auto refuse = [&](ml::error_code code, std::string_view reason) -> ml::array {
            return refused("take", {table, indices}, code, reason, location);
        };
        if (!std::ranges::contains(detail::index_dtypes, indices.dtype())) {
            return refuse(ml::error_code::no_kernel, "an index is int32 or uint32");
        }

        const auto given = table.shape().extents();
        if (given.empty()) {
            return refuse(ml::error_code::shape_mismatch, "one number has no rows");
        }
        const auto along = detail::axis_in("take", table, axis, location);
        if (!along) {
            return along.error();
        }
        const auto count = given[*along];
        const auto [is_checked, outside] = detail::check_indices(indices, count);
        if (outside) {
            return refuse(ml::error_code::invalid_argument,
                          std::format("the index {} is outside the {} {}", *outside, count,
                                      *along == 0 ? "rows" : std::format("places on axis {}", axis)));
        }

        const auto rows = *along == 0 ? table : moved_to_the_front(table, *along, 1, location);
        auto extents = std::ranges::to<std::vector>(indices.shape().extents());
        extents.append_range(rows.shape().extents().subspan(1));
        const auto taken =
            operation::make(nodes::take{.target = nodes::role::result, .is_checked = is_checked},
                            {rows, indices}, table.dtype(), ml::shape{std::move(extents)}, location);

        return *along == 0 ? taken
                           : moved_to_the_front(taken, indices.shape().extents().size(), *along, location);
    }

    auto broadcast(const ml::array& value, const ml::shape& shape, std::source_location location)
        -> ml::array {
        if (value.error() || value.shape() == shape) {
            return value;
        }
        if (detail::common_shape(value.shape(), shape) != shape) {
            return refused("broadcast", {value}, ml::error_code::shape_mismatch,
                           std::format("the shape does not broadcast to {}", shape), location);
        }

        return operation::make(nodes::broadcast{}, {value}, value.dtype(), shape, location);
    }

    auto reshape(const ml::array& value, const ml::shape& shape, std::source_location location) -> ml::array {
        if (value.error() || value.shape() == shape) {
            return value;
        }
        if (value.shape().elements() != shape.elements()) {
            return refused("reshape", {value}, ml::error_code::shape_mismatch,
                           std::format("{} has another number of elements", shape), location);
        }

        return operation::make(nodes::reshape{}, {value}, value.dtype(), shape, location);
    }

    auto transpose(const ml::array& value, const ml::axes& order, std::source_location location)
        -> ml::array {
        if (value.error()) {
            return value;
        }

        const auto extents = value.shape().extents();
        auto axes = detail::axes_of(order, extents.size());
        if (!axes || axes->size() != extents.size()) {
            return refused("transpose", {value}, ml::error_code::invalid_argument,
                           std::format("{} does not name each axis once", order), location);
        }

        auto moved = *axes | std::views::transform([&](std::uint32_t axis) -> std::uint64_t {
            return extents[axis];
        }) | std::ranges::to<std::vector>();
        return operation::make(nodes::transpose{std::move(*axes)}, {value}, value.dtype(),
                               ml::shape{std::move(moved)}, location);
    }

    auto slice(const ml::array& value, std::int32_t axis, ml::range range, std::source_location location)
        -> ml::array {
        const auto found = detail::axis_in("slice", value, axis, location);
        if (!found) {
            return found.error();
        }

        auto extents = std::ranges::to<std::vector>(value.shape().extents());
        const auto along = static_cast<std::uint32_t>(*found);
        if (range.begin >= range.end || range.end > extents[along]) {
            return refused("slice", {value}, ml::error_code::invalid_argument,
                           std::format("axis {} has no elements {} to {}", axis, range.begin, range.end),
                           location);
        }
        if (range.end - range.begin == extents[along]) {
            return value;
        }

        extents[along] = range.end - range.begin;
        return operation::make(nodes::slice{.axis = along, .begin = range.begin}, {value}, value.dtype(),
                               ml::shape{std::move(extents)}, location);
    }

    auto sort(const ml::array& value, std::int32_t axis, std::source_location location) -> ml::array {
        const auto along = detail::ordered_axis_in("sort", value, axis, location);
        if (!along) {
            return along.error();
        }

        return operation::make(nodes::arrange{.axis = static_cast<std::uint32_t>(*along)},
                               {value, ml::argsort(value, axis, location)}, value.dtype(), value.shape(),
                               location);
    }

    auto argsort(const ml::array& value, std::int32_t axis, std::source_location location) -> ml::array {
        const auto along = detail::ordered_axis_in("argsort", value, axis, location);
        if (!along) {
            return along.error();
        }

        return operation::make(nodes::argsort{.axis = static_cast<std::uint32_t>(*along)}, {value},
                               ml::dtype::int32, value.shape(), location);
    }

    auto concatenate(std::initializer_list<ml::array> values, std::int32_t axis,
                     std::source_location location) -> ml::array {
        return ml::concatenate(std::span{values.begin(), values.size()}, axis, location);
    }

    auto concatenate(std::span<const ml::array> values, std::int32_t axis, std::source_location location)
        -> ml::array {
        const auto refuse = [&](ml::error_code code, std::string_view reason) -> ml::array {
            return operation::failed(rei::error{
                code,
                std::format("concatenate of {} arrays on axis {}: {}", values.size(), axis, reason),
                location,
            });
        };

        if (values.empty()) {
            return refuse(ml::error_code::invalid_argument, "there is nothing to join");
        }
        if (const auto failed = detail::first_failed(values)) {
            return *failed;
        }

        const auto& first = values.front();
        auto extents = std::ranges::to<std::vector>(first.shape().extents());
        const auto found = detail::axis_of(axis, extents.size());
        if (!found) {
            return refuse(ml::error_code::invalid_argument,
                          std::format("{} has no such axis", first.shape()));
        }

        const auto along = static_cast<std::uint32_t>(*found);
        for (const auto& value : values.subspan(1)) {
            auto others = std::ranges::to<std::vector>(value.shape().extents());
            const auto more = others.size() == extents.size() ? others[along] : 0;
            if (more != 0) {
                others[along] = extents[along];
            }
            if (others != extents || value.dtype() != first.dtype()) {
                return refuse(ml::error_code::shape_mismatch,
                              std::format("{} {} does not fit {} {}", value.dtype(), value.shape(),
                                          first.dtype(), first.shape()));
            }

            extents[along] += more;
        }
        if (values.size() == 1) {
            return first;
        }

        return operation::make(nodes::concatenate{along}, std::ranges::to<std::vector>(values), first.dtype(),
                               ml::shape{std::move(extents)}, location);
    }
} // namespace rei::ml
