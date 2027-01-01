#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <limits>
#include <optional>
#include <ranges>
#include <source_location>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/detail/refusals.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::detail {
    auto refused(std::string_view name, std::initializer_list<ml::operand> operands, ml::error_code code,
                 std::string_view reason, std::source_location location) -> ml::array {
        const auto described = [](const ml::operand& operand) -> std::string {
            if (const auto* const array = std::get_if<ml::array>(&operand.value())) {
                return std::format("{} {}", array->dtype(), array->shape());
            }

            return std::visit([](auto number) -> std::string { return std::format("{}", number); },
                              std::get<detail::plain_number>(operand.value()));
        };

        return operation::failed(rei::error{
            code,
            std::format("{} of {}: {}", name,
                        operands | std::views::transform(described) |
                            std::views::join_with(std::string_view{" and "}) | std::ranges::to<std::string>(),
                        reason),
            location,
        });
    }

    auto missing_kernel(ml::dtype dtype) -> std::string {
        const auto exact_in_float32 = ml::bits(dtype) <= 16 && dtype != ml::dtype::float8_e8m0;

        return std::format("no kernel computes it in {}{}", dtype,
                           exact_in_float32 ? ", convert to float32 first, which loses nothing" : "");
    }

    auto missing_number(ml::dtype dtype) -> std::string {
        return dtype == ml::dtype::boolean || std::ranges::contains(computed_dtypes, dtype)
                   ? std::format("{} does not hold the number", dtype)
                   : std::format("no number can be written in {}", dtype);
    }

    auto refused_unless_floating(std::string_view name, std::initializer_list<ml::array> values,
                                 std::source_location location) -> std::optional<ml::array> {
        if (auto failed = detail::first_failed({values.begin(), values.end()})) {
            return failed;
        }

        const auto& first = *values.begin();
        if (!std::ranges::contains(floating_dtypes, first.dtype())) {
            return refused(name, {first}, ml::error_code::no_kernel, missing_kernel(first.dtype()), location);
        }
        for (const auto& value : values) {
            if (value.dtype() != first.dtype()) {
                return refused(name, {first, value}, ml::error_code::shape_mismatch, mixed_dtypes, location);
            }
        }

        return std::nullopt;
    }

    auto check_indices(const ml::array& indices, std::uint64_t count, std::optional<std::int64_t> ignored)
        -> detail::index_check {
        const auto lock = operation::hold_host_values();
        const auto* const host = std::any_cast<detail::given_tensor>(&operation::output_of(indices).value);
        if (host == nullptr) {
            return {};
        }

        const auto first_outside = [&](const auto& values) -> std::optional<std::int64_t> {
            const auto found = std::ranges::find_if(values, [&](auto index) -> bool {
                const auto is_inside = !std::cmp_less(index, 0) && std::cmp_less(index, count);
                return !is_inside && ignored != std::int64_t{index};
            });

            return found == values.end() ? std::nullopt : std::optional{std::int64_t{*found}};
        };
        const auto numbers = (*host)->values<std::int32_t>();

        return {
            .is_done = true,
            .outside =
                numbers ? first_outside(*numbers) : (*host)->values<std::uint32_t>().and_then(first_outside),
        };
    }

    auto axis_of(std::int32_t axis, std::size_t rank) noexcept -> std::optional<std::size_t> {
        const auto counted = axis < 0 ? axis + static_cast<std::int64_t>(rank) : std::int64_t{axis};

        return counted < 0 || std::cmp_greater_equal(counted, rank)
                   ? std::nullopt
                   : std::optional{static_cast<std::size_t>(counted)};
    }

    auto axis_in(std::string_view name, const ml::array& value, std::int32_t axis,
                 std::source_location location) -> std::expected<std::size_t, ml::array> {
        if (value.error()) {
            return std::unexpected(value);
        }

        const auto found = detail::axis_of(axis, value.shape().extents().size());
        if (!found) {
            return std::unexpected(refused(name, {value}, ml::error_code::invalid_argument,
                                           std::format("it has no axis {}", axis), location));
        }

        return *found;
    }

    auto ordered_axis_in(std::string_view name, const ml::array& value, std::int32_t axis,
                         std::source_location location) -> std::expected<std::size_t, ml::array> {
        return axis_in(name, value, axis, location)
            .and_then([&](std::size_t along) -> std::expected<std::size_t, ml::array> {
                if (!std::ranges::contains(computed_dtypes, value.dtype())) {
                    return std::unexpected(refused(name, {value}, ml::error_code::no_kernel,
                                                   missing_kernel(value.dtype()), location));
                }
                if (value.shape().extents()[along] > std::numeric_limits<std::int32_t>::max()) {
                    return std::unexpected(refused(name, {value}, ml::error_code::too_large,
                                                   "int32 does not count the places of a line", location));
                }

                return along;
            });
    }

    auto axes_of(const ml::axes& axes, std::size_t rank) -> std::optional<std::vector<std::uint32_t>> {
        auto result = std::vector<std::uint32_t>{};
        for (const auto axis : axes) {
            const auto found = detail::axis_of(axis, rank);
            if (!found || std::ranges::contains(result, *found)) {
                return std::nullopt;
            }

            result.push_back(static_cast<std::uint32_t>(*found));
        }

        return result;
    }

    auto common_shape(const ml::shape& left, const ml::shape& right) -> std::optional<ml::shape> {
        const auto left_is_longer = left.extents().size() > right.extents().size();
        const auto shorter = (left_is_longer ? right : left).extents();
        auto extents = std::ranges::to<std::vector>((left_is_longer ? left : right).extents());

        for (auto [extent, other] :
             std::views::zip(extents | std::views::reverse, shorter | std::views::reverse)) {
            if (extent != other && extent != 1 && other != 1) {
                return std::nullopt;
            }

            extent = std::max(extent, other);
        }

        return ml::shape{std::move(extents)};
    }
} // namespace rei::ml::detail
