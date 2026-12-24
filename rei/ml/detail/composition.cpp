#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <numeric>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/composition.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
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

    auto missing_axis(std::int32_t axis) -> std::string {
        return std::format("it has no axis {}", axis);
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

    auto check_indices(const ml::array& indices, std::uint64_t count) -> detail::index_check {
        const auto lock = operation::hold_host_values();
        const auto* const host = std::any_cast<ml::tensor>(&operation::output_of(indices).value);
        if (host == nullptr) {
            return {};
        }

        const auto first_outside = [&](const auto& values) -> std::optional<std::int64_t> {
            const auto found = std::ranges::find_if(values, [&](auto index) -> bool {
                return std::cmp_less(index, 0) || std::cmp_greater_equal(index, count);
            });

            return found == values.end() ? std::nullopt : std::optional{std::int64_t{*found}};
        };
        const auto numbers = host->values<std::int32_t>();

        return {
            .is_done = true,
            .outside =
                numbers ? first_outside(*numbers) : host->values<std::uint32_t>().and_then(first_outside),
        };
    }

    auto axis_of(std::int32_t axis, std::size_t rank) noexcept -> std::optional<std::size_t> {
        const auto counted = axis < 0 ? axis + static_cast<std::int64_t>(rank) : std::int64_t{axis};

        return counted < 0 || std::cmp_greater_equal(counted, rank)
                   ? std::nullopt
                   : std::optional{static_cast<std::size_t>(counted)};
    }

    auto every_axis(const ml::array& value) -> ml::axes {
        return std::views::iota(0, static_cast<std::int32_t>(value.shape().extents().size())) |
               std::ranges::to<ml::axes>();
    }

    auto turned(const ml::array& value, std::source_location location) -> ml::array {
        if (value.error()) {
            return value;
        }

        auto order = detail::every_axis(value);
        std::swap(order[order.size() - 2], order[order.size() - 1]);
        return ml::transpose(value, order, location);
    }

    auto counted(ml::dtype dtype, std::uint64_t count, std::source_location location) -> ml::array {
        auto numbers = ml::tensor::make(dtype, {count});
        if (!numbers) {
            return operation::failed(numbers.error(), location);
        }
        std::ranges::iota(*numbers->values<std::uint32_t>(), 0U);

        return ml::array{std::move(*numbers), location};
    }

    auto widened(ml::dtype dtype) noexcept -> ml::dtype {
        return ml::bits(dtype) < 32 ? ml::dtype::float32 : dtype;
    }

    auto widened(const ml::array& value, std::source_location location) -> ml::array {
        return ml::convert(value, detail::widened(value.dtype()), location);
    }
} // namespace rei::ml::detail
