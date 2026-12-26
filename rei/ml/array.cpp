#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml {
    namespace {
        using detail::operation;
        namespace nodes = detail::nodes;

        constexpr auto floating_dtypes = std::array{
            ml::dtype::float16,
            ml::dtype::bfloat16,
            ml::dtype::float32,
            ml::dtype::float64,
        };

        constexpr auto computed_dtypes = std::array{
            ml::dtype::float16, ml::dtype::bfloat16, ml::dtype::float32, ml::dtype::float64,
            ml::dtype::int8,    ml::dtype::uint8,    ml::dtype::int16,   ml::dtype::uint16,
            ml::dtype::int32,   ml::dtype::uint32,   ml::dtype::int64,   ml::dtype::uint64,
        };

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
                                std::views::join_with(std::string_view{" and "}) |
                                std::ranges::to<std::string>(),
                            reason),
                location,
            });
        }

        auto missing_kernel(ml::dtype dtype) -> std::string {
            const auto exact_in_float32 = ml::bits(dtype) <= 16 && dtype != ml::dtype::float8_e8m0;

            return std::format("no kernel computes it in {}{}", dtype,
                               exact_in_float32 ? ", convert to float32 first, which loses nothing" : "");
        }

        template <std::integral TargetType>
        auto held(detail::plain_number value) -> std::optional<std::uint64_t> {
            return std::visit(
                []<typename NumberType>(NumberType number) -> std::optional<std::uint64_t> {
                    if constexpr (std::integral<NumberType>) {
                        if (!std::in_range<TargetType>(number)) {
                            return std::nullopt;
                        }
                    } else {
                        const auto end = std::ldexp(1.0, std::numeric_limits<TargetType>::digits);
                        const auto begin = std::signed_integral<TargetType> ? -end : 0.0;

                        if (number != std::trunc(number) || number < begin || number >= end) {
                            return std::nullopt;
                        }
                    }

                    return static_cast<std::make_unsigned_t<TargetType>>(static_cast<TargetType>(number));
                },
                value);
        }

        auto encode(detail::plain_number value, ml::dtype dtype) -> std::optional<std::uint64_t> {
            switch (dtype) {
            case ml::dtype::boolean:
                return held<std::uint8_t>(value).and_then(
                    [](std::uint64_t bits) -> std::optional<std::uint64_t> {
                        return bits <= 1 ? std::optional{bits} : std::nullopt;
                    });
            case ml::dtype::int8:
                return held<std::int8_t>(value);
            case ml::dtype::uint8:
                return held<std::uint8_t>(value);
            case ml::dtype::int16:
                return held<std::int16_t>(value);
            case ml::dtype::uint16:
                return held<std::uint16_t>(value);
            case ml::dtype::int32:
                return held<std::int32_t>(value);
            case ml::dtype::uint32:
                return held<std::uint32_t>(value);
            case ml::dtype::int64:
                return held<std::int64_t>(value);
            case ml::dtype::uint64:
                return held<std::uint64_t>(value);
            default:
                break;
            }

            const auto number =
                std::visit([](auto plain) -> double { return static_cast<double>(plain); }, value);
            const auto source =
                ml::tensor_view::make(ml::dtype::float64, {}, std::as_bytes(std::span{&number, 1}));
            const auto converted = ml::convert(*source, dtype);
            if (!converted) {
                return std::nullopt;
            }

            const auto rounded = ml::convert(converted->view(), ml::dtype::float64);
            if (std::isfinite(number) && std::isinf(rounded->values<double>()->front())) {
                return std::nullopt;
            }

            auto bits = std::uint64_t{};
            std::memcpy(&bits, converted->bytes().data(), converted->bytes().size());
            return bits;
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

        auto aligned(std::string_view name, std::initializer_list<ml::operand> operands,
                     std::size_t conditions = 0) -> std::expected<std::vector<ml::array>, ml::array> {
            const auto location = std::next(operands.begin(), conditions)->location();
            const auto refuse = [&](ml::error_code code,
                                    std::string_view reason) -> std::unexpected<ml::array> {
                return std::unexpected(refused(name, operands, code, reason, location));
            };

            auto dtype = std::optional<ml::dtype>{};
            auto shape = std::optional{ml::shape{}};
            for (const auto& [index, operand] : std::views::zip(std::views::iota(0uz), operands)) {
                const auto* const array = std::get_if<ml::array>(&operand.value());
                if (array == nullptr) {
                    continue;
                }
                if (array->error()) {
                    return std::unexpected(*array);
                }

                if (index >= conditions) {
                    if (dtype && *dtype != array->dtype()) {
                        return refuse(ml::error_code::shape_mismatch,
                                      "the element types differ, convert one of them");
                    }

                    dtype = array->dtype();
                }
                shape = shape.and_then([&](const ml::shape& known) -> std::optional<ml::shape> {
                    return common_shape(known, array->shape());
                });
            }

            if (!dtype) {
                return refuse(ml::error_code::invalid_argument,
                              "a plain number takes the element type of an array, and there is none");
            }
            if (conditions == 0 && !std::ranges::contains(computed_dtypes, *dtype)) {
                return refuse(ml::error_code::no_kernel, missing_kernel(*dtype));
            }
            if (!shape) {
                return refuse(ml::error_code::shape_mismatch, "the shapes do not broadcast");
            }

            auto arrays = std::vector<ml::array>{};
            for (const auto& operand : operands) {
                if (const auto* const array = std::get_if<ml::array>(&operand.value())) {
                    arrays.push_back(ml::broadcast(*array, *shape, location));
                } else if (const auto bits =
                               encode(std::get<detail::plain_number>(operand.value()), *dtype)) {
                    arrays.push_back(operation::make(nodes::full{*bits}, {}, *dtype, *shape, location));
                } else {
                    return refuse(ml::error_code::invalid_argument,
                                  std::format("{} does not hold the number", *dtype));
                }

                if (arrays.back().error()) {
                    return refuse(ml::error_code::too_large,
                                  std::format("the size of {} does not fit 64 bits", *shape));
                }
            }

            return arrays;
        }

        enum class operand_order : std::uint8_t { kept, reversed };

        auto combine(std::string_view name, const detail::node& node, const ml::operand& left,
                     const ml::operand& right, operand_order order = operand_order::kept) -> ml::array {
            auto arrays = aligned(name, {left, right});
            if (!arrays) {
                return arrays.error();
            }
            if (order == operand_order::reversed) {
                std::ranges::reverse(*arrays);
            }

            const auto is_comparison = std::holds_alternative<nodes::comparison>(node);
            const auto dtype = is_comparison ? ml::dtype::boolean : arrays->front().dtype();
            auto shape = arrays->front().shape();
            return operation::make(node, std::move(*arrays), dtype, std::move(shape), left.location());
        }

        auto apply(std::string_view name, nodes::unary node, const ml::array& value,
                   std::source_location location) -> ml::array {
            if (value.error()) {
                return value;
            }
            if (!std::ranges::contains(floating_dtypes, value.dtype())) {
                return refused(name, {value}, ml::error_code::no_kernel, missing_kernel(value.dtype()),
                               location);
            }

            return operation::make(node, {value}, value.dtype(), value.shape(), location);
        }

        auto resolved(const ml::axes& axes, std::size_t rank) -> std::optional<std::vector<std::uint32_t>> {
            auto result = std::vector<std::uint32_t>{};
            for (const auto axis : axes) {
                const auto counted = axis < 0 ? axis + static_cast<std::int64_t>(rank) : std::int64_t{axis};
                if (counted < 0 || std::cmp_greater_equal(counted, rank) ||
                    std::ranges::contains(result, counted)) {
                    return std::nullopt;
                }

                result.push_back(static_cast<std::uint32_t>(counted));
            }

            return result;
        }

        auto fold(std::string_view name, nodes::reduction kind, const ml::array& value, const ml::axes& axes,
                  std::source_location location) -> ml::array {
            if (value.error()) {
                return value;
            }
            if (!std::ranges::contains(computed_dtypes, value.dtype())) {
                return refused(name, {value}, ml::error_code::no_kernel, missing_kernel(value.dtype()),
                               location);
            }

            auto folded = resolved(axes, value.shape().extents().size());
            if (!folded) {
                return refused(name, {value}, ml::error_code::invalid_argument,
                               std::format("{} names an axis twice or one it does not have", axes), location);
            }
            std::ranges::sort(*folded);

            auto extents = std::ranges::to<std::vector>(value.shape().extents());
            for (const auto axis : *folded) {
                extents[axis] = 1;
            }

            auto shape = ml::shape{std::move(extents)};
            if (shape == value.shape()) {
                return value;
            }

            return operation::make(nodes::reduce{.kind = kind, .axes = std::move(*folded)}, {value},
                                   value.dtype(), std::move(shape), location);
        }

        auto every_axis(const ml::array& value) -> ml::axes {
            return std::views::iota(0, static_cast<std::int32_t>(value.shape().extents().size())) |
                   std::ranges::to<std::vector>();
        }
    } // namespace

    array::array(std::shared_ptr<detail::operation> source, std::uint32_t output) noexcept
        : m_source(std::move(source)), m_output(output) {}

    array::array(ml::tensor value, std::source_location location)
        : array(operation::make(nodes::leaf{}, {}, value.dtype(), value.shape(), location)) {
        if (!error()) {
            operation::output_of(*this).value = std::move(value);
        }
    }

    auto array::dtype() const noexcept -> ml::dtype {
        return operation::output_of(*this).dtype;
    }

    auto array::shape() const noexcept -> const ml::shape& {
        return operation::output_of(*this).shape;
    }

    auto array::error() const noexcept -> const std::optional<rei::error>& {
        return m_source->error();
    }

    auto array::evaluated() const noexcept -> bool {
        const auto is_leaf = std::holds_alternative<nodes::leaf>(m_source->node());

        return !error() && (is_leaf || operation::output_of(*this).value.has_value());
    }

    auto operator-(const ml::operand& value) -> ml::array {
        const auto arrays = aligned("negate", {value});
        if (!arrays) {
            return arrays.error();
        }

        return ml::operand{-0.0, value.location()} - arrays->front();
    }

    auto operator+(const ml::operand& left, const ml::operand& right) -> ml::array {
        return combine("add", nodes::binary::add, left, right);
    }

    auto operator-(const ml::operand& left, const ml::operand& right) -> ml::array {
        return combine("subtract", nodes::binary::subtract, left, right);
    }

    auto operator*(const ml::operand& left, const ml::operand& right) -> ml::array {
        return combine("multiply", nodes::binary::multiply, left, right);
    }

    auto operator/(const ml::operand& left, const ml::operand& right) -> ml::array {
        return combine("divide", nodes::binary::divide, left, right);
    }

    auto maximum(const ml::operand& left, const ml::operand& right) -> ml::array {
        return combine("maximum", nodes::binary::maximum, left, right);
    }

    auto minimum(const ml::operand& left, const ml::operand& right) -> ml::array {
        return combine("minimum", nodes::binary::minimum, left, right);
    }

    auto operator<(const ml::operand& left, const ml::operand& right) -> ml::array {
        return combine("less", nodes::comparison::less, left, right);
    }

    auto operator<=(const ml::operand& left, const ml::operand& right) -> ml::array {
        return combine("less_equal", nodes::comparison::less_equal, left, right);
    }

    auto operator>(const ml::operand& left, const ml::operand& right) -> ml::array {
        return combine("greater", nodes::comparison::less, left, right, operand_order::reversed);
    }

    auto operator>=(const ml::operand& left, const ml::operand& right) -> ml::array {
        return combine("greater_equal", nodes::comparison::less_equal, left, right, operand_order::reversed);
    }

    auto equal(const ml::operand& left, const ml::operand& right) -> ml::array {
        return combine("equal", nodes::comparison::equal, left, right);
    }

    auto not_equal(const ml::operand& left, const ml::operand& right) -> ml::array {
        return combine("not_equal", nodes::comparison::not_equal, left, right);
    }

    auto select(const ml::array& condition, const ml::operand& if_true, const ml::operand& if_false)
        -> ml::array {
        const auto arrays = aligned("select", {condition, if_true, if_false}, 1);
        if (!arrays) {
            return arrays.error();
        }
        if (condition.dtype() != ml::dtype::boolean) {
            return refused("select", {condition, if_true, if_false}, ml::error_code::no_kernel,
                           "the condition has to be boolean", if_true.location());
        }

        return operation::make(nodes::select{}, *arrays, arrays->back().dtype(), arrays->back().shape(),
                               if_true.location());
    }

    auto exp(const ml::array& value, ml::precision precision, std::source_location location) -> ml::array {
        return apply("exp", {.function = nodes::function::exp, .precision = precision}, value, location);
    }

    auto log(const ml::array& value, ml::precision precision, std::source_location location) -> ml::array {
        return apply("log", {.function = nodes::function::log, .precision = precision}, value, location);
    }

    auto sqrt(const ml::array& value, std::source_location location) -> ml::array {
        return apply("sqrt", {.function = nodes::function::sqrt}, value, location);
    }

    auto reciprocal(const ml::array& value, std::source_location location) -> ml::array {
        return apply("reciprocal", {.function = nodes::function::reciprocal}, value, location);
    }

    auto tanh(const ml::array& value, ml::precision precision, std::source_location location) -> ml::array {
        return apply("tanh", {.function = nodes::function::tanh, .precision = precision}, value, location);
    }

    auto sigmoid(const ml::array& value, ml::precision precision, std::source_location location)
        -> ml::array {
        return apply("sigmoid", {.function = nodes::function::sigmoid, .precision = precision}, value,
                     location);
    }

    auto relu(const ml::array& value, std::source_location location) -> ml::array {
        return apply("relu", {.function = nodes::function::relu}, value, location);
    }

    auto sum(const ml::array& value, std::source_location location) -> ml::array {
        return fold("sum", nodes::reduction::sum, value, every_axis(value), location);
    }

    auto sum(const ml::array& value, const ml::axes& axes, std::source_location location) -> ml::array {
        return fold("sum", nodes::reduction::sum, value, axes, location);
    }

    auto max(const ml::array& value, std::source_location location) -> ml::array {
        return fold("max", nodes::reduction::max, value, every_axis(value), location);
    }

    auto max(const ml::array& value, const ml::axes& axes, std::source_location location) -> ml::array {
        return fold("max", nodes::reduction::max, value, axes, location);
    }

    auto matmul(const ml::array& left, const ml::array& right, std::source_location location) -> ml::array {
        if (left.error()) {
            return left;
        }
        if (right.error()) {
            return right;
        }

        const auto refuse = [&](ml::error_code code, std::string_view reason) -> ml::array {
            return refused("matmul", {left, right}, code, reason, location);
        };
        if (left.dtype() != right.dtype()) {
            return refuse(ml::error_code::shape_mismatch, "the element types differ, convert one of them");
        }

        auto dtype = left.dtype();
        switch (dtype) {
        case ml::dtype::float16:
        case ml::dtype::bfloat16:
        case ml::dtype::float32:
        case ml::dtype::float64:
        case ml::dtype::int32:
        case ml::dtype::uint32:
            break;
        case ml::dtype::int8:
        case ml::dtype::int16:
            dtype = ml::dtype::int32;
            break;
        case ml::dtype::uint8:
        case ml::dtype::uint16:
            dtype = ml::dtype::uint32;
            break;
        case ml::dtype::float8_e4m3:
        case ml::dtype::float8_e5m2:
            dtype = ml::dtype::float32;
            break;
        default:
            return refuse(ml::error_code::no_kernel, missing_kernel(dtype));
        }

        const auto rows = left.shape().extents();
        const auto columns = right.shape().extents();
        if (rows.size() != 2 || columns.size() != 2) {
            return refuse(ml::error_code::shape_mismatch, "it takes two matrices");
        }
        if (rows[1] != columns[0]) {
            return refuse(ml::error_code::shape_mismatch,
                          std::format("{} columns do not fit {} rows", rows[1], columns[0]));
        }

        return operation::make(nodes::matmul{}, {left, right}, dtype, {rows[0], columns[1]}, location);
    }

    auto broadcast(const ml::array& value, const ml::shape& shape, std::source_location location)
        -> ml::array {
        if (value.error() || value.shape() == shape) {
            return value;
        }
        if (common_shape(value.shape(), shape) != shape) {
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
        auto axes = resolved(order, extents.size());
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

    auto convert(const ml::array& value, ml::dtype target, std::source_location location) -> ml::array {
        if (value.error() || value.dtype() == target) {
            return value;
        }
        if (value.dtype() == ml::dtype::complex64 || value.dtype() == ml::dtype::float8_e8m0 ||
            !std::ranges::contains(computed_dtypes, target)) {
            return refused("convert", {value}, ml::error_code::unsupported_conversion,
                           std::format("no kernel turns it into {}", target), location);
        }

        return operation::make(nodes::convert{}, {value}, target, value.shape(), location);
    }

    auto detach(const ml::array& value, std::source_location location) -> ml::array {
        if (value.error()) {
            return value;
        }

        return operation::make(nodes::detach{}, {value}, value.dtype(), value.shape(), location);
    }

    auto detail::full(ml::shape shape, detail::plain_number value, ml::dtype dtype,
                      std::source_location location) -> ml::array {
        const auto bits = encode(value, dtype);
        if (!bits) {
            const auto number =
                std::visit([&](auto plain) -> ml::operand { return ml::operand{plain, location}; }, value);

            return refused("full", {number}, ml::error_code::invalid_argument,
                           std::format("{} does not hold the number", dtype), location);
        }

        return operation::make(nodes::full{*bits}, {}, dtype, std::move(shape), location);
    }
} // namespace rei::ml
