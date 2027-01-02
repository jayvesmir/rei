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
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/arrays.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/detail/refusals.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml {
    namespace {
        using detail::computed_dtypes;
        using detail::floating_dtypes;
        using detail::largest_picture;
        using detail::missing_kernel;
        using detail::missing_number;
        using detail::mixed_dtypes;
        using detail::operation;
        using detail::refused;
        namespace nodes = detail::nodes;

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
            const auto size = std::abs(number);
            if (dtype == ml::dtype::float32 && (size == 0 || (size >= std::numeric_limits<float>::min() &&
                                                              size <= std::numeric_limits<float>::max()))) {
                return std::bit_cast<std::uint32_t>(static_cast<float>(number));
            }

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

        auto unwritten(std::string_view name, detail::plain_number value, ml::dtype dtype,
                       std::source_location location) -> ml::array {
            const auto number =
                std::visit([&](auto plain) -> ml::operand { return ml::operand{plain, location}; }, value);

            return refused(name, {number}, ml::error_code::invalid_argument, missing_number(dtype), location);
        }

        struct aligned_operands {
            std::vector<ml::array> arrays;
            ml::shape shape;
        };

        auto aligned(std::string_view name, std::initializer_list<ml::operand> operands,
                     std::size_t conditions = 0) -> std::expected<aligned_operands, ml::array> {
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
                        return refuse(ml::error_code::shape_mismatch, mixed_dtypes);
                    }

                    dtype = array->dtype();
                }
                if (shape && *shape != array->shape()) {
                    shape = detail::common_shape(*shape, array->shape());
                }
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
            arrays.reserve(operands.size());
            for (const auto& operand : operands) {
                if (const auto* const array = std::get_if<ml::array>(&operand.value())) {
                    arrays.push_back(ml::broadcast(*array, *shape, location));
                } else if (const auto bits =
                               encode(std::get<detail::plain_number>(operand.value()), *dtype)) {
                    arrays.push_back(operation::make(nodes::full{*bits}, {}, *dtype, *shape, location));
                } else {
                    return refuse(ml::error_code::invalid_argument, missing_number(*dtype));
                }

                if (arrays.back().error()) {
                    return refuse(ml::error_code::too_large,
                                  std::format("the size of {} does not fit 64 bits", *shape));
                }
            }

            return aligned_operands{.arrays = std::move(arrays), .shape = std::move(*shape)};
        }

        enum class operand_order : std::uint8_t { kept, reversed };

        auto combine(std::string_view name, const detail::node& node, const ml::operand& left,
                     const ml::operand& right, operand_order order = operand_order::kept) -> ml::array {
            auto operands = aligned(name, {left, right});
            if (!operands) {
                return operands.error();
            }

            auto& [arrays, shape] = *operands;
            if (order == operand_order::reversed) {
                std::ranges::reverse(arrays);
            }

            const auto is_comparison = std::holds_alternative<nodes::comparison>(node);
            const auto dtype = is_comparison ? ml::dtype::boolean : arrays.front().dtype();
            return operation::make(node, std::move(arrays), dtype, std::move(shape), left.location());
        }

        auto apply(const nodes::unary& node, const ml::array& value, std::source_location location)
            -> ml::array {
            if (const auto refused =
                    detail::refused_unless_floating(detail::name_of(node), {value}, location)) {
                return *refused;
            }

            return operation::make(node, {value}, value.dtype(), value.shape(), location);
        }

        auto in_reverse_order(const ml::array& value, std::source_location location) -> ml::array {
            const auto dtype = value.dtype();
            const auto turned = ml::operand{value, location};
            if (std::ranges::contains(detail::floating_dtypes, dtype)) {
                return -turned;
            }

            const auto every_bit = std::numeric_limits<std::uint64_t>::max() >> (64U - ml::bits(dtype));
            const auto highest = operation::make(nodes::full{every_bit}, {}, dtype, {}, location);
            return ml::operand{highest, location} - turned;
        }

        auto fold(std::string_view name, nodes::reduction kind, const ml::array& value, const ml::axes& axes,
                  ml::reduced_axes reduced, std::source_location location) -> ml::array {
            if (value.error()) {
                return value;
            }
            if (!std::ranges::contains(computed_dtypes, value.dtype())) {
                return refused(name, {value}, ml::error_code::no_kernel, missing_kernel(value.dtype()),
                               location);
            }

            auto folded = detail::axes_of(axes, value.shape().extents().size());
            if (!folded) {
                return refused(name, {value}, ml::error_code::invalid_argument,
                               std::format("{} names an axis twice or one it does not have", axes), location);
            }
            std::ranges::sort(*folded);

            auto extents = std::ranges::to<std::vector>(value.shape().extents());
            for (const auto axis : *folded) {
                extents[axis] = 1;
            }

            const auto has_folded = !std::ranges::equal(extents, value.shape().extents());
            if (reduced == ml::reduced_axes::drop) {
                for (const auto axis : *folded | std::views::reverse) {
                    extents.erase(std::next(extents.begin(), static_cast<std::ptrdiff_t>(axis)));
                }
            }

            auto shape = ml::shape{std::move(extents)};
            if (!has_folded) {
                return ml::reshape(value, shape, location);
            }

            return operation::make(nodes::reduce{.kind = kind, .axes = std::move(*folded)}, {value},
                                   value.dtype(), std::move(shape), location);
        }
    } // namespace

    array::array(std::shared_ptr<detail::operation> source, std::uint32_t output) noexcept
        : m_source(std::move(source)), m_output(output) {}

    array::array(ml::tensor value, std::source_location location)
        : array(operation::make(nodes::leaf{}, {}, value.dtype(), value.shape(), location)) {
        if (!error()) {
            operation::output_of(*this).value = std::make_shared<ml::tensor>(std::move(value));
        }
    }

    auto array::_make(ml::shape shape, ml::dtype dtype, std::span<const std::byte> numbers,
                      std::source_location location) -> ml::array {
        const auto count = numbers.size() * 8 / ml::bits(dtype);
        if (shape.elements() != count) {
            return operation::failed(rei::error{
                ml::error_code::shape_mismatch,
                std::format("make of {} {}: {} numbers do not fill it", dtype, shape, count),
                location,
            });
        }

        auto bytes = std::vector<std::byte>(numbers.begin(), numbers.end());
        return {*ml::tensor::make(dtype, std::move(shape), std::move(bytes)), location};
    }

    auto array::make(ml::shape shape, std::initializer_list<detail::listed_number> numbers, ml::dtype dtype,
                     std::source_location location) -> ml::array {
        const auto width = std::size_t{ml::bits(dtype)} / 8;
        auto bytes = std::vector<std::byte>{};
        for (const auto& number : numbers) {
            const auto bits = encode(number.value, dtype);
            if (!bits) {
                return unwritten("make", number.value, dtype, location);
            }

            bytes.append_range(std::as_bytes(std::span{&*bits, 1}).first(width));
        }

        return _make(std::move(shape), dtype, bytes, location);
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
        const auto operands = aligned("negate", {value});
        if (!operands) {
            return operands.error();
        }

        return ml::operand{-0.0, value.location()} - operands->arrays.front();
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

    auto operator+=(ml::array& left, const ml::operand& right) -> ml::array& {
        return left = ml::operand{left, right.location()} + right;
    }

    auto operator-=(ml::array& left, const ml::operand& right) -> ml::array& {
        return left = ml::operand{left, right.location()} - right;
    }

    auto operator*=(ml::array& left, const ml::operand& right) -> ml::array& {
        return left = ml::operand{left, right.location()} * right;
    }

    auto operator/=(ml::array& left, const ml::operand& right) -> ml::array& {
        return left = ml::operand{left, right.location()} / right;
    }

    auto maximum(const ml::operand& left, const ml::operand& right) -> ml::array {
        return combine("maximum", nodes::binary::maximum, left, right);
    }

    auto minimum(const ml::operand& left, const ml::operand& right) -> ml::array {
        return combine("minimum", nodes::binary::minimum, left, right);
    }

    auto power(const ml::operand& base, const ml::operand& exponent) -> ml::array {
        auto made = combine("power", nodes::binary::power, base, exponent);
        if (!made.error() && !std::ranges::contains(detail::floating_dtypes, made.dtype())) {
            return refused("power", {base, exponent}, ml::error_code::no_kernel, missing_kernel(made.dtype()),
                           base.location());
        }

        return made;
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
        auto operands = aligned("select", {condition, if_true, if_false}, 1);
        if (!operands) {
            return operands.error();
        }
        if (condition.dtype() != ml::dtype::boolean) {
            return refused("select", {condition, if_true, if_false}, ml::error_code::no_kernel,
                           "the condition has to be boolean", if_true.location());
        }

        auto& [arrays, shape] = *operands;
        const auto dtype = arrays.back().dtype();
        return operation::make(nodes::select{}, std::move(arrays), dtype, std::move(shape),
                               if_true.location());
    }

    auto exp(const ml::array& value, ml::precision precision, std::source_location location) -> ml::array {
        return apply({.function = nodes::function::exp, .precision = precision}, value, location);
    }

    auto log(const ml::array& value, ml::precision precision, std::source_location location) -> ml::array {
        return apply({.function = nodes::function::log, .precision = precision}, value, location);
    }

    auto sin(const ml::array& value, ml::precision precision, std::source_location location) -> ml::array {
        return apply({.function = nodes::function::sin, .precision = precision}, value, location);
    }

    auto cos(const ml::array& value, ml::precision precision, std::source_location location) -> ml::array {
        return apply({.function = nodes::function::cos, .precision = precision}, value, location);
    }

    auto sqrt(const ml::array& value, std::source_location location) -> ml::array {
        return apply({.function = nodes::function::sqrt}, value, location);
    }

    auto reciprocal(const ml::array& value, std::source_location location) -> ml::array {
        return apply({.function = nodes::function::reciprocal}, value, location);
    }

    auto tanh(const ml::array& value, ml::precision precision, std::source_location location) -> ml::array {
        return apply({.function = nodes::function::tanh, .precision = precision}, value, location);
    }

    auto sigmoid(const ml::array& value, ml::precision precision, std::source_location location)
        -> ml::array {
        return apply({.function = nodes::function::sigmoid, .precision = precision}, value, location);
    }

    auto relu(const ml::array& value, std::source_location location) -> ml::array {
        return apply({.function = nodes::function::relu}, value, location);
    }

    auto leaky_relu(const ml::array& value, double slope, std::source_location location) -> ml::array {
        return apply({.function = nodes::function::leaky_relu, .parameter = slope}, value, location);
    }

    auto absolute(const ml::array& value, std::source_location location) -> ml::array {
        return apply({.function = nodes::function::absolute}, value, location);
    }

    auto floor(const ml::array& value, std::source_location location) -> ml::array {
        return apply({.function = nodes::function::floor}, value, location);
    }

    auto round(const ml::array& value, std::source_location location) -> ml::array {
        return apply({.function = nodes::function::round}, value, location);
    }

    auto erf(const ml::array& value, std::source_location location) -> ml::array {
        return apply({.function = nodes::function::erf}, value, location);
    }

    auto sum(const ml::array& value, ml::reduced_axes reduced, std::source_location location) -> ml::array {
        return ml::sum(value, detail::every_axis(value), reduced, location);
    }

    auto sum(const ml::array& value, const ml::axes& axes, ml::reduced_axes reduced,
             std::source_location location) -> ml::array {
        return fold("sum", nodes::reduction::sum, value, axes, reduced, location);
    }

    auto max(const ml::array& value, ml::reduced_axes reduced, std::source_location location) -> ml::array {
        return ml::max(value, detail::every_axis(value), reduced, location);
    }

    auto max(const ml::array& value, const ml::axes& axes, ml::reduced_axes reduced,
             std::source_location location) -> ml::array {
        return fold("max", nodes::reduction::max, value, axes, reduced, location);
    }

    auto min(const ml::array& value, ml::reduced_axes reduced, std::source_location location) -> ml::array {
        return ml::min(value, detail::every_axis(value), reduced, location);
    }

    auto min(const ml::array& value, const ml::axes& axes, ml::reduced_axes reduced,
             std::source_location location) -> ml::array {
        const auto is_ordered = !value.error() && std::ranges::contains(computed_dtypes, value.dtype());
        const auto turned = is_ordered ? in_reverse_order(value, location) : value;
        const auto largest = fold("min", nodes::reduction::max, turned, axes, reduced, location);

        return largest.error() ? largest : in_reverse_order(largest, location);
    }

    auto mean(const ml::array& value, ml::reduced_axes reduced, std::source_location location) -> ml::array {
        return ml::mean(value, detail::every_axis(value), reduced, location);
    }

    auto mean(const ml::array& value, const ml::axes& axes, ml::reduced_axes reduced,
              std::source_location location) -> ml::array {
        if (const auto refused = detail::refused_unless_floating("mean", {value}, location)) {
            return *refused;
        }

        auto total =
            fold("mean", nodes::reduction::sum, detail::widened(value, location), axes, reduced, location);
        if (total.error()) {
            return total;
        }

        const auto count = *value.shape().elements() / *total.shape().elements();
        return ml::convert(ml::operand{total, location} / ml::operand{count, location}, value.dtype(),
                           location);
    }

    auto resize(const ml::array& value, std::array<std::uint64_t, 2> size, std::source_location location)
        -> ml::array {
        if (const auto refused = detail::refused_unless_floating("resize", {value}, location)) {
            return *refused;
        }

        const auto refuse = [&](ml::error_code code, std::string_view reason) -> ml::array {
            return refused("resize", {value}, code, reason, location);
        };
        const auto given = value.shape().extents();
        if (given.size() != 4) {
            return refuse(ml::error_code::shape_mismatch, "it takes a batch of pictures, 4 axes");
        }
        if (std::ranges::contains(size, std::uint64_t{})) {
            return refuse(ml::error_code::invalid_argument,
                          std::format("a picture of {} has no pixels", size));
        }
        if (given[2] == size[0] && given[3] == size[1]) {
            return value;
        }

        return operation::make(nodes::resize{nodes::role::result}, {value}, value.dtype(),
                               {given[0], given[1], size[0], size[1]}, location);
    }

    auto sample(const ml::array& value, const ml::array& positions, std::source_location location)
        -> ml::array {
        if (const auto failed = detail::first_failed(std::array{value, positions})) {
            return *failed;
        }

        const auto refuse = [&](ml::error_code code, std::string_view reason) -> ml::array {
            return refused("sample", {value, positions}, code, reason, location);
        };
        if (!std::ranges::contains(floating_dtypes, value.dtype())) {
            return refuse(ml::error_code::no_kernel, missing_kernel(value.dtype()));
        }
        if (positions.dtype() != ml::dtype::float32) {
            return refuse(ml::error_code::no_kernel, "positions are counted in float32");
        }

        const auto given = value.shape().extents();
        const auto places = positions.shape().extents();
        if (given.size() != 4 || places.size() != 4 || places[0] != given[0] || places[1] != 2) {
            return refuse(ml::error_code::shape_mismatch,
                          "it takes a batch of pictures, and an x and a y for each result");
        }

        return operation::make(nodes::sample{nodes::role::result}, {value, positions}, value.dtype(),
                               {given[0], given[1], places[2], places[3]}, location);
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
            return unwritten("full", value, dtype, location);
        }

        return operation::make(nodes::full{*bits}, {}, dtype, std::move(shape), location);
    }
} // namespace rei::ml
