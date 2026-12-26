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

        constexpr auto convolved_dtypes = std::array{
            ml::dtype::float16, ml::dtype::bfloat16, ml::dtype::float32,     ml::dtype::float64,
            ml::dtype::int8,    ml::dtype::uint8,    ml::dtype::float8_e4m3, ml::dtype::float8_e5m2,
        };

        constexpr auto narrow_dtypes = std::array{
            ml::dtype::float16,     ml::dtype::bfloat16, ml::dtype::float8_e4m3,
            ml::dtype::float8_e5m2, ml::dtype::int8,
        };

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
                    shape = common_shape(*shape, array->shape());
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

        auto resolved(const ml::axes& axes, std::size_t rank) -> std::optional<std::vector<std::uint32_t>> {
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

        auto product_dtype(ml::dtype dtype) -> std::optional<ml::dtype> {
            switch (dtype) {
            case ml::dtype::float16:
            case ml::dtype::bfloat16:
            case ml::dtype::float32:
            case ml::dtype::float64:
            case ml::dtype::int32:
            case ml::dtype::uint32:
                return dtype;
            case ml::dtype::int8:
            case ml::dtype::int16:
                return ml::dtype::int32;
            case ml::dtype::uint8:
            case ml::dtype::uint16:
                return ml::dtype::uint32;
            case ml::dtype::float8_e4m3:
            case ml::dtype::float8_e5m2:
                return ml::dtype::float32;
            default:
                return std::nullopt;
            }
        }

        struct refusal {
            ml::error_code code;
            std::string reason;
        };

        auto refusal_of_dtypes(const ml::array& value, const ml::array& weight,
                               const std::optional<ml::array>& bias, std::optional<ml::dtype> narrow)
            -> std::optional<refusal> {
            const auto given = value.dtype();
            if (!std::ranges::contains(convolved_dtypes, given)) {
                return refusal{.code = ml::error_code::no_kernel, .reason = missing_kernel(given)};
            }
            if (weight.dtype() != given) {
                return refusal{.code = ml::error_code::shape_mismatch, .reason = std::string{mixed_dtypes}};
            }

            const auto dtype = *product_dtype(given);
            if (bias && bias->dtype() != dtype) {
                return refusal{
                    .code = ml::error_code::shape_mismatch,
                    .reason = std::format("the bias is {} and the result {}", bias->dtype(), dtype),
                };
            }
            if (narrow &&
                (!std::ranges::contains(narrow_dtypes, *narrow) || ml::bits(*narrow) >= ml::bits(given))) {
                const auto name_of = [](ml::dtype each) -> std::string_view { return ml::to_string(each); };
                const auto names = narrow_dtypes | std::views::transform(name_of) |
                                   std::views::join_with(std::string_view{", "}) |
                                   std::ranges::to<std::string>();
                return refusal{
                    .code = ml::error_code::invalid_argument,
                    .reason =
                        std::format("{} is not one of [{}] with fewer bits than {}", *narrow, names, given),
                };
            }

            return std::nullopt;
        }

        auto refusal_of_shapes(nodes::role target, const ml::array& value, const ml::array& weight,
                               const std::optional<ml::array>& bias, const ml::convolution_options& options)
            -> std::optional<refusal> {
            const auto given = value.shape().extents();
            const auto kernel = weight.shape().extents();
            if (given.size() != 4 || kernel.size() != 4) {
                return refusal{
                    .code = ml::error_code::shape_mismatch,
                    .reason = "it takes a batch of pictures and its weights, 4 axes each",
                };
            }
            if (std::max(std::ranges::max(given), std::ranges::max(kernel)) > largest_picture) {
                return refusal{
                    .code = ml::error_code::too_large,
                    .reason = std::format("an axis has more than {} elements", largest_picture),
                };
            }
            if (options.groups == 0 || std::ranges::contains(options.stride, 0U) ||
                std::ranges::contains(options.dilation, 0U)) {
                return refusal{
                    .code = ml::error_code::invalid_argument,
                    .reason = std::format("strides {}, dilations {} and groups {} have to be 1 or more",
                                          options.stride, options.dilation, options.groups),
                };
            }

            const auto taken = target == nodes::role::result ? kernel[1] * options.groups : kernel[0];
            if (given[1] != taken || kernel[0] % options.groups != 0) {
                return refusal{
                    .code = ml::error_code::shape_mismatch,
                    .reason = std::format("{} channels in {} groups do not fit these weights", given[1],
                                          options.groups),
                };
            }

            const auto made = target == nodes::role::result ? kernel[0] : kernel[1] * options.groups;
            if (bias && bias->shape() != ml::shape{made}) {
                return refusal{
                    .code = ml::error_code::shape_mismatch,
                    .reason = std::format("the bias is {} and not {}", bias->shape(), ml::shape{made}),
                };
            }

            return std::nullopt;
        }

        auto extents_after(nodes::role target, std::span<const std::uint64_t> given,
                           std::span<const std::uint64_t> kernel, const ml::convolution_options& options)
            -> std::expected<std::vector<std::uint64_t>, refusal> {
            const auto is_forward = target == nodes::role::result;

            auto extents = std::vector{given[0], is_forward ? kernel[0] : kernel[1] * options.groups};
            for (auto axis = 0uz; axis < options.stride.size(); axis++) {
                const auto size = given[axis + 2];
                const auto reach = (options.dilation[axis] * (kernel[axis + 2] - 1)) + 1;
                const auto padding = 2 * std::uint64_t{options.padding[axis]};
                const auto stride = std::uint64_t{options.stride[axis]};
                const auto whole = is_forward ? size + padding : ((size - 1) * stride) + reach;
                const auto lost = is_forward ? reach - 1 : padding;
                if (whole <= lost) {
                    return std::unexpected(refusal{
                        .code = ml::error_code::shape_mismatch,
                        .reason =
                            std::format("nothing is left of the picture with strides {}, dilations {} and a "
                                        "padding of {}",
                                        options.stride, options.dilation, options.padding),
                    });
                }

                extents.push_back(is_forward ? ((whole - reach) / stride) + 1 : whole - padding);
            }

            return extents;
        }

        auto make_convolution(std::string_view name, nodes::role target, const ml::array& value,
                              const ml::array& weight, const std::optional<ml::array>& bias,
                              const ml::convolution_options& options, std::source_location location)
            -> ml::array {
            auto operands = std::vector{value, weight};
            if (bias) {
                operands.push_back(*bias);
            }
            if (const auto failed = detail::first_failed(operands)) {
                return *failed;
            }

            const auto refuse = [&](const refusal& found) -> ml::array {
                return refused(name, {value, weight}, found.code, found.reason, location);
            };
            if (const auto found = refusal_of_dtypes(value, weight, bias, options.multiply_in)) {
                return refuse(*found);
            }
            if (const auto found = refusal_of_shapes(target, value, weight, bias, options)) {
                return refuse(*found);
            }
            auto extents = extents_after(target, value.shape().extents(), weight.shape().extents(), options);
            if (!extents) {
                return refuse(extents.error());
            }

            return operation::make(nodes::convolve{.target = target, .options = options}, std::move(operands),
                                   *product_dtype(value.dtype()), ml::shape{std::move(*extents)}, location);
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

    auto sum(const ml::array& value, std::source_location location) -> ml::array {
        return fold("sum", nodes::reduction::sum, value, detail::every_axis(value), location);
    }

    auto sum(const ml::array& value, const ml::axes& axes, std::source_location location) -> ml::array {
        return fold("sum", nodes::reduction::sum, value, axes, location);
    }

    auto max(const ml::array& value, std::source_location location) -> ml::array {
        return fold("max", nodes::reduction::max, value, detail::every_axis(value), location);
    }

    auto max(const ml::array& value, const ml::axes& axes, std::source_location location) -> ml::array {
        return fold("max", nodes::reduction::max, value, axes, location);
    }

    auto mean(const ml::array& value, std::source_location location) -> ml::array {
        return ml::mean(value, detail::every_axis(value), location);
    }

    auto mean(const ml::array& value, const ml::axes& axes, std::source_location location) -> ml::array {
        if (const auto refused = detail::refused_unless_floating("mean", {value}, location)) {
            return *refused;
        }

        auto total = fold("mean", nodes::reduction::sum, detail::widened(value, location), axes, location);
        if (total.error()) {
            return total;
        }

        const auto count = *value.shape().elements() / *total.shape().elements();
        return ml::convert(ml::operand{total, location} / ml::operand{count, location}, value.dtype(),
                           location);
    }

    auto convolve(const ml::array& value, const ml::array& weight, const std::optional<ml::array>& bias,
                  const ml::convolution_options& options, std::source_location location) -> ml::array {
        return make_convolution("convolve", nodes::role::result, value, weight, bias, options, location);
    }

    auto convolve_transposed(const ml::array& value, const ml::array& weight,
                             const std::optional<ml::array>& bias, const ml::convolution_options& options,
                             std::source_location location) -> ml::array {
        return make_convolution("convolve_transposed", nodes::role::first, value, weight, bias, options,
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
        if (value.error()) {
            return value;
        }
        if (positions.error()) {
            return positions;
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
            return refuse(ml::error_code::shape_mismatch, mixed_dtypes);
        }

        const auto dtype = product_dtype(left.dtype());
        if (!dtype) {
            return refuse(ml::error_code::no_kernel, missing_kernel(left.dtype()));
        }

        const auto rows = left.shape().extents();
        const auto columns = right.shape().extents();
        if (rows.size() < 2 || columns.size() < 2) {
            return refuse(ml::error_code::shape_mismatch, "it takes two matrices or stacks of them");
        }

        const auto inner = rows.back();
        const auto width = columns.back();
        if (inner != columns[columns.size() - 2]) {
            return refuse(ml::error_code::shape_mismatch,
                          std::format("{} columns do not fit {} rows", inner, columns[columns.size() - 2]));
        }
        if (rows.size() == 2 && columns.size() == 2) {
            return operation::make(nodes::matmul{}, {left, right}, *dtype, {rows[0], width}, location);
        }

        const auto height = rows[rows.size() - 2];
        const auto stack =
            common_shape(ml::shape{std::ranges::to<std::vector>(rows.first(rows.size() - 2))},
                         ml::shape{std::ranges::to<std::vector>(columns.first(columns.size() - 2))});
        if (!stack) {
            return refuse(ml::error_code::shape_mismatch, "the stacks do not broadcast");
        }

        const auto stacked = [&](std::uint64_t down, std::uint64_t across) -> ml::shape {
            auto extents = std::ranges::to<std::vector>(stack->extents());
            extents.append_range(std::array{down, across});
            return ml::shape{std::move(extents)};
        };
        if (columns.size() == 2) {
            const auto joined = ml::reshape(left, {*left.shape().elements() / inner, inner}, location);
            return ml::reshape(ml::matmul(joined, right, location), stacked(height, width), location);
        }

        return operation::make(nodes::matmul{},
                               {
                                   ml::broadcast(left, stacked(height, inner), location),
                                   ml::broadcast(right, stacked(inner, width), location),
                               },
                               *dtype, stacked(height, width), location);
    }

    auto take(const ml::array& table, const ml::array& indices, std::source_location location) -> ml::array {
        if (table.error()) {
            return table;
        }
        if (indices.error()) {
            return indices;
        }

        const auto refuse = [&](ml::error_code code, std::string_view reason) -> ml::array {
            return refused("take", {table, indices}, code, reason, location);
        };
        if (indices.dtype() != ml::dtype::int32 && indices.dtype() != ml::dtype::uint32) {
            return refuse(ml::error_code::no_kernel, "an index is int32 or uint32");
        }

        const auto rows = table.shape().extents();
        if (rows.empty()) {
            return refuse(ml::error_code::shape_mismatch, "one number has no rows");
        }
        const auto [is_checked, outside] = detail::check_indices(indices, rows[0]);
        if (outside) {
            return refuse(ml::error_code::invalid_argument,
                          std::format("the index {} is outside the {} rows", *outside, rows[0]));
        }

        auto extents = std::ranges::to<std::vector>(indices.shape().extents());
        extents.append_range(rows.subspan(1));
        return operation::make(nodes::take{.target = nodes::role::result, .is_checked = is_checked},
                               {table, indices}, table.dtype(), ml::shape{std::move(extents)}, location);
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

    auto slice(const ml::array& value, std::int32_t axis, ml::range range, std::source_location location)
        -> ml::array {
        if (value.error()) {
            return value;
        }

        auto extents = std::ranges::to<std::vector>(value.shape().extents());
        const auto found = detail::axis_of(axis, extents.size());
        if (!found) {
            return refused("slice", {value}, ml::error_code::invalid_argument, detail::missing_axis(axis),
                           location);
        }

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

            return refused("full", {number}, ml::error_code::invalid_argument, missing_number(dtype),
                           location);
        }

        return operation::make(nodes::full{*bits}, {}, dtype, std::move(shape), location);
    }
} // namespace rei::ml
