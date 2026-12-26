#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <initializer_list>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/detail/refusals.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml {
    namespace {
        using detail::largest_picture;
        using detail::missing_kernel;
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
            detail::common_shape(ml::shape{std::ranges::to<std::vector>(rows.first(rows.size() - 2))},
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
} // namespace rei::ml
