#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <limits>
#include <optional>
#include <source_location>
#include <string>
#include <string_view>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml::detail {
    inline constexpr auto floating_dtypes = std::array{
        ml::dtype::float16,
        ml::dtype::bfloat16,
        ml::dtype::float32,
        ml::dtype::float64,
    };

    inline constexpr auto computed_dtypes = std::array{
        ml::dtype::float16, ml::dtype::bfloat16, ml::dtype::float32, ml::dtype::float64,
        ml::dtype::int8,    ml::dtype::uint8,    ml::dtype::int16,   ml::dtype::uint16,
        ml::dtype::int32,   ml::dtype::uint32,   ml::dtype::int64,   ml::dtype::uint64,
    };

    inline constexpr auto index_dtypes = std::array{ml::dtype::int32, ml::dtype::uint32};

    inline constexpr auto largest_picture = std::uint64_t{std::numeric_limits<std::int32_t>::max()};
    inline constexpr auto mixed_dtypes = std::string_view{"the element types differ, convert one of them"};

    [[nodiscard]] auto refused(std::string_view name, std::initializer_list<ml::operand> operands,
                               ml::error_code code, std::string_view reason, std::source_location location)
        -> ml::array;
    [[nodiscard]] auto missing_kernel(ml::dtype dtype) -> std::string;
    [[nodiscard]] auto missing_number(ml::dtype dtype) -> std::string;
    [[nodiscard]] auto refused_unless_floating(std::string_view name, std::initializer_list<ml::array> values,
                                               std::source_location location) -> std::optional<ml::array>;

    struct index_check {
        bool is_done{false};
        std::optional<std::int64_t> outside{};
    };

    [[nodiscard]] auto check_indices(const ml::array& indices, std::uint64_t count,
                                     std::optional<std::int64_t> ignored = {}) -> detail::index_check;
    [[nodiscard]] auto axis_of(std::int32_t axis, std::size_t rank) noexcept -> std::optional<std::size_t>;
    [[nodiscard]] auto axis_in(std::string_view name, const ml::array& value, std::int32_t axis,
                               std::source_location location) -> std::expected<std::size_t, ml::array>;
    [[nodiscard]] auto ordered_axis_in(std::string_view name, const ml::array& value, std::int32_t axis,
                                       std::source_location location)
        -> std::expected<std::size_t, ml::array>;
    [[nodiscard]] auto axes_of(const ml::axes& axes, std::size_t rank)
        -> std::optional<std::vector<std::uint32_t>>;
    [[nodiscard]] auto common_shape(const ml::shape& left, const ml::shape& right)
        -> std::optional<ml::shape>;
} // namespace rei::ml::detail
