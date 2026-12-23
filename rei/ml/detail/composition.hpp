#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <source_location>
#include <string>
#include <string_view>

#include "rei/ml/array.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"

namespace rei::ml::detail {
    [[nodiscard]] auto refused(std::string_view name, std::initializer_list<ml::operand> operands,
                               ml::error_code code, std::string_view reason, std::source_location location)
        -> ml::array;
    [[nodiscard]] auto missing_kernel(ml::dtype dtype) -> std::string;
    [[nodiscard]] auto refused_unless_floating(std::string_view name, std::initializer_list<ml::array> values,
                                               std::source_location location) -> std::optional<ml::array>;
    [[nodiscard]] auto index_outside(const ml::array& indices, std::uint64_t count)
        -> std::optional<std::int64_t>;
    [[nodiscard]] auto axis_of(std::int32_t axis, std::size_t rank) noexcept -> std::optional<std::size_t>;
    [[nodiscard]] auto widened(const ml::array& value, std::source_location location) -> ml::array;
} // namespace rei::ml::detail
