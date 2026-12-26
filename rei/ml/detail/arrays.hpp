#pragma once

#include <cstdint>
#include <source_location>

#include "rei/ml/array.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::detail {
    class located : public ml::operand {
      private:
      public:
        located(ml::array array, std::source_location location) noexcept;

        [[nodiscard]] operator const ml::array&() const noexcept;
    };

    [[nodiscard]] auto operator-(const detail::located& value) -> detail::located;
    [[nodiscard]] auto operator+(const detail::located& left, const ml::operand& right) -> detail::located;
    [[nodiscard]] auto operator-(const detail::located& left, const ml::operand& right) -> detail::located;
    [[nodiscard]] auto operator*(const detail::located& left, const ml::operand& right) -> detail::located;
    [[nodiscard]] auto operator/(const detail::located& left, const ml::operand& right) -> detail::located;

    [[nodiscard]] auto every_axis(const ml::array& value) -> ml::axes;
    [[nodiscard]] auto turned(const ml::array& value, std::source_location location) -> ml::array;
    [[nodiscard]] auto counted(ml::dtype dtype, std::uint64_t count, std::source_location location)
        -> ml::array;
    [[nodiscard]] auto widened(ml::dtype dtype) noexcept -> ml::dtype;
    [[nodiscard]] auto widened(const ml::array& value, std::source_location location) -> ml::array;
} // namespace rei::ml::detail
