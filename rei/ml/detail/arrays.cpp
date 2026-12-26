#include <cstdint>
#include <numeric>
#include <ranges>
#include <source_location>
#include <utility>
#include <variant>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/arrays.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::detail {
    located::located(ml::array array, std::source_location location) noexcept
        : ml::operand(std::move(array), location) {}

    located::operator const ml::array&() const noexcept {
        return std::get<ml::array>(value());
    }

    auto operator-(const detail::located& value) -> detail::located {
        return {ml::operator-(value), value.location()};
    }

    auto operator+(const detail::located& left, const ml::operand& right) -> detail::located {
        return {ml::operator+(left, right), left.location()};
    }

    auto operator-(const detail::located& left, const ml::operand& right) -> detail::located {
        return {ml::operator-(left, right), left.location()};
    }

    auto operator*(const detail::located& left, const ml::operand& right) -> detail::located {
        return {ml::operator*(left, right), left.location()};
    }

    auto operator/(const detail::located& left, const ml::operand& right) -> detail::located {
        return {ml::operator/(left, right), left.location()};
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
