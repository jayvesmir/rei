#pragma once

#include <concepts>
#include <cstdint>
#include <memory>
#include <optional>
#include <source_location>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml {
    namespace detail {
        class operation;
    } // namespace detail

    class array {
      private:
        friend class detail::operation;

        std::shared_ptr<detail::operation> m_source;
        std::uint32_t m_output;

        array(std::shared_ptr<detail::operation> source, std::uint32_t output) noexcept;

      public:
        array(ml::tensor value, std::source_location location = std::source_location::current());

        [[nodiscard]] auto dtype() const noexcept -> ml::dtype;
        [[nodiscard]] auto shape() const noexcept -> const ml::shape&;
        [[nodiscard]] auto error() const noexcept -> const std::optional<rei::error>&;
        [[nodiscard]] auto evaluated() const noexcept -> bool;
    };

    template <typename ValueType>
    concept number =
        (std::integral<ValueType> || std::floating_point<ValueType>) && !std::same_as<ValueType, bool>;

    namespace detail {
        using plain_number = std::variant<std::int64_t, std::uint64_t, double>;

        template <ml::number NumberType> constexpr auto plain(NumberType value) noexcept -> plain_number {
            if constexpr (std::floating_point<NumberType>) {
                return static_cast<double>(value);
            } else if constexpr (std::signed_integral<NumberType>) {
                return static_cast<std::int64_t>(value);
            } else {
                return static_cast<std::uint64_t>(value);
            }
        }
    } // namespace detail

    class operand {
      private:
        std::variant<ml::array, detail::plain_number> m_value;
        std::source_location m_location;

      public:
        operand(ml::array value, std::source_location location = std::source_location::current()) noexcept
            : m_value(std::move(value)), m_location(location) {}

        template <ml::number NumberType>
        operand(NumberType value, std::source_location location = std::source_location::current()) noexcept
            : m_value(detail::plain(value)), m_location(location) {}

        [[nodiscard]] auto value() const noexcept -> const std::variant<ml::array, detail::plain_number>& {
            return m_value;
        }
        [[nodiscard]] auto location() const noexcept -> std::source_location { return m_location; }
    };

    using axes = std::vector<std::int32_t>;

    enum class precision : std::uint8_t { full, native };

    [[nodiscard]] auto operator-(const ml::operand& value) -> ml::array;
    [[nodiscard]] auto operator+(const ml::operand& left, const ml::operand& right) -> ml::array;
    [[nodiscard]] auto operator-(const ml::operand& left, const ml::operand& right) -> ml::array;
    [[nodiscard]] auto operator*(const ml::operand& left, const ml::operand& right) -> ml::array;
    [[nodiscard]] auto operator/(const ml::operand& left, const ml::operand& right) -> ml::array;
    [[nodiscard]] auto maximum(const ml::operand& left, const ml::operand& right) -> ml::array;
    [[nodiscard]] auto minimum(const ml::operand& left, const ml::operand& right) -> ml::array;

    [[nodiscard]] auto operator<(const ml::operand& left, const ml::operand& right) -> ml::array;
    [[nodiscard]] auto operator<=(const ml::operand& left, const ml::operand& right) -> ml::array;
    [[nodiscard]] auto operator>(const ml::operand& left, const ml::operand& right) -> ml::array;
    [[nodiscard]] auto operator>=(const ml::operand& left, const ml::operand& right) -> ml::array;
    [[nodiscard]] auto equal(const ml::operand& left, const ml::operand& right) -> ml::array;
    [[nodiscard]] auto not_equal(const ml::operand& left, const ml::operand& right) -> ml::array;
    [[nodiscard]] auto select(const ml::array& condition, const ml::operand& if_true,
                              const ml::operand& if_false) -> ml::array;

    [[nodiscard]] auto exp(const ml::array& value, ml::precision precision = ml::precision::full,
                           std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto log(const ml::array& value, ml::precision precision = ml::precision::full,
                           std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto sqrt(const ml::array& value,
                            std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto reciprocal(const ml::array& value,
                                  std::source_location location = std::source_location::current())
        -> ml::array;
    [[nodiscard]] auto tanh(const ml::array& value, ml::precision precision = ml::precision::full,
                            std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto sigmoid(const ml::array& value, ml::precision precision = ml::precision::full,
                               std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto relu(const ml::array& value,
                            std::source_location location = std::source_location::current()) -> ml::array;

    [[nodiscard]] auto sum(const ml::array& value,
                           std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto sum(const ml::array& value, const ml::axes& axes,
                           std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto max(const ml::array& value,
                           std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto max(const ml::array& value, const ml::axes& axes,
                           std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto matmul(const ml::array& left, const ml::array& right,
                              std::source_location location = std::source_location::current()) -> ml::array;

    [[nodiscard]] auto broadcast(const ml::array& value, const ml::shape& shape,
                                 std::source_location location = std::source_location::current())
        -> ml::array;
    [[nodiscard]] auto reshape(const ml::array& value, const ml::shape& shape,
                               std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto transpose(const ml::array& value, const ml::axes& order,
                                 std::source_location location = std::source_location::current())
        -> ml::array;
    [[nodiscard]] auto convert(const ml::array& value, ml::dtype target,
                               std::source_location location = std::source_location::current()) -> ml::array;

    [[nodiscard]] auto detach(const ml::array& value,
                              std::source_location location = std::source_location::current()) -> ml::array;

    namespace detail {
        [[nodiscard]] auto full(ml::shape shape, detail::plain_number value, ml::dtype dtype,
                                std::source_location location) -> ml::array;
    } // namespace detail

    template <ml::number NumberType>
    [[nodiscard]] auto full(ml::shape shape, NumberType value, ml::dtype dtype = ml::dtype::float32,
                            std::source_location location = std::source_location::current()) -> ml::array {
        return detail::full(std::move(shape), detail::plain(value), dtype, location);
    }
} // namespace rei::ml
