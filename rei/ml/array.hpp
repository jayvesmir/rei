#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <memory>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/detail/formatters.hpp"
#include "rei/core/error.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml {
    template <typename ValueType>
    concept number =
        (std::integral<ValueType> || std::floating_point<ValueType>) && !std::same_as<ValueType, bool>;

    namespace detail {
        class operation;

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

        struct listed_number {
            detail::plain_number value;

            template <ml::number NumberType>
            constexpr listed_number(NumberType number) noexcept : value(detail::plain(number)) {}
        };
    } // namespace detail

    class array {
      private:
        friend class detail::operation;

        std::shared_ptr<detail::operation> m_source;
        std::uint32_t m_output;

        array(std::shared_ptr<detail::operation> source, std::uint32_t output) noexcept;

        static auto _make(ml::shape shape, ml::dtype dtype, std::span<const std::byte> numbers,
                          std::source_location location) -> ml::array;

      public:
        array(ml::tensor value, std::source_location location = std::source_location::current());

        [[nodiscard]] static auto make(ml::shape shape, std::initializer_list<detail::listed_number> numbers,
                                       ml::dtype dtype = ml::dtype::float32,
                                       std::source_location location = std::source_location::current())
            -> ml::array;
        template <std::ranges::contiguous_range RangeType>
            requires std::ranges::sized_range<RangeType> && ml::element<std::ranges::range_value_t<RangeType>>
        [[nodiscard]] static auto make(ml::shape shape, const RangeType& numbers,
                                       std::source_location location = std::source_location::current())
            -> ml::array {
            return _make(std::move(shape), detail::dtype_of<std::ranges::range_value_t<RangeType>>,
                         std::as_bytes(std::span{numbers}), location);
        }

        [[nodiscard]] auto dtype() const noexcept -> ml::dtype;
        [[nodiscard]] auto shape() const noexcept -> const ml::shape&;
        [[nodiscard]] auto error() const noexcept -> const std::optional<rei::error>&;
        [[nodiscard]] auto evaluated() const noexcept -> bool;
    };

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
    enum class reduced_axes : std::uint8_t { drop, keep };

    struct range {
        std::uint64_t begin{};
        std::uint64_t end{};
    };

    struct margins {
        std::uint64_t before{};
        std::uint64_t after{};
    };

    struct convolution_options {
        std::array<std::uint32_t, 2> stride{1, 1};
        std::array<std::uint32_t, 2> padding{};
        std::array<std::uint32_t, 2> dilation{1, 1};
        std::uint32_t groups{1};
        std::optional<ml::dtype> multiply_in{};
    };

    [[nodiscard]] auto operator-(const ml::operand& value) -> ml::array;
    [[nodiscard]] auto operator+(const ml::operand& left, const ml::operand& right) -> ml::array;
    [[nodiscard]] auto operator-(const ml::operand& left, const ml::operand& right) -> ml::array;
    [[nodiscard]] auto operator*(const ml::operand& left, const ml::operand& right) -> ml::array;
    [[nodiscard]] auto operator/(const ml::operand& left, const ml::operand& right) -> ml::array;
    auto operator+=(ml::array& left, const ml::operand& right) -> ml::array&;
    auto operator-=(ml::array& left, const ml::operand& right) -> ml::array&;
    auto operator*=(ml::array& left, const ml::operand& right) -> ml::array&;
    auto operator/=(ml::array& left, const ml::operand& right) -> ml::array&;
    [[nodiscard]] auto maximum(const ml::operand& left, const ml::operand& right) -> ml::array;
    [[nodiscard]] auto minimum(const ml::operand& left, const ml::operand& right) -> ml::array;
    [[nodiscard]] auto power(const ml::operand& base, const ml::operand& exponent) -> ml::array;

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
    [[nodiscard]] auto sin(const ml::array& value, ml::precision precision = ml::precision::full,
                           std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto cos(const ml::array& value, ml::precision precision = ml::precision::full,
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
    [[nodiscard]] auto leaky_relu(const ml::array& value, double slope,
                                  std::source_location location = std::source_location::current())
        -> ml::array;
    [[nodiscard]] auto absolute(const ml::array& value,
                                std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto floor(const ml::array& value,
                             std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto ceil(const ml::array& value,
                            std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto trunc(const ml::array& value,
                             std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto round(const ml::array& value,
                             std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto erf(const ml::array& value,
                           std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto gelu(const ml::array& value,
                            std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto gelu_tanh(const ml::array& value,
                                 std::source_location location = std::source_location::current())
        -> ml::array;
    [[nodiscard]] auto silu(const ml::array& value,
                            std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto softmax(const ml::array& value, std::int32_t axis,
                               std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto log_softmax(const ml::array& value, std::int32_t axis,
                                   std::source_location location = std::source_location::current())
        -> ml::array;

    [[nodiscard]] auto sum(const ml::array& value, ml::reduced_axes reduced = ml::reduced_axes::drop,
                           std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto sum(const ml::array& value, const ml::axes& axes,
                           ml::reduced_axes reduced = ml::reduced_axes::drop,
                           std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto max(const ml::array& value, ml::reduced_axes reduced = ml::reduced_axes::drop,
                           std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto max(const ml::array& value, const ml::axes& axes,
                           ml::reduced_axes reduced = ml::reduced_axes::drop,
                           std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto min(const ml::array& value, ml::reduced_axes reduced = ml::reduced_axes::drop,
                           std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto min(const ml::array& value, const ml::axes& axes,
                           ml::reduced_axes reduced = ml::reduced_axes::drop,
                           std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto cumsum(const ml::array& value, std::int32_t axis,
                              std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto argmax(const ml::array& value, std::int32_t axis,
                              ml::reduced_axes reduced = ml::reduced_axes::drop,
                              std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto argmin(const ml::array& value, std::int32_t axis,
                              ml::reduced_axes reduced = ml::reduced_axes::drop,
                              std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto mean(const ml::array& value, ml::reduced_axes reduced = ml::reduced_axes::drop,
                            std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto mean(const ml::array& value, const ml::axes& axes,
                            ml::reduced_axes reduced = ml::reduced_axes::drop,
                            std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto matmul(const ml::array& left, const ml::array& right,
                              std::source_location location = std::source_location::current()) -> ml::array;

    [[nodiscard]] auto convolve(const ml::array& value, const ml::array& weight,
                                const std::optional<ml::array>& bias,
                                const ml::convolution_options& options = {},
                                std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto convolve_transposed(const ml::array& value, const ml::array& weight,
                                           const std::optional<ml::array>& bias,
                                           const ml::convolution_options& options = {},
                                           std::source_location location = std::source_location::current())
        -> ml::array;
    [[nodiscard]] auto resize(const ml::array& value, std::array<std::uint64_t, 2> size,
                              std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto sample(const ml::array& value, const ml::array& positions,
                              std::source_location location = std::source_location::current()) -> ml::array;

    [[nodiscard]] auto broadcast(const ml::array& value, const ml::shape& shape,
                                 std::source_location location = std::source_location::current())
        -> ml::array;
    [[nodiscard]] auto reshape(const ml::array& value, const ml::shape& shape,
                               std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto transpose(const ml::array& value, const ml::axes& order,
                                 std::source_location location = std::source_location::current())
        -> ml::array;
    [[nodiscard]] auto slice(const ml::array& value, std::int32_t axis, ml::range range,
                             std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto concatenate(std::initializer_list<ml::array> values, std::int32_t axis,
                                   std::source_location location = std::source_location::current())
        -> ml::array;
    [[nodiscard]] auto concatenate(std::span<const ml::array> values, std::int32_t axis,
                                   std::source_location location = std::source_location::current())
        -> ml::array;
    [[nodiscard]] auto pad(const ml::array& value, std::int32_t axis, ml::margins margins, double number = 0,
                           std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto pixel_shuffle(const ml::array& value, std::uint64_t factor,
                                     std::source_location location = std::source_location::current())
        -> ml::array;
    [[nodiscard]] auto take(const ml::array& table, const ml::array& indices,
                            std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto take(const ml::array& table, const ml::array& indices, std::int32_t axis,
                            std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto sort(const ml::array& value, std::int32_t axis,
                            std::source_location location = std::source_location::current()) -> ml::array;
    [[nodiscard]] auto argsort(const ml::array& value, std::int32_t axis,
                               std::source_location location = std::source_location::current()) -> ml::array;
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

template <> struct std::formatter<rei::ml::precision> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei::ml::reduced_axes> : rei::core::detail::enum_formatter {};
