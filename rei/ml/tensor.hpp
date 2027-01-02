#pragma once

#include <bit>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <span>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml {
    static_assert(std::endian::native == std::endian::little);

    template <typename ValueType>
    concept element = std::same_as<ValueType, std::uint8_t> || std::same_as<ValueType, std::int8_t> ||
                      std::same_as<ValueType, std::uint16_t> || std::same_as<ValueType, std::int16_t> ||
                      std::same_as<ValueType, std::uint32_t> || std::same_as<ValueType, std::int32_t> ||
                      std::same_as<ValueType, std::uint64_t> || std::same_as<ValueType, std::int64_t> ||
                      std::same_as<ValueType, float> || std::same_as<ValueType, double> ||
                      std::same_as<ValueType, std::complex<float>>;

    template <ml::element ValueType> [[nodiscard]] constexpr auto holds(ml::dtype dtype) noexcept -> bool {
        switch (dtype) {
        case dtype::boolean:
        case dtype::uint8:
        case dtype::float8_e5m2:
        case dtype::float8_e4m3:
        case dtype::float8_e8m0:
        case dtype::float8_e4m3fnuz:
        case dtype::float8_e5m2fnuz:
            return std::same_as<ValueType, std::uint8_t>;
        case dtype::int8:
            return std::same_as<ValueType, std::int8_t> || std::same_as<ValueType, std::uint8_t>;
        case dtype::uint16:
        case dtype::float16:
        case dtype::bfloat16:
            return std::same_as<ValueType, std::uint16_t>;
        case dtype::int16:
            return std::same_as<ValueType, std::int16_t> || std::same_as<ValueType, std::uint16_t>;
        case dtype::uint32:
            return std::same_as<ValueType, std::uint32_t>;
        case dtype::int32:
            return std::same_as<ValueType, std::int32_t> || std::same_as<ValueType, std::uint32_t>;
        case dtype::float32:
            return std::same_as<ValueType, float> || std::same_as<ValueType, std::uint32_t>;
        case dtype::uint64:
            return std::same_as<ValueType, std::uint64_t>;
        case dtype::int64:
            return std::same_as<ValueType, std::int64_t> || std::same_as<ValueType, std::uint64_t>;
        case dtype::float64:
            return std::same_as<ValueType, double> || std::same_as<ValueType, std::uint64_t>;
        case dtype::complex64:
            return std::same_as<ValueType, std::complex<float>> || std::same_as<ValueType, std::uint64_t>;
        case dtype::float4:
        case dtype::float6_e2m3:
        case dtype::float6_e3m2:
            return false;
        }

        return false;
    }

    namespace detail {
        template <ml::element ValueType> inline constexpr auto dtype_of = ml::dtype::float32;
        template <> inline constexpr auto dtype_of<double> = ml::dtype::float64;
        template <> inline constexpr auto dtype_of<std::int8_t> = ml::dtype::int8;
        template <> inline constexpr auto dtype_of<std::uint8_t> = ml::dtype::uint8;
        template <> inline constexpr auto dtype_of<std::int16_t> = ml::dtype::int16;
        template <> inline constexpr auto dtype_of<std::uint16_t> = ml::dtype::uint16;
        template <> inline constexpr auto dtype_of<std::int32_t> = ml::dtype::int32;
        template <> inline constexpr auto dtype_of<std::uint32_t> = ml::dtype::uint32;
        template <> inline constexpr auto dtype_of<std::int64_t> = ml::dtype::int64;
        template <> inline constexpr auto dtype_of<std::uint64_t> = ml::dtype::uint64;
        template <> inline constexpr auto dtype_of<std::complex<float>> = ml::dtype::complex64;

        [[nodiscard]] auto byte_size(ml::dtype dtype, const ml::shape& shape)
            -> std::expected<std::uint64_t, rei::error>;
    } // namespace detail

    class tensor_view {
      private:
        ml::dtype m_dtype;
        ml::shape m_shape;
        std::span<const std::byte> m_bytes;

        tensor_view(ml::dtype dtype, ml::shape shape, std::span<const std::byte> bytes) noexcept;

      public:
        [[nodiscard]] static auto make(ml::dtype dtype, ml::shape shape, std::span<const std::byte> bytes)
            -> std::expected<ml::tensor_view, rei::error>;

        [[nodiscard]] auto dtype() const noexcept -> ml::dtype;
        [[nodiscard]] auto shape() const noexcept -> const ml::shape&;
        [[nodiscard]] auto bytes() const noexcept -> std::span<const std::byte>;
        [[nodiscard]] auto elements() const noexcept -> std::uint64_t;

        template <ml::element ValueType>
        [[nodiscard]] auto values() const noexcept -> std::optional<std::span<const ValueType>> {
            const auto address = std::bit_cast<std::uintptr_t>(m_bytes.data());

            if (!ml::holds<ValueType>(m_dtype) || address % alignof(ValueType) != 0) {
                return std::nullopt;
            }

            return std::span{
                reinterpret_cast<const ValueType*>(m_bytes.data()),
                m_bytes.size() / sizeof(ValueType),
            };
        }
    };

    class tensor {
      private:
        ml::dtype m_dtype;
        ml::shape m_shape;
        std::vector<std::byte> m_bytes;

        tensor(ml::dtype dtype, ml::shape shape, std::vector<std::byte> bytes) noexcept;

      public:
        [[nodiscard]] static auto make(ml::dtype dtype, ml::shape shape)
            -> std::expected<ml::tensor, rei::error>;
        [[nodiscard]] static auto make(ml::dtype dtype, ml::shape shape, std::vector<std::byte> bytes)
            -> std::expected<ml::tensor, rei::error>;
        explicit tensor(const ml::tensor_view& source);

        [[nodiscard]] auto dtype() const noexcept -> ml::dtype;
        [[nodiscard]] auto shape() const noexcept -> const ml::shape&;
        [[nodiscard]] auto bytes() const noexcept -> std::span<const std::byte>;
        [[nodiscard]] auto bytes() noexcept -> std::span<std::byte>;
        [[nodiscard]] auto elements() const noexcept -> std::uint64_t;
        [[nodiscard]] auto view() const -> ml::tensor_view;

        template <ml::element ValueType>
        [[nodiscard]] auto values() const noexcept -> std::optional<std::span<const ValueType>> {
            if (!ml::holds<ValueType>(m_dtype)) {
                return std::nullopt;
            }

            return std::span{
                reinterpret_cast<const ValueType*>(m_bytes.data()),
                m_bytes.size() / sizeof(ValueType),
            };
        }

        template <ml::element ValueType>
        [[nodiscard]] auto values() noexcept -> std::optional<std::span<ValueType>> {
            if (!ml::holds<ValueType>(m_dtype)) {
                return std::nullopt;
            }

            return std::span{
                reinterpret_cast<ValueType*>(m_bytes.data()),
                m_bytes.size() / sizeof(ValueType),
            };
        }
    };
} // namespace rei::ml

template <> struct std::formatter<rei::ml::tensor_view> {
    static constexpr auto parse(std::format_parse_context& context) -> std::format_parse_context::iterator {
        return context.begin();
    }

    template <typename Context>
    static auto format(const rei::ml::tensor_view& tensor, Context& context) -> typename Context::iterator {
        return std::format_to(context.out(), "{} {}", tensor.dtype(), tensor.shape());
    }
};

template <> struct std::formatter<rei::ml::tensor> {
    static constexpr auto parse(std::format_parse_context& context) -> std::format_parse_context::iterator {
        return context.begin();
    }

    template <typename Context>
    static auto format(const rei::ml::tensor& tensor, Context& context) -> typename Context::iterator {
        return std::format_to(context.out(), "{} {}", tensor.dtype(), tensor.shape());
    }
};
