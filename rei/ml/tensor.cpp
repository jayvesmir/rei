#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <new>
#include <span>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml {
    namespace detail {
        auto byte_size(ml::dtype dtype, const ml::shape& shape) -> std::expected<std::uint64_t, rei::error> {
            const auto elements = shape.elements();
            if (!elements) {
                return std::unexpected(rei::error{
                    ml::error_code::shape_mismatch,
                    std::format("the elements of {} do not fit 64 bits", shape),
                });
            }

            const auto width = ml::bits(dtype);
            if (*elements > std::numeric_limits<std::uint64_t>::max() / width) {
                return std::unexpected(rei::error{
                    ml::error_code::shape_mismatch,
                    std::format("the bits of {} {} do not fit 64 bits", dtype, shape),
                });
            }

            const auto total = *elements * width;
            if (total % 8 != 0) {
                return std::unexpected(rei::error{
                    ml::error_code::shape_mismatch,
                    std::format("{} {} takes {} bits, which is not a whole number of bytes", dtype, shape,
                                total),
                });
            }

            return total / 8;
        }
    } // namespace detail

    namespace {
        auto check_size(ml::dtype dtype, const ml::shape& shape, std::uint64_t size)
            -> std::expected<void, rei::error> {
            const auto expected = detail::byte_size(dtype, shape);
            if (!expected) {
                return std::unexpected(expected.error());
            }
            if (size != *expected) {
                return std::unexpected(rei::error{
                    ml::error_code::shape_mismatch,
                    std::format("{} bytes do not hold {} {}, which takes {}", size, dtype, shape, *expected),
                });
            }

            return {};
        }
    } // namespace

    tensor_view::tensor_view(ml::dtype dtype, ml::shape shape, std::span<const std::byte> bytes) noexcept
        : m_dtype(dtype), m_shape(std::move(shape)), m_bytes(bytes) {}

    auto tensor_view::make(ml::dtype dtype, ml::shape shape, std::span<const std::byte> bytes)
        -> std::expected<ml::tensor_view, rei::error> {
        if (const auto checked = check_size(dtype, shape, bytes.size()); !checked) {
            return std::unexpected(checked.error());
        }

        return ml::tensor_view{dtype, std::move(shape), bytes};
    }

    auto tensor_view::dtype() const noexcept -> ml::dtype {
        return m_dtype;
    }

    auto tensor_view::shape() const noexcept -> const ml::shape& {
        return m_shape;
    }

    auto tensor_view::bytes() const noexcept -> std::span<const std::byte> {
        return m_bytes;
    }

    auto tensor_view::elements() const noexcept -> std::uint64_t {
        return *m_shape.elements();
    }

    tensor::tensor(ml::dtype dtype, ml::shape shape, std::vector<std::byte> bytes) noexcept
        : m_dtype(dtype), m_shape(std::move(shape)), m_bytes(std::move(bytes)) {}

    auto tensor::make(ml::dtype dtype, ml::shape shape) -> std::expected<ml::tensor, rei::error> {
        const auto size = detail::byte_size(dtype, shape);
        if (!size) {
            return std::unexpected(size.error());
        }

        auto bytes = std::vector<std::byte>{};
#if defined(__cpp_exceptions)
        try {
#endif
            bytes.resize(*size);
#if defined(__cpp_exceptions)
        } catch (const std::bad_alloc&) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("{} {} takes {} bytes, more than the system gives", dtype, shape, *size),
            });
        }
#endif

        return ml::tensor{dtype, std::move(shape), std::move(bytes)};
    }

    auto tensor::make(ml::dtype dtype, ml::shape shape, std::vector<std::byte> bytes)
        -> std::expected<ml::tensor, rei::error> {
        if (const auto checked = check_size(dtype, shape, bytes.size()); !checked) {
            return std::unexpected(checked.error());
        }

        return ml::tensor{dtype, std::move(shape), std::move(bytes)};
    }

    tensor::tensor(const ml::tensor_view& source)
        : m_dtype(source.dtype()), m_shape(source.shape()),
          m_bytes(source.bytes().begin(), source.bytes().end()) {}

    auto tensor::dtype() const noexcept -> ml::dtype {
        return m_dtype;
    }

    auto tensor::shape() const noexcept -> const ml::shape& {
        return m_shape;
    }

    auto tensor::bytes() const noexcept -> std::span<const std::byte> {
        return m_bytes;
    }

    auto tensor::bytes() noexcept -> std::span<std::byte> {
        return m_bytes;
    }

    auto tensor::elements() const noexcept -> std::uint64_t {
        return *m_shape.elements();
    }

    auto tensor::view() const -> ml::tensor_view {
        return *ml::tensor_view::make(m_dtype, m_shape, m_bytes);
    }
} // namespace rei::ml
