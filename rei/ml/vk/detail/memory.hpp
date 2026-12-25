#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/vk/detail/small_vector.hpp"

namespace rei::ml::vk::detail {
    using extents = detail::small_vector<std::uint64_t, ml::detail::max_rank>;
    using recorded = std::expected<void, rei::error>;

    struct memory {
        std::shared_ptr<const void> owner{};
        std::uintptr_t handle{};
        std::uint64_t size{};
    };

    struct lent_memory {
        detail::memory memory;
        std::uint64_t begin{};
    };

    struct storage {
        std::uint64_t engine{};
        detail::memory memory{};
        bool wrapped{false};
        std::uint64_t offset{};
        detail::extents strides{};
        std::optional<ml::path> path{};
    };

    struct tensor {
        ml::dtype dtype;
        detail::extents extents;
        detail::storage storage;
    };

    struct layout {
        detail::extents extents{};
        std::vector<detail::extents> strides{};
    };

    [[nodiscard]] constexpr auto rounded_up(std::uint64_t value, std::uint64_t unit) noexcept
        -> std::uint64_t {
        return ((value + unit - 1) / unit) * unit;
    }

    [[nodiscard]] constexpr auto parts(std::uint64_t whole, std::uint64_t part) noexcept -> std::uint64_t {
        return (whole + part - 1) / part;
    }

    [[nodiscard]] auto bytes_of(ml::dtype dtype, std::span<const std::uint64_t> extents, std::uint64_t most)
        -> std::expected<std::uint64_t, rei::error>;
    [[nodiscard]] auto elements(std::span<const std::uint64_t> extents) noexcept -> std::uint64_t;
    [[nodiscard]] auto dense_strides(std::span<const std::uint64_t> extents) -> detail::extents;
    [[nodiscard]] auto merged(std::span<const detail::tensor> operands) -> detail::layout;
    [[nodiscard]] auto contiguous(const detail::tensor& tensor) -> bool;
} // namespace rei::ml::vk::detail
