#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/small_vector.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend {
    using extents = backend::small_vector<std::uint64_t, ml::detail::max_rank>;
    using recorded = std::expected<void, rei::error>;

    struct limits {
        std::uint64_t bound;
        std::uint64_t allocated;
        std::size_t under_way{1};
        std::size_t dispatches_of_a_part{std::numeric_limits<std::size_t>::max()};
        std::optional<std::uint64_t> working_set{};
        bool computes_at_once{false};
    };

    struct memory {
        std::shared_ptr<const void> owner{};
        std::uintptr_t handle{};
        std::uint64_t size{};
        std::span<std::byte> bytes{};
    };

    struct lent_memory {
        backend::memory memory;
        std::uint64_t begin{};
    };

    struct storage {
        std::uint64_t engine{};
        backend::memory memory{};
        bool wrapped{false};
        std::uint64_t offset{};
        backend::extents strides{};
        std::optional<ml::path> path{};
        std::optional<std::uint64_t> submission{};
    };

    struct tensor {
        ml::dtype dtype;
        backend::extents extents;
        backend::storage storage;
    };

    struct layout {
        backend::extents extents{};
        std::vector<backend::extents> strides{};

        [[nodiscard]] auto rank() const noexcept -> std::uint32_t {
            return static_cast<std::uint32_t>(extents.size());
        }
    };

    constexpr auto bytes_of_a_page = std::uint64_t{16384};

    [[nodiscard]] constexpr auto rounded_up(std::uint64_t value, std::uint64_t unit) noexcept
        -> std::uint64_t {
        return ((value + unit - 1) / unit) * unit;
    }

    [[nodiscard]] constexpr auto rounded_down(std::uint64_t value, std::uint64_t unit) noexcept
        -> std::uint64_t {
        return value / unit * unit;
    }

    [[nodiscard]] constexpr auto parts(std::uint64_t whole, std::uint64_t part) noexcept -> std::uint64_t {
        return (whole + part - 1) / part;
    }

    [[nodiscard]] auto bytes_of(ml::dtype dtype, std::span<const std::uint64_t> extents, std::uint64_t most)
        -> std::expected<std::uint64_t, rei::error>;
    [[nodiscard]] auto rounded_to(ml::dtype dtype, double number) -> std::expected<double, rei::error>;
    [[nodiscard]] auto elements(std::span<const std::uint64_t> extents) noexcept -> std::uint64_t;
    [[nodiscard]] auto dense_strides(std::span<const std::uint64_t> extents) -> backend::extents;
    [[nodiscard]] auto strides_in_rows(ml::dtype dtype, std::span<const std::uint64_t> extents)
        -> backend::extents;
    [[nodiscard]] auto bytes_in_rows(ml::dtype dtype, std::span<const std::uint64_t> extents)
        -> std::uint64_t;
    [[nodiscard]] auto strides_over_source(const ml::detail::nodes::reduce& node, std::size_t source_rank,
                                           std::span<const std::uint64_t> result_strides) -> backend::extents;
    [[nodiscard]] auto merged(std::span<const backend::tensor> operands) -> backend::layout;
    [[nodiscard]] auto contiguous(const backend::tensor& tensor) -> bool;
    [[nodiscard]] auto turned(backend::tensor stack) -> backend::tensor;
    [[nodiscard]] auto tensor_of(const ml::array& array) -> backend::tensor;
} // namespace rei::ml::backend
