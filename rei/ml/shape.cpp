#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "rei/ml/shape.hpp"

namespace rei::ml {
    shape::shape(std::initializer_list<std::uint64_t> extents) : m_extents(extents) {}

    shape::shape(std::vector<std::uint64_t> extents) noexcept : m_extents(std::move(extents)) {}

    auto shape::extents() const noexcept -> std::span<const std::uint64_t> {
        return m_extents;
    }

    auto shape::elements() const noexcept -> std::optional<std::uint64_t> {
        auto product = std::uint64_t{1};
        for (const auto extent : m_extents) {
            if (extent == 0) {
                continue;
            }
            if (product > std::numeric_limits<std::uint64_t>::max() / extent) {
                return std::nullopt;
            }

            product *= extent;
        }

        if (std::ranges::contains(m_extents, std::uint64_t{})) {
            return std::uint64_t{};
        }

        return product;
    }

    auto shape::strides() const -> std::optional<std::vector<std::uint64_t>> {
        if (!elements()) {
            return std::nullopt;
        }

        auto result = std::vector<std::uint64_t>(m_extents.size());
        auto stride = std::uint64_t{1};
        for (auto axis = m_extents.size(); axis > 0; axis--) {
            result[axis - 1] = stride;
            stride *= m_extents[axis - 1];
        }

        return result;
    }

    auto shape::offset(std::span<const std::uint64_t> index) const noexcept -> std::optional<std::uint64_t> {
        if (index.size() != m_extents.size() || !elements()) {
            return std::nullopt;
        }

        auto position = std::uint64_t{};
        for (auto axis = 0uz; axis < m_extents.size(); axis++) {
            if (index[axis] >= m_extents[axis]) {
                return std::nullopt;
            }

            position = (position * m_extents[axis]) + index[axis];
        }

        return position;
    }
} // namespace rei::ml
