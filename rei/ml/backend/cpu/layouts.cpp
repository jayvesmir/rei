#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <optional>
#include <span>

#include "rei/ml/backend/cpu/layouts.hpp"

namespace rei::ml::backend::cpu {
    auto merged(std::span<const std::uint64_t> extents,
                std::span<const std::span<const std::uint64_t>> strides) -> cpu::layout {
        auto result = cpu::layout{.strides = cpu::per_operand<cpu::per_axis>(strides.size())};
        for (auto axis = 0uz; axis < extents.size(); axis++) {
            if (extents[axis] == 1) {
                continue;
            }

            auto adjacent = result.rank > 0;
            for (auto i = 0uz; adjacent && i < strides.size(); i++) {
                adjacent = result.strides[i][result.rank - 1] == strides[i][axis] * extents[axis];
            }
            if (!adjacent) {
                result.extents[result.rank] = 1;
                result.rank++;
            }

            result.extents[result.rank - 1] *= extents[axis];
            for (auto i = 0uz; i < strides.size(); i++) {
                result.strides[i][result.rank - 1] = strides[i][axis];
            }
        }
        if (result.rank == 0) {
            result.extents[0] = 1;
            result.rank = 1;
        }

        return result;
    }

    auto elements(std::span<const std::uint64_t> extents) noexcept -> std::uint64_t {
        return std::accumulate(extents.begin(), extents.end(), std::uint64_t{1}, std::multiplies{});
    }

    auto index_of(const cpu::layout& layout, std::uint64_t element) noexcept -> cpu::per_axis {
        auto index = cpu::per_axis{};
        for (auto axis = layout.rank; axis > 0; axis--) {
            index[axis - 1] = element % layout.extents[axis - 1];
            element /= layout.extents[axis - 1];
        }

        return index;
    }

    auto place_of(const cpu::layout& layout, std::size_t operand, const cpu::per_axis& index) noexcept
        -> std::uint64_t {
        const auto along = std::span{index}.first(layout.rank);
        return std::inner_product(along.begin(), along.end(), layout.strides[operand].begin(),
                                  std::uint64_t{});
    }

    auto place_of_run(const cpu::layout& layout, std::size_t operand, const cpu::per_axis& first,
                      std::uint64_t count) noexcept -> std::optional<std::uint64_t> {
        const auto last = layout.rank - 1;
        const auto lies_in_a_row = first[last] + count <= layout.extents[last];
        return lies_in_a_row && layout.strides[operand][last] == 1
                   ? std::optional{cpu::place_of(layout, operand, first)}
                   : std::nullopt;
    }

    auto is_dense(const cpu::layout& layout, std::size_t operand) noexcept -> bool {
        auto dense = std::uint64_t{1};
        for (auto axis = layout.rank; axis > 0; axis--) {
            if (layout.extents[axis - 1] > 1 && layout.strides[operand][axis - 1] != dense) {
                return false;
            }
            dense *= layout.extents[axis - 1];
        }

        return true;
    }

    auto is_constant(const cpu::layout& layout, std::size_t operand) noexcept -> bool {
        const auto strides = std::span{layout.strides[operand]}.first(layout.rank);
        return std::ranges::all_of(strides, [](std::uint64_t stride) -> bool { return stride == 0; });
    }
} // namespace rei::ml::backend::cpu
