#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "rei/ml/backend/small_vector.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::backend::cpu {
    inline constexpr auto usual_operands = 9uz;

    template <typename ValueType> using per_operand = backend::small_vector<ValueType, cpu::usual_operands>;
    using per_axis = std::array<std::uint64_t, ml::detail::max_rank>;

    using four_axes = std::array<std::uint64_t, 4>;

    [[nodiscard]] constexpr auto four_of(std::span<const std::uint64_t> axes) noexcept -> cpu::four_axes {
        return {axes[0], axes[1], axes[2], axes[3]};
    }

    struct layout {
        std::size_t rank{};
        cpu::per_axis extents{};
        cpu::per_operand<cpu::per_axis> strides{};
    };

    [[nodiscard]] auto merged(std::span<const std::uint64_t> extents,
                              std::span<const std::span<const std::uint64_t>> strides) -> cpu::layout;
    [[nodiscard]] auto by_channels(const cpu::four_axes& extents, const cpu::four_axes& strides)
        -> cpu::layout;
    [[nodiscard]] auto index_of(const cpu::layout& layout, std::uint64_t element) noexcept -> cpu::per_axis;
    [[nodiscard]] auto place_of(const cpu::layout& layout, std::size_t operand,
                                const cpu::per_axis& index) noexcept -> std::uint64_t;
    [[nodiscard]] auto place_of_run(const cpu::layout& layout, std::size_t operand,
                                    const cpu::per_axis& first, std::uint64_t count) noexcept
        -> std::optional<std::uint64_t>;
    [[nodiscard]] auto is_constant(const cpu::layout& layout, std::size_t operand) noexcept -> bool;

    template <std::size_t walked, typename RunType>
    auto for_each_run(const cpu::layout& layout, const std::array<std::size_t, walked>& operands,
                      std::uint64_t first, std::uint64_t count, const RunType& run) -> void {
        const auto& extents = layout.extents;
        const auto last = layout.rank - 1;

        auto index = cpu::index_of(layout, first);
        auto strides = std::array<cpu::per_axis, walked>{};
        auto places = std::array<std::uint64_t, walked>{};
        for (auto i = 0uz; i < walked; i++) {
            strides[i] = layout.strides[operands[i]];
            places[i] = cpu::place_of(layout, operands[i], index);
        }

        for (auto done = std::uint64_t{}; done < count;) {
            const auto length = std::min(extents[last] - index[last], count - done);
            run(places, done, length);
            done += length;

            index[last] += length;
            for (auto i = 0uz; i < walked; i++) {
                places[i] += length * strides[i][last];
            }
            for (auto axis = last; axis > 0 && index[axis] == extents[axis]; axis--) {
                for (auto i = 0uz; i < walked; i++) {
                    places[i] += strides[i][axis - 1] - (index[axis] * strides[i][axis]);
                }
                index[axis] = 0;
                index[axis - 1]++;
            }
        }
    }

    template <typename RunType>
    auto for_each_run(const cpu::layout& layout, std::size_t operand, std::uint64_t first,
                      std::uint64_t count, const RunType& run) -> void {
        cpu::for_each_run(layout, std::array{operand}, first, count,
                          [&](const std::array<std::uint64_t, 1>& places, std::uint64_t done,
                              std::uint64_t length) -> void { run(places.front(), done, length); });
    }

    template <typename ElementType>
    auto gather(std::span<const ElementType> from, const cpu::layout& layout, std::size_t operand,
                std::uint64_t first, std::span<ElementType> into) -> void {
        const auto stride = layout.strides[operand][layout.rank - 1];
        cpu::for_each_run(layout, operand, first, into.size(),
                          [&](std::uint64_t place, std::uint64_t done, std::uint64_t length) -> void {
                              if (stride == 1) {
                                  std::ranges::copy(from.subspan(place, length), into.subspan(done).begin());
                                  return;
                              }
                              if (stride == 0) {
                                  std::ranges::fill(into.subspan(done, length), from[place]);
                                  return;
                              }
                              for (auto i = std::uint64_t{}; i < length; i++) {
                                  into[done + i] = from[place + (i * stride)];
                              }
                          });
    }

    template <typename ElementType>
    auto scatter(std::span<const ElementType> from, const cpu::layout& layout, std::size_t operand,
                 std::uint64_t first, std::span<ElementType> into) -> void {
        const auto stride = layout.strides[operand][layout.rank - 1];
        cpu::for_each_run(layout, operand, first, from.size(),
                          [&](std::uint64_t place, std::uint64_t done, std::uint64_t length) -> void {
                              if (stride == 1) {
                                  std::ranges::copy(from.subspan(done, length), into.subspan(place).begin());
                                  return;
                              }
                              for (auto i = std::uint64_t{}; i < length; i++) {
                                  into[place + (i * stride)] = from[done + i];
                              }
                          });
    }
} // namespace rei::ml::backend::cpu
