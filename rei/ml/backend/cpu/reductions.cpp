#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

#include "hwy/aligned_allocator.h"

#include "rei/ml/backend/cpu/blocks.hpp"
#include "rei/ml/backend/cpu/chains.hpp"
#include "rei/ml/backend/cpu/conversions.hpp"
#include "rei/ml/backend/cpu/layouts.hpp"
#include "rei/ml/backend/cpu/reductions.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/cpu/types.hpp"
#include "rei/ml/backend/cpu/values.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/small_vector.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::cpu {
    namespace {
        constexpr auto elements_of_a_part = std::uint64_t{16} * 1024;
        constexpr auto fewest_elements_of_a_part = std::uint64_t{8} * 1024;
        constexpr auto fewest_columns = std::uint64_t{256};
        constexpr auto most_elements_by_columns = std::uint64_t{256} * 1024;
        constexpr auto rows_at_once = 8uz;

        template <typename ValueType> struct sums {
            using total = std::conditional_t<std::floating_point<ValueType>, double, std::uint64_t>;
            static constexpr auto nothing = total{};

            static auto join(total sum, auto value) -> total { return sum + static_cast<total>(value); }
        };

        template <typename ValueType> struct maxima {
            using total = ValueType;
            using limits = std::numeric_limits<ValueType>;
            static constexpr auto nothing =
                std::floating_point<ValueType> ? limits::quiet_NaN() : limits::lowest();

            static auto join(total largest, ValueType value) -> total {
                if constexpr (std::floating_point<ValueType>) {
                    return std::isnan(largest) || largest < value ? value : largest;
                } else {
                    return std::max(largest, value);
                }
            }
        };

        template <typename FoldType, typename ValueType>
        auto fold_rows(std::span<const std::span<const ValueType>> rows,
                       std::span<typename FoldType::total> totals) -> void {
            if constexpr (std::same_as<FoldType, sums<float>>) {
                cpu::add_rows(rows, totals);
            } else {
                for (const auto& row : rows) {
                    if constexpr (std::same_as<FoldType, maxima<float>>) {
                        cpu::apply(nodes::binary::maximum, totals, row, totals);
                    } else {
                        for (auto i = 0uz; i < totals.size(); i++) {
                            totals[i] = FoldType::join(totals[i], row[i]);
                        }
                    }
                }
            }
        }

        template <typename FoldType, typename ValueType>
        auto folded(std::span<const ValueType> values) -> FoldType::total {
            if constexpr (std::same_as<FoldType, sums<float>>) {
                return cpu::total_of(values);
            } else {
                auto lanes = std::array<typename FoldType::total, 16>{};
                lanes.fill(FoldType::nothing);
                const auto whole = values.size() / lanes.size() * lanes.size();
                for (auto done = 0uz; done < whole; done += lanes.size()) {
                    for (auto lane = 0uz; lane < lanes.size(); lane++) {
                        lanes[lane] = FoldType::join(lanes[lane], values[done + lane]);
                    }
                }

                auto total = FoldType::nothing;
                for (const auto lane : lanes) {
                    total = FoldType::join(total, lane);
                }
                for (const auto value : values.subspan(whole)) {
                    total = FoldType::join(total, value);
                }

                return total;
            }
        }

        struct shape_of_a_fold {
            std::uint64_t outer{1};
            std::uint64_t folded{1};
            std::uint64_t inner{1};
            cpu::layout source{};
            cpu::layout kept{};
        };

        auto shape_of(const nodes::reduce& node, std::span<const cpu::view> inputs,
                      const cpu::writable_view& result) -> shape_of_a_fold {
            const auto extents = inputs.front().extents;
            const auto is_folded = [&](std::size_t axis) -> bool {
                return extents[axis] > 1 && std::ranges::contains(node.axes, axis);
            };
            auto end_of_folded = 0uz;
            for (auto axis = 0uz; axis < extents.size(); axis++) {
                end_of_folded = is_folded(axis) ? axis + 1 : end_of_folded;
            }

            auto shape = shape_of_a_fold{};
            using axes = backend::small_vector<std::size_t, ml::detail::max_rank>;
            auto outer = axes{};
            auto folded = axes{};
            auto inner = axes{};
            for (auto axis = 0uz; axis < extents.size(); axis++) {
                if (is_folded(axis)) {
                    folded.push_back(axis);
                    shape.folded *= extents[axis];
                } else if (axis < end_of_folded) {
                    outer.push_back(axis);
                    shape.outer *= extents[axis];
                } else {
                    inner.push_back(axis);
                    shape.inner *= extents[axis];
                }
            }

            const auto layout_of = [&](const axes& chosen, const auto& operands) -> cpu::layout {
                const auto along = [&](std::span<const std::uint64_t> values) -> cpu::per_axis {
                    auto found = cpu::per_axis{};
                    for (auto i = 0uz; i < chosen.size(); i++) {
                        found[i] = values[chosen[i]];
                    }
                    return found;
                };
                const auto lengths = along(extents);
                auto steps = cpu::per_operand<cpu::per_axis>{};
                for (const auto& operand : operands) {
                    steps.push_back(along(operand.strides));
                }
                auto strides = cpu::per_operand<std::span<const std::uint64_t>>{};
                for (const auto& each : steps) {
                    strides.push_back(std::span{each}.first(chosen.size()));
                }
                return cpu::merged(std::span{lengths}.first(chosen.size()), strides);
            };
            auto kept = outer;
            kept.append_range(inner);
            const auto strides = backend::strides_over_source(node, extents.size(), result.strides);
            const auto over_source = cpu::writable_view{
                .dtype = result.dtype,
                .extents = extents,
                .strides = strides,
                .bytes = result.bytes,
            };
            shape.kept = layout_of(kept, std::span{&over_source, 1});
            outer.append_range(folded);
            outer.append_range(inner);
            shape.source = layout_of(outer, inputs);
            return shape;
        }

        template <typename ValueType, typename FoldType> class reduction {
          private:
            using total = FoldType::total;

            const shape_of_a_fold& m_shape;
            std::span<const cpu::link> m_chain;
            std::span<const cpu::view> m_inputs;
            const cpu::writable_view& m_result;
            ml::dtype m_dtype;
            std::uint64_t m_results_at_once{cpu::most_at_once};

            struct part {
                std::uint64_t first_result;
                std::uint64_t first_turn;
                std::uint64_t turns;
            };

            auto _fold(cpu::chain_reader<ValueType>& reader, const part& part, std::span<ValueType> held,
                       std::span<total> totals) const -> void {
                std::ranges::fill(totals, FoldType::nothing);
                const auto& [first_result, first_turn, turns] = part;
                const auto end = first_turn + turns;
                if (m_shape.inner == 1 && turns <= cpu::most_at_once) {
                    const auto values = reader.read((first_result * m_shape.folded) + first_turn,
                                                    held.first(totals.size() * turns));
                    for (auto result = 0uz; result < totals.size(); result++) {
                        totals[result] = folded<FoldType>(values.subspan(result * turns, turns));
                    }
                    return;
                }
                if (m_shape.inner == 1) {
                    for (auto turn = first_turn; turn < end; turn += cpu::most_at_once) {
                        const auto count = std::min<std::uint64_t>(end - turn, cpu::most_at_once);
                        const auto values =
                            reader.read((first_result * m_shape.folded) + turn, held.first(count));
                        totals[0] = FoldType::join(totals[0], folded<FoldType>(values));
                    }
                    return;
                }

                const auto size = totals.size();
                const auto outer = first_result / m_shape.inner;
                const auto column = first_result % m_shape.inner;
                const auto follow_each_other =
                    size == m_shape.inner && size * rows_at_once <= cpu::most_at_once;
                for (auto turn = first_turn; turn < end; turn += rows_at_once) {
                    const auto count = std::min<std::uint64_t>(end - turn, rows_at_once);
                    const auto begin = (((outer * m_shape.folded) + turn) * m_shape.inner) + column;
                    auto rows = std::array<std::span<const ValueType>, rows_at_once>{};
                    if (follow_each_other) {
                        const auto values = reader.read(begin, held.first(count * size));
                        for (auto row = std::uint64_t{}; row < count; row++) {
                            rows[row] = values.subspan(row * size, size);
                        }
                    } else {
                        for (auto row = std::uint64_t{}; row < count; row++) {
                            rows[row] = reader.read(begin + (row * m_shape.inner),
                                                    held.subspan(row * cpu::most_at_once, size));
                        }
                    }
                    fold_rows<FoldType, ValueType>(std::span{rows}.first(count), totals);
                }
            }

            [[nodiscard]] auto _columns_at_once(std::uint64_t most, const cpu::thread_pool& pool) const
                -> std::uint64_t {
                constexpr auto columns_of_a_piece = std::uint64_t{64};
                const auto parts = std::min<std::uint64_t>(m_shape.folded * most / fewest_elements_of_a_part,
                                                           pool.threads());
                if (m_shape.inner == 1 || parts < 2) {
                    return most;
                }

                const auto together = parts * columns_of_a_piece;
                return backend::parts(most, together) * columns_of_a_piece;
            }

            auto _store(std::span<const total> totals, std::uint64_t first) const -> void {
                if constexpr (std::same_as<total, std::uint64_t> && !std::same_as<ValueType, std::uint64_t>) {
                    auto wrapped = std::array<ValueType, cpu::most_at_once>{};
                    std::ranges::transform(totals, wrapped.begin(), [](std::uint64_t value) -> ValueType {
                        return static_cast<ValueType>(value);
                    });
                    cpu::store<ValueType>(std::span{wrapped}.first(totals.size()), m_result, m_shape.kept, 0,
                                          first);
                } else {
                    cpu::store<total>(totals, m_result, m_shape.kept, 0, first);
                }
            }

          public:
            reduction(const shape_of_a_fold& shape, std::span<const cpu::link> chain,
                      std::span<const cpu::view> inputs, const cpu::writable_view& result, ml::dtype dtype)
                : m_shape(shape), m_chain(chain), m_inputs(inputs), m_result(result), m_dtype(dtype) {
                if (shape.inner == 1) {
                    m_results_at_once = std::max<std::uint64_t>(cpu::most_at_once / shape.folded, 1);
                }
            }

            auto compute(cpu::thread_pool& pool) const -> void {
                const auto results = m_shape.outer * m_shape.inner;
                const auto row = m_shape.inner == 1 ? results : m_shape.inner;
                const auto most = std::min(m_results_at_once, row);
                const auto turns_of_a_part = std::max<std::uint64_t>(elements_of_a_part / most, 1);
                const auto folds_whole_columns =
                    m_shape.folded <= turns_of_a_part ||
                    (m_shape.inner >= fewest_columns && m_shape.folded * most <= most_elements_by_columns);
                const auto at_once = folds_whole_columns ? _columns_at_once(most, pool) : most;
                const auto parts_of_a_row = backend::parts(row, at_once);
                const auto cells = results / row * parts_of_a_row;
                const auto results_of = [&](std::uint64_t cell) -> std::array<std::uint64_t, 2> {
                    const auto begin = cell % parts_of_a_row * at_once;
                    return {(cell / parts_of_a_row * row) + begin, std::min(at_once, row - begin)};
                };
                const auto held_values =
                    m_shape.inner == 1 ? cpu::most_at_once : rows_at_once * cpu::most_at_once;
                const auto reader_here = [&] -> cpu::chain_reader<ValueType> {
                    return {m_chain, m_inputs, m_shape.source, m_dtype};
                };

                if (folds_whole_columns) {
                    const auto together =
                        std::max<std::uint64_t>(fewest_elements_of_a_part / (m_shape.folded * at_once), 1);
                    cpu::in_parts(
                        pool, cells, together, [&](std::uint64_t first, std::uint64_t count) -> void {
                            auto reader = reader_here();
                            const auto held = hwy::AllocateAligned<ValueType>(held_values);
                            auto totals = std::array<total, cpu::most_at_once>{};
                            for (auto cell = first; cell < first + count; cell++) {
                                const auto [begin, size] = results_of(cell);
                                const auto here = std::span{totals}.first(size);
                                _fold(reader,
                                      {.first_result = begin, .first_turn = 0, .turns = m_shape.folded},
                                      {held.get(), held_values}, here);
                                _store(here, begin);
                            }
                        });
                    return;
                }

                const auto parts = backend::parts(m_shape.folded, turns_of_a_part);
                auto totals = std::vector<total>(parts * at_once);
                for (auto cell = std::uint64_t{}; cell < cells; cell++) {
                    const auto [begin, size] = results_of(cell);
                    cpu::in_parts(
                        pool, m_shape.folded, turns_of_a_part,
                        [&](std::uint64_t first, std::uint64_t count) -> void {
                            auto reader = reader_here();
                            const auto held = hwy::AllocateAligned<ValueType>(held_values);
                            _fold(reader, {.first_result = begin, .first_turn = first, .turns = count},
                                  {held.get(), held_values},
                                  std::span{totals}.subspan(first / turns_of_a_part * at_once, size));
                        });
                    for (auto part = std::uint64_t{1}; part < parts; part++) {
                        for (auto i = std::uint64_t{}; i < size; i++) {
                            totals[i] = FoldType::join(totals[i], totals[(part * at_once) + i]);
                        }
                    }
                    _store(std::span{totals}.first(size), begin);
                }
            }
        };
    } // namespace

    auto compute(const nodes::reduce& node, std::span<const cpu::link> chain,
                 std::span<const cpu::view> inputs, const cpu::writable_view& result, cpu::thread_pool& pool)
        -> void {
        const auto dtype = cpu::dtype_of_values(inputs);
        const auto shape = shape_of(node, inputs, result);
        cpu::in_type_of(dtype, [&]<typename ValueType> -> void {
            if (node.kind == nodes::reduction::sum) {
                reduction<ValueType, sums<ValueType>>{shape, chain, inputs, result, dtype}.compute(pool);
            } else {
                reduction<ValueType, maxima<ValueType>>{shape, chain, inputs, result, dtype}.compute(pool);
            }
        });
    }

    auto compute(const nodes::reduce& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
        cpu::compute(node, {}, inputs, result, pool);
    }
} // namespace rei::ml::backend::cpu
