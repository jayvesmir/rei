#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "hwy/aligned_allocator.h"

#include "rei/ml/backend/cpu/conversions.hpp"
#include "rei/ml/backend/cpu/layouts.hpp"
#include "rei/ml/backend/cpu/patches.hpp"
#include "rei/ml/backend/cpu/pictures.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/cpu/values.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::cpu {
    namespace {
        constexpr auto pixels_of_a_part = std::uint64_t{4096};
        constexpr auto elements_laid_out_at_once = std::uint64_t{128} * 1024;

        template <typename ValueType> struct plane {
            std::span<const ValueType> values;
            std::uint64_t row_step;
            std::uint64_t column_step;

            [[nodiscard]] auto at(std::uint64_t row, std::uint64_t column) const -> ValueType {
                return values[(row * row_step) + (column * column_step)];
            }
        };

        template <typename ValueType> class pictures {
          private:
            cpu::operand<ValueType> m_operand;
            std::uint64_t m_channels;

          public:
            std::uint64_t height;
            std::uint64_t width;

            pictures(const cpu::view& view, cpu::thread_pool& pool)
                : m_operand(cpu::operand_of<ValueType>(view, pool)), m_channels(view.extents[1]),
                  height(view.extents[2]), width(view.extents[3]) {}

            [[nodiscard]] auto plane_of(std::uint64_t picture, std::uint64_t channel) const
                -> plane<ValueType> {
                const auto& strides = m_operand.strides;
                return {
                    .values = m_operand.values.subspan((picture * strides[0]) + (channel * strides[1])),
                    .row_step = strides[2],
                    .column_step = strides[3],
                };
            }
            [[nodiscard]] auto plane_of(std::uint64_t index) const -> plane<ValueType> {
                return plane_of(index / m_channels, index % m_channels);
            }
        };

        class lines {
          private:
            const cpu::writable_view& m_result;
            cpu::layout m_layout;

          public:
            explicit lines(const cpu::writable_view& result)
                : m_result(result), m_layout(cpu::merged(result.extents, std::array{result.strides})) {}

            template <typename ValueType>
            auto store(std::span<const ValueType> values, std::uint64_t first) const -> void {
                cpu::store<ValueType>(values, m_result, m_layout, 0, first);
            }
        };

        template <typename WorkType>
        auto for_each_line(cpu::thread_pool& pool, std::uint64_t count, std::uint64_t pixels,
                           const WorkType& work) -> void {
            cpu::in_parts(pool, count, (pixels_of_a_part / (pixels + 1)) + 1, work);
        }

        template <typename ValueType> class windows {
          private:
            cpu::phase m_phase;
            cpu::operand<ValueType> m_values;
            cpu::four_axes m_extents;
            cpu::patches<ValueType> m_patches;

            static auto _phase_of(const nodes::max_pool& node, const std::array<std::uint64_t, 2>& windows)
                -> cpu::phase {
                auto phase = cpu::phase{};
                for (auto which = 0uz; which < phase.size(); which++) {
                    phase[which] = {
                        .first = 0,
                        .apart = 1,
                        .count = windows[which],
                        .step = node.stride[which],
                        .taps = {},
                    };
                    for (auto index = std::uint64_t{}; index < node.window[which]; index++) {
                        const auto offset = static_cast<std::int64_t>(index) - node.padding[which];
                        phase[which].taps.push_back({.index = index, .offset = offset});
                    }
                }
                return phase;
            }

          public:
            windows(const nodes::max_pool& node, const cpu::view& values,
                    const std::array<std::uint64_t, 2>& windows, cpu::thread_pool& pool)
                : m_phase(_phase_of(node, windows)), m_values(cpu::operand_of<ValueType>(values, pool)),
                  m_extents(cpu::four_of(values.extents)),
                  m_patches(m_values, m_extents, m_phase, std::numeric_limits<ValueType>::quiet_NaN()) {}

            windows(const windows&) = delete;
            auto operator=(const windows&) -> windows& = delete;

            [[nodiscard]] auto phase() const noexcept -> const cpu::phase& { return m_phase; }
            [[nodiscard]] auto taps() const noexcept -> std::uint64_t { return m_patches.taps(); }
            [[nodiscard]] auto at_once() const noexcept -> std::uint64_t {
                return std::max<std::uint64_t>(elements_laid_out_at_once / m_patches.taps(), 1);
            }

            auto lay_out(std::uint64_t channel, std::uint64_t first, std::uint64_t count,
                         std::span<ValueType> into, cpu::thread_pool& pool) const -> void {
                m_patches.lay_out(channel, 1, {}, first, count, into, pool);
            }
        };

        template <typename ValueType>
        auto largest_of(std::span<const ValueType> taps, std::span<ValueType> largest) -> void {
            std::ranges::fill(largest, std::numeric_limits<ValueType>::quiet_NaN());
            for (auto tap = taps; !tap.empty(); tap = tap.subspan(largest.size())) {
                for (auto i = 0uz; i < largest.size(); i++) {
                    largest[i] = std::isnan(largest[i]) || tap[i] > largest[i] ? tap[i] : largest[i];
                }
            }
        }

        template <typename ValueType>
        auto pool_pixels(const nodes::max_pool& node, std::span<const cpu::view> inputs,
                         const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
            const auto extents = cpu::four_of(result.extents);
            const auto [pictures, channels, height, width] = extents;
            const auto value = windows<ValueType>{node, inputs.back(), {height, width}, pool};
            auto other = std::optional<windows<ValueType>>{};
            if (node.target != nodes::role::result) {
                other.emplace(node, inputs.front(), std::array{height, width}, pool);
            }
            const auto positions = pictures * height * width;
            const auto places = cpu::by_channels(extents, cpu::four_of(result.strides));

            const auto at_once = std::min<std::uint64_t>(value.at_once(), cpu::most_at_once);
            const auto blocks = backend::parts(positions, at_once);
            const auto pool_block = [&](std::uint64_t block, std::span<ValueType> held) -> void {
                const auto channel = block / blocks;
                const auto first = block % blocks * at_once;
                const auto count = std::min(at_once, positions - first);
                const auto size = value.taps() * count;
                const auto taps = held.first(size);
                const auto largest = held.subspan(size, count);
                value.lay_out(channel, first, count, taps, pool);
                largest_of<ValueType>(taps, largest);
                if (!other) {
                    cpu::store<ValueType>(largest, result, places, 0, (channel * positions) + first);
                    return;
                }

                const auto taken = held.subspan(size + count, size);
                other->lay_out(channel, first, count, taken, pool);
                auto totals = std::array<double, cpu::most_at_once>{};
                auto ties = std::array<double, cpu::most_at_once>{};
                for (auto tap = std::uint64_t{}; tap < size; tap += count) {
                    for (auto i = 0uz; i < count; i++) {
                        const auto is_largest = taps[tap + i] == largest[i];
                        const auto here = static_cast<double>(taken[tap + i]);
                        totals[i] += is_largest ? here : 0.0;
                        ties[i] += is_largest ? 1.0 : 0.0;
                    }
                }
                for (auto i = 0uz; i < count; i++) {
                    totals[i] /= ties[i];
                }
                cpu::store<double>(std::span{totals}.first(count), result, places, 0,
                                   (channel * positions) + first);
            };
            for_each_line(pool, channels * blocks, at_once * value.taps(),
                          [&](std::uint64_t first, std::uint64_t count) -> void {
                              const auto sides = other ? 2U : 1U;
                              const auto size = ((sides * value.taps()) + 1) * at_once;
                              const auto held = hwy::AllocateAligned<ValueType>(size);
                              for (auto block = first; block < first + count; block++) {
                                  pool_block(block, {held.get(), size});
                              }
                          });
        }

        template <typename ValueType> class shared_slopes {
          private:
            cpu::thread_pool& m_pool;
            const cpu::writable_view& m_result;
            cpu::four_axes m_extents;
            pictures<ValueType> m_slope;
            windows<ValueType> m_value;
            std::vector<cpu::range> m_inside;

            auto _share_row(std::uint64_t first, std::uint64_t place, std::span<const ValueType> taps,
                            std::span<const ValueType> largest, std::span<const double> shares,
                            std::span<double> totals) const -> void {
                const auto& [rows, columns] = m_value.phase();
                const auto height = m_extents[2];
                const auto width = m_extents[3];
                const auto window = first / m_slope.width;
                const auto before = first % m_slope.width;
                const auto here = std::min(m_slope.width - before, largest.size() - place);
                for (auto tap = m_value.taps(); tap > 0; tap--) {
                    const auto& down = rows.taps[(tap - 1) / columns.taps.size()];
                    const auto across = (tap - 1) % columns.taps.size();
                    const auto row = static_cast<std::int64_t>(window * rows.step) + down.offset;
                    const auto begin = std::clamp(m_inside[across].begin, before, before + here);
                    const auto end = std::clamp(m_inside[across].end, before, before + here);
                    if (row < 0 || std::cmp_greater_equal(row, height) || begin == end) {
                        continue;
                    }

                    const auto column =
                        static_cast<std::int64_t>(begin * columns.step) + columns.taps[across].offset;
                    const auto onto_pixels = totals.subspan((static_cast<std::uint64_t>(row) * width) +
                                                            static_cast<std::uint64_t>(column));
                    const auto start = place + begin - before;
                    const auto from = taps.subspan(((tap - 1) * largest.size()) + start);
                    const auto of_windows = largest.subspan(start, end - begin);
                    const auto shares_here = shares.subspan(start, end - begin);
                    for (auto i = 0uz; i < of_windows.size(); i++) {
                        const auto share = shares_here[i];
                        onto_pixels[i * columns.step] += from[i] == of_windows[i] ? share : 0.0;
                    }
                }
            }

            auto _share_block(std::uint64_t plane, std::uint64_t first, std::uint64_t count,
                              std::span<ValueType> held, std::span<double> shares,
                              std::span<double> totals) const -> void {
                const auto channels = m_extents[1];
                const auto windows_of_a_plane = m_slope.height * m_slope.width;
                const auto taps = held.first(m_value.taps() * count);
                const auto largest = held.subspan(taps.size(), count);
                m_value.lay_out(plane % channels, (plane / channels * windows_of_a_plane) + first, count,
                                taps, m_pool);
                largest_of<ValueType>(taps, largest);

                std::ranges::fill(shares, 0.0);
                for (auto tap = std::span<const ValueType>{taps}; !tap.empty(); tap = tap.subspan(count)) {
                    for (auto i = 0uz; i < count; i++) {
                        shares[i] += tap[i] == largest[i] ? 1.0 : 0.0;
                    }
                }
                const auto slopes = m_slope.plane_of(plane);
                for (auto done = std::uint64_t{}; done < count;) {
                    const auto row = (first + done) / m_slope.width;
                    const auto column = (first + done) % m_slope.width;
                    const auto length = std::min(m_slope.width - column, count - done);
                    for (auto i = std::uint64_t{}; i < length; i++) {
                        shares[done + i] = static_cast<double>(slopes.at(row, column + i)) / shares[done + i];
                    }
                    _share_row(first + done, done, taps, largest, shares, totals);
                    done += length;
                }
            }

          public:
            shared_slopes(const nodes::max_pool& node, std::span<const cpu::view> inputs,
                          const cpu::writable_view& result, cpu::thread_pool& pool)
                : m_pool(pool), m_result(result), m_extents(cpu::four_of(result.extents)),
                  m_slope(inputs.front(), pool),
                  m_value(node, inputs.back(), {m_slope.height, m_slope.width}, pool) {
                const auto& columns = m_value.phase()[1];
                for (const auto& tap : columns.taps) {
                    m_inside.push_back(cpu::positions_inside(columns, tap, m_extents[3]));
                }
            }

            auto compute() const -> void {
                const auto [pictures, channels, height, width] = m_extents;
                const auto windows_of_a_plane = m_slope.height * m_slope.width;
                const auto at_once = std::min(m_value.at_once(), windows_of_a_plane);
                const auto onto = lines{m_result};
                for_each_line(m_pool, pictures * channels, height * width,
                              [&](std::uint64_t begin, std::uint64_t many) -> void {
                                  const auto size = (m_value.taps() + 1) * at_once;
                                  const auto held = hwy::AllocateAligned<ValueType>(size);
                                  auto shares = std::vector<double>(at_once);
                                  auto totals = std::vector<double>(height * width);
                                  for (auto plane = begin; plane < begin + many; plane++) {
                                      std::ranges::fill(totals, 0.0);
                                      for (auto first = std::uint64_t{}; first < windows_of_a_plane;
                                           first += at_once) {
                                          const auto count = std::min(at_once, windows_of_a_plane - first);
                                          _share_block(plane, first, count, {held.get(), size},
                                                       std::span{shares}.first(count), totals);
                                      }
                                      onto.store<double>(totals, plane * height * width);
                                  }
                              });
            }
        };

        struct place {
            std::uint64_t corner;
            std::uint64_t next;
            float part;
        };

        auto places_along(std::uint64_t size, std::uint64_t count) -> std::vector<place> {
            const auto ratio = static_cast<float>(static_cast<double>(size) / static_cast<double>(count));
            const auto last = static_cast<float>(size - 1);
            auto places = std::vector<place>(count);
            for (auto i = std::uint64_t{}; i < count; i++) {
                const auto wanted = ((static_cast<float>(i) + 0.5F) * ratio) - 0.5F;
                const auto position = std::clamp(wanted, 0.0F, last);
                const auto corner =
                    std::min(static_cast<std::uint64_t>(position), std::max(size, std::uint64_t{2}) - 2);
                places[i] = {
                    .corner = corner,
                    .next = std::min(corner + 1, size - 1),
                    .part = position - static_cast<float>(corner),
                };
            }

            return places;
        }

        struct sampled_place {
            place row;
            place column;
            bool has_lower;
            bool has_right;
        };

        class sampled_places {
          private:
            plane<float> m_horizontal;
            plane<float> m_vertical;
            std::uint64_t m_height;
            std::uint64_t m_width;

            static auto _within(float wanted, std::uint64_t size) -> place {
                const auto last = std::bit_cast<std::int32_t>(static_cast<float>(size - 1));
                const auto position =
                    std::bit_cast<float>(std::clamp(std::bit_cast<std::int32_t>(wanted), 0, last));
                const auto corner = static_cast<std::uint64_t>(position);
                return {.corner = corner, .next = corner + 1, .part = position - static_cast<float>(corner)};
            }

          public:
            sampled_places(const pictures<float>& positions, std::uint64_t picture, std::uint64_t height,
                           std::uint64_t width)
                : m_horizontal(positions.plane_of(picture, 0)), m_vertical(positions.plane_of(picture, 1)),
                  m_height(height), m_width(width) {}

            [[nodiscard]] auto at(std::uint64_t line, std::uint64_t index) const -> sampled_place {
                const auto row = _within(m_vertical.at(line, index), m_height);
                const auto column = _within(m_horizontal.at(line, index), m_width);
                return {
                    .row = row,
                    .column = column,
                    .has_lower = row.next < m_height,
                    .has_right = column.next < m_width,
                };
            }
        };

        template <typename ValueType>
        auto mixed(ValueType left, ValueType right, float part) noexcept -> ValueType {
            const auto weight = static_cast<ValueType>(part);
            return (left * (1 - weight)) + (right * weight);
        }

        template <typename ValueType>
        auto resize_pixels(const cpu::view& source, const cpu::writable_view& result, cpu::thread_pool& pool)
            -> void {
            const auto from = pictures<ValueType>{source, pool};
            const auto [batches, channels, height, width] = cpu::four_of(result.extents);
            const auto rows = places_along(from.height, height);
            const auto columns = places_along(from.width, width);
            const auto onto = lines{result};
            for_each_line(pool, batches * channels * height, width,
                          [&](std::uint64_t first, std::uint64_t count) -> void {
                              auto made = std::vector<ValueType>(width);
                              for (auto line = first; line < first + count; line++) {
                                  const auto pixels = from.plane_of(line / height);
                                  const auto& [upper, lower, down] = rows[line % height];
                                  for (auto i = std::uint64_t{}; i < width; i++) {
                                      const auto& [left, right, across] = columns[i];
                                      const auto above =
                                          mixed(pixels.at(upper, left), pixels.at(upper, right), across);
                                      const auto below =
                                          mixed(pixels.at(lower, left), pixels.at(lower, right), across);
                                      made[i] = mixed(above, below, down);
                                  }
                                  onto.store<ValueType>(made, line * width);
                              }
                          });
        }

        template <typename ValueType>
        auto spread_slopes(const cpu::view& slope, const cpu::writable_view& result, cpu::thread_pool& pool)
            -> void {
            const auto from = pictures<ValueType>{slope, pool};
            const auto [batches, channels, height, width] = cpu::four_of(result.extents);
            const auto rows = places_along(height, from.height);
            const auto columns = places_along(width, from.width);
            const auto onto = lines{result};
            for_each_line(pool, batches * channels, from.height * from.width,
                          [&](std::uint64_t first, std::uint64_t count) -> void {
                              auto between = std::vector<double>(height * from.width);
                              auto totals = std::vector<double>(height * width);
                              for (auto index = first; index < first + count; index++) {
                                  const auto slopes = from.plane_of(index);
                                  std::ranges::fill(between, 0.0);
                                  std::ranges::fill(totals, 0.0);
                                  for (auto row = std::uint64_t{}; row < from.height; row++) {
                                      const auto& [upper, lower, down] = rows[row];
                                      for (auto i = std::uint64_t{}; i < from.width; i++) {
                                          const auto given = static_cast<double>(slopes.at(row, i));
                                          between[(upper * from.width) + i] += given * (1 - double{down});
                                          between[(lower * from.width) + i] += given * double{down};
                                      }
                                  }
                                  for (auto row = std::uint64_t{}; row < height; row++) {
                                      for (auto i = std::uint64_t{}; i < from.width; i++) {
                                          const auto& [left, right, across] = columns[i];
                                          const auto given = between[(row * from.width) + i];
                                          totals[(row * width) + left] += given * (1 - double{across});
                                          totals[(row * width) + right] += given * double{across};
                                      }
                                  }
                                  onto.store<double>(totals, index * height * width);
                              }
                          });
        }

        template <typename ValueType> struct corners {
            ValueType here;
            ValueType beside;
            ValueType under;
            ValueType across;
        };

        template <typename ValueType>
        auto corners_at(const plane<ValueType>& pixels, const sampled_place& place) -> corners<ValueType> {
            const auto& [row, column, has_lower, has_right] = place;
            return {
                .here = pixels.at(row.corner, column.corner),
                .beside = has_right ? pixels.at(row.corner, column.next) : 0,
                .under = has_lower ? pixels.at(row.next, column.corner) : 0,
                .across = has_right && has_lower ? pixels.at(row.next, column.next) : 0,
            };
        }

        template <typename ValueType>
        auto sample_pixels(std::span<const cpu::view> inputs, const cpu::writable_view& result,
                           cpu::thread_pool& pool) -> void {
            const auto from = pictures<ValueType>{inputs[0], pool};
            const auto positions = pictures<float>{inputs[1], pool};
            const auto [batches, channels, height, width] = cpu::four_of(result.extents);
            const auto onto = lines{result};
            for_each_line(pool, batches * channels * height, width,
                          [&](std::uint64_t first, std::uint64_t count) -> void {
                              auto made = std::vector<ValueType>(width);
                              for (auto line = first; line < first + count; line++) {
                                  const auto index = line / height;
                                  const auto pixels = from.plane_of(index);
                                  const auto places =
                                      sampled_places{positions, index / channels, from.height, from.width};
                                  for (auto i = std::uint64_t{}; i < width; i++) {
                                      const auto place = places.at(line % height, i);
                                      const auto found = corners_at(pixels, place);
                                      made[i] = mixed(mixed(found.here, found.beside, place.column.part),
                                                      mixed(found.under, found.across, place.column.part),
                                                      place.row.part);
                                  }
                                  onto.store<ValueType>(made, line * width);
                              }
                          });
        }

        template <typename ValueType>
        auto scatter_slopes(std::span<const cpu::view> inputs, const cpu::writable_view& result,
                            cpu::thread_pool& pool) -> void {
            const auto slope = pictures<ValueType>{inputs[0], pool};
            const auto positions = pictures<float>{inputs[1], pool};
            const auto [batches, channels, height, width] = cpu::four_of(result.extents);
            const auto onto = lines{result};
            const auto scatter_plane = [&](std::uint64_t index, std::span<double> totals) -> void {
                const auto slopes = slope.plane_of(index);
                const auto places = sampled_places{positions, index / channels, height, width};
                const auto add = [&](std::uint64_t row, std::uint64_t column, double share) -> void {
                    if (row < height && column < width && share != 0) {
                        totals[(row * width) + column] += share;
                    }
                };
                for (auto down = std::uint64_t{}; down < slope.height; down++) {
                    for (auto across = std::uint64_t{}; across < slope.width; across++) {
                        const auto given = static_cast<double>(slopes.at(down, across));
                        const auto [row, column, has_lower, has_right] = places.at(down, across);
                        const auto above = given * (1 - double{row.part});
                        const auto below = given * double{row.part};
                        add(row.corner, column.corner, above * (1 - double{column.part}));
                        add(row.corner, column.next, above * double{column.part});
                        add(row.next, column.corner, below * (1 - double{column.part}));
                        add(row.next, column.next, below * double{column.part});
                    }
                }
            };
            for_each_line(pool, batches * channels, slope.height * slope.width,
                          [&](std::uint64_t first, std::uint64_t count) -> void {
                              auto totals = std::vector<double>(height * width);
                              for (auto index = first; index < first + count; index++) {
                                  std::ranges::fill(totals, 0.0);
                                  scatter_plane(index, totals);
                                  onto.store<double>(totals, index * height * width);
                              }
                          });
        }

        template <typename ValueType>
        auto slopes_of_positions(std::span<const cpu::view> inputs, const cpu::writable_view& result,
                                 cpu::thread_pool& pool) -> void {
            const auto slope = pictures<ValueType>{inputs[0], pool};
            const auto from = pictures<ValueType>{inputs[1], pool};
            const auto positions = pictures<float>{inputs[2], pool};
            const auto channels = inputs[1].extents[1];
            const auto height = result.extents[2];
            const auto width = result.extents[3];
            const auto onto = lines{result};
            for_each_line(
                pool, result.extents[0] * height, width * channels,
                [&](std::uint64_t first, std::uint64_t count) -> void {
                    auto along_columns = std::vector<double>(width);
                    auto along_rows = std::vector<double>(width);
                    for (auto line = first; line < first + count; line++) {
                        const auto picture = line / height;
                        const auto places = sampled_places{positions, picture, from.height, from.width};
                        for (auto i = std::uint64_t{}; i < width; i++) {
                            const auto place = places.at(line % height, i);
                            const auto& [row, column, has_lower, has_right] = place;
                            auto across = 0.0;
                            auto down = 0.0;
                            for (auto channel = std::uint64_t{}; channel < channels; channel++) {
                                const auto given = static_cast<double>(
                                    slope.plane_of(picture, channel).at(line % height, i));
                                const auto found = corners_at(from.plane_of(picture, channel), place);
                                across +=
                                    given * static_cast<double>(mixed(found.beside - found.here,
                                                                      found.across - found.under, row.part));
                                down += given *
                                        static_cast<double>(mixed(found.under - found.here,
                                                                  found.across - found.beside, column.part));
                            }
                            along_columns[i] =
                                has_right && (column.corner > 0 || column.part > 0) ? across : 0;
                            along_rows[i] = has_lower && (row.corner > 0 || row.part > 0) ? down : 0;
                        }
                        const auto of_the_picture = 2 * picture * height * width;
                        const auto place = of_the_picture + (line % height * width);
                        onto.store<double>(along_columns, place);
                        onto.store<double>(along_rows, place + (height * width));
                    }
                });
        }

        template <typename ValueType>
        auto sample_in(const nodes::sample& node, std::span<const cpu::view> inputs,
                       const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
            switch (node.target) {
            case nodes::role::result:
                sample_pixels<ValueType>(inputs, result, pool);
                break;
            case nodes::role::first:
                scatter_slopes<ValueType>(inputs, result, pool);
                break;
            case nodes::role::second:
                slopes_of_positions<ValueType>(inputs, result, pool);
                break;
            }
        }

        template <typename CallType> auto in_floats_of(ml::dtype dtype, const CallType& call) -> void {
            if (dtype == ml::dtype::float64) {
                call.template operator()<double>();
            } else {
                call.template operator()<float>();
            }
        }
    } // namespace

    auto compute(const nodes::max_pool& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
        in_floats_of(result.dtype, [&]<typename ValueType> -> void {
            if (node.target == nodes::role::first) {
                shared_slopes<ValueType>{node, inputs, result, pool}.compute();
            } else {
                pool_pixels<ValueType>(node, inputs, result, pool);
            }
        });
    }

    auto compute(const nodes::resize& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
        in_floats_of(result.dtype, [&]<typename ValueType> -> void {
            if (node.target == nodes::role::first) {
                spread_slopes<ValueType>(inputs.front(), result, pool);
            } else {
                resize_pixels<ValueType>(inputs.front(), result, pool);
            }
        });
    }

    auto compute(const nodes::sample& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
        in_floats_of(inputs.front().dtype,
                     [&]<typename ValueType> -> void { sample_in<ValueType>(node, inputs, result, pool); });
    }
} // namespace rei::ml::backend::cpu
