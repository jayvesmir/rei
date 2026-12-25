#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "rei/ml/backend/cpu/layouts.hpp"
#include "rei/ml/backend/cpu/pictures.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/cpu/values.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::cpu {
    namespace {
        constexpr auto pixels_of_a_part = std::uint64_t{4096};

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

        struct range {
            std::uint64_t begin;
            std::uint64_t end;
        };

        auto window_of(const nodes::max_pool& node, std::size_t axis, std::uint64_t index, std::uint64_t size)
            -> range {
            const auto begin = index * node.stride[axis];
            const auto padding = std::uint64_t{node.padding[axis]};
            return {
                .begin = begin > padding ? begin - padding : 0,
                .end = std::min(begin + node.window[axis] - padding, size),
            };
        }

        template <typename CallType>
        auto for_each_pixel(const range& rows, const range& columns, const CallType& call) -> void {
            for (auto row = rows.begin; row < rows.end; row++) {
                for (auto column = columns.begin; column < columns.end; column++) {
                    call(row, column);
                }
            }
        }

        template <typename ValueType>
        auto largest_in(const plane<ValueType>& pixels, const range& rows, const range& columns)
            -> ValueType {
            auto largest = std::numeric_limits<ValueType>::quiet_NaN();
            for_each_pixel(rows, columns, [&](std::uint64_t row, std::uint64_t column) -> void {
                const auto value = pixels.at(row, column);
                largest = std::isnan(largest) || value > largest ? value : largest;
            });

            return largest;
        }

        template <typename ValueType>
        auto pool_pixels(const nodes::max_pool& node, std::span<const cpu::view> inputs,
                         const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
            const auto value = pictures<ValueType>{inputs.back(), pool};
            const auto other = pictures<ValueType>{inputs.front(), pool};
            const auto height = result.extents[2];
            const auto width = result.extents[3];
            const auto onto = lines{result};
            const auto pixels = width * node.window[0] * node.window[1];
            for_each_line(pool, result.extents[0] * result.extents[1] * height, pixels,
                          [&](std::uint64_t first, std::uint64_t count) -> void {
                              auto made = std::vector<double>(width);
                              for (auto line = first; line < first + count; line++) {
                                  const auto from = value.plane_of(line / height);
                                  const auto taken = other.plane_of(line / height);
                                  const auto rows = window_of(node, 0, line % height, value.height);
                                  for (auto column = std::uint64_t{}; column < width; column++) {
                                      const auto columns = window_of(node, 1, column, value.width);
                                      const auto largest = largest_in(from, rows, columns);
                                      made[column] = static_cast<double>(largest);
                                      if (node.target == nodes::role::result) {
                                          continue;
                                      }
                                      auto total = 0.0;
                                      auto ties = 0.0;
                                      for_each_pixel(rows, columns,
                                                     [&](std::uint64_t down, std::uint64_t across) -> void {
                                                         if (from.at(down, across) == largest) {
                                                             total +=
                                                                 static_cast<double>(taken.at(down, across));
                                                             ties++;
                                                         }
                                                     });
                                      made[column] = total / ties;
                                  }
                                  onto.store<double>(made, line * width);
                              }
                          });
        }

        template <typename ValueType>
        auto share_slopes(const nodes::max_pool& node, std::span<const cpu::view> inputs,
                          const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
            const auto slope = pictures<ValueType>{inputs.front(), pool};
            const auto value = pictures<ValueType>{inputs.back(), pool};
            const auto pixels = value.height * value.width;
            const auto onto = lines{result};
            for_each_line(
                pool, result.extents[0] * result.extents[1], pixels,
                [&](std::uint64_t first, std::uint64_t count) -> void {
                    auto totals = std::vector<double>(pixels);
                    for (auto index = first; index < first + count; index++) {
                        const auto from = value.plane_of(index);
                        const auto slopes = slope.plane_of(index);
                        std::ranges::fill(totals, 0.0);
                        for_each_pixel(
                            {.begin = 0, .end = slope.height}, {.begin = 0, .end = slope.width},
                            [&](std::uint64_t row, std::uint64_t column) -> void {
                                const auto rows = window_of(node, 0, row, value.height);
                                const auto columns = window_of(node, 1, column, value.width);
                                const auto largest = largest_in(from, rows, columns);
                                auto ties = 0.0;
                                for_each_pixel(rows, columns,
                                               [&](std::uint64_t down, std::uint64_t across) -> void {
                                                   ties += from.at(down, across) == largest ? 1 : 0;
                                               });
                                const auto share = static_cast<double>(slopes.at(row, column)) / ties;
                                for_each_pixel(rows, columns,
                                               [&](std::uint64_t down, std::uint64_t across) -> void {
                                                   if (from.at(down, across) == largest) {
                                                       totals[(down * value.width) + across] += share;
                                                   }
                                               });
                            });
                        onto.store<double>(totals, index * pixels);
                    }
                });
        }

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

        auto place_within(float wanted, std::uint64_t size) -> place {
            const auto last = std::bit_cast<std::int32_t>(static_cast<float>(size - 1));
            const auto position =
                std::bit_cast<float>(std::clamp(std::bit_cast<std::int32_t>(wanted), 0, last));
            const auto corner = static_cast<std::uint64_t>(position);
            return {.corner = corner, .next = corner + 1, .part = position - static_cast<float>(corner)};
        }

        template <typename ValueType>
        auto mixed(ValueType left, ValueType right, float part) noexcept -> ValueType {
            const auto weight = static_cast<ValueType>(part);
            return (left * (1 - weight)) + (right * weight);
        }

        template <typename ValueType>
        auto resize_pixels(const cpu::view& source, const cpu::writable_view& result, cpu::thread_pool& pool)
            -> void {
            const auto from = pictures<ValueType>{source, pool};
            const auto height = result.extents[2];
            const auto width = result.extents[3];
            const auto rows = places_along(from.height, height);
            const auto columns = places_along(from.width, width);
            const auto onto = lines{result};
            for_each_line(pool, result.extents[0] * result.extents[1] * height, width,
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
            const auto height = result.extents[2];
            const auto width = result.extents[3];
            const auto rows = places_along(height, from.height);
            const auto columns = places_along(width, from.width);
            const auto onto = lines{result};
            for_each_line(pool, result.extents[0] * result.extents[1], from.height * from.width,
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
        auto corners_at(const plane<ValueType>& pixels, const place& row, const place& column, bool has_lower,
                        bool has_right) -> corners<ValueType> {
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
            const auto channels = result.extents[1];
            const auto height = result.extents[2];
            const auto width = result.extents[3];
            const auto onto = lines{result};
            for_each_line(
                pool, result.extents[0] * channels * height, width,
                [&](std::uint64_t first, std::uint64_t count) -> void {
                    auto made = std::vector<ValueType>(width);
                    for (auto line = first; line < first + count; line++) {
                        const auto index = line / height;
                        const auto pixels = from.plane_of(index);
                        const auto horizontal = positions.plane_of(index / channels, 0);
                        const auto vertical = positions.plane_of(index / channels, 1);
                        for (auto i = std::uint64_t{}; i < width; i++) {
                            const auto column = place_within(horizontal.at(line % height, i), from.width);
                            const auto row = place_within(vertical.at(line % height, i), from.height);
                            const auto found = corners_at(pixels, row, column, row.next < from.height,
                                                          column.next < from.width);
                            made[i] = mixed(mixed(found.here, found.beside, column.part),
                                            mixed(found.under, found.across, column.part), row.part);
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
            const auto channels = result.extents[1];
            const auto height = result.extents[2];
            const auto width = result.extents[3];
            const auto onto = lines{result};
            const auto scatter_plane = [&](std::uint64_t index, std::span<double> totals) -> void {
                const auto slopes = slope.plane_of(index);
                const auto horizontal = positions.plane_of(index / channels, 0);
                const auto vertical = positions.plane_of(index / channels, 1);
                const auto add = [&](std::uint64_t row, std::uint64_t column, double share) -> void {
                    if (row < height && column < width && share != 0) {
                        totals[(row * width) + column] += share;
                    }
                };
                for_each_pixel({.begin = 0, .end = slope.height}, {.begin = 0, .end = slope.width},
                               [&](std::uint64_t down, std::uint64_t across) -> void {
                                   const auto given = static_cast<double>(slopes.at(down, across));
                                   const auto column = place_within(horizontal.at(down, across), width);
                                   const auto row = place_within(vertical.at(down, across), height);
                                   const auto above = given * (1 - double{row.part});
                                   const auto below = given * double{row.part};
                                   add(row.corner, column.corner, above * (1 - double{column.part}));
                                   add(row.corner, column.next, above * double{column.part});
                                   add(row.next, column.corner, below * (1 - double{column.part}));
                                   add(row.next, column.next, below * double{column.part});
                               });
            };
            for_each_line(pool, result.extents[0] * channels, slope.height * slope.width,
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
                        const auto horizontal = positions.plane_of(picture, 0);
                        const auto vertical = positions.plane_of(picture, 1);
                        for (auto i = std::uint64_t{}; i < width; i++) {
                            const auto column = place_within(horizontal.at(line % height, i), from.width);
                            const auto row = place_within(vertical.at(line % height, i), from.height);
                            const auto has_right = column.next < from.width;
                            const auto has_lower = row.next < from.height;
                            auto across = 0.0;
                            auto down = 0.0;
                            for (auto channel = std::uint64_t{}; channel < channels; channel++) {
                                const auto given = static_cast<double>(
                                    slope.plane_of(picture, channel).at(line % height, i));
                                const auto found = corners_at(from.plane_of(picture, channel), row, column,
                                                              has_lower, has_right);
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
                share_slopes<ValueType>(node, inputs, result, pool);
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
