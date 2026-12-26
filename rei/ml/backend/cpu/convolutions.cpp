#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "hwy/aligned_allocator.h"

#include "rei/ml/array.hpp"
#include "rei/ml/backend/cpu/conversions.hpp"
#include "rei/ml/backend/cpu/convolutions.hpp"
#include "rei/ml/backend/cpu/layouts.hpp"
#include "rei/ml/backend/cpu/patches.hpp"
#include "rei/ml/backend/cpu/products.hpp"
#include "rei/ml/backend/cpu/rows.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/cpu/types.hpp"
#include "rei/ml/backend/cpu/values.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::cpu {
    namespace {
        constexpr auto elements_of_a_block = std::uint64_t{256} * 1024;
        constexpr auto fewest_positions = std::uint64_t{64};
        constexpr auto most_terms = std::uint64_t{1024};
        constexpr auto most_parts_of_a_slope = std::uint64_t{16};
        constexpr auto most_totals_of_a_slope = std::uint64_t{4} * 1024 * 1024;
        constexpr auto pixels_of_a_centre = std::uint64_t{512};
        constexpr auto digits_of_a_centre = 4;

        auto reading_axis(const ml::convolution_options& options, std::size_t which, std::uint64_t taps,
                          std::uint64_t pixels) -> axis {
            auto made = axis{
                .first = 0,
                .apart = 1,
                .count = pixels,
                .step = options.stride[which],
                .taps = {},
            };
            for (auto index = std::uint64_t{}; index < taps; index++) {
                const auto reach = static_cast<std::int64_t>(index * options.dilation[which]);
                made.taps.push_back({.index = index, .offset = reach - options.padding[which]});
            }

            return made;
        }

        auto painting_axis(const ml::convolution_options& options, std::size_t which, std::uint64_t taps,
                           std::uint64_t pixels, std::uint64_t first) -> axis {
            const auto stride = std::int64_t{options.stride[which]};
            auto made = axis{
                .first = first,
                .apart = options.stride[which],
                .count = backend::parts(pixels - first, options.stride[which]),
                .step = 1,
                .taps = {},
            };
            for (auto index = std::uint64_t{}; index < taps; index++) {
                const auto reach = static_cast<std::int64_t>(index * options.dilation[which]);
                const auto from = static_cast<std::int64_t>(first) + options.padding[which] - reach;
                if (from % stride == 0) {
                    made.taps.push_back({.index = index, .offset = from / stride});
                }
            }

            return made;
        }

        auto positions_of_a_block(std::uint64_t terms, std::uint64_t positions, std::uint64_t row,
                                  std::uint64_t most) -> std::uint64_t {
            const auto wanted = std::min(std::max(elements_of_a_block / terms, fewest_positions), most);
            return std::min(wanted < row ? wanted : wanted / row * row, positions);
        }

        template <typename ValueType, typename TotalType>
        auto multiply(std::span<const ValueType> left, std::uint64_t left_step,
                      std::span<const ValueType> right, const std::array<std::uint64_t, 2>& right_steps,
                      std::span<TotalType> totals, const std::array<std::uint64_t, 2>& sizes,
                      std::uint64_t inner, const cpu::product_options& options, cpu::thread_pool& pool)
            -> void {
            const auto [rows, columns] = sizes;
            const auto left_extents = std::array{rows, inner};
            const auto left_strides = std::array{left_step, std::uint64_t{1}};
            const auto right_extents = std::array{inner, columns};
            const auto total_strides = std::array{columns, std::uint64_t{1}};
            const auto pair = cpu::factors{
                .left =
                    {
                        .dtype = cpu::dtype_of<ValueType>,
                        .extents = left_extents,
                        .strides = left_strides,
                        .bytes = std::as_bytes(left),
                    },
                .right =
                    {
                        .dtype = cpu::dtype_of<ValueType>,
                        .extents = right_extents,
                        .strides = right_steps,
                        .bytes = std::as_bytes(right),
                    },
            };
            const auto result = cpu::writable_view{
                .dtype = cpu::dtype_of<TotalType>,
                .extents = sizes,
                .strides = total_strides,
                .bytes = std::as_writable_bytes(totals),
            };
            cpu::multiply({&pair, 1}, result, options, pool);
        }

        template <typename TotalType> auto are_finite(std::span<const TotalType> totals) -> bool {
            auto others = std::uint32_t{};
            for (const auto total : totals) {
                others |= std::isfinite(total) ? 0U : 1U;
            }

            return others == 0;
        }

        template <typename ValueType, typename TotalType> class correlation {
          private:
            const cpu::product_options& m_options;
            cpu::thread_pool& m_pool;
            const cpu::view& m_slope;
            const cpu::operand<ValueType>& m_large;
            const cpu::writable_view& m_result;
            cpu::four_axes m_small_extents;
            cpu::four_axes m_large_extents;
            cpu::four_axes m_kernel;
            std::uint64_t m_groups;
            std::uint64_t m_made;
            std::uint64_t m_terms;
            phase m_phase;
            patches<ValueType> m_patches;
            cpu::layout m_channels;
            std::array<std::vector<cpu::range>, 2> m_inside;
            std::uint64_t m_at_once;
            std::uint64_t m_blocks;
            std::uint64_t m_parts_of_a_group;
            std::vector<ValueType> m_centres;

            [[nodiscard]] auto _positions_inside(std::size_t which) const -> std::vector<cpu::range> {
                return m_phase[which].taps | std::views::transform([&](const cpu::tap& tap) -> cpu::range {
                           return cpu::positions_inside(m_phase[which], tap, m_large_extents[which + 2]);
                       }) |
                       std::ranges::to<std::vector>();
            }

            [[nodiscard]] auto _parts_that_fit() const -> std::uint64_t {
                return m_groups >= most_parts_of_a_slope
                           ? 1
                           : std::clamp(most_totals_of_a_slope / (m_groups * m_made * m_terms),
                                        std::uint64_t{1}, std::min(m_blocks, most_parts_of_a_slope));
            }

            [[nodiscard]] auto _centre_of(std::uint64_t channel) const -> ValueType {
                const auto [pictures, channels, height, width] = m_large_extents;
                const auto& strides = m_large.strides;
                const auto pixels = pictures * height * width;
                const auto step = backend::parts(pixels, pixels_of_a_centre);
                auto sum = 0.0;
                auto largest = 0.0;
                auto taken = 0.0;
                for (auto pixel = std::uint64_t{}; pixel < pixels; pixel += step) {
                    const auto place = (pixel / width / height * strides[0]) + (channel * strides[1]) +
                                       (pixel / width % height * strides[2]) + (pixel % width * strides[3]);
                    const auto value = static_cast<double>(m_large.values[place]);
                    sum += value;
                    largest = std::max(largest, std::abs(value));
                    taken++;
                }
                if (largest == 0 || !std::isfinite(sum)) {
                    return {};
                }

                const auto unit = std::ilogb(largest) - digits_of_a_centre;
                return static_cast<ValueType>(
                    std::ldexp(std::nearbyint(std::ldexp(sum / taken, -unit)), unit));
            }

            template <typename WalkType>
            auto _for_each_output(std::span<double> sums, std::span<const TotalType> totals,
                                  const WalkType& walk) const -> void {
                cpu::in_parts(m_pool, m_made, backend::parts(cpu::elements_of_a_part, m_terms),
                              [&](std::uint64_t first, std::uint64_t count) -> void {
                                  for (auto output = first; output < first + count; output++) {
                                      const auto begin = output * m_terms;
                                      walk(output, sums.subspan(begin, m_terms),
                                           totals.subspan(begin, m_terms));
                                  }
                              });
            }

            auto _add_slopes_inside(std::uint64_t first, std::span<const ValueType> line,
                                    std::span<double> sums) const -> void {
                const auto& [rows_inside, columns_inside] = m_inside;
                const auto height = m_small_extents[2];
                const auto width = m_small_extents[3];
                const auto across = columns_inside.size();
                auto before = std::vector<double>(width + 1);
                auto of_a_row = std::vector<double>(across);
                for (auto done = std::uint64_t{}; done < line.size();) {
                    const auto row = (first + done) / width % height;
                    const auto column = (first + done) % width;
                    const auto length = std::min(width - column, line.size() - done);
                    for (auto i = std::uint64_t{}; i < width; i++) {
                        const auto is_here = i >= column && i < column + length;
                        before[i + 1] = before[i];
                        before[i + 1] += is_here ? static_cast<double>(line[done + i - column]) : 0.0;
                    }
                    for (auto tap = 0uz; tap < across; tap++) {
                        const auto [begin, end] = columns_inside[tap];
                        of_a_row[tap] = before[end] - before[begin];
                    }
                    for (auto down = 0uz; down < rows_inside.size(); down++) {
                        if (row >= rows_inside[down].begin && row < rows_inside[down].end) {
                            const auto taps = sums.subspan(down * across, across);
                            std::ranges::transform(taps, of_a_row, taps.begin(), std::plus{});
                        }
                    }
                    done += length;
                }
            }

            [[nodiscard]] auto _are_finite(std::span<const TotalType> totals) const -> bool {
                auto are_right = std::atomic<bool>{true};
                cpu::in_parts(m_pool, m_made, backend::parts(cpu::elements_of_a_part, m_terms),
                              [&](std::uint64_t first, std::uint64_t count) -> void {
                                  if (!are_finite(totals.subspan(first * m_terms, count * m_terms))) {
                                      are_right.store(false, std::memory_order_relaxed);
                                  }
                              });

                return are_right.load(std::memory_order_relaxed);
            }

            auto _correlate_part(std::uint64_t part, std::span<double> sums) const -> void {
                const auto group = part / m_parts_of_a_group;
                const auto taps = m_patches.taps();
                const auto held = hwy::AllocateAligned<ValueType>((m_terms + m_made) * m_at_once);
                const auto held_totals = hwy::AllocateAligned<TotalType>(sums.size());
                const auto totals = std::span{held_totals.get(), sums.size()};
                const auto is_centred = !m_centres.empty();
                auto slopes_inside = std::vector<double>(is_centred ? m_made * taps : 0);
                _for_each_output(sums, totals, [](std::uint64_t, std::span<double> own, auto) -> void {
                    std::ranges::fill(own, 0.0);
                });

                const auto positions = m_patches.positions();
                const auto blocks_of_a_part = backend::parts(m_blocks, m_parts_of_a_group);
                const auto begin = part % m_parts_of_a_group * blocks_of_a_part;
                for (auto block = begin; block < std::min(begin + blocks_of_a_part, m_blocks); block++) {
                    const auto first = block * m_at_once;
                    const auto count = std::min(m_at_once, positions - first);
                    const auto pixels = std::span{held.get(), m_terms * count};
                    const auto slopes = std::span{held.get() + (m_terms * m_at_once), m_made * count};
                    for (auto output = std::uint64_t{}; output < m_made; output++) {
                        cpu::read<ValueType>(m_slope, m_channels, 0,
                                             (((group * m_made) + output) * positions) + first,
                                             slopes.subspan(output * count, count));
                    }

                    const auto multiply_block = [&](std::span<const ValueType> centres) -> void {
                        m_patches.lay_out(group * m_kernel[1], m_kernel[1], centres, first, count, pixels,
                                          m_pool);
                        multiply<ValueType, TotalType>(slopes, count, pixels, {1, count}, totals,
                                                       {m_made, m_terms}, count, m_options, m_pool);
                    };
                    multiply_block(m_centres);
                    if (is_centred && !_are_finite(totals)) {
                        multiply_block({});
                    } else if (is_centred) {
                        _for_each_output(sums, totals, [&](std::uint64_t output, auto, auto) -> void {
                            _add_slopes_inside(first, slopes.subspan(output * count, count),
                                               std::span{slopes_inside}.subspan(output * taps, taps));
                        });
                    }
                    _for_each_output(
                        sums, totals,
                        [](std::uint64_t, std::span<double> own, std::span<const TotalType> found) -> void {
                            std::ranges::transform(own, found, own.begin(), std::plus{});
                        });
                }
                if (!is_centred) {
                    return;
                }

                _for_each_output(
                    sums, totals, [&](std::uint64_t output, std::span<double> own, auto) -> void {
                        const auto inside = std::span{slopes_inside}.subspan(output * taps, taps);
                        for (auto channel = std::uint64_t{}; channel < m_kernel[1]; channel++) {
                            const auto centre =
                                static_cast<double>(m_centres[(group * m_kernel[1]) + channel]);
                            const auto here = own.subspan(channel * taps, taps);
                            for (auto tap = 0uz; tap < here.size(); tap++) {
                                here[tap] += inside[tap] * centre;
                            }
                        }
                    });
            }

            auto _store(std::span<double> sums) const -> void {
                const auto onto = cpu::merged(m_result.extents, std::array{m_result.strides});
                const auto of_a_part = m_made * m_terms;
                const auto of_a_group = m_parts_of_a_group * of_a_part;
                cpu::in_parts(m_pool, m_groups * of_a_part, cpu::elements_of_a_part,
                              [&](std::uint64_t first, std::uint64_t count) -> void {
                                  for (auto done = std::uint64_t{}; done < count;) {
                                      const auto place = first + done;
                                      const auto within = place % of_a_part;
                                      const auto length = std::min(count - done, of_a_part - within);
                                      const auto parts =
                                          sums.subspan(place / of_a_part * of_a_group, of_a_group);
                                      const auto joined = parts.subspan(within, length);
                                      for (auto part = std::uint64_t{1}; part < m_parts_of_a_group; part++) {
                                          std::ranges::transform(
                                              joined, parts.subspan((part * of_a_part) + within, length),
                                              joined.begin(), std::plus{});
                                      }
                                      cpu::store<double>(joined, m_result, onto, 0, place);
                                      done += length;
                                  }
                              });
            }

          public:
            correlation(const nodes::convolve& node, std::span<const cpu::view> inputs,
                        const cpu::operand<ValueType>& large, const cpu::writable_view& result,
                        const cpu::product_options& options, cpu::thread_pool& pool)
                : m_options(options), m_pool(pool), m_slope(inputs[0]), m_large(large), m_result(result),
                  m_small_extents(cpu::four_of(inputs[0].extents)),
                  m_large_extents(cpu::four_of(inputs[1].extents)), m_kernel(cpu::four_of(result.extents)),
                  m_groups(node.options.groups), m_made(m_small_extents[1] / m_groups),
                  m_terms(m_kernel[1] * m_kernel[2] * m_kernel[3]),
                  m_phase{
                      reading_axis(node.options, 0, m_kernel[2], m_small_extents[2]),
                      reading_axis(node.options, 1, m_kernel[3], m_small_extents[3]),
                  },
                  m_patches(large, m_large_extents, m_phase),
                  m_channels(cpu::by_channels(m_small_extents, cpu::four_of(inputs[0].strides))),
                  m_inside{_positions_inside(0), _positions_inside(1)},
                  m_at_once(
                      positions_of_a_block(m_terms, m_patches.positions(), m_small_extents[3], most_terms)),
                  m_blocks(backend::parts(m_patches.positions(), m_at_once)),
                  m_parts_of_a_group(_parts_that_fit()) {
                if (std::same_as<TotalType, float> && !node.options.multiply_in) {
                    for (auto channel = std::uint64_t{}; channel < m_large_extents[1]; channel++) {
                        m_centres.push_back(_centre_of(channel));
                    }
                }
            }

            correlation(const correlation&) = delete;
            auto operator=(const correlation&) -> correlation& = delete;

            auto compute() const -> void {
                const auto of_a_part = m_made * m_terms;
                const auto parts = m_groups * m_parts_of_a_group;
                const auto held = hwy::AllocateAligned<double>(parts * of_a_part);
                const auto sums = std::span{held.get(), parts * of_a_part};
                const auto correlate_part = [&](std::uint64_t part) -> void {
                    _correlate_part(part, sums.subspan(part * of_a_part, of_a_part));
                };
                if (parts >= m_pool.threads()) {
                    m_pool.run(parts, correlate_part);
                } else {
                    for (auto part = std::uint64_t{}; part < parts; part++) {
                        correlate_part(part);
                    }
                }
                _store(sums);
            }
        };

        template <typename ValueType, typename TotalType> class convolution {
          private:
            using addend = std::conditional_t<std::floating_point<TotalType>, double, TotalType>;

            struct canvas {
                std::span<const ValueType> factors;
                std::span<const addend> bias;
                cpu::layout places;
                cpu::writable_view target;
                std::uint64_t taken;
                std::uint64_t made;
                std::uint64_t terms;
                std::uint64_t positions;
                std::uint64_t at_once;
                std::uint64_t blocks;
            };

            const nodes::convolve& m_node;
            std::span<const cpu::view> m_inputs;
            const cpu::writable_view& m_result;
            const cpu::product_options& m_options;
            cpu::thread_pool& m_pool;
            cpu::four_axes m_kernel;
            bool m_reads;

            [[nodiscard]] auto _factors_of(const cpu::operand<ValueType>& weight, const phase& phase,
                                           std::uint64_t taken, std::uint64_t made) const
                -> cpu::scratch<ValueType> {
                const auto& [rows, columns] = phase;
                const auto& strides = weight.strides;
                const auto lines = m_node.options.groups * made;
                const auto terms = taken * rows.taps.size() * columns.taps.size();
                auto held = hwy::AllocateAligned<ValueType>(lines * terms);
                const auto lay_out = [&](std::uint64_t first, std::uint64_t count) -> void {
                    auto place = first * terms;
                    for (auto line = first; line < first + count; line++) {
                        for (auto channel = std::uint64_t{}; channel < taken; channel++) {
                            const auto output = m_reads ? line : (line / made * taken) + channel;
                            const auto input = m_reads ? channel : line % made;
                            const auto corner = (output * strides[0]) + (input * strides[1]);
                            for (const auto& row : rows.taps) {
                                for (const auto& column : columns.taps) {
                                    held[place] = weight.values[corner + (row.index * strides[2]) +
                                                                (column.index * strides[3])];
                                    place++;
                                }
                            }
                        }
                    }
                };
                cpu::in_parts(m_pool, lines, std::max<std::uint64_t>(cpu::elements_of_a_part / terms, 1),
                              lay_out);
                return held;
            }

            [[nodiscard]] auto _places_of(const phase& phase) const -> cpu::layout {
                const auto& [rows, columns] = phase;
                const auto onto = cpu::four_of(m_result.extents);
                const auto strides = cpu::four_of(m_result.strides);

                return cpu::by_channels(
                    {onto[0], onto[1], rows.count, columns.count},
                    {strides[0], strides[1], strides[2] * rows.apart, strides[3] * columns.apart});
            }

            [[nodiscard]] auto _target_of(const phase& phase) const -> cpu::writable_view {
                const auto& [rows, columns] = phase;
                const auto corner =
                    (rows.first * m_result.strides[2]) + (columns.first * m_result.strides[3]);
                auto target = m_result;
                target.bytes = m_result.bytes.subspan(corner * ml::bits(m_result.dtype) / 8);

                return target;
            }

            [[nodiscard]] auto _is_dense(const cpu::operand<ValueType>& weight) const -> bool {
                const auto dense = backend::dense_strides(m_kernel);
                return m_reads && std::ranges::equal(weight.strides, dense);
            }

            template <typename SumType>
            static auto _store_block(const canvas& canvas, std::uint64_t group, std::uint64_t first,
                                     std::uint64_t count, std::span<SumType> sums) -> void {
                for (auto channel = std::uint64_t{}; channel < canvas.made; channel++) {
                    const auto line = (group * canvas.made) + channel;
                    const auto row = sums.subspan(channel * count, count);
                    if (!canvas.bias.empty()) {
                        const auto more = static_cast<SumType>(canvas.bias[line]);
                        std::ranges::transform(row, row.begin(), [=](SumType sum) -> SumType {
                            return static_cast<SumType>(sum + more);
                        });
                    }
                    cpu::store<SumType>(row, canvas.target, canvas.places, 0,
                                        (line * canvas.positions) + first);
                }
            }

            auto _paint_block(const patches<ValueType>& laid_out, const canvas& canvas,
                              std::uint64_t task) const -> void {
                const auto terms = canvas.terms;
                const auto made = canvas.made;
                const auto group = task / canvas.blocks;
                const auto first = task % canvas.blocks * canvas.at_once;
                const auto count = std::min(canvas.at_once, canvas.positions - first);
                const auto held = hwy::AllocateAligned<ValueType>(std::max<std::uint64_t>(terms * count, 1));
                const auto pixels = std::span{held.get(), terms * count};
                laid_out.lay_out(group * canvas.taken, canvas.taken, {}, first, count, pixels, m_pool);

                const auto held_totals = hwy::AllocateAligned<TotalType>(made * count);
                const auto totals = std::span{held_totals.get(), made * count};
                const auto add_terms = [&](std::uint64_t begin, std::uint64_t many) -> void {
                    multiply<ValueType, TotalType>(canvas.factors.subspan((group * made * terms) + begin),
                                                   terms, pixels.subspan(begin * count), {count, 1}, totals,
                                                   {made, count}, many, m_options, m_pool);
                };
                if (terms == 0) {
                    std::ranges::fill(totals, TotalType{});
                    _store_block(canvas, group, first, count, totals);
                } else if (!std::same_as<TotalType, float> || terms <= most_terms) {
                    add_terms(0, terms);
                    _store_block(canvas, group, first, count, totals);
                } else {
                    auto sums = std::vector<double>(made * count);
                    for (auto begin = std::uint64_t{}; begin < terms; begin += most_terms) {
                        add_terms(begin, std::min(terms - begin, most_terms));
                        std::ranges::transform(sums, totals, sums.begin(), std::plus{});
                    }
                    _store_block(canvas, group, first, count, std::span{sums});
                }
            }

            auto _paint(const phase& phase, const cpu::operand<ValueType>& source,
                        const cpu::operand<ValueType>& weight, std::span<const addend> bias) const -> void {
                const auto groups = std::uint64_t{m_node.options.groups};
                const auto from = cpu::four_of(m_inputs[0].extents);
                const auto taken = from[1] / groups;
                const auto made = m_result.extents[1] / groups;
                const auto laid_out = patches<ValueType>{source, from, phase};
                const auto positions = laid_out.positions();
                const auto terms = taken * laid_out.taps();

                auto held_factors = cpu::scratch<ValueType>{};
                auto factors = weight.values;
                if (terms > 0 && !_is_dense(weight)) {
                    held_factors = _factors_of(weight, phase, taken, made);
                    factors = {held_factors.get(), groups * made * terms};
                }

                const auto at_once = positions_of_a_block(std::max<std::uint64_t>(terms, 1), positions,
                                                          phase[1].count, positions);
                const auto canvas = convolution::canvas{
                    .factors = factors,
                    .bias = bias,
                    .places = _places_of(phase),
                    .target = _target_of(phase),
                    .taken = taken,
                    .made = made,
                    .terms = terms,
                    .positions = positions,
                    .at_once = at_once,
                    .blocks = backend::parts(positions, at_once),
                };
                const auto together =
                    std::max<std::uint64_t>(cpu::elements_of_a_part / ((terms + made) * at_once), 1);
                cpu::in_parts(m_pool, groups * canvas.blocks, together,
                              [&](std::uint64_t begin, std::uint64_t count) -> void {
                                  for (auto task = begin; task < begin + count; task++) {
                                      _paint_block(laid_out, canvas, task);
                                  }
                              });
            }

          public:
            convolution(const nodes::convolve& node, std::span<const cpu::view> inputs,
                        const cpu::writable_view& result, const cpu::product_options& options,
                        cpu::thread_pool& pool)
                : m_node(node), m_inputs(inputs), m_result(result), m_options(options), m_pool(pool),
                  m_kernel(cpu::four_of(inputs[1].extents)), m_reads(node.target == nodes::role::result) {}

            auto compute(const cpu::operand<ValueType>& one, const cpu::operand<ValueType>& other) const
                -> void {
                auto bias = std::vector<addend>{};
                if (m_inputs.size() > 2) {
                    const auto layout = cpu::merged(m_inputs[2].extents, std::array{m_inputs[2].strides});
                    bias.resize(backend::elements(m_inputs[2].extents));
                    cpu::read<addend>(m_inputs[2], layout, 0, 0, bias);
                }

                const auto& options = m_node.options;
                const auto rows = m_result.extents[2];
                const auto columns = m_result.extents[3];
                if (m_reads) {
                    const auto whole = std::array{
                        reading_axis(options, 0, m_kernel[2], rows),
                        reading_axis(options, 1, m_kernel[3], columns),
                    };
                    _paint(whole, one, other, bias);
                    return;
                }

                const auto phases_down = std::min<std::uint64_t>(options.stride[0], rows);
                const auto phases_across = std::min<std::uint64_t>(options.stride[1], columns);
                for (auto each = std::uint64_t{}; each < phases_down * phases_across; each++) {
                    const auto of_the_stride = std::array{
                        painting_axis(options, 0, m_kernel[2], rows, each / phases_across),
                        painting_axis(options, 1, m_kernel[3], columns, each % phases_across),
                    };
                    _paint(of_the_stride, one, other, bias);
                }
            }
        };

        struct number_format {
            std::int32_t digits;
            std::int32_t lowest_unit;
            std::optional<std::int32_t> top;
            double largest{std::numeric_limits<double>::infinity()};
        };

        auto format_of(ml::dtype narrow) -> number_format {
            switch (narrow) {
            case ml::dtype::float16:
                return {.digits = 10, .lowest_unit = -24, .top = 14};
            case ml::dtype::float8_e5m2:
                return {.digits = 2, .lowest_unit = -16, .top = 14};
            case ml::dtype::float8_e4m3:
                return {.digits = 3, .lowest_unit = -9, .top = 7};
            case ml::dtype::int8:
                return {.digits = 7, .lowest_unit = 0, .top = 6, .largest = 127};
            default:
                return {.digits = 7, .lowest_unit = -133, .top = std::nullopt};
            }
        }

        auto rounded_to(const number_format& format, std::int32_t power, float value) -> float {
            if (value == 0 || !std::isfinite(value)) {
                return value;
            }

            const auto scaled = std::ldexp(static_cast<double>(value), power);
            const auto unit = std::max(std::ilogb(scaled) - format.digits, format.lowest_unit);
            const auto nearest = std::ldexp(std::nearbyint(std::ldexp(scaled, -unit)), unit);
            const auto held = std::clamp(nearest, -format.largest, format.largest);
            return static_cast<float>(std::ldexp(held, -power));
        }

        struct narrowed {
            cpu::operand<float> operand;
            bool is_finite;
        };

        auto narrowed_through(ml::dtype narrow, const cpu::view& view, cpu::thread_pool& pool) -> narrowed {
            const auto count = backend::elements(view.extents);
            const auto layout = cpu::merged(view.extents, std::array{view.strides});
            auto held = hwy::AllocateAligned<float>(count);
            const auto values = std::span{held.get(), count};
            const auto block_of = [&](std::uint64_t block) -> std::span<float> {
                const auto first = block * cpu::most_at_once;
                return values.subspan(first, std::min<std::uint64_t>(count - first, cpu::most_at_once));
            };
            const auto blocks = backend::parts(count, cpu::most_at_once);
            auto largest = std::vector<float>(blocks);
            pool.run(blocks, [&](std::uint64_t block) -> void {
                const auto numbers = block_of(block);
                cpu::read<float>(view, layout, 0, block * cpu::most_at_once, numbers);
                for (const auto number : numbers) {
                    const auto size = std::abs(number);
                    largest[block] = std::isnan(size) || size > largest[block] ? size : largest[block];
                }
            });

            const auto is_finite =
                std::ranges::all_of(largest, [](float value) -> bool { return std::isfinite(value); });
            const auto format = format_of(narrow);
            if (format.top && !is_finite) {
                std::ranges::fill(values, std::numeric_limits<float>::quiet_NaN());
            } else {
                const auto top = std::ranges::max(largest);
                const auto power = format.top && top > 0 ? *format.top - std::ilogb(top) : 0;
                pool.run(blocks, [&](std::uint64_t block) -> void {
                    const auto numbers = block_of(block);
                    std::ranges::transform(numbers, numbers.begin(), [&](float value) -> float {
                        return rounded_to(format, power, value);
                    });
                });
            }

            return {
                .operand =
                    {
                        .held = std::move(held),
                        .values = values,
                        .strides = std::ranges::to<std::vector>(backend::dense_strides(view.extents)),
                    },
                .is_finite = is_finite,
            };
        }

        template <typename ValueType, typename TotalType>
        auto convolve_in(const nodes::convolve& node, std::span<const cpu::view> inputs,
                         const cpu::writable_view& result, const cpu::product_options& options,
                         cpu::thread_pool& pool) -> void {
            const auto one = cpu::operand_of<ValueType>(inputs[0], pool);
            const auto other = cpu::operand_of<ValueType>(inputs[1], pool);
            if (node.target != nodes::role::second) {
                convolution<ValueType, TotalType>{node, inputs, result, options, pool}.compute(one, other);
            } else if constexpr (std::floating_point<ValueType>) {
                correlation<ValueType, TotalType>{node, inputs, other, result, options, pool}.compute();
            }
        }

        auto convolve_floats(const nodes::convolve& node, std::span<const cpu::view> inputs,
                             const cpu::writable_view& result, const cpu::product_options& options,
                             cpu::thread_pool& pool) -> void {
            if (options.sums == cpu::sums::in_float64) {
                convolve_in<float, double>(node, inputs, result, options, pool);
            } else {
                convolve_in<float, float>(node, inputs, result, options, pool);
            }
        }

        auto convolve_narrowed(const nodes::convolve& node, ml::dtype narrow,
                               std::span<const cpu::view> inputs, const cpu::writable_view& result,
                               const cpu::product_options& options, cpu::thread_pool& pool) -> void {
            const auto operands = std::array{
                narrowed_through(narrow, inputs[0], pool),
                narrowed_through(narrow, inputs[1], pool),
            };
            if (narrow == ml::dtype::int8 && !std::ranges::all_of(operands, &narrowed::is_finite)) {
                const auto no_number = std::array{std::numeric_limits<float>::quiet_NaN()};
                const auto nowhere = std::vector<std::uint64_t>(result.extents.size());
                const auto spread = cpu::view{
                    .dtype = ml::dtype::float32,
                    .extents = result.extents,
                    .strides = nowhere,
                    .bytes = std::as_bytes(std::span{no_number}),
                };
                cpu::compute(nodes::convert{}, std::array{spread}, result, pool);
                return;
            }

            auto rounded = std::ranges::to<std::vector>(inputs);
            for (auto input = 0uz; input < operands.size(); input++) {
                rounded[input].dtype = ml::dtype::float32;
                rounded[input].strides = operands[input].operand.strides;
                rounded[input].bytes = std::as_bytes(operands[input].operand.values);
            }
            convolve_floats(node, rounded, result, options, pool);
        }
    } // namespace

    auto compute(const nodes::convolve& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, const cpu::product_options& options,
                 cpu::thread_pool& pool) -> void {
        const auto guard = cpu::blocking_signals{};
        if (const auto narrow = node.options.multiply_in) {
            convolve_narrowed(node, *narrow, inputs, result, options, pool);
            return;
        }

        switch (inputs.front().dtype) {
        case ml::dtype::float64:
            convolve_in<double, double>(node, inputs, result, options, pool);
            break;
        case ml::dtype::int8:
            convolve_in<std::int8_t, std::uint32_t>(node, inputs, result, options, pool);
            break;
        case ml::dtype::uint8:
            convolve_in<std::uint8_t, std::uint32_t>(node, inputs, result, options, pool);
            break;
        default:
            convolve_floats(node, inputs, result, options, pool);
        }
    }
} // namespace rei::ml::backend::cpu
