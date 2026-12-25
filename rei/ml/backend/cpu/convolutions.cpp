#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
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
#include "rei/ml/backend/cpu/products.hpp"
#include "rei/ml/backend/cpu/rows.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/cpu/types.hpp"
#include "rei/ml/backend/cpu/values.hpp"
#include "rei/ml/backend/cpu/views.hpp"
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

        struct tap {
            std::uint64_t index;
            std::int64_t offset;
        };

        struct axis {
            std::uint64_t first;
            std::uint64_t apart;
            std::uint64_t count;
            std::uint64_t step;
            std::vector<tap> taps;
        };

        using phase = std::array<axis, 2>;
        using extents = std::array<std::uint64_t, 4>;

        auto extents_of(const auto& view) -> extents {
            return {view.extents[0], view.extents[1], view.extents[2], view.extents[3]};
        }

        constexpr auto parts(std::uint64_t whole, std::uint64_t part) noexcept -> std::uint64_t {
            return (whole + part - 1) / part;
        }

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
                .count = parts(pixels - first, options.stride[which]),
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

        template <typename ValueType> class patches {
          private:
            const cpu::operand<ValueType>& m_source;
            extents m_extents;
            const phase& m_phase;

            static auto _first_inside(std::int64_t offset, std::uint64_t step) noexcept -> std::uint64_t {
                return offset >= 0 ? 0 : parts(static_cast<std::uint64_t>(-offset), step);
            }

            auto _lay_out_line(std::uint64_t channel, const tap& down, const tap& across, ValueType centre,
                               std::uint64_t first, std::span<ValueType> into) const -> void {
                const auto& [rows, columns] = m_phase;
                const auto [pictures, channels, height, width] = m_extents;
                const auto& strides = m_source.strides;
                const auto along = columns.step * strides[3];
                const auto outside = static_cast<ValueType>(ValueType{} - centre);
                const auto beyond = across.offset - static_cast<std::int64_t>(width);
                const auto inside = std::min(_first_inside(across.offset, columns.step), columns.count);
                const auto end = std::clamp(_first_inside(beyond, columns.step), inside, columns.count);
                for (auto done = std::uint64_t{}; done < into.size();) {
                    const auto position = first + done;
                    const auto column = position % columns.count;
                    const auto row = position / columns.count % rows.count;
                    const auto picture = position / columns.count / rows.count;
                    const auto length = std::min(columns.count - column, into.size() - done);
                    const auto segment = into.subspan(done, length);
                    done += length;

                    const auto from_row = static_cast<std::int64_t>(row * rows.step) + down.offset;
                    if (from_row < 0 || std::cmp_greater_equal(from_row, height)) {
                        std::ranges::fill(segment, outside);
                        continue;
                    }

                    const auto begins = std::clamp(inside, column, column + length) - column;
                    const auto ends = std::clamp(end, column, column + length) - column;
                    std::ranges::fill(segment.first(begins), outside);
                    std::ranges::fill(segment.subspan(ends), outside);
                    if (begins == ends) {
                        continue;
                    }
                    const auto from_column = ((column + begins) * columns.step) + across.offset;
                    const auto place = (picture * strides[0]) + (channel * strides[1]) +
                                       (static_cast<std::uint64_t>(from_row) * strides[2]) +
                                       (from_column * strides[3]);
                    const auto from = m_source.values.subspan(place);
                    if (along == 1 && centre == 0) {
                        std::ranges::copy(from.first(ends - begins), segment.subspan(begins).begin());
                        continue;
                    }
                    for (auto i = std::uint64_t{}; i < ends - begins; i++) {
                        segment[begins + i] = static_cast<ValueType>(from[i * along] - centre);
                    }
                }
            }

          public:
            patches(const cpu::operand<ValueType>& source, const extents& extents, const phase& phase)
                : m_source(source), m_extents(extents), m_phase(phase) {}

            [[nodiscard]] auto positions() const noexcept -> std::uint64_t {
                return m_extents[0] * m_phase[0].count * m_phase[1].count;
            }
            [[nodiscard]] auto taps() const noexcept -> std::uint64_t {
                return m_phase[0].taps.size() * m_phase[1].taps.size();
            }

            auto lay_out(std::uint64_t first_channel, std::uint64_t channels,
                         std::span<const ValueType> centres, std::uint64_t first, std::uint64_t count,
                         std::span<ValueType> into, cpu::thread_pool& pool) const -> void {
                const auto& [rows, columns] = m_phase;
                const auto together = std::max<std::uint64_t>(cpu::elements_of_a_part / count, 1);
                cpu::in_parts(
                    pool, channels * taps(), together, [&](std::uint64_t begin, std::uint64_t lines) -> void {
                        for (auto line = begin; line < begin + lines; line++) {
                            const auto channel = first_channel + (line / taps());
                            _lay_out_line(channel, rows.taps[line / columns.taps.size() % rows.taps.size()],
                                          columns.taps[line % columns.taps.size()],
                                          centres.empty() ? ValueType{} : centres[channel], first,
                                          into.subspan(line * count, count));
                        }
                    });
            }
        };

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

        template <typename ValueType, typename TotalType> class convolution {
          private:
            using addend = std::conditional_t<std::floating_point<TotalType>, double, TotalType>;

            const nodes::convolve& m_node;
            std::span<const cpu::view> m_inputs;
            const cpu::writable_view& m_result;
            const cpu::product_options& m_options;
            cpu::thread_pool& m_pool;
            extents m_kernel;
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

            auto _paint(const phase& phase, const cpu::operand<ValueType>& source,
                        const cpu::operand<ValueType>& weight, std::span<const addend> bias) const -> void {
                const auto& [rows, columns] = phase;
                const auto groups = std::uint64_t{m_node.options.groups};
                const auto from = extents_of(m_inputs[0]);
                const auto onto = extents_of(m_result);
                const auto taken = from[1] / groups;
                const auto made = onto[1] / groups;
                const auto laid_out = patches<ValueType>{source, from, phase};
                const auto positions = laid_out.positions();
                const auto terms = taken * laid_out.taps();

                const auto dense = std::array{
                    m_kernel[1] * m_kernel[2] * m_kernel[3],
                    m_kernel[2] * m_kernel[3],
                    m_kernel[3],
                    std::uint64_t{1},
                };
                auto held_factors = cpu::scratch<ValueType>{};
                auto factors = weight.values;
                if (terms > 0 && (!m_reads || !std::ranges::equal(weight.strides, dense))) {
                    held_factors = _factors_of(weight, phase, taken, made);
                    factors = {held_factors.get(), groups * made * terms};
                }

                const auto strides = m_result.strides;
                const auto steps = std::array{
                    strides[1],
                    strides[0],
                    strides[2] * rows.apart,
                    strides[3] * columns.apart,
                };
                const auto places = cpu::merged(std::array{onto[1], onto[0], rows.count, columns.count},
                                                std::array{std::span<const std::uint64_t>{steps}});
                auto target = m_result;
                target.bytes =
                    m_result.bytes.subspan(((rows.first * strides[2]) + (columns.first * strides[3])) *
                                           ml::bits(m_result.dtype) / 8);

                const auto at_once = positions_of_a_block(std::max<std::uint64_t>(terms, 1), positions,
                                                          columns.count, positions);
                const auto blocks = parts(positions, at_once);
                const auto paint_block = [&](std::uint64_t task) -> void {
                    const auto group = task / blocks;
                    const auto first = task % blocks * at_once;
                    const auto count = std::min(at_once, positions - first);
                    const auto totals_of_a_block = made * count;
                    const auto held =
                        hwy::AllocateAligned<ValueType>(std::max<std::uint64_t>(terms * count, 1));
                    const auto pixels = std::span{held.get(), terms * count};
                    laid_out.lay_out(group * taken, taken, {}, first, count, pixels, m_pool);

                    const auto held_totals = hwy::AllocateAligned<TotalType>(totals_of_a_block);
                    const auto totals = std::span{held_totals.get(), totals_of_a_block};
                    const auto finish = [&]<typename SumType>(std::span<SumType> sums) -> void {
                        for (auto channel = std::uint64_t{}; channel < made; channel++) {
                            const auto line = (group * made) + channel;
                            const auto row = sums.subspan(channel * count, count);
                            if (!bias.empty()) {
                                const auto more = static_cast<SumType>(bias[line]);
                                std::ranges::transform(row, row.begin(), [=](SumType sum) -> SumType {
                                    return static_cast<SumType>(sum + more);
                                });
                            }
                            cpu::store<SumType>(row, target, places, 0, (line * positions) + first);
                        }
                    };
                    const auto add_terms = [&](std::uint64_t begin, std::uint64_t many) -> void {
                        multiply<ValueType, TotalType>(factors.subspan((group * made * terms) + begin), terms,
                                                       pixels.subspan(begin * count), {count, 1}, totals,
                                                       {made, count}, many, m_options, m_pool);
                    };
                    if (terms == 0) {
                        std::ranges::fill(totals, TotalType{});
                        finish(totals);
                    } else if (!std::same_as<TotalType, float> || terms <= most_terms) {
                        add_terms(0, terms);
                        finish(totals);
                    } else {
                        auto sums = std::vector<double>(totals_of_a_block);
                        for (auto begin = std::uint64_t{}; begin < terms; begin += most_terms) {
                            add_terms(begin, std::min(terms - begin, most_terms));
                            std::ranges::transform(sums, totals, sums.begin(), std::plus{});
                        }
                        finish(std::span{sums});
                    }
                };
                const auto together =
                    std::max<std::uint64_t>(cpu::elements_of_a_part / ((terms + made) * at_once), 1);
                cpu::in_parts(m_pool, groups * blocks, together,
                              [&](std::uint64_t begin, std::uint64_t count) -> void {
                                  for (auto task = begin; task < begin + count; task++) {
                                      paint_block(task);
                                  }
                              });
            }

            [[nodiscard]] auto _centres_of(const cpu::operand<ValueType>& large) const
                -> std::vector<ValueType> {
                const auto [pictures, channels, height, width] = extents_of(m_inputs[1]);
                const auto pixels = pictures * height * width;
                const auto step = parts(pixels, pixels_of_a_centre);
                auto centres = std::vector<ValueType>(channels);
                for (auto channel = std::uint64_t{}; channel < channels; channel++) {
                    auto sum = 0.0;
                    auto largest = 0.0;
                    auto taken = 0.0;
                    for (auto pixel = std::uint64_t{}; pixel < pixels; pixel += step) {
                        const auto place =
                            (pixel / width / height * large.strides[0]) + (channel * large.strides[1]) +
                            (pixel / width % height * large.strides[2]) + (pixel % width * large.strides[3]);
                        const auto value = static_cast<double>(large.values[place]);
                        sum += value;
                        largest = std::max(largest, std::abs(value));
                        taken++;
                    }
                    if (largest > 0 && std::isfinite(sum)) {
                        const auto unit = std::ilogb(largest) - digits_of_a_centre;
                        centres[channel] = static_cast<ValueType>(
                            std::ldexp(std::nearbyint(std::ldexp(sum / taken, -unit)), unit));
                    }
                }

                return centres;
            }

            auto _correlate(const cpu::operand<ValueType>& large) const -> void {
                const auto& options = m_node.options;
                const auto groups = std::uint64_t{options.groups};
                const auto small = extents_of(m_inputs[0]);
                const auto made = small[1] / groups;
                const auto phase = std::array{
                    reading_axis(options, 0, m_kernel[2], small[2]),
                    reading_axis(options, 1, m_kernel[3], small[3]),
                };
                const auto laid_out = patches<ValueType>{large, extents_of(m_inputs[1]), phase};
                const auto positions = laid_out.positions();
                const auto terms = m_kernel[1] * m_kernel[2] * m_kernel[3];
                const auto steps = std::array{
                    m_inputs[0].strides[1],
                    m_inputs[0].strides[0],
                    m_inputs[0].strides[2],
                    m_inputs[0].strides[3],
                };
                const auto places = cpu::merged(std::array{small[1], small[0], small[2], small[3]},
                                                std::array{std::span<const std::uint64_t>{steps}});

                const auto at_once = positions_of_a_block(terms, positions, small[3], most_terms);
                const auto blocks = parts(positions, at_once);
                const auto sums_of_a_part = made * terms;
                const auto parts_of_a_group =
                    groups >= most_parts_of_a_slope
                        ? 1
                        : std::clamp(most_totals_of_a_slope / (groups * sums_of_a_part), std::uint64_t{1},
                                     std::min(blocks, most_parts_of_a_slope));
                const auto blocks_of_a_part = parts(blocks, parts_of_a_group);
                const auto held_sums =
                    hwy::AllocateAligned<double>(groups * parts_of_a_group * sums_of_a_part);
                const auto sums = std::span{held_sums.get(), groups * parts_of_a_group * sums_of_a_part};
                const auto is_centred = std::same_as<TotalType, float> && !options.multiply_in.has_value();
                const auto centres = is_centred ? _centres_of(large) : std::vector<ValueType>{};
                const auto correlate_part = [&](std::uint64_t part) -> void {
                    const auto group = part / parts_of_a_group;
                    const auto own = sums.subspan(part * sums_of_a_part, sums_of_a_part);
                    std::ranges::fill(own, 0.0);
                    const auto held = hwy::AllocateAligned<ValueType>((terms + made) * at_once);
                    const auto held_totals = hwy::AllocateAligned<TotalType>(sums_of_a_part);
                    const auto totals = std::span{held_totals.get(), sums_of_a_part};
                    auto taken_out = std::vector<double>(made);
                    auto of_a_block = std::vector<double>(made);
                    const auto begin = part % parts_of_a_group * blocks_of_a_part;
                    for (auto block = begin; block < std::min(begin + blocks_of_a_part, blocks); block++) {
                        const auto first = block * at_once;
                        const auto count = std::min(at_once, positions - first);
                        const auto pixels = std::span{held.get(), terms * count};
                        const auto slopes = std::span{held.get() + (terms * at_once), made * count};
                        for (auto output = std::uint64_t{}; output < made; output++) {
                            const auto line = slopes.subspan(output * count, count);
                            cpu::read<ValueType>(m_inputs[0], places, 0,
                                                 (((group * made) + output) * positions) + first, line);
                            of_a_block[output] =
                                is_centred ? std::accumulate(line.begin(), line.end(), 0.0) : 0;
                        }
                        const auto multiply_block = [&](std::span<const ValueType> taken) -> bool {
                            laid_out.lay_out(group * m_kernel[1], m_kernel[1], taken, first, count, pixels,
                                             m_pool);
                            multiply<ValueType, TotalType>(slopes, count, pixels, {1, count}, totals,
                                                           {made, terms}, count, m_options, m_pool);
                            return std::ranges::all_of(
                                totals, [](TotalType total) -> bool { return std::isfinite(total); });
                        };
                        if (is_centred && multiply_block(centres)) {
                            std::ranges::transform(taken_out, of_a_block, taken_out.begin(), std::plus{});
                        } else {
                            multiply_block({});
                        }
                        std::ranges::transform(own, totals, own.begin(), std::plus{});
                    }
                    for (auto place = std::uint64_t{}; is_centred && place < sums_of_a_part; place++) {
                        const auto channel = (group * m_kernel[1]) + (place % terms / laid_out.taps());
                        own[place] += taken_out[place / terms] * static_cast<double>(centres[channel]);
                    }
                };
                m_pool.run(groups * parts_of_a_group, correlate_part);

                const auto onto = cpu::merged(m_result.extents, std::array{m_result.strides});
                cpu::in_parts(
                    m_pool, groups * sums_of_a_part, cpu::elements_of_a_part,
                    [&](std::uint64_t first, std::uint64_t count) -> void {
                        for (auto done = std::uint64_t{}; done < count;) {
                            const auto place = first + done;
                            const auto group = place / sums_of_a_part;
                            const auto within = place % sums_of_a_part;
                            const auto length = std::min(count - done, sums_of_a_part - within);
                            const auto of_the_group = sums.subspan(group * parts_of_a_group * sums_of_a_part,
                                                                   parts_of_a_group * sums_of_a_part);
                            const auto joined = of_the_group.subspan(within, length);
                            for (auto part = std::uint64_t{1}; part < parts_of_a_group; part++) {
                                std::ranges::transform(
                                    joined, of_the_group.subspan((part * sums_of_a_part) + within, length),
                                    joined.begin(), std::plus{});
                            }
                            cpu::store<double>(joined, m_result, onto, 0, place);
                            done += length;
                        }
                    });
            }

          public:
            convolution(const nodes::convolve& node, std::span<const cpu::view> inputs,
                        const cpu::writable_view& result, const cpu::product_options& options,
                        cpu::thread_pool& pool)
                : m_node(node), m_inputs(inputs), m_result(result), m_options(options), m_pool(pool),
                  m_kernel(node.target == nodes::role::second ? extents_of(result) : extents_of(inputs[1])),
                  m_reads(node.target == nodes::role::result) {}

            auto compute(const cpu::operand<ValueType>& one, const cpu::operand<ValueType>& other) const
                -> void {
                if (m_node.target == nodes::role::second) {
                    if constexpr (std::floating_point<ValueType>) {
                        _correlate(other);
                    }
                    return;
                }

                auto bias = std::vector<addend>{};
                if (m_inputs.size() > 2) {
                    const auto layout = cpu::merged(m_inputs[2].extents, std::array{m_inputs[2].strides});
                    bias.resize(cpu::elements(m_inputs[2].extents));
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
            const auto count = cpu::elements(view.extents);
            const auto layout = cpu::merged(view.extents, std::array{view.strides});
            auto held = hwy::AllocateAligned<float>(count);
            const auto values = std::span{held.get(), count};
            const auto block_of = [&](std::uint64_t block) -> std::span<float> {
                const auto first = block * cpu::most_at_once;
                return values.subspan(first, std::min<std::uint64_t>(count - first, cpu::most_at_once));
            };
            const auto blocks = parts(count, cpu::most_at_once);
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

            auto strides = std::vector<std::uint64_t>(view.extents.size());
            auto stride = std::uint64_t{1};
            for (auto axis = strides.size(); axis > 0; axis--) {
                strides[axis - 1] = stride;
                stride *= view.extents[axis - 1];
            }
            return {
                .operand = {.held = std::move(held), .values = values, .strides = std::move(strides)},
                .is_finite = is_finite,
            };
        }

        template <typename ValueType, typename TotalType>
        auto convolve_in(const nodes::convolve& node, std::span<const cpu::view> inputs,
                         const cpu::writable_view& result, const cpu::product_options& options,
                         cpu::thread_pool& pool) -> void {
            const auto one = cpu::operand_of<ValueType>(inputs[0], pool);
            const auto other = cpu::operand_of<ValueType>(inputs[1], pool);
            convolution<ValueType, TotalType>{node, inputs, result, options, pool}.compute(one, other);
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

    auto compute(const nodes::convolve& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
        cpu::compute(node, inputs, result, cpu::product_options{}, pool);
    }
} // namespace rei::ml::backend::cpu
