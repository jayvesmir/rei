#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <span>
#include <vector>

#include "rei/ml/backend/cpu/conversions.hpp"
#include "rei/ml/backend/cpu/layouts.hpp"
#include "rei/ml/backend/cpu/rows.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/cpu/types.hpp"
#include "rei/ml/backend/cpu/values.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/detail/threefry.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::cpu {
    namespace {
        constexpr auto numbers_of_a_draw = 2uz;

        constexpr auto logarithm = std::array{
            1.16992474F,   -0.416255981F,  0.191343963F,  -0.0976869836F,
            0.0522617064F, -0.0291830543F, 0.0204903465F, -0.0123706432F,
        };
        constexpr auto centre = std::array{
            2.21791959F,     0.23928301F,      -0.00346882478F,  -0.000480987743F,
            6.78254146e-05F, -2.05909487e-06F, -3.91131238e-07F, 3.81981309e-08F,
        };
        constexpr auto tail = std::array{
            5.03539705F,      0.132769704F,  -0.00163078925F,  3.89628258e-05F,
            -1.22604422e-06F, 4.396097e-08F, -5.57591695e-10F, -2.937596e-11F,
        };

        template <typename WordType>
        auto copy_range(std::span<const WordType> from, std::span<WordType> into, const cpu::layout& layout,
                        std::uint64_t first, std::uint64_t count) -> void {
            const auto onto = layout.strides[0][layout.rank - 1];
            const auto along = layout.strides[1][layout.rank - 1];
            cpu::for_each_run(layout, std::array{0uz, 1uz}, first, count,
                              [&](const std::array<std::uint64_t, 2>& places,
                                  [[maybe_unused]] std::uint64_t done, std::uint64_t length) -> void {
                                  const auto [place, source] = places;
                                  if (onto == 1 && along == 1) {
                                      std::ranges::copy(from.subspan(source, length),
                                                        into.subspan(place).begin());
                                  } else if (onto == 1 && along == 0) {
                                      std::ranges::fill(into.subspan(place, length), from[source]);
                                  } else {
                                      for (auto i = std::uint64_t{}; i < length; i++) {
                                          into[place + (i * onto)] = from[source + (i * along)];
                                      }
                                  }
                              });
        }

        auto rows_of(const cpu::view& indices) -> std::vector<std::uint32_t> {
            const auto layout = cpu::merged(indices.extents, std::array{indices.strides});
            auto rows = std::vector<std::uint32_t>(backend::elements(indices.extents));
            cpu::read<std::uint32_t>(indices, layout, 0, 0, rows);

            return rows;
        }

        auto rows_of_a_part(std::uint64_t width) noexcept -> std::uint64_t {
            return std::max(cpu::elements_of_a_part / width, std::uint64_t{1});
        }

        auto look_up(const cpu::view& table, const cpu::view& indices, const cpu::writable_view& result,
                     cpu::thread_pool& pool) -> void {
            const auto rank = indices.extents.size();
            const auto extents = table.extents.subspan(1);
            const auto places = cpu::merged(indices.extents, std::array{result.strides.first(rank)});
            const auto row =
                cpu::merged(extents, std::array{result.strides.subspan(rank), table.strides.subspan(1)});
            auto zeros = row;
            zeros.strides[1].fill(0);

            const auto stride = places.strides[0][places.rank - 1];
            const auto width = backend::elements(extents);
            const auto wanted = rows_of(indices);
            cpu::in_words_of(table.dtype, [&]<typename WordType> -> void {
                static constexpr auto zero = std::array<WordType, 1>{};
                const auto from = cpu::elements_in<WordType>(table.bytes);
                const auto into = cpu::elements_in<WordType>(result.bytes);
                const auto copy_row = [&](std::uint32_t index, std::uint64_t place) -> void {
                    const auto onto = into.subspan(place);
                    if (index < table.extents[0]) {
                        copy_range(from.subspan(index * table.strides[0]), onto, row, 0, width);
                    } else {
                        copy_range(std::span<const WordType>{zero}, onto, zeros, 0, width);
                    }
                };
                const auto copy_rows = [&](std::uint64_t first, std::uint64_t count) -> void {
                    cpu::for_each_run(
                        places, 0, first, count,
                        [&](std::uint64_t place, std::uint64_t done, std::uint64_t length) -> void {
                            for (auto i = std::uint64_t{}; i < length; i++) {
                                copy_row(wanted[first + done + i], place + (i * stride));
                            }
                        });
                };
                cpu::in_parts(pool, wanted.size(), rows_of_a_part(width), copy_rows);
            });
        }

        auto add_rows(const cpu::view& slopes, const cpu::view& indices, const cpu::writable_view& result,
                      cpu::thread_pool& pool) -> void {
            const auto rows = result.extents[0];
            const auto width = backend::elements(result.extents.subspan(1));
            const auto wanted = rows_of(indices);
            auto begins = std::vector<std::uint64_t>(rows + 1);
            for (const auto row : wanted) {
                if (row < rows) {
                    begins[row + 1]++;
                }
            }
            std::partial_sum(begins.begin(), begins.end(), begins.begin());

            auto places = std::vector<std::uint64_t>(begins.back());
            auto next = begins;
            for (auto place = 0uz; place < wanted.size(); place++) {
                if (wanted[place] < rows) {
                    places[next[wanted[place]]++] = place;
                }
            }

            const auto given = cpu::merged(slopes.extents, std::array{slopes.strides});
            const auto made = cpu::merged(result.extents, std::array{result.strides});

            cpu::in_type_of(slopes.dtype, [&]<typename ValueType> -> void {
                const auto add_up = [&](std::uint64_t first, std::uint64_t count) -> void {
                    auto shares = std::vector<ValueType>(width);
                    auto totals = std::vector<double>(width);
                    for (auto row = first; row < first + count; row++) {
                        std::ranges::fill(totals, 0.0);
                        for (auto i = begins[row]; i < begins[row + 1]; i++) {
                            cpu::read<ValueType>(slopes, given, 0, places[i] * width, shares);
                            std::ranges::transform(totals, shares, totals.begin(), std::plus{});
                        }
                        cpu::store<double>(totals, result, made, 0, row * width);
                    }
                };
                cpu::in_parts(pool, rows, rows_of_a_part(width), add_up);
            });
        }

        auto digits_of(ml::dtype dtype) noexcept -> std::uint32_t {
            switch (dtype) {
            case ml::dtype::float16:
                return 11;
            case ml::dtype::bfloat16:
                return 8;
            default:
                return 24;
            }
        }

        auto horner(float value, std::span<const float> factors) noexcept -> float {
            auto total = factors.back();
            for (auto i = factors.size() - 1; i > 0; i--) {
                const auto product = total * value;
                total = product + factors[i - 1];
            }

            return total;
        }

        // The inverse of the normal distribution, by M. Giles ("Approximating the erfinv function", 2011,
        // GPU Computing Gems Jade Edition, https://people.maths.ox.ac.uk/gilesm/codes/erfinv), with
        // polynomials fitted for rei.
        auto normal_number(std::uint32_t word) noexcept -> float {
            const auto twice = (word << 1U) | 1U;
            const auto share = static_cast<float>(twice) * 0x1p-32F;
            const auto apart = static_cast<float>(~twice) * 0x1p-32F;
            const auto below = share * (2.0F - share);
            const auto bits = std::bit_cast<std::uint32_t>(below);
            const auto exponent = static_cast<float>(static_cast<std::int32_t>(bits >> 23U) - 127);
            const auto part = std::bit_cast<float>((bits & 0x7FFFFFU) | 0x3F800000U);
            const auto fraction = (part - 1.0F) * horner(part - 1.5F, logarithm);
            const auto depth = -(exponent + fraction);
            const auto size =
                apart * (depth < 8.0F ? horner(depth - 4.0F, centre) : horner(depth - 20.0F, tail));
            return std::bit_cast<float>(std::bit_cast<std::uint32_t>(size) ^ (word & 0x80000000U));
        }

        auto draw(const nodes::random& node, std::uint32_t digits, std::uint64_t first, std::span<float> into)
            -> void {
            const auto unit = std::bit_cast<float>((127U - digits) << 23U);
            for (auto i = 0uz; i < into.size(); i += numbers_of_a_draw) {
                const auto counter = static_cast<std::uint32_t>((first + i) / numbers_of_a_draw);
                const auto words = ml::detail::threefry({counter, 0}, node.key);
                for (auto j = 0uz; j < std::min(numbers_of_a_draw, into.size() - i); j++) {
                    into[i + j] = node.distribution == nodes::distribution::uniform
                                      ? static_cast<float>(words[j] >> (32U - digits)) * unit
                                      : normal_number(words[j]);
                }
            }
        }
    } // namespace

    auto copy(const cpu::view& source, const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
        const auto layout = cpu::merged(result.extents, std::array{result.strides, source.strides});
        cpu::in_words_of(result.dtype, [&]<typename WordType> -> void {
            const auto from = cpu::elements_in<WordType>(source.bytes);
            const auto into = cpu::elements_in<WordType>(result.bytes);
            cpu::in_parts(pool, backend::elements(result.extents), cpu::elements_of_a_part,
                          [&](std::uint64_t first, std::uint64_t count) -> void {
                              copy_range(from, into, layout, first, count);
                          });
        });
    }

    auto compute([[maybe_unused]] const nodes::convert& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
        const auto& source = inputs.front();
        const auto layout = cpu::merged(result.extents, std::array{result.strides, source.strides});
        const auto convert_words = [&]<typename SourceType, typename TargetType> -> void {
            const auto from = cpu::elements_in<SourceType>(source.bytes);
            const auto into = cpu::elements_in<TargetType>(result.bytes);
            const auto convert_part = [&](std::uint64_t first, std::uint64_t count) -> void {
                auto given = std::array<SourceType, cpu::most_at_once>{};
                auto made = std::array<TargetType, cpu::most_at_once>{};
                cpu::in_blocks(count, [&](std::size_t done, std::size_t size) -> void {
                    const auto words = std::span{given}.first(size);
                    const auto converted = std::span{made}.first(size);
                    cpu::gather(from, layout, 1, first + done, words);
                    cpu::convert(source.dtype, std::as_bytes(words), result.dtype,
                                 std::as_writable_bytes(converted));
                    cpu::scatter(std::span<const TargetType>{converted}, layout, 0, first + done, into);
                });
            };
            cpu::in_parts(pool, backend::elements(result.extents), cpu::elements_of_a_part, convert_part);
        };
        cpu::in_words_of(source.dtype, [&]<typename SourceType> -> void {
            cpu::in_words_of(result.dtype, [&]<typename TargetType> -> void {
                convert_words.template operator()<SourceType, TargetType>();
            });
        });
    }

    auto compute(const nodes::concatenate& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
        const auto step = result.strides[node.axis] * ml::bits(result.dtype) / 8;
        auto begin = std::uint64_t{};
        for (const auto& input : inputs) {
            cpu::copy(input,
                      {
                          .dtype = result.dtype,
                          .extents = input.extents,
                          .strides = result.strides,
                          .bytes = result.bytes.subspan(begin * step),
                      },
                      pool);
            begin += input.extents[node.axis];
        }
    }

    auto compute(const nodes::take& node, std::span<const cpu::view> inputs, const cpu::writable_view& result,
                 cpu::thread_pool& pool) -> void {
        if (node.target == nodes::role::result) {
            look_up(inputs[0], inputs[1], result, pool);
        } else {
            add_rows(inputs[0], inputs[1], result, pool);
        }
    }

    auto compute(const nodes::random& node, [[maybe_unused]] std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
        const auto layout = cpu::merged(result.extents, std::array{result.strides});
        const auto digits = digits_of(result.dtype);
        const auto draw_part = [&](std::uint64_t first, std::uint64_t count) -> void {
            auto held = std::array<float, cpu::most_at_once>{};
            cpu::in_blocks(count, [&](std::size_t done, std::size_t size) -> void {
                const auto numbers = std::span{held}.first(size);
                draw(node, digits, first + done, numbers);
                cpu::store<float>(numbers, result, layout, 0, first + done);
            });
        };
        cpu::in_parts(pool, backend::elements(result.extents), cpu::elements_of_a_part, draw_part);
    }
} // namespace rei::ml::backend::cpu
