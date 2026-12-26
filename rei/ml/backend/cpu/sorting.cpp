#include <algorithm>
#include <array>
#include <compare>
#include <cstdint>
#include <limits>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "rei/ml/backend/cpu/layouts.hpp"
#include "rei/ml/backend/cpu/rows.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/cpu/types.hpp"
#include "rei/ml/backend/cpu/values.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/orders.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::backend::cpu {
    namespace {
        constexpr auto shortest_shared_line = std::uint64_t{1} << 14U;

        struct wide_record {
            std::uint64_t key;
            std::uint64_t place;

            auto operator<=>(const wide_record& other) const noexcept = default;
        };

        auto keep(std::uint64_t& record, std::uint64_t key, std::uint64_t place) -> void {
            record = (key << 32U) | place;
        }

        auto keep(wide_record& record, std::uint64_t key, std::uint64_t place) -> void {
            record = {.key = key, .place = place};
        }

        auto place_in(std::uint64_t record) -> std::int32_t {
            return static_cast<std::int32_t>(record);
        }

        auto place_in(const wide_record& record) -> std::int32_t {
            return static_cast<std::int32_t>(record.place);
        }

        template <typename WordType>
        auto key_of(WordType word, const backend::order_of_bits& order) -> std::uint64_t {
            const auto size = word & (order.sign - 1);
            switch (order.ordering) {
            case backend::ordering::of_unsigned:
                return word;
            case backend::ordering::of_signed:
                return word ^ order.sign;
            case backend::ordering::of_floats:
                if (size > order.infinity) {
                    return std::numeric_limits<WordType>::max();
                }

                return size == word || size == 0 ? size | order.sign : order.sign - 1 - size;
            }

            std::unreachable();
        }

        template <typename RecordType>
        auto sort_together(std::span<RecordType> records, cpu::thread_pool& pool) -> void {
            const auto count = std::uint64_t{records.size()};
            const auto of_a_part = backend::parts(count, pool.threads());
            cpu::in_parts(pool, count, of_a_part, [&](std::uint64_t begin, std::uint64_t held) -> void {
                std::ranges::sort(records.subspan(begin, held));
            });

            auto merged = std::vector<RecordType>(count);
            for (auto run = of_a_part; run < count; run *= 2) {
                cpu::in_parts(pool, count, 2 * run, [&](std::uint64_t begin, std::uint64_t held) -> void {
                    const auto both = records.subspan(begin, held);
                    const auto middle = std::min(run, held);
                    const auto into = std::span{merged}.subspan(begin, held);
                    std::ranges::merge(both.first(middle), both.subspan(middle), into.begin());
                    std::ranges::copy(into, both.begin());
                });
            }
        }
    } // namespace

    auto compute(const nodes::argsort& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
        const auto& value = inputs.front();
        const auto length = value.extents[node.axis];
        const auto along = value.strides[node.axis];
        const auto onto = result.strides[node.axis];
        const auto lines = backend::elements(value.extents) / length;
        const auto is_shared = length >= shortest_shared_line && lines < pool.threads();
        const auto order = backend::order_of(value.dtype);

        auto starts = std::ranges::to<std::vector>(value.extents);
        starts[node.axis] = 1;
        const auto layout = cpu::merged(starts, std::array{value.strides, result.strides});
        const auto steps = std::array{
            layout.strides[0][layout.rank - 1],
            layout.strides[1][layout.rank - 1],
        };

        cpu::in_words_of(value.dtype, [&]<typename WordType> -> void {
            using record = std::conditional_t<sizeof(WordType) == 8, wide_record, std::uint64_t>;
            const auto from = cpu::elements_in<WordType>(value.bytes);
            const auto into = cpu::elements_in<std::int32_t>(result.bytes);
            const auto sort_line = [&](std::span<record> records, std::uint64_t source,
                                       std::uint64_t target) -> void {
                for (auto i = std::uint64_t{}; i < length; i++) {
                    keep(records[i], key_of(from[source + (i * along)], order), i);
                }
                if (is_shared) {
                    sort_together(records, pool);
                } else {
                    std::ranges::sort(records);
                }
                for (auto i = std::uint64_t{}; i < length; i++) {
                    into[target + (i * onto)] = place_in(records[i]);
                }
            };
            const auto sort_lines = [&](std::uint64_t first, std::uint64_t count) -> void {
                auto records = std::vector<record>(length);
                cpu::for_each_run(layout, std::array{0uz, 1uz}, first, count,
                                  [&](const std::array<std::uint64_t, 2>& places,
                                      [[maybe_unused]] std::uint64_t done, std::uint64_t run) -> void {
                                      for (auto i = std::uint64_t{}; i < run; i++) {
                                          sort_line(records, places[0] + (i * steps[0]),
                                                    places[1] + (i * steps[1]));
                                      }
                                  });
            };

            if (is_shared) {
                sort_lines(0, lines);
            } else {
                const auto together = std::max(cpu::elements_of_a_part / length, std::uint64_t{1});
                cpu::in_parts(pool, lines, together, sort_lines);
            }
        });
    }

    auto compute(const nodes::arrange& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
        const auto& value = inputs[0];
        const auto& places = inputs[1];
        const auto along = value.strides[node.axis];
        auto beside = std::ranges::to<std::vector>(value.strides);
        beside[node.axis] = 0;
        const auto strides = std::array{
            result.strides,
            places.strides,
            std::span<const std::uint64_t>{beside},
        };
        const auto layout = cpu::merged(result.extents, strides);

        cpu::in_words_of(value.dtype, [&]<typename WordType> -> void {
            const auto from = cpu::elements_in<WordType>(value.bytes);
            const auto taken = cpu::elements_in<std::int32_t>(places.bytes);
            const auto into = cpu::elements_in<WordType>(result.bytes);
            const auto last = layout.rank - 1;
            const auto steps = std::array{
                layout.strides[0][last],
                layout.strides[1][last],
                layout.strides[2][last],
            };
            const auto arrange = [&](std::uint64_t first, std::uint64_t count) -> void {
                cpu::for_each_run(layout, std::array{0uz, 1uz, 2uz}, first, count,
                                  [&](const std::array<std::uint64_t, 3>& starts,
                                      [[maybe_unused]] std::uint64_t done, std::uint64_t run) -> void {
                                      for (auto i = std::uint64_t{}; i < run; i++) {
                                          const auto place =
                                              static_cast<std::uint64_t>(taken[starts[1] + (i * steps[1])]);
                                          into[starts[0] + (i * steps[0])] =
                                              from[starts[2] + (i * steps[2]) + (place * along)];
                                      }
                                  });
            };
            cpu::in_parts(pool, backend::elements(result.extents), cpu::elements_of_a_part, arrange);
        });
    }
} // namespace rei::ml::backend::cpu
