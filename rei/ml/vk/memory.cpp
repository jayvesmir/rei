#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <ranges>
#include <span>
#include <vector>

#include "rei/ml/vk/detail/memory.hpp"

namespace rei::ml::vk::detail {
    auto byte_ranges::add(detail::byte_range range) -> void {
        const auto first = std::ranges::lower_bound(m_ranges, range.begin, {}, &byte_range::end);
        const auto last = std::ranges::upper_bound(m_ranges, range.end, {}, &byte_range::begin);
        if (first == last) {
            m_ranges.insert(first, range);
            return;
        }

        *first = {
            .begin = std::min(first->begin, range.begin),
            .end = std::max(std::prev(last)->end, range.end),
        };
        m_ranges.erase(std::next(first), last);
    }

    auto byte_ranges::meets(detail::byte_range range) const noexcept -> bool {
        const auto found = std::ranges::upper_bound(m_ranges, range.begin, {}, &byte_range::end);

        return found != m_ranges.end() && found->begin < range.end;
    }

    auto placed(std::span<const detail::claim> claims, std::uint64_t block) -> detail::placement {
        struct place {
            std::uint64_t begin;
            std::uint64_t end;
            std::uint32_t first;
            std::uint32_t last;
        };

        auto order = std::views::iota(0uz, claims.size()) | std::ranges::to<std::vector>();
        std::ranges::stable_sort(order, std::ranges::greater{},
                                 [&](std::size_t index) -> std::uint64_t { return claims[index].size; });

        auto result = detail::placement{.offsets = std::vector<std::uint64_t>(claims.size())};
        auto places = std::vector<place>{};
        for (const auto index : order) {
            const auto& [size, first, last] = claims[index];
            const auto within_a_block = [&](std::uint64_t begin) -> std::uint64_t {
                return (begin % block) + size > block ? ((begin / block) + 1) * block : begin;
            };

            auto begin = std::uint64_t{};
            for (const auto& other : places) {
                if (other.first > last || first > other.last) {
                    continue;
                }
                if (other.begin >= begin + size) {
                    break;
                }
                begin = within_a_block(std::max(begin, other.end));
            }

            const auto after = std::ranges::upper_bound(places, begin, {}, &place::begin);
            places.insert(after, {.begin = begin, .end = begin + size, .first = first, .last = last});
            result.offsets[index] = begin;
            result.size = std::max(result.size, begin + size);
        }

        return result;
    }
} // namespace rei::ml::vk::detail
