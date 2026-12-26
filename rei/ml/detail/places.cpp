#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

#include "rei/ml/detail/places.hpp"

namespace rei::ml::detail {
    auto places::_fill_slots(std::size_t count) -> void {
        m_slots.assign(count, std::nullopt);
        for (auto place = std::uint32_t{}; place < m_ids.size(); place++) {
            m_slots[_slot_of(m_ids[place])] = place;
        }
    }

    auto places::sort() -> std::vector<std::uint32_t> {
        auto order = std::vector<std::pair<std::uint64_t, std::uint32_t>>{};
        order.reserve(m_ids.size());
        for (auto place = std::uint32_t{}; place < m_ids.size(); place++) {
            order.emplace_back(m_ids[place], place);
        }
        std::ranges::sort(order);

        std::ranges::copy(order | std::views::keys, m_ids.begin());
        _fill_slots(m_slots.size());
        return order | std::views::values | std::ranges::to<std::vector>();
    }
} // namespace rei::ml::detail
