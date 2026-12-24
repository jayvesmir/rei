#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace rei::ml::detail {
    class places {
      private:
        std::vector<std::uint64_t> m_ids{};
        std::vector<std::optional<std::uint32_t>> m_slots = std::vector<std::optional<std::uint32_t>>(64);

        // Fibonacci hashing, by Donald E. Knuth (The Art of Computer Programming, volume 3, 1973,
        // section 6.4).
        [[nodiscard]] auto _slot_of(std::uint64_t id) const noexcept -> std::size_t {
            const auto spread = id * 0x9E3779B97F4A7C15;
            auto slot = static_cast<std::size_t>(spread >> (std::countl_zero(m_slots.size()) + 1));
            while (m_slots[slot] && m_ids[*m_slots[slot]] != id) {
                slot = (slot + 1) & (m_slots.size() - 1);
            }

            return slot;
        }

        auto _fill_slots(std::size_t count) -> void;

      public:
        auto add(std::uint64_t id) -> bool {
            if (2 * m_ids.size() >= m_slots.size()) {
                _fill_slots(2 * m_slots.size());
            }

            auto& slot = m_slots[_slot_of(id)];
            if (slot) {
                return false;
            }

            slot = static_cast<std::uint32_t>(m_ids.size());
            m_ids.push_back(id);
            return true;
        }

        auto sort() -> std::vector<std::uint32_t>;

        [[nodiscard]] auto find(std::uint64_t id) const noexcept -> std::optional<std::uint32_t> {
            return m_slots[_slot_of(id)];
        }
    };
} // namespace rei::ml::detail
