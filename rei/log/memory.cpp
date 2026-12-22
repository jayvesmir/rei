#include "rei/log/memory.hpp"

#include <cstddef>
#include <deque>
#include <expected>
#include <memory>
#include <mutex>
#include <ranges>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/log/detail/pack.hpp"
#include "rei/log/record.hpp"

namespace rei::log {
    struct memory::state {
        struct kept {
            std::vector<std::byte> bytes;
            std::vector<log::named_value> fields;
            log::record record;
        };

        std::mutex mutex;
        std::deque<kept> records;
    };

    memory::memory() : m_state(std::make_shared<memory::state>()) {}

    auto memory::write(const log::record& record) const -> std::expected<void, rei::error> {
        auto bytes = std::vector<std::byte>(detail::packed_size(record));
        detail::pack(record, bytes);

        const auto lock = std::scoped_lock{m_state->mutex};
        auto& kept = m_state->records.emplace_back();
        kept.bytes = std::move(bytes);
        kept.record = detail::unpack(kept.bytes, kept.fields).record;
        return {};
    }

    auto memory::flush() const -> std::expected<void, rei::error> {
        return {};
    }

    auto memory::records() const -> std::vector<log::record> {
        const auto lock = std::scoped_lock{m_state->mutex};
        return m_state->records | std::views::transform(&memory::state::kept::record) |
               std::ranges::to<std::vector>();
    }

    auto memory::clear() const -> void {
        const auto lock = std::scoped_lock{m_state->mutex};
        m_state->records.clear();
    }
} // namespace rei::log
