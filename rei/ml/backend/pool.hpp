#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/places.hpp"
#include "rei/ml/backend/work.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend {
    template <typename TicketType> struct arrival {
        std::uint64_t number;
        TicketType ticket;
    };

    template <backend::allocates_memory DeviceType>
    class memory_pool : public std::enable_shared_from_this<backend::memory_pool<DeviceType>> {
      private:
        using ticket = DeviceType::ticket;

        struct lease {
            std::weak_ptr<memory_pool> home;
            DeviceType::allocation allocation;
            backend::use use;
            std::uint64_t needed_in;

            ~lease() {
                if (const auto owner = home.lock()) {
                    owner->_take_back(*this);
                }
            }
        };

        struct spare_memory {
            DeviceType::allocation allocation;
            backend::use use;
            std::uint64_t submission;
            std::uint64_t evaluation;
            std::optional<memory_pool::ticket> held_until;
        };

        struct hold_on_memory {
            memory_pool::ticket until;
            std::optional<std::uint64_t> arrival{};
        };

        using sized_spares = std::multimap<std::uint64_t, memory_pool::spare_memory>;

        static constexpr auto m_idle_evaluations = std::uint64_t{4};

        const DeviceType& m_device;
        std::uint64_t m_block;
        std::optional<std::uint64_t> m_limit;
        std::optional<std::uint64_t> m_working_set;

        mutable std::mutex m_mutex{};
        std::map<backend::use, memory_pool::sized_spares> m_spare{};
        std::vector<memory_pool::spare_memory> m_returned{};
        std::unordered_map<std::uintptr_t, memory_pool::hold_on_memory> m_held{};
        ml::engine_memory m_memory{};
        std::uint64_t m_evaluation{};
        std::uint64_t m_arrivals{};
        std::uint64_t m_submitted{};
        std::uint64_t m_newest_user{};
        std::uint64_t m_finished{};

        [[nodiscard]] auto _lend(std::uint64_t size, backend::use use, bool must_be_idle = false)
            -> std::expected<std::shared_ptr<memory_pool::lease>, rei::error>;
        auto _take_back(memory_pool::lease& lease) -> void;
        [[nodiscard]] static auto _memory_of(const std::shared_ptr<memory_pool::lease>& lease)
            -> backend::memory;

      public:
        memory_pool(const DeviceType& device, std::optional<std::uint64_t> limit)
            : m_device(device), m_block(device.limits().allocated), m_limit(limit),
              m_working_set(device.limits().working_set) {}

        [[nodiscard]] auto lend(std::uint64_t size) -> std::expected<backend::memory, rei::error>;
        [[nodiscard]] auto lend_idle(std::uint64_t size) -> std::expected<backend::memory, rei::error>;
        [[nodiscard]] auto lend(std::span<const std::byte> content)
            -> std::expected<backend::memory, rei::error>;
        [[nodiscard]] auto workspace(std::uint64_t size)
            -> std::expected<std::vector<backend::memory>, rei::error>;
        [[nodiscard]] auto lender() -> backend::lender;
        auto hold(const backend::memory& memory, const memory_pool::ticket& until) -> void;
        auto arrives(const backend::memory& memory, const memory_pool::ticket& ticket) -> void;

        auto next_evaluation() -> void;
        auto next_pass() -> void;
        auto submitted() -> std::uint64_t;
        auto finished(std::uint64_t submission) -> void;

        [[nodiscard]] auto block() const noexcept -> std::uint64_t { return m_block; }
        [[nodiscard]] auto is_held(const backend::memory& memory) const -> bool;
        [[nodiscard]] auto arrival_of(const backend::memory& memory) const
            -> std::optional<backend::arrival<memory_pool::ticket>>;
        [[nodiscard]] auto memory() const -> ml::engine_memory;
        auto trim() -> void;
    };

    template <backend::allocates_memory DeviceType>
    auto memory_pool<DeviceType>::_lend(std::uint64_t size, backend::use use, bool must_be_idle)
        -> std::expected<std::shared_ptr<memory_pool::lease>, rei::error> {
        const auto is_workspace = use == backend::use::workspaces;
        auto lock = std::unique_lock{m_mutex};

        auto& spares = m_spare[use];
        for (auto each = spares.lower_bound(size); each != spares.end(); each++) {
            auto& [held, spare] = *each;
            const auto is_half_empty = held > 2 * size;
            if (is_half_empty && !is_workspace) {
                break;
            }
            if ((must_be_idle && spare.submission > m_finished) ||
                (spare.held_until && !m_device.done(*spare.held_until))) {
                continue;
            }

            auto lease =
                std::make_shared<memory_pool::lease>(this->weak_from_this(), std::move(spare.allocation), use,
                                                     is_half_empty ? spare.evaluation : m_evaluation);
            m_memory.spare -= held;
            m_memory.used += held;
            spares.erase(each);

            return lease;
        }
        if (is_workspace) {
            lock.unlock();
            trim();
            lock.lock();
        }

        const auto held = m_memory.used + m_memory.spare;
        const auto most = m_limit ? m_limit : m_working_set;
        if (most && held + size > *most) {
            return std::unexpected(rei::error{
                make_error_code(DeviceType::out_of_memory),
                std::format("{} bytes more are needed, the engine holds {}, {} of them spare, and {} {}",
                            size, held, m_memory.spare,
                            m_limit ? "engine_options::memory_limit is"
                                    : "without an engine_options::memory_limit the most is the device's "
                                      "working set of",
                            *most),
            });
        }
        lock.unlock();

        auto allocation = m_device.allocate(size, use);
        if (!allocation) {
            return std::unexpected(std::move(allocation).error());
        }

        lock.lock();
        m_memory.used += DeviceType::memory_of(*allocation).size;
        m_memory.peak = std::max(m_memory.peak, m_memory.used + m_memory.spare);

        return std::make_shared<memory_pool::lease>(this->weak_from_this(), std::move(*allocation), use,
                                                    m_evaluation);
    }

    template <backend::allocates_memory DeviceType>
    auto memory_pool<DeviceType>::_take_back(memory_pool::lease& lease) -> void {
        const auto memory = DeviceType::memory_of(lease.allocation);
        const auto lock = std::scoped_lock{m_mutex};
        const auto held = m_held.extract(memory.handle);

        m_memory.used -= memory.size;
        m_memory.spare += memory.size;
        m_returned.push_back({
            .allocation = std::move(lease.allocation),
            .use = lease.use,
            .submission = m_newest_user,
            .evaluation = lease.use == backend::use::workspaces ? lease.needed_in : m_evaluation,
            .held_until = held ? std::optional{held.mapped().until} : std::nullopt,
        });
    }

    template <backend::allocates_memory DeviceType>
    auto memory_pool<DeviceType>::_memory_of(const std::shared_ptr<memory_pool::lease>& lease)
        -> backend::memory {
        auto memory = DeviceType::memory_of(lease->allocation);
        memory.owner = std::shared_ptr<const void>{lease, &lease->allocation};

        return memory;
    }

    template <backend::allocates_memory DeviceType>
    auto memory_pool<DeviceType>::lend(std::uint64_t size) -> std::expected<backend::memory, rei::error> {
        return _lend(backend::rounded_up(size, backend::memory_unit), backend::use::arrays)
            .transform(&memory_pool::_memory_of);
    }

    template <backend::allocates_memory DeviceType>
    auto memory_pool<DeviceType>::lend_idle(std::uint64_t size)
        -> std::expected<backend::memory, rei::error> {
        return _lend(backend::rounded_up(size, backend::memory_unit), backend::use::arrays, true)
            .transform(&memory_pool::_memory_of);
    }

    template <backend::allocates_memory DeviceType>
    auto memory_pool<DeviceType>::lend(std::span<const std::byte> content)
        -> std::expected<backend::memory, rei::error> {
        const auto lease =
            _lend(backend::rounded_up(content.size(), backend::memory_unit), backend::use::numbers, true);
        if (!lease) {
            return std::unexpected(lease.error());
        }

        auto memory = _memory_of(*lease);
        if constexpr (backend::moves_bytes<DeviceType>) {
            if (auto written = DeviceType::write((*lease)->allocation, content); !written) {
                return std::unexpected(std::move(written).error());
            }
        } else {
            std::ranges::copy(content, memory.bytes.begin());
        }

        return memory;
    }

    template <backend::allocates_memory DeviceType>
    auto memory_pool<DeviceType>::workspace(std::uint64_t size)
        -> std::expected<std::vector<backend::memory>, rei::error> {
        auto blocks = std::vector<backend::memory>{};
        for (auto begin = std::uint64_t{}; begin < size; begin += m_block) {
            const auto lease = _lend(std::min(size - begin, m_block), backend::use::workspaces);
            if (!lease) {
                return std::unexpected(lease.error());
            }
            blocks.push_back(_memory_of(*lease));
        }

        return blocks;
    }

    template <backend::allocates_memory DeviceType>
    auto memory_pool<DeviceType>::lender() -> backend::lender {
        {
            const auto lock = std::scoped_lock{m_mutex};
            m_newest_user = m_submitted + 1;
        }

        return {
            .lend = [this](std::uint64_t bytes) -> std::expected<backend::lent_memory, rei::error> {
                return lend(bytes).transform([](backend::memory memory) -> backend::lent_memory {
                    return {.memory = std::move(memory)};
                });
            },
            .pass_ended = [this] -> void { next_pass(); },
            .lend_alone = [this](std::uint64_t bytes) -> std::expected<backend::memory, rei::error> {
                return lend(bytes);
            },
        };
    }

    template <backend::allocates_memory DeviceType>
    auto memory_pool<DeviceType>::hold(const backend::memory& memory, const memory_pool::ticket& until)
        -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_held.insert_or_assign(memory.handle, memory_pool::hold_on_memory{.until = until});
    }

    template <backend::allocates_memory DeviceType>
    auto memory_pool<DeviceType>::arrives(const backend::memory& memory, const memory_pool::ticket& ticket)
        -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_arrivals++;
        m_held.insert_or_assign(memory.handle,
                                memory_pool::hold_on_memory{.until = ticket, .arrival = m_arrivals});
    }

    template <backend::allocates_memory DeviceType> auto memory_pool<DeviceType>::next_evaluation() -> void {
        next_pass();
        const auto lock = std::scoped_lock{m_mutex};

        m_evaluation++;
        for (auto& spares : m_spare | std::views::values) {
            std::erase_if(spares, [&](const auto& each) -> bool {
                const auto& [size, spare] = each;
                const auto idle = m_evaluation - spare.evaluation > m_idle_evaluations;
                m_memory.spare -= idle ? size : 0;

                return idle;
            });
        }
    }

    template <backend::allocates_memory DeviceType> auto memory_pool<DeviceType>::next_pass() -> void {
        const auto lock = std::scoped_lock{m_mutex};
        for (auto& each : m_returned) {
            const auto size = DeviceType::memory_of(each.allocation).size;
            auto& spares = m_spare[each.use];
            spares.emplace_hint(spares.lower_bound(size), size, std::move(each));
        }
        m_returned.clear();
    }

    template <backend::allocates_memory DeviceType>
    auto memory_pool<DeviceType>::submitted() -> std::uint64_t {
        const auto lock = std::scoped_lock{m_mutex};
        m_submitted++;

        return m_submitted;
    }

    template <backend::allocates_memory DeviceType>
    auto memory_pool<DeviceType>::finished(std::uint64_t submission) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_finished = std::max(m_finished, submission);
    }

    template <backend::allocates_memory DeviceType>
    auto memory_pool<DeviceType>::is_held(const backend::memory& memory) const -> bool {
        const auto lock = std::scoped_lock{m_mutex};
        const auto held = m_held.find(memory.handle);

        return held != m_held.end() && !m_device.done(held->second.until);
    }

    template <backend::allocates_memory DeviceType>
    auto memory_pool<DeviceType>::arrival_of(const backend::memory& memory) const
        -> std::optional<backend::arrival<memory_pool::ticket>> {
        const auto lock = std::scoped_lock{m_mutex};
        const auto held = m_held.find(memory.handle);
        if (held == m_held.end() || !held->second.arrival) {
            return std::nullopt;
        }

        return backend::arrival{.number = *held->second.arrival, .ticket = held->second.until};
    }

    template <backend::allocates_memory DeviceType>
    auto memory_pool<DeviceType>::memory() const -> ml::engine_memory {
        const auto lock = std::scoped_lock{m_mutex};
        return m_memory;
    }

    template <backend::allocates_memory DeviceType> auto memory_pool<DeviceType>::trim() -> void {
        {
            const auto lock = std::scoped_lock{m_mutex};
            m_spare.clear();
            m_returned.clear();
            m_memory.spare = 0;
        }

        m_device.collect();
    }
} // namespace rei::ml::backend
