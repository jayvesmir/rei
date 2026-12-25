#include "rei/ml/vk/detail/pool.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/error_code.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/vk/detail/memory.hpp"
#include "rei/ml/vk/detail/places.hpp"
#include "rei/ml/vk/detail/recording.hpp"

namespace rei::ml::vk::detail {
    namespace {
        constexpr auto idle_evaluations = std::uint64_t{4};
    } // namespace

    struct buffer_pool::lease {
        std::weak_ptr<detail::buffer_pool> home;
        detail::memory memory;
        buffer_pool::shelf shelf;
        std::uint64_t needed_in;

        ~lease() {
            if (const auto owner = home.lock()) {
                owner->_take_back(*this);
            }
        }
    };

    buffer_pool::buffer_pool(gpu::vk::device device, std::string_view name,
                             std::optional<std::uint64_t> limit)
        : m_device(std::move(device)), m_name(name.empty() ? "array" : std::format("{} array", name)),
          m_block(detail::limits_of(m_device).allocated), m_limit(limit) {}

    auto buffer_pool::_lend(std::uint64_t size, buffer_pool::shelf shelf)
        -> std::expected<std::shared_ptr<buffer_pool::lease>, rei::error> {
        const auto is_workspace = shelf == buffer_pool::shelf::workspaces;
        const auto holds_numbers = shelf == buffer_pool::shelf::numbers;
        auto lock = std::unique_lock{m_mutex};

        auto& spares = m_spare[shelf];
        for (auto each = spares.lower_bound(size); each != spares.end(); each++) {
            auto& [held, spare] = *each;
            const auto is_half_empty = held > 2 * size;
            if (is_half_empty && !is_workspace) {
                break;
            }
            if ((holds_numbers && spare.submission > m_finished) ||
                (spare.held_until && !m_device.done(*spare.held_until))) {
                continue;
            }

            auto lease =
                std::make_shared<buffer_pool::lease>(weak_from_this(), std::move(spare.memory), shelf,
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
        if (m_limit && held + size > *m_limit) {
            return std::unexpected(rei::error{
                gpu::vk::error_code::out_of_memory,
                std::format("{} bytes more are needed, the engine holds {}, {} of them spare, and "
                            "engine_options::memory_limit is {}",
                            size, held, m_memory.spare, *m_limit),
            });
        }
        lock.unlock();

        auto buffer = gpu::vk::buffer::make(
            m_device, {
                          .size = size,
                          .usage = gpu::vk::buffer_usage::storage_buffer |
                                   gpu::vk::buffer_usage::transfer_dst | gpu::vk::buffer_usage::transfer_src,
                          .host = holds_numbers ? gpu::vk::host_access::write : gpu::vk::host_access::none,
                          .name = m_name,
                      });
        if (!buffer) {
            return std::unexpected(std::move(buffer).error());
        }

        lock.lock();
        m_memory.used += size;
        m_memory.peak = std::max(m_memory.peak, m_memory.used + m_memory.spare);

        return std::make_shared<buffer_pool::lease>(
            weak_from_this(), detail::memory_of(std::make_shared<gpu::vk::buffer>(std::move(*buffer))), shelf,
            m_evaluation);
    }

    auto buffer_pool::_memory_of(const std::shared_ptr<buffer_pool::lease>& lease) -> detail::memory {
        const auto& [owner, handle, size] = lease->memory;
        return {
            .owner = std::shared_ptr<const void>{lease, owner.get()},
            .handle = handle,
            .size = size,
        };
    }

    auto buffer_pool::_take_back(buffer_pool::lease& lease) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        const auto held = m_held.extract(lease.memory.handle);
        const auto size = lease.memory.size;

        m_memory.used -= size;
        m_memory.spare += size;
        m_returned.push_back({
            .memory = std::move(lease.memory),
            .shelf = lease.shelf,
            .submission = m_submitted,
            .evaluation = lease.shelf == buffer_pool::shelf::workspaces ? lease.needed_in : m_evaluation,
            .held_until = held ? std::optional{held.mapped().until} : std::nullopt,
        });
    }

    auto buffer_pool::lend(std::uint64_t size) -> std::expected<detail::memory, rei::error> {
        return _lend(detail::rounded_up(size, detail::memory_unit), buffer_pool::shelf::arrays)
            .transform(&buffer_pool::_memory_of);
    }

    auto buffer_pool::lend(std::span<const std::byte> content) -> std::expected<detail::memory, rei::error> {
        return _lend(detail::rounded_up(content.size(), detail::memory_unit), buffer_pool::shelf::numbers)
            .transform(&buffer_pool::_memory_of)
            .and_then([&](detail::memory memory) -> std::expected<detail::memory, rei::error> {
                return detail::write(memory, content).transform([&] -> detail::memory {
                    return std::move(memory);
                });
            });
    }

    auto buffer_pool::workspace(std::uint64_t size)
        -> std::expected<std::vector<detail::memory>, rei::error> {
        auto blocks = std::vector<detail::memory>{};
        for (auto begin = std::uint64_t{}; begin < size; begin += m_block) {
            const auto lease = _lend(std::min(size - begin, m_block), buffer_pool::shelf::workspaces);
            if (!lease) {
                return std::unexpected(lease.error());
            }
            blocks.push_back(_memory_of(*lease));
        }

        return blocks;
    }

    auto buffer_pool::hold(const detail::memory& memory, gpu::vk::ticket until) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_held.insert_or_assign(memory.handle, buffer_pool::hold_on_memory{.until = until});
    }

    auto buffer_pool::arrives(const detail::memory& memory, gpu::vk::ticket ticket) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_arrivals++;
        m_held.insert_or_assign(memory.handle,
                                buffer_pool::hold_on_memory{.until = ticket, .arrival = m_arrivals});
    }

    auto buffer_pool::next_evaluation() -> void {
        next_pass();
        const auto lock = std::scoped_lock{m_mutex};

        m_evaluation++;
        for (auto& spares : m_spare | std::views::values) {
            std::erase_if(spares, [&](const auto& each) -> bool {
                const auto& [size, spare] = each;
                const auto idle = m_evaluation - spare.evaluation > idle_evaluations;
                m_memory.spare -= idle ? size : 0;

                return idle;
            });
        }
    }

    auto buffer_pool::next_pass() -> void {
        const auto lock = std::scoped_lock{m_mutex};
        for (auto& each : m_returned) {
            const auto size = each.memory.size;
            auto& spares = m_spare[each.shelf];
            spares.emplace_hint(spares.lower_bound(size), size, std::move(each));
        }
        m_returned.clear();
    }

    auto buffer_pool::submitted(gpu::vk::ticket ticket) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_submitted = ticket.value;
    }

    auto buffer_pool::finished(gpu::vk::ticket ticket) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_finished = std::max(m_finished, ticket.value);
    }

    auto buffer_pool::block() const noexcept -> std::uint64_t {
        return m_block;
    }

    auto buffer_pool::is_held(const detail::memory& memory) const -> bool {
        const auto lock = std::scoped_lock{m_mutex};
        const auto held = m_held.find(memory.handle);

        return held != m_held.end() && !m_device.done(held->second.until);
    }

    auto buffer_pool::arrival_of(const detail::memory& memory) const -> std::optional<detail::arrival> {
        const auto lock = std::scoped_lock{m_mutex};
        const auto held = m_held.find(memory.handle);
        if (held == m_held.end() || !held->second.arrival) {
            return std::nullopt;
        }

        return detail::arrival{.number = *held->second.arrival, .ticket = held->second.until};
    }

    auto buffer_pool::memory() const -> ml::engine_memory {
        const auto lock = std::scoped_lock{m_mutex};
        return m_memory;
    }

    auto buffer_pool::trim() -> void {
        {
            const auto lock = std::scoped_lock{m_mutex};
            m_spare.clear();
            m_returned.clear();
            m_memory.spare = 0;
        }

        m_device.collect();
    }
} // namespace rei::ml::vk::detail
