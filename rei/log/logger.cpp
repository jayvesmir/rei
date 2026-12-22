#include "rei/log/logger.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/log/detail/compose.hpp"
#include "rei/log/detail/deliver.hpp"
#include "rei/log/record.hpp"
#include "rei/log/sink.hpp"

namespace rei::log {
    logger::logger(std::string name, log::logger_options options, std::vector<log::any_sink> sinks)
        : m_state(std::make_shared<detail::logger_state>(options.level, options.when_full,
                                                         std::move(options.on_error), std::move(sinks))),
          m_name(std::move(name)) {}

    auto logger::_open(log::level level, const log::call_options& options) const noexcept
        -> std::optional<detail::draft> {
        auto skipped = std::uint64_t{};
        if (options.m_limit) {
            using time_point = std::chrono::steady_clock::time_point;

            auto& [every, state] = options.m_limit->get();
            const auto now = std::chrono::steady_clock::now();
            const auto later = every < time_point::max() - now ? now + every : time_point::max();
            auto next = state.next.load(std::memory_order_relaxed);
            if (now < next || !state.next.compare_exchange_strong(next, later, std::memory_order_relaxed)) {
                state.skipped.fetch_add(1, std::memory_order_relaxed);
                return std::nullopt;
            }
            skipped = state.skipped.exchange(0, std::memory_order_relaxed);
        }

        return detail::draft{
            .record =
                {
                    .level = level,
                    .logger = m_name.empty() ? std::nullopt : std::optional<std::string_view>{m_name},
                    .fields = m_fields->fields,
                    .when_full = options.m_when_full.value_or(m_state->when_full),
                },
            .skipped = skipped,
            .sinks = m_state->sinks,
            .on_error = m_state->on_error,
        };
    }

    auto logger::level() const noexcept -> log::level {
        return m_state->level.load(std::memory_order_relaxed);
    }

    auto logger::level(log::level level) const noexcept -> void {
        m_state->level.store(level, std::memory_order_relaxed);
    }

    auto logger::flush() const -> std::expected<void, rei::error> {
        return detail::flush(m_state->sinks, m_state->on_error);
    }
} // namespace rei::log
