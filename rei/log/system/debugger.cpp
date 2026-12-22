#include "rei/log/debugger.hpp"

#include <atomic>
#include <expected>
#include <memory>
#include <utility>

#include <windows.h>

#include "rei/core/error.hpp"
#include "rei/log/backend/windows/utf16.hpp"
#include "rei/log/format.hpp"
#include "rei/log/record.hpp"

namespace rei::log {
    struct debugger::state {
        std::atomic<log::level> level;
        log::any_format format;
    };

    debugger::debugger(log::debugger_options options)
        : m_state(std::make_shared<debugger::state>(options.level, std::move(options.format))) {}

    auto debugger::level() const noexcept -> log::level {
        return m_state->level.load(std::memory_order_relaxed);
    }

    auto debugger::level(log::level level) const noexcept -> void {
        m_state->level.store(level, std::memory_order_relaxed);
    }

    auto debugger::write(const log::record& record) const -> std::expected<void, rei::error> {
        if (record.level < level()) {
            return {};
        }

        ::OutputDebugStringW(detail::to_utf16(m_state->format(record) + '\n').c_str());
        return {};
    }

    auto debugger::flush() const -> std::expected<void, rei::error> {
        return {};
    }
} // namespace rei::log
