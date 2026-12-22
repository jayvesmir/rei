#include "rei/log/event_log.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <system_error>
#include <utility>

#include <windows.h>

#include "rei/core/error.hpp"
#include "rei/log/backend/windows/utf16.hpp"
#include "rei/log/format.hpp"
#include "rei/log/record.hpp"

namespace rei::log {
    namespace {
        // Windows documents 31,839 but drops an entry of 31,838 without an error (Windows Server 2025).
        constexpr auto longest_text = 30'000uz;
        constexpr auto types = std::to_array<WORD>({
            EVENTLOG_INFORMATION_TYPE,
            EVENTLOG_INFORMATION_TYPE,
            EVENTLOG_INFORMATION_TYPE,
            EVENTLOG_WARNING_TYPE,
            EVENTLOG_ERROR_TYPE,
            EVENTLOG_ERROR_TYPE,
        });

        using source_handle = std::unique_ptr<void, decltype(&::DeregisterEventSource)>;
    } // namespace

    struct event_log::state {
        std::atomic<log::level> level;
        log::any_format format;
        source_handle source;
    };

    event_log::event_log(std::shared_ptr<event_log::state> state) noexcept : m_state(std::move(state)) {}

    auto event_log::open(std::string source, log::event_log_options options)
        -> std::expected<log::event_log, rei::error> {
        const auto name = detail::to_utf16(source);
        auto handle = source_handle{::RegisterEventSourceW(nullptr, name.c_str()), &::DeregisterEventSource};
        if (!handle) {
            return std::unexpected(rei::error{
                {static_cast<std::int32_t>(::GetLastError()), std::system_category()},
                "failed to open the event log as " + source,
            });
        }

        return log::event_log{
            std::make_shared<event_log::state>(options.level, std::move(options.format), std::move(handle))};
    }

    auto event_log::level() const noexcept -> log::level {
        return m_state->level.load(std::memory_order_relaxed);
    }

    auto event_log::level(log::level level) const noexcept -> void {
        m_state->level.store(level, std::memory_order_relaxed);
    }

    auto event_log::write(const log::record& record) const -> std::expected<void, rei::error> {
        if (record.level < level()) {
            return {};
        }

        auto text = detail::to_utf16(m_state->format(record));
        if (text.size() > longest_text) {
            text.resize(IS_HIGH_SURROGATE(text[longest_text - 1]) ? longest_text - 1 : longest_text);
        }

        const auto* inserted = text.c_str();
        if (::ReportEventW(m_state->source.get(), types[std::to_underlying(record.level)], 0, 0, nullptr, 1,
                           0, &inserted, nullptr) == 0) {
            return std::unexpected(rei::error{
                {static_cast<std::int32_t>(::GetLastError()), std::system_category()},
                "failed to write to the event log",
            });
        }

        return {};
    }

    auto event_log::flush() const -> std::expected<void, rei::error> {
        return {};
    }
} // namespace rei::log
