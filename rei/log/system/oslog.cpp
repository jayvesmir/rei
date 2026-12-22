#include "rei/log/oslog.hpp"

#include <array>
#include <atomic>
#include <expected>
#include <memory>
#include <string>
#include <utility>

#include <os/log.h>

#include "rei/core/error.hpp"
#include "rei/log/format.hpp"
#include "rei/log/record.hpp"

namespace rei::log {
    namespace {
        constexpr auto types = std::to_array<os_log_type_t>({
            OS_LOG_TYPE_DEBUG,
            OS_LOG_TYPE_DEBUG,
            OS_LOG_TYPE_INFO,
            OS_LOG_TYPE_DEFAULT,
            OS_LOG_TYPE_ERROR,
            OS_LOG_TYPE_FAULT,
        });
    } // namespace

    struct oslog::state {
        std::string subsystem;
        std::atomic<log::level> level;
        log::any_format format;
    };

    oslog::oslog(std::string subsystem, log::oslog_options options)
        : m_state(std::make_shared<oslog::state>(std::move(subsystem), options.level,
                                                 std::move(options.format))) {}

    auto oslog::level() const noexcept -> log::level {
        return m_state->level.load(std::memory_order_relaxed);
    }

    auto oslog::level(log::level level) const noexcept -> void {
        m_state->level.store(level, std::memory_order_relaxed);
    }

    auto oslog::write(const log::record& record) const -> std::expected<void, rei::error> {
        if (record.level < level()) {
            return {};
        }

        const auto category = std::string{record.logger.value_or("")};
        auto* const handle = ::os_log_create(m_state->subsystem.c_str(), category.c_str());
        os_log_with_type(handle, types[std::to_underlying(record.level)], "%{public}s",
                         m_state->format(record).c_str());
        return {};
    }

    auto oslog::flush() const -> std::expected<void, rei::error> {
        return {};
    }
} // namespace rei::log
