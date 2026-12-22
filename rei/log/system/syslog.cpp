#include "rei/log/syslog.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include <unistd.h>

#include "rei/core/error.hpp"
#include "rei/log/detail/program_name.hpp"
#include "rei/log/detail/text.hpp"
#include "rei/log/format.hpp"
#include "rei/log/record.hpp"
#include "rei/log/system/datagram.hpp"

namespace rei::log {
    namespace {
        constexpr auto longest_line = 1'024uz;
    } // namespace

    struct syslog::state {
        std::atomic<log::level> level;
        log::any_format format;
        std::string identifier;
        log::syslog_facility facility;
        detail::datagram_socket socket;
    };

    syslog::syslog(std::shared_ptr<syslog::state> state) noexcept : m_state(std::move(state)) {}

    auto syslog::open(log::syslog_options options) -> std::expected<log::syslog, rei::error> {
        auto socket = detail::datagram_socket::open(options.socket);
        if (!socket) {
            return std::unexpected(std::move(socket).error());
        }

        auto identifier = std::move(options.identifier).or_else(detail::program_name).value_or("");
        return log::syslog{std::make_shared<syslog::state>(options.level, std::move(options.format),
                                                           std::move(identifier), options.facility,
                                                           std::move(*socket))};
    }

    auto syslog::level() const noexcept -> log::level {
        return m_state->level.load(std::memory_order_relaxed);
    }

    auto syslog::level(log::level level) const noexcept -> void {
        m_state->level.store(level, std::memory_order_relaxed);
    }

    auto syslog::write(const log::record& record) const -> std::expected<void, rei::error> {
        if (record.level < level()) {
            return {};
        }

        const auto severity = detail::syslog_severities[std::to_underlying(record.level)];
        const auto second = std::chrono::floor<std::chrono::seconds>(record.time);
        auto line =
            std::format("<{}>{:%b %e %T} {}[{}]: ", (std::to_underlying(m_state->facility) * 8) + severity,
                        second + detail::local_offset(second), m_state->identifier, ::getpid());
        if (record.logger) {
            detail::append_message(line, *record.logger);
            line += ": ";
        }
        detail::render(m_state->format, record, false, line);
        std::ranges::replace_if(line, [](char unit) -> bool { return unit == '\n' || unit == '\r'; }, ' ');

        auto sent = m_state->socket.send(line);
        if (!sent && sent.error().code() == std::errc::message_size) {
            auto end = std::min(line.size(), longest_line);
            while (end > 0 && (static_cast<std::uint8_t>(line[end]) & 0xC0) == 0x80) {
                end--;
            }
            sent = m_state->socket.send(std::string_view{line}.substr(0, end));
        }

        return sent;
    }

    auto syslog::flush() const -> std::expected<void, rei::error> {
        return {};
    }
} // namespace rei::log
