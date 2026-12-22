#include "rei/log/journald.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>

#include "rei/core/ascii.hpp"
#include "rei/core/error.hpp"
#include "rei/log/detail/program_name.hpp"
#include "rei/log/detail/text.hpp"
#include "rei/log/record.hpp"
#include "rei/log/system/datagram.hpp"

namespace rei::log {
    namespace {
        constexpr auto longest_name = 64uz;
        constexpr auto own_names = std::to_array<std::string_view>({
            "MESSAGE",
            "PRIORITY",
            "SYSLOG_IDENTIFIER",
            "LOGGER",
            "CODE_FILE",
            "CODE_LINE",
            "CODE_FUNC",
            "TID",
            "TIMESTAMP",
            "ERRNO",
        });

        auto append_field(std::string& entry, std::string_view name, std::string_view value) -> void {
            entry += name;
            if (value.contains('\n')) {
                entry += '\n';
                for (auto shift = 0; shift < 64; shift += 8) {
                    entry += static_cast<char>(std::uint64_t{value.size()} >> shift);
                }
            } else {
                entry += '=';
            }
            entry += value;
            entry += '\n';
        }
    } // namespace

    struct journald::state {
        std::atomic<log::level> level;
        std::optional<std::string> identifier;
        detail::datagram_socket socket;
    };

    journald::journald(std::shared_ptr<journald::state> state) noexcept : m_state(std::move(state)) {}

    auto journald::open(log::journald_options options) -> std::expected<log::journald, rei::error> {
        auto socket = detail::datagram_socket::open(options.socket);
        if (!socket) {
            return std::unexpected(std::move(socket).error());
        }

        return log::journald{std::make_shared<journald::state>(
            options.level, std::move(options.identifier).or_else(detail::program_name), std::move(*socket))};
    }

    auto journald::level() const noexcept -> log::level {
        return m_state->level.load(std::memory_order_relaxed);
    }

    auto journald::level(log::level level) const noexcept -> void {
        m_state->level.store(level, std::memory_order_relaxed);
    }

    auto journald::write(const log::record& record) const -> std::expected<void, rei::error> {
        if (record.level < level()) {
            return {};
        }

        auto entry = std::string{};
        append_field(entry, "MESSAGE", record.message);
        append_field(entry, "PRIORITY",
                     std::to_string(detail::syslog_severities[std::to_underlying(record.level)]));
        if (m_state->identifier) {
            append_field(entry, "SYSLOG_IDENTIFIER", *m_state->identifier);
        }
        if (record.logger) {
            append_field(entry, "LOGGER", *record.logger);
        }
        if (record.location) {
            append_field(entry, "CODE_FILE", record.location->file_name());
            append_field(entry, "CODE_LINE", std::to_string(record.location->line()));
            append_field(entry, "CODE_FUNC", detail::function_name(record.location->function_name()));
        }
        append_field(entry, "TID", std::to_string(record.thread));

        auto text = std::string{};
        detail::append_timestamp(text, record.time, 6);
        append_field(entry, "TIMESTAMP", text);

        auto first_error = std::optional<std::error_code>{};
        for (const auto& field : record.fields) {
            const auto* const failed = std::get_if<log::error_value>(&field.value);
            if (failed != nullptr && !first_error) {
                first_error = failed->code;
            }

            auto name = field.name | std::views::transform([](char unit) -> char {
                            const auto upper = core::to_ascii_upper(unit);
                            const auto stays =
                                (upper >= 'A' && upper <= 'Z') || (upper >= '0' && upper <= '9');
                            return stays ? upper : '_';
                        }) |
                        std::ranges::to<std::string>();
            const auto begins_well = !name.empty() && name.front() >= 'A' && name.front() <= 'Z';
            if (!begins_well || std::ranges::contains(own_names, name)) {
                name.insert(0, "FIELD_");
            }
            name.resize(std::min(name.size(), longest_name));

            text.clear();
            detail::append_value_text(text, field.value);
            append_field(entry, name, text);
        }
        if (first_error && (first_error->category() == std::generic_category() ||
                            first_error->category() == std::system_category())) {
            append_field(entry, "ERRNO", std::to_string(first_error->value()));
        }

        auto sent = m_state->socket.send(entry);
#if defined(__linux__)
        if (!sent && (sent.error().code() == std::errc::message_size ||
                      sent.error().code() == std::errc::no_buffer_space)) {
            return m_state->socket.send_in_sealed_file(entry);
        }
#endif

        return sent;
    }

    auto journald::flush() const -> std::expected<void, rei::error> {
        return {};
    }
} // namespace rei::log
