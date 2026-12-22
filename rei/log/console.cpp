#include "rei/log/console.hpp"

#include <atomic>
#include <cstdlib>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/log/detail/output.hpp"
#include "rei/log/format.hpp"
#include "rei/log/record.hpp"

namespace rei::log {
    struct console::state {
        std::atomic<log::level> level;
        log::any_format format;
        detail::standard_stream& stream;
        bool color;
    };

    console::console(log::console_options options) {
        auto& stream = options.stream == log::stream::error ? detail::standard_stream::error()
                                                            : detail::standard_stream::output();
        const auto* const no_color = std::getenv("NO_COLOR");
        const auto* const terminal = std::getenv("TERM");
        const auto allowed = (no_color == nullptr || *no_color == '\0') &&
                             (terminal == nullptr || std::string_view{terminal} != "dumb");

        m_state = std::make_shared<console::state>(options.level, std::move(options.format), stream,
                                                   options.color.value_or(stream.shows_color() && allowed));
    }

    auto console::level() const noexcept -> log::level {
        return m_state->level.load(std::memory_order_relaxed);
    }

    auto console::level(log::level level) const noexcept -> void {
        m_state->level.store(level, std::memory_order_relaxed);
    }

    auto console::write(const log::record& record) const -> std::expected<void, rei::error> {
        if (record.level < level()) {
            return {};
        }

        auto line = std::string{};
        detail::render(m_state->format, record, m_state->color, line);
        line += '\n';
        if (const auto failed = m_state->stream.write(line)) {
            return std::unexpected(rei::error{failed, "failed to write to the console"});
        }

        return {};
    }

    auto console::flush() const -> std::expected<void, rei::error> {
        return {};
    }
} // namespace rei::log
