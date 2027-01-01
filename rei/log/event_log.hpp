#pragma once

#include <expected>
#include <memory>
#include <string>

#include "rei/core/error.hpp"
#include "rei/log/format.hpp"
#include "rei/log/record.hpp"

namespace rei::log {
    struct event_log_options {
        log::level level{log::level::warning};
        log::any_format format{log::text{}};
    };

    class event_log {
      private:
        struct state;

        std::shared_ptr<event_log::state> m_state;

        explicit event_log(std::shared_ptr<event_log::state> state) noexcept;

      public:
        [[nodiscard]] static auto open(std::string source, log::event_log_options options = {})
            -> std::expected<log::event_log, rei::error>;

        [[nodiscard]] auto level() const noexcept -> log::level;
        auto level(log::level level) const noexcept -> void;

        [[nodiscard]] auto write(const log::record& record) const -> std::expected<void, rei::error>;
        [[nodiscard]] auto flush() const -> std::expected<void, rei::error>;
    };
} // namespace rei::log
