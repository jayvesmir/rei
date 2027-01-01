#pragma once

#include <expected>
#include <memory>
#include <string>

#include "rei/core/error.hpp"
#include "rei/log/format.hpp"
#include "rei/log/record.hpp"

namespace rei::log {
    struct oslog_options {
        log::level level{log::level::trace};
        log::any_format format{log::pattern{"{message}{fields} ({file}:{line})"}};
    };

    class oslog {
      private:
        struct state;

        std::shared_ptr<oslog::state> m_state;

      public:
        explicit oslog(std::string subsystem, log::oslog_options options = {});

        [[nodiscard]] auto level() const noexcept -> log::level;
        auto level(log::level level) const noexcept -> void;

        [[nodiscard]] auto write(const log::record& record) const -> std::expected<void, rei::error>;
        [[nodiscard]] auto flush() const -> std::expected<void, rei::error>;
    };
} // namespace rei::log
