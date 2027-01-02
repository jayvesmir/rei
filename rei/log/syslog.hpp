#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

#include "rei/core/error.hpp"
#include "rei/log/format.hpp"
#include "rei/log/record.hpp"

namespace rei::log {
    enum class syslog_facility : std::uint8_t {
        user = 1,
        daemon = 3,
        local0 = 16,
        local1 = 17,
        local2 = 18,
        local3 = 19,
        local4 = 20,
        local5 = 21,
        local6 = 22,
        local7 = 23,
    };

    struct syslog_options {
        log::level level{log::level::trace};
        log::any_format format{log::pattern{"{message}{fields}"}};
        std::filesystem::path socket{"/dev/log"};
        std::optional<std::string> identifier{};
        log::syslog_facility facility{log::syslog_facility::user};
    };

    class syslog {
      private:
        struct state;

        std::shared_ptr<syslog::state> m_state;

        explicit syslog(std::shared_ptr<syslog::state> state) noexcept;

      public:
        [[nodiscard]] static auto open(log::syslog_options options = {})
            -> std::expected<log::syslog, rei::error>;

        [[nodiscard]] auto level() const noexcept -> log::level;
        auto level(log::level level) const noexcept -> void;

        [[nodiscard]] auto write(const log::record& record) const -> std::expected<void, rei::error>;
        [[nodiscard]] auto flush() const -> std::expected<void, rei::error>;
    };
} // namespace rei::log
