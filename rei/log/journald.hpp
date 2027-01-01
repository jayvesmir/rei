#pragma once

#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

#include "rei/core/error.hpp"
#include "rei/log/record.hpp"

namespace rei::log {
    struct journald_options {
        log::level level{log::level::trace};
        std::filesystem::path socket{"/run/systemd/journal/socket"};
        std::optional<std::string> identifier{};
    };

    class journald {
      private:
        struct state;

        std::shared_ptr<journald::state> m_state;

        explicit journald(std::shared_ptr<journald::state> state) noexcept;

      public:
        [[nodiscard]] static auto open(log::journald_options options = {})
            -> std::expected<log::journald, rei::error>;

        [[nodiscard]] auto level() const noexcept -> log::level;
        auto level(log::level level) const noexcept -> void;

        [[nodiscard]] auto write(const log::record& record) const -> std::expected<void, rei::error>;
        [[nodiscard]] auto flush() const -> std::expected<void, rei::error>;
    };
} // namespace rei::log
