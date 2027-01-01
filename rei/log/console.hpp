#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>

#include "rei/core/error.hpp"
#include "rei/log/format.hpp"
#include "rei/log/record.hpp"

namespace rei::log {
    enum class stream : std::uint8_t {
        error,
        output,
    };

    struct console_options {
        log::level level{log::level::trace};
        log::any_format format{log::text{}};
        std::optional<bool> color{};
        log::stream stream{log::stream::error};
    };

    class console {
      private:
        struct state;

        std::shared_ptr<console::state> m_state;

      public:
        explicit console(log::console_options options = {});

        [[nodiscard]] auto level() const noexcept -> log::level;
        auto level(log::level level) const noexcept -> void;

        [[nodiscard]] auto write(const log::record& record) const -> std::expected<void, rei::error>;
        [[nodiscard]] auto flush() const -> std::expected<void, rei::error>;
    };
} // namespace rei::log
