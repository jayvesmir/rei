#pragma once

#include <expected>
#include <memory>
#include <stop_token>

#include "rei/core/error.hpp"

namespace rei::core {
    class stop_signals {
      private:
        struct state;

        std::unique_ptr<stop_signals::state> m_state;

        explicit stop_signals(std::unique_ptr<stop_signals::state> state) noexcept;

      public:
        stop_signals(stop_signals&& other) noexcept;
        auto operator=(stop_signals&& other) noexcept -> stop_signals&;
        ~stop_signals();

        [[nodiscard]] static auto make() -> std::expected<core::stop_signals, rei::error>;

        [[nodiscard]] auto token() const noexcept -> std::stop_token;
    };
} // namespace rei::core
