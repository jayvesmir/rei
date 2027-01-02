#pragma once

#include <expected>
#include <memory>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/log/record.hpp"

namespace rei::log {
    class memory {
      private:
        struct state;

        std::shared_ptr<memory::state> m_state;

      public:
        memory();

        [[nodiscard]] auto write(const log::record& record) const -> std::expected<void, rei::error>;
        [[nodiscard]] auto flush() const -> std::expected<void, rei::error>;

        [[nodiscard]] auto records() const -> std::vector<log::record>;
        auto clear() const -> void;
    };
} // namespace rei::log
