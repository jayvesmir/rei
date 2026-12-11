#pragma once

#include <expected>
#include <optional>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/nsh/error_code.hpp"

namespace rei::nsh::detail {
    template <typename Owner> class built {
      private:
        std::expected<Owner, rei::error> m_made;

      public:
        explicit built(std::expected<Owner, rei::error> made) : m_made(std::move(made)) {}

        template <typename Apply> auto apply(Apply apply) -> void {
            if (!m_made) {
                return;
            }
            if (!*m_made) {
                m_made = std::unexpected(rei::error{nsh::error_code::failed, "the builder was given away"});
                return;
            }

            if (auto done = apply(m_made->get()); !done) {
                m_made = std::unexpected(std::move(done.error()));
            }
        }

        [[nodiscard]] auto error() const -> std::optional<rei::error> {
            if (m_made) {
                return std::nullopt;
            }

            return m_made.error();
        }

        [[nodiscard]] auto take() -> std::expected<Owner, rei::error> {
            return std::exchange(
                m_made, std::unexpected(rei::error{nsh::error_code::failed, "the builder was given away"}));
        }
    };
} // namespace rei::nsh::detail
