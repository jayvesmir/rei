#pragma once

#include <expected>
#include <memory>
#include <string_view>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/element.hpp"
#include "rei/nsh/error_code.hpp"

namespace rei::nsh::testing {
    class headless {
      private:
        std::shared_ptr<detail::kept_errors> m_kept;
        detail::headless_box m_app;

        headless(std::shared_ptr<detail::kept_errors> kept, detail::headless_box app) noexcept
            : m_kept(std::move(kept)), m_app(std::move(app)) {}

        auto _step(std::expected<void, rei::error> ran) -> std::expected<void, rei::error> {
            if (!m_kept || (!ran && ran.error().code() == nsh::error_code::on_engine_thread)) {
                return ran;
            }
            if (auto first = m_kept->drain()) {
                return std::unexpected(std::move(*first));
            }

            return ran;
        }

      public:
        template <yields<nsh::element> Root>
        [[nodiscard]] static auto start(Root root) -> std::expected<headless, rei::error> {
            auto kept = std::make_shared<detail::kept_errors>();
            return detail::make<detail::headless_box>(rei_nsh_headless_start,
                                                      detail::root(std::move(root), kept))
                .transform([&](detail::headless_box app) -> headless {
                    return headless{std::move(kept), std::move(app)};
                });
        }

        [[nodiscard]] auto first_render() -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_first_render, m_app.get()));
        }

        [[nodiscard]] auto wait_for(std::string_view selector) -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_wait_for, m_app.get(),
                                      rei_nsh_str{.data = selector.data(), .size = selector.size()}));
        }

        [[nodiscard]] auto press(std::string_view selector) -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_press, m_app.get(),
                                      rei_nsh_str{.data = selector.data(), .size = selector.size()}));
        }

        [[nodiscard]] auto long_press(std::string_view selector) -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_long_press, m_app.get(),
                                      rei_nsh_str{.data = selector.data(), .size = selector.size()}));
        }

        [[nodiscard]] auto hover(std::string_view selector) -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_hover, m_app.get(),
                                      rei_nsh_str{.data = selector.data(), .size = selector.size()}));
        }

        [[nodiscard]] auto shows(std::string_view text) -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_shows, m_app.get(),
                                      rei_nsh_str{.data = text.data(), .size = text.size()}));
        }

        [[nodiscard]] auto layout(std::string_view selector) -> std::expected<nsh::bounds, rei::error> {
            auto placed = nsh::bounds{};
            return _step(detail::call(rei_nsh_headless_layout, m_app.get(),
                                      rei_nsh_str{.data = selector.data(), .size = selector.size()}, &placed))
                .transform([&] -> nsh::bounds { return placed; });
        }
    };
} // namespace rei::nsh::testing
