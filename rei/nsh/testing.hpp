#pragma once

#include <chrono>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/nsh/app.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/element.hpp"
#include "rei/nsh/error_code.hpp"
#include "rei/nsh/task.hpp"

namespace rei::nsh::testing {
    using clock = rei_nsh_clock;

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
        [[nodiscard]] static auto start(Root root, testing::clock clock = testing::clock::system)
            -> std::expected<headless, rei::error> {
            auto kept = std::make_shared<detail::kept_errors>();
            return detail::make<detail::headless_box>(rei_nsh_headless_start,
                                                      detail::root(std::move(root), kept), clock)
                .transform([&](detail::headless_box app) -> headless {
                    return headless{std::move(kept), std::move(app)};
                });
        }

        [[nodiscard]] auto first_render() -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_first_render, m_app.get()));
        }

        [[nodiscard]] auto run_for(std::chrono::milliseconds time) -> std::expected<void, rei::error> {
            return detail::milliseconds_of(time, "a run's time")
                .and_then([this](std::uint64_t count) -> std::expected<void, rei::error> {
                    return _step(detail::call(rei_nsh_headless_run_for, m_app.get(), count));
                });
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

        [[nodiscard]] auto type_text(std::string_view selector, std::string_view text)
            -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_type_text, m_app.get(),
                                      rei_nsh_str{.data = selector.data(), .size = selector.size()},
                                      rei_nsh_str{.data = text.data(), .size = text.size()}));
        }

        [[nodiscard]] auto submit(std::string_view selector) -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_submit, m_app.get(),
                                      rei_nsh_str{.data = selector.data(), .size = selector.size()}));
        }

        [[nodiscard]] auto press_key(std::string_view keys) -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_press_key, m_app.get(),
                                      rei_nsh_str{.data = keys.data(), .size = keys.size()}));
        }

        [[nodiscard]] auto hold_keys(std::string_view keys) -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_hold_keys, m_app.get(),
                                      rei_nsh_str{.data = keys.data(), .size = keys.size()}, true));
        }

        [[nodiscard]] auto release_keys(std::string_view keys) -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_hold_keys, m_app.get(),
                                      rei_nsh_str{.data = keys.data(), .size = keys.size()}, false));
        }

        [[nodiscard]] auto scroll(std::string_view selector, float distance)
            -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_scroll, m_app.get(),
                                      rei_nsh_str{.data = selector.data(), .size = selector.size()},
                                      distance));
        }

        [[nodiscard]] auto drag(std::string_view selector, nsh::point offset)
            -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_drag, m_app.get(),
                                      rei_nsh_str{.data = selector.data(), .size = selector.size()}, offset));
        }

        [[nodiscard]] auto fail_images(std::string_view url) -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_fail_images, m_app.get(),
                                      rei_nsh_str{.data = url.data(), .size = url.size()}));
        }
    };

    [[nodiscard]] inline auto run_in_memory(nsh::root made, std::uint16_t columns, std::uint16_t rows,
                                            const nsh::app_options& options = {})
        -> std::expected<std::string, rei::error> {
        auto shown = std::string{};
        return detail::launch(rei_nsh_run_in_memory, made, options, columns, rows, detail::sink_into(shown))
            .transform([&] -> std::string { return std::move(shown); });
    }
} // namespace rei::nsh::testing
