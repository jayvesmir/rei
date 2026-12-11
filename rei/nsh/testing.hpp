#pragma once

#include <chrono>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/nsh/app.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/element.hpp"
#include "rei/nsh/error_code.hpp"
#include "rei/nsh/task.hpp"

namespace rei::nsh::testing {
    using clock = rei_nsh_clock;

    struct dialog {
        std::optional<std::string> title;
        std::optional<std::string> message;
        std::vector<std::string> buttons;
    };

    class headless {
      private:
        std::shared_ptr<detail::kept_errors> m_kept;
        detail::headless_box m_app;

        static auto _listing(std::vector<std::string>& texts) -> rei_nsh_text_list {
            return rei_nsh_text_list{
                .into = &texts,
                .add = [](void* into, rei_nsh_str text) noexcept -> void {
                    static_cast<std::vector<std::string>*>(into)->emplace_back(text.data, text.size);
                },
            };
        }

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
                                                      detail::root(std::move(root), kept), clock,
                                                      detail::declares_windows<Root>)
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

        [[nodiscard]] auto window_ids() -> std::expected<std::vector<std::string>, rei::error> {
            auto ids = std::vector<std::string>{};
            return _step(detail::call(rei_nsh_headless_window_ids, m_app.get(), _listing(ids)))
                .transform([&] -> std::vector<std::string> { return std::move(ids); });
        }

        [[nodiscard]] auto press_window_close(std::string_view name) -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_press_window_close, m_app.get(),
                                      rei_nsh_str{.data = name.data(), .size = name.size()}));
        }

        [[nodiscard]] auto pending_dialog() -> std::expected<std::optional<testing::dialog>, rei::error> {
            auto shown = false;
            auto seen = testing::dialog{};
            auto sink = rei_nsh_dialog_sink{
                .into = &seen,
                .write = [](void* into, rei_nsh_dialog_field field, rei_nsh_str text) noexcept -> void {
                    auto& filled = *static_cast<testing::dialog*>(into);
                    auto written = std::string{text.data, text.size};
                    switch (field) {
                    case rei_nsh_dialog_field::title:
                        filled.title = std::move(written);
                        break;
                    case rei_nsh_dialog_field::message:
                        filled.message = std::move(written);
                        break;
                    case rei_nsh_dialog_field::button:
                        filled.buttons.push_back(std::move(written));
                        break;
                    }
                },
            };
            return _step(detail::call(rei_nsh_headless_pending_dialog, m_app.get(), &shown, sink))
                .transform([&] -> std::optional<testing::dialog> {
                    if (!shown) {
                        return std::nullopt;
                    }

                    return std::move(seen);
                });
        }

        [[nodiscard]] auto answer_dialog(std::string_view button,
                                         std::optional<std::string_view> text = std::nullopt)
            -> std::expected<void, rei::error> {
            auto typed = rei_nsh_text_option{.kind = rei_nsh_option_kind::absent, .text = {}};
            if (text) {
                typed = rei_nsh_text_option{
                    .kind = rei_nsh_option_kind::given,
                    .text = {.data = text->data(), .size = text->size()},
                };
            }

            return _step(detail::call(rei_nsh_headless_answer_dialog, m_app.get(),
                                      rei_nsh_str{.data = button.data(), .size = button.size()}, typed));
        }

        [[nodiscard]] auto dismiss_dialog() -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_dismiss_dialog, m_app.get()));
        }

        [[nodiscard]] auto back() -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_back, m_app.get()));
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
