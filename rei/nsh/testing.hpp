#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/nsh/app.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/element.hpp"
#include "rei/nsh/error_code.hpp"
#include "rei/nsh/task.hpp"

namespace rei::nsh::testing {
    using clock = rei_nsh_clock;
    using transform_step = rei_nsh_transform_step;

    struct drawn_view {
        float opacity;
        float effective_opacity;
        std::vector<testing::transform_step> transform;
        std::uint32_t background;
        float border_width;
        std::uint32_t border_color;
        float radius;
        std::uint32_t text_color;
        float text_size;
        nsh::edge_insets hit_slop;
        std::optional<nsh::selection> selection;
        std::vector<nsh::filter> filters;
        std::vector<nsh::filter> backdrop_filters;
        std::optional<nsh::macos_backdrop> macos_backdrop;
        std::optional<nsh::windows_material> windows_backdrop;
        std::optional<std::string> parent;
        std::vector<std::string> children;
    };

    struct dialog {
        std::optional<std::string> title;
        std::optional<std::string> message;
        std::vector<std::string> buttons;
    };

    struct accessibility_state : nsh::accessibility_state {
        bool disabled = false;
    };

    struct accessibility_node {
        std::optional<nsh::accessibility_role> role;
        std::optional<std::string> label;
        std::string name;
        std::optional<std::string> value;
        std::optional<std::string> description;
    };

    using environment = rei_nsh_environment;
    using audio_command = rei_nsh_audio_command;

    struct audio_call {
        testing::audio_command command;
        std::string source;
        std::optional<float> volume;
        std::optional<float> rate;
        std::optional<std::chrono::nanoseconds> position;
    };

    struct touch_down {
        std::string target;
        std::optional<nsh::point> position;
    };

    struct touch_move {
        nsh::point position;
    };

    struct touch_up {};

    struct touch_cancel {};

    struct touch_pause {
        std::optional<std::chrono::milliseconds> duration;
    };

    using touch_action = std::variant<testing::touch_down, testing::touch_move, testing::touch_up,
                                      testing::touch_cancel, testing::touch_pause>;

    struct touch_pointer {
        std::uint32_t id;
        std::vector<testing::touch_action> actions;
    };

    class headless {
      private:
        std::shared_ptr<detail::kept_errors> m_kept;
        detail::headless_box m_app;

        static auto _action_of(const testing::touch_action& action) -> rei_nsh_touch_action {
            auto made = rei_nsh_touch_action{
                .kind = rei_nsh_touch_action_kind::up,
                .target = {},
                .position_kind = rei_nsh_option_kind::absent,
                .position = {},
                .duration_kind = rei_nsh_option_kind::absent,
                .duration_ms = 0,
            };
            if (const auto* down = std::get_if<testing::touch_down>(&action)) {
                made.kind = rei_nsh_touch_action_kind::down;
                made.target = rei_nsh_str{.data = down->target.data(), .size = down->target.size()};
                if (down->position) {
                    made.position_kind = rei_nsh_option_kind::given;
                    made.position = *down->position;
                }
            } else if (const auto* moved = std::get_if<testing::touch_move>(&action)) {
                made.kind = rei_nsh_touch_action_kind::move;
                made.position_kind = rei_nsh_option_kind::given;
                made.position = moved->position;
            } else if (std::holds_alternative<testing::touch_cancel>(action)) {
                made.kind = rei_nsh_touch_action_kind::cancel;
            } else if (const auto* paused = std::get_if<testing::touch_pause>(&action)) {
                made.kind = rei_nsh_touch_action_kind::pause;
                if (paused->duration) {
                    made.duration_kind = rei_nsh_option_kind::given;
                    made.duration_ms = static_cast<std::uint64_t>(paused->duration->count());
                }
            }

            return made;
        }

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

        [[nodiscard]] auto _step(std::expected<void, rei::error> ran) -> std::expected<void, rei::error> {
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

        [[nodiscard]] auto window_attributes(std::string_view name)
            -> std::expected<nsh::window_attributes, rei::error> {
            auto set = nsh::window_attributes{};
            auto read = [&](void* seen) -> void {
                const auto& given = *static_cast<const rei_nsh_window_attributes*>(seen);
                auto toggled = [](rei_nsh_toggle toggle) -> std::optional<bool> {
                    if (toggle == rei_nsh_toggle::unset) {
                        return std::nullopt;
                    }

                    return toggle == rei_nsh_toggle::on;
                };
                auto optional = [](rei_nsh_option_kind kind, auto value) -> std::optional<decltype(value)> {
                    if (kind == rei_nsh_option_kind::absent) {
                        return std::nullopt;
                    }

                    return value;
                };
                auto nullable = [](rei_nsh_attribute_kind kind,
                                   auto value) -> std::optional<std::optional<decltype(value)>> {
                    switch (kind) {
                    case rei_nsh_attribute_kind::unset:
                        return std::nullopt;
                    case rei_nsh_attribute_kind::cleared:
                        return std::optional<decltype(value)>{};
                    case rei_nsh_attribute_kind::given:
                        return std::optional{value};
                    }
                    std::unreachable();
                };

                set = nsh::window_attributes{
                    .title = optional(given.title_kind, std::string{given.title.data, given.title.size}),
                    .title_bar = optional(
                        given.title_bar_kind,
                        nsh::title_bar{
                            .style = given.title_bar_style,
                            .height = optional(given.title_bar_height_kind, given.title_bar_height),
                            .controls_offset = optional(given.controls_offset_kind, given.controls_offset),
                        }),
                    .frame = optional(given.frame_kind, given.frame),
                    .min_size = nullable(given.min_size_kind, given.min_size),
                    .max_size = nullable(given.max_size_kind, given.max_size),
                    .aspect_ratio = nullable(given.aspect_ratio_kind, given.aspect_ratio),
                    .size_to_content = optional(given.size_to_content_kind, given.size_to_content),
                    .resizable = toggled(given.resizable),
                    .movable = toggled(given.movable),
                    .minimizable = toggled(given.minimizable),
                    .maximizable = toggled(given.maximizable),
                    .closable = toggled(given.closable),
                    .focusable = toggled(given.focusable),
                    .activate = toggled(given.activate),
                    .close_on_press = toggled(given.close_on_press),
                    .close_on_escape = toggled(given.close_on_escape),
                    .close_on_blur = toggled(given.close_on_blur),
                    .level = optional(given.level_kind, given.level),
                    .taskbar = toggled(given.taskbar),
                    .workspaces = optional(given.workspaces_kind, given.workspaces),
                    .transparent = toggled(given.transparent),
                    .backdrop = optional(given.backdrop_kind, given.backdrop),
                    .shadow = toggled(given.shadow),
                    .progress =
                        nullable(given.progress_kind,
                                 nsh::window_progress{
                                     .value = optional(given.progress_value_kind, given.progress_value),
                                     .state = given.progress_state,
                                 }),
                };
            };
            return _step(detail::call(rei_nsh_headless_window_attributes, m_app.get(),
                                      rei_nsh_str{.data = name.data(), .size = name.size()},
                                      detail::borrow(read)))
                .transform([&] -> nsh::window_attributes { return std::move(set); });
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

        [[nodiscard]] auto drawn(std::string_view selector)
            -> std::expected<testing::drawn_view, rei::error> {
            auto look = rei_nsh_drawn_look{};
            auto steps = std::vector<testing::transform_step>{};
            auto each_step = [&](void* step) -> void {
                steps.push_back(*static_cast<const testing::transform_step*>(step));
            };
            auto filters = std::vector<nsh::filter>{};
            auto each_filter = [&](void* seen) -> void {
                filters.push_back(*static_cast<const nsh::filter*>(seen));
            };
            auto backdrop_filters = std::vector<nsh::filter>{};
            auto each_backdrop_filter = [&](void* seen) -> void {
                backdrop_filters.push_back(*static_cast<const nsh::filter*>(seen));
            };
            auto parent = std::vector<std::string>{};
            auto children = std::vector<std::string>{};
            return _step(detail::call(rei_nsh_headless_drawn, m_app.get(),
                                      rei_nsh_str{.data = selector.data(), .size = selector.size()}, &look,
                                      detail::borrow(each_step), detail::borrow(each_filter),
                                      detail::borrow(each_backdrop_filter), _listing(parent),
                                      _listing(children)))
                .transform([&] -> testing::drawn_view {
                    auto selection = std::optional<nsh::selection>{};
                    if (look.selection_kind == rei_nsh_option_kind::given) {
                        selection = nsh::selection{.start = look.selection_start, .end = look.selection_end};
                    }
                    auto macos = std::optional<nsh::macos_backdrop>{};
                    if (look.macos_backdrop.kind == rei_nsh_option_kind::given) {
                        macos = look.macos_backdrop.backdrop;
                    }
                    auto windows = std::optional<nsh::windows_material>{};
                    if (look.windows_backdrop.kind == rei_nsh_option_kind::given) {
                        windows = look.windows_backdrop.backdrop;
                    }
                    auto outer = std::optional<std::string>{};
                    if (!parent.empty()) {
                        outer = std::move(parent.front());
                    }

                    return testing::drawn_view{
                        .opacity = look.opacity,
                        .effective_opacity = look.effective_opacity,
                        .transform = std::move(steps),
                        .background = look.background,
                        .border_width = look.border_width,
                        .border_color = look.border_color,
                        .radius = look.radius,
                        .text_color = look.text_color,
                        .text_size = look.text_size,
                        .hit_slop =
                            {
                                .top = look.hit_slop_top,
                                .right = look.hit_slop_right,
                                .bottom = look.hit_slop_bottom,
                                .left = look.hit_slop_left,
                            },
                        .selection = selection,
                        .filters = std::move(filters),
                        .backdrop_filters = std::move(backdrop_filters),
                        .macos_backdrop = macos,
                        .windows_backdrop = windows,
                        .parent = std::move(outer),
                        .children = std::move(children),
                    };
                });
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

        [[nodiscard]] auto load_image(std::string_view selector, nsh::pixel_size size)
            -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_load_image, m_app.get(),
                                      rei_nsh_str{.data = selector.data(), .size = selector.size()}, size));
        }

        [[nodiscard]] auto set_pixel_ratio(float ratio) -> std::expected<void, rei::error> {
            if (!std::isfinite(ratio) || ratio <= 0.0F) {
                return std::unexpected(rei::error{std::make_error_code(std::errc::invalid_argument),
                                                  "a pixel ratio is finite and above 0"});
            }

            return _step(detail::call(rei_nsh_headless_set_pixel_ratio, m_app.get(), ratio));
        }

        [[nodiscard]] auto wheel(std::string_view selector, nsh::point delta)
            -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_wheel, m_app.get(),
                                      rei_nsh_str{.data = selector.data(), .size = selector.size()}, delta));
        }

        [[nodiscard]] auto right_click(std::string_view selector) -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_right_click, m_app.get(),
                                      rei_nsh_str{.data = selector.data(), .size = selector.size()}));
        }

        [[nodiscard]] auto drop_files(std::string_view selector, std::span<const std::string> uris)
            -> std::expected<void, rei::error> {
            auto given = std::vector<rei_nsh_str>{};
            given.reserve(uris.size());
            for (const auto& uri : uris) {
                given.push_back(rei_nsh_str{.data = uri.data(), .size = uri.size()});
            }

            return _step(detail::call(rei_nsh_headless_drop_files, m_app.get(),
                                      rei_nsh_str{.data = selector.data(), .size = selector.size()},
                                      given.data(), given.size()));
        }

        [[nodiscard]] auto touch(std::span<const testing::touch_pointer> pointers)
            -> std::expected<void, rei::error> {
            auto actions = std::vector<std::vector<rei_nsh_touch_action>>{};
            auto given = std::vector<rei_nsh_touch_pointer>{};
            actions.reserve(pointers.size());
            given.reserve(pointers.size());
            for (const auto& pointer : pointers) {
                auto& listed = actions.emplace_back();
                for (const auto& action : pointer.actions) {
                    listed.push_back(_action_of(action));
                }

                given.push_back(rei_nsh_touch_pointer{
                    .id = pointer.id,
                    .actions = listed.data(),
                    .count = listed.size(),
                });
            }

            return _step(detail::call(rei_nsh_headless_touch, m_app.get(), given.data(), given.size()));
        }

        [[nodiscard]] auto accessibility_state(std::string_view selector)
            -> std::expected<testing::accessibility_state, rei::error> {
            auto read = rei_nsh_accessibility_state{};
            return _step(detail::call(rei_nsh_headless_accessibility_state, m_app.get(),
                                      rei_nsh_str{.data = selector.data(), .size = selector.size()}, &read))
                .transform([&] -> testing::accessibility_state {
                    auto seen = testing::accessibility_state{};
                    seen.disabled = read.disabled;
                    seen.selected = read.selected;
                    seen.busy = read.busy;
                    seen.has_popup = read.has_popup;
                    seen.invalid = read.invalid;
                    if (read.checked_kind == rei_nsh_option_kind::given) {
                        seen.checked = read.checked;
                    }
                    if (read.expanded_kind == rei_nsh_option_kind::given) {
                        seen.expanded = read.expanded;
                    }
                    if (read.pressed_kind == rei_nsh_option_kind::given) {
                        seen.pressed = read.pressed;
                    }
                    if (read.current_kind == rei_nsh_option_kind::given) {
                        seen.current = read.current;
                    }

                    return seen;
                });
        }

        [[nodiscard]] auto accessibility(std::string_view selector)
            -> std::expected<testing::accessibility_node, rei::error> {
            auto read = rei_nsh_accessibility_node{};
            auto seen = testing::accessibility_node{};
            auto sink = rei_nsh_accessibility_sink{
                .into = &seen,
                .write = [](void* into, rei_nsh_accessibility_text field, rei_nsh_str text) noexcept -> void {
                    auto& filled = *static_cast<testing::accessibility_node*>(into);
                    auto written = std::string{text.data, text.size};
                    switch (field) {
                    case rei_nsh_accessibility_text::label:
                        filled.label = std::move(written);
                        break;
                    case rei_nsh_accessibility_text::name:
                        filled.name = std::move(written);
                        break;
                    case rei_nsh_accessibility_text::value:
                        filled.value = std::move(written);
                        break;
                    case rei_nsh_accessibility_text::description:
                        filled.description = std::move(written);
                        break;
                    }
                },
            };
            return _step(detail::call(rei_nsh_headless_accessibility, m_app.get(),
                                      rei_nsh_str{.data = selector.data(), .size = selector.size()}, &read,
                                      sink))
                .transform([&] -> testing::accessibility_node {
                    if (read.role_kind == rei_nsh_option_kind::given) {
                        seen.role = read.role;
                    }

                    return std::move(seen);
                });
        }

        [[nodiscard]] auto set_environment(testing::environment environment)
            -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_set_environment, m_app.get(), environment));
        }

        [[nodiscard]] auto audio_calls() -> std::expected<std::vector<testing::audio_call>, rei::error> {
            auto calls = std::vector<testing::audio_call>{};
            auto each_call = [&](void* seen) -> void {
                const auto& given = *static_cast<const rei_nsh_audio_call*>(seen);
                auto number_of = [](rei_nsh_number_option option) -> std::optional<float> {
                    if (option.kind == rei_nsh_option_kind::absent) {
                        return std::nullopt;
                    }

                    return option.number;
                };
                auto position = std::optional<std::chrono::nanoseconds>{};
                if (given.position.kind == rei_nsh_option_kind::given) {
                    position = std::chrono::nanoseconds{given.position.nanoseconds};
                }

                calls.push_back(testing::audio_call{
                    .command = given.command,
                    .source = std::string{given.source.data, given.source.size},
                    .volume = number_of(given.volume),
                    .rate = number_of(given.rate),
                    .position = position,
                });
            };
            return _step(detail::call(rei_nsh_headless_audio_calls, m_app.get(), detail::borrow(each_call)))
                .transform([&] -> std::vector<testing::audio_call> { return std::move(calls); });
        }

        [[nodiscard]] auto end_audio() -> std::expected<void, rei::error> {
            return _step(detail::call(rei_nsh_headless_end_audio, m_app.get()));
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
