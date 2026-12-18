#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/nsh/nsh.hpp"
#include "rei/nsh/testing.hpp"

namespace rei::nsh::tests {
    namespace {
        constexpr auto windows_in_a_terminal = REI_NSH_BACKEND == 1;

        class held_page {
          private:
          public:
            static inline auto alive = std::atomic<std::int32_t>{0};

            held_page() { alive++; }
            held_page([[maybe_unused]] const held_page& other) { alive++; }
            held_page([[maybe_unused]] held_page&& other) noexcept { alive++; }
            ~held_page() { alive--; }

            auto operator=(const held_page&) -> held_page& = default;
            auto operator=(held_page&&) noexcept -> held_page& = default;
        };

        auto described(const std::optional<nsh::window_state>& seen) -> std::string {
            if (!seen) {
                return "no state";
            }

            constexpr auto modes = std::array<std::string_view, 3>{"normal", "maximized", "full screen"};
            return std::format("{}x{} {}{}{} @{}", seen->content_bounds.width, seen->content_bounds.height,
                               modes.at(static_cast<std::size_t>(std::to_underlying(seen->mode))),
                               seen->minimized ? " minimized" : "", seen->visible ? "" : " hidden",
                               seen->scale_factor);
        }

        template <typename Action> auto pressable(std::string_view name, Action action) -> nsh::view {
            return nsh::view().on_press(std::move(action)).child(nsh::text(name));
        }

        auto declared(nsh::signal<bool> inspecting, std::vector<nsh::open_change>& changes) -> nsh::windows {
            return nsh::windows()
                .window(nsh::window().id("main").title("Main").content(
                    [] -> nsh::text { return nsh::text("main content"); }))
                .window(nsh::window()
                            .id("inspector")
                            .kind(nsh::window_kind::panel)
                            .title("Inspector")
                            .open(inspecting)
                            .on_open_change([inspecting, &changes](const nsh::open_change& changed)
                                                -> std::expected<void, rei::error> {
                                changes.push_back(changed);
                                return inspecting.set(changed.open);
                            })
                            .content([held = held_page{}] -> nsh::text {
                                return nsh::text("inspector content");
                            }));
        }
    } // namespace

    static_assert(nsh::detail::declares_windows<decltype([] -> nsh::window { return {}; })>);
    static_assert(nsh::detail::declares_windows<decltype([] -> std::expected<nsh::windows, rei::error> {
        return nsh::windows();
    })>);
    static_assert(!nsh::detail::declares_windows<decltype([] -> nsh::view { return {}; })>);

    template <typename Kind>
    concept takes_window_chrome = requires(Kind made) {
        std::move(made).window_drag(true);
        std::move(made).window_control(nsh::window_control::close);
        std::move(made).window_resize(nsh::resize_edge::bottom_right);
    };

    static_assert(takes_window_chrome<nsh::view> && takes_window_chrome<nsh::text> &&
                  !takes_window_chrome<nsh::button> && !takes_window_chrome<nsh::progress>);

    TEST(nsh_windows, a_root_declares_its_windows_and_the_app_menu_opens_one) {
        auto baseline = held_page::alive.load();
        auto changes = std::vector<nsh::open_change>{};
        auto refused = std::optional<std::expected<void, rei::error>>{};

        auto app = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start([&] -> std::expected<nsh::windows, rei::error> {
            auto inspecting = nsh::signal{false};
            auto menu = nsh::set_application_menu(
                nsh::menu_item::submenu("View",
                                        nsh::menu_item("Inspector")
                                            .shortcut("mod+i")
                                            .on_select([inspecting] -> std::expected<void, rei::error> {
                                                return inspecting.set(true);
                                            })),
                nsh::menu_item::role(nsh::menu_role::quit));
            refused = nsh::set_application_menu(
                nsh::menu_item("Broken").shortcut("mod+no such key").on_select([held = held_page{}] -> void {
                }));
            if (!menu) {
                return std::unexpected(std::move(menu.error()));
            }

            return tests::declared(inspecting, changes);
        });
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        auto ids = app->window_ids();
        ASSERT_TRUE(ids) << ids.error();
        EXPECT_EQ(*ids, std::vector<std::string>{"main"});
        step = app->shows("main content");
        EXPECT_TRUE(step) << step.error();
        ASSERT_TRUE(refused);
        ASSERT_FALSE(*refused);
        EXPECT_EQ(refused->error().code(), nsh::error_code::failed);

        step = app->press_key("mod+i");
        ASSERT_TRUE(step) << step.error();
        ids = app->window_ids();
        ASSERT_TRUE(ids) << ids.error();
        EXPECT_EQ(*ids, (std::vector<std::string>{"main", "inspector"}));
        step = app->shows("inspector content");
        EXPECT_TRUE(step) << step.error();
        EXPECT_GT(held_page::alive, baseline);

        step = app->press_window_close("inspector");
        ASSERT_TRUE(step) << step.error();
        ids = app->window_ids();
        ASSERT_TRUE(ids) << ids.error();
        EXPECT_EQ(*ids, std::vector<std::string>{"main"});
        ASSERT_EQ(changes.size(), 1uz);
        EXPECT_FALSE(changes.front().open);
        EXPECT_EQ(changes.front().reason, nsh::close_cause::close_press);

        auto outside = nsh::set_application_menu(nsh::menu_item("Late"));
        ASSERT_FALSE(outside);
        EXPECT_EQ(outside.error().code(), nsh::error_code::off_engine_thread);

        app.reset();
        EXPECT_EQ(held_page::alive, baseline);

        if constexpr (windows_in_a_terminal) {
            auto shown = nsh::testing::run_in_memory(
                [] -> std::expected<nsh::windows, rei::error> {
                    auto closing =
                        nsh::set_timeout(std::chrono::milliseconds{0},
                                         [] -> std::expected<void, rei::error> { return nsh::quit(); });
                    if (!closing) {
                        return std::unexpected(std::move(closing.error()));
                    }

                    closing->detach();
                    return nsh::windows()
                        .window(
                            nsh::window().id("main").content([] -> nsh::text { return nsh::text("first"); }))
                        .window(nsh::window().id("second").content(
                            [] -> nsh::text { return nsh::text("second"); }));
                },
                30, 4);
            ASSERT_TRUE(shown) << shown.error();
            EXPECT_NE(shown->find("first"), std::string::npos) << *shown;
            EXPECT_NE(shown->find("second"), std::string::npos) << *shown;
        }
    }

    TEST(nsh_windows, an_alert_is_awaited_in_a_task_and_answered_by_the_driver) {
        auto app = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start([] -> nsh::view {
            auto said = nsh::signal<std::string>{"nothing chosen"};
            auto ask = [said](nsh::alert_dialog dialog) -> std::expected<void, rei::error> {
                return nsh::spawn([said, dialog = std::move(dialog)] mutable -> nsh::task {
                           auto answer = co_await std::move(dialog).show();
                           co_await said.set(std::format("{} / {}", answer.action.value_or("no action"),
                                                         answer.value.value_or("no value")));
                       })
                    .transform([](nsh::spawned made) -> void { made.detach(); });
            };

            return nsh::view()
                .child(nsh::text(said))
                .child(nsh::view()
                           .on_press([ask] -> std::expected<void, rei::error> {
                               return ask(nsh::alert_dialog()
                                              .title("Delete the photo?")
                                              .description("This cannot be undone.")
                                              .cancel("cancel", "Cancel")
                                              .destructive("delete", "Delete"));
                           })
                           .child(nsh::text("delete")))
                .child(nsh::view()
                           .on_press([ask] -> std::expected<void, rei::error> {
                               return ask(nsh::alert_dialog()
                                              .title("Rename")
                                              .input({.default_value = "Trip", .required = true})
                                              .cancel("cancel", "Cancel")
                                              .action("rename", "Rename"));
                           })
                           .child(nsh::text("rename")))
                .child(nsh::view()
                           .on_press([ask] -> std::expected<void, rei::error> {
                               return ask(nsh::alert_dialog()
                                              .title("Share")
                                              .action_sheet()
                                              .action("save", "Save")
                                              .cancel("cancel", "Cancel"));
                           })
                           .child(nsh::text("share")))
                .child(nsh::view()
                           .on_press([ask] -> std::expected<void, rei::error> {
                               return ask(nsh::alert_dialog().title("Nothing to press"));
                           })
                           .child(nsh::text("empty")));
        });
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        step = app->press("delete");
        ASSERT_TRUE(step) << step.error();
        auto pending = app->pending_dialog();
        ASSERT_TRUE(pending) << pending.error();
        ASSERT_TRUE(*pending);
        EXPECT_EQ((*pending)->title, "Delete the photo?");
        EXPECT_EQ((*pending)->message, "This cannot be undone.");
        EXPECT_EQ((*pending)->buttons, (std::vector<std::string>{"Cancel", "Delete"}));
        step = app->answer_dialog("Delete");
        ASSERT_TRUE(step) << step.error();
        step = app->shows("delete / no value");
        EXPECT_TRUE(step) << step.error();

        step = app->press("rename");
        ASSERT_TRUE(step) << step.error();
        step = app->answer_dialog("Rename", "Summer");
        ASSERT_TRUE(step) << step.error();
        step = app->shows("rename / Summer");
        EXPECT_TRUE(step) << step.error();

        step = app->press("share");
        ASSERT_TRUE(step) << step.error();
        step = app->dismiss_dialog();
        ASSERT_TRUE(step) << step.error();
        step = app->shows("no action / no value");
        EXPECT_TRUE(step) << step.error();
        pending = app->pending_dialog();
        ASSERT_TRUE(pending) << pending.error();
        EXPECT_FALSE(*pending);

        step = app->press("empty");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), nsh::error_code::failed);
        EXPECT_EQ(step.error().detail(), "an alert dialog needs an action");
    }

    TEST(nsh_windows, pages_are_pushed_and_popped_and_a_covered_page_keeps_its_state) {
        auto baseline = held_page::alive.load();
        auto app = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start([] -> nsh::view {
            auto routes = nsh::signal<std::vector<std::string>>{std::vector<std::string>{"home"}};
            auto page = [routes](nsh::read_signal<std::string> route,
                                 nsh::read_signal<std::size_t>) -> std::expected<nsh::nav_page, rei::error> {
                return route.get_untracked().transform([&](const std::string& name) -> nsh::nav_page {
                    auto count = nsh::signal{std::int32_t{0}};
                    auto made =
                        nsh::nav_page().title(name).on_dismiss([routes] -> std::expected<void, rei::error> {
                            return routes.update(
                                [](std::vector<std::string>& now) -> void { now.pop_back(); });
                        });
                    if (name == "home") {
                        return std::move(made)
                            .child(nsh::text([count] -> std::expected<std::string, rei::error> {
                                return count.with([](std::int32_t now) -> std::string {
                                    return std::format("count {}", now);
                                });
                            }))
                            .child(nsh::view()
                                       .on_press([count] -> std::expected<void, rei::error> {
                                           return count.update([](std::int32_t& now) -> void { now++; });
                                       })
                                       .child(nsh::text("add")))
                            .child(nsh::view()
                                       .on_press([routes] -> std::expected<void, rei::error> {
                                           return routes.update([](std::vector<std::string>& now) -> void {
                                               now.emplace_back("detail");
                                           });
                                       })
                                       .child(nsh::text("open")));
                    }

                    return std::move(made).child(
                        nsh::text([held = held_page{}] -> std::string { return "detail page"; }));
                });
            };

            return nsh::view().child(nsh::nav_stack().child(
                nsh::each(routes, [](const std::string& route) -> std::string { return route; }, page)));
        });
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        step = app->press("add");
        ASSERT_TRUE(step) << step.error();
        step = app->shows("count 1");
        EXPECT_TRUE(step) << step.error();

        step = app->press("open");
        ASSERT_TRUE(step) << step.error();
        step = app->shows("detail page");
        EXPECT_TRUE(step) << step.error();
        EXPECT_GT(held_page::alive, baseline);

        step = app->back();
        ASSERT_TRUE(step) << step.error();
        step = app->shows("count 1");
        EXPECT_TRUE(step) << step.error();
        EXPECT_FALSE(app->shows("detail page"));
        EXPECT_EQ(held_page::alive, baseline);

        app.reset();
        EXPECT_EQ(held_page::alive, baseline);
    }

    TEST(nsh_windows, a_window_is_controlled_from_code_and_its_state_and_the_ratio_are_tracked) {
        auto outside = std::optional<std::expected<nsh::window_ref, rei::error>>{};
        auto in_listener = std::optional<std::expected<std::string, rei::error>>{};
        auto after_close = std::optional<std::expected<std::optional<nsh::window_state>, rei::error>>{};
        auto held = std::optional<nsh::window_ref>{};
        auto seen = std::vector<std::string>{};
        auto close_presses = 0;

        auto app = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start(
            [&] -> nsh::windows {
                outside = nsh::current_window();
                auto controlled = [&] -> std::expected<nsh::view, rei::error> {
                    auto window = nsh::current_window();
                    if (!window) {
                        return std::unexpected(std::move(window.error()));
                    }

                    held = *window;
                    auto watched = nsh::effect([window = *window, &seen] -> std::expected<void, rei::error> {
                        return window.state().transform(
                            [&](const std::optional<nsh::window_state>& state) -> void {
                                auto now = tests::described(state);
                                if (seen.empty() || seen.back() != now) {
                                    seen.push_back(std::move(now));
                                }
                            });
                    });
                    if (!watched) {
                        return std::unexpected(std::move(watched.error()));
                    }

                    return tests::pressable("run", [window = *window] -> std::expected<void, rei::error> {
                        return nsh::spawn([window] -> nsh::task {
                                   auto tick = std::chrono::milliseconds{10};
                                   co_await window.resize({.width = 640.0F, .height = 480.0F});
                                   co_await nsh::timer(tick);
                                   co_await window.minimize();
                                   co_await nsh::timer(tick);
                                   co_await window.restore();
                                   co_await nsh::timer(tick);
                                   co_await window.set_mode(nsh::window_mode::maximized);
                                   co_await nsh::timer(tick);
                                   co_await window.set_mode(nsh::window_mode::normal);
                                   co_await nsh::timer(tick);
                                   co_await window.hide();
                                   co_await nsh::timer(tick);
                                   co_await window.show();
                                   co_await nsh::timer(tick);
                                   co_await window.focus();
                                   co_await window.close();
                               })
                            .transform([](nsh::spawned made) -> void { made.detach(); });
                    });
                };

                return nsh::windows()
                    .window(nsh::window()
                                .id("main")
                                .default_size({.width = 400.0F, .height = 300.0F})
                                .close_on_press(false)
                                .transparent(true)
                                .on_close_press([&close_presses] -> void { close_presses++; })
                                .content(controlled))
                    .window(nsh::window()
                                .id("probe")
                                .default_size({.width = 300.0F, .height = 200.0F})
                                .content([&] -> nsh::view {
                                    return nsh::view()
                                        .child(nsh::text([] -> std::expected<std::string, rei::error> {
                                            return nsh::pixel_ratio().transform(
                                                [](float ratio) -> std::string {
                                                    return std::format("ratio {}", ratio);
                                                });
                                        }))
                                        .child(tests::pressable("probe", [&] -> void {
                                            in_listener =
                                                nsh::current_window()
                                                    .and_then(
                                                        [](const nsh::window_ref& window)
                                                            -> std::expected<std::optional<nsh::window_state>,
                                                                             rei::error> {
                                                            return window.state();
                                                        })
                                                    .transform(tests::described);
                                            after_close = held->state();
                                        }));
                                }));
            },
            nsh::testing::clock::manual);
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(outside);
        ASSERT_FALSE(*outside);
        EXPECT_EQ(outside->error().code(), nsh::error_code::failed);
        ASSERT_TRUE(held);

        auto refused = held->resize({.width = 0.0F, .height = 480.0F});
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().code(), std::errc::invalid_argument);
        refused = held->minimize();
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().code(), nsh::error_code::off_engine_thread);

        step = app->shows("ratio 1");
        EXPECT_TRUE(step) << step.error();
        step = app->set_pixel_ratio(2.0F);
        ASSERT_TRUE(step) << step.error();
        step = app->shows("ratio 2");
        EXPECT_TRUE(step) << step.error();

        step = app->press_window_close("main");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(close_presses, 1);
        auto ids = app->window_ids();
        ASSERT_TRUE(ids) << ids.error();
        EXPECT_EQ(*ids, (std::vector<std::string>{"main", "probe"}));

        step = app->press("run");
        ASSERT_TRUE(step) << step.error();
        step = app->run_for(std::chrono::milliseconds{200});
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(seen, (std::vector<std::string>{
                            "no state",
                            "400x300 normal @1",
                            "640x480 normal @1",
                            "640x480 normal minimized hidden @1",
                            "640x480 normal @1",
                            "1920x1080 maximized @1",
                            "640x480 normal @1",
                            "640x480 normal hidden @1",
                            "640x480 normal @1",
                        }));
        ids = app->window_ids();
        ASSERT_TRUE(ids) << ids.error();
        EXPECT_EQ(*ids, std::vector<std::string>{"probe"});

        step = app->press("probe");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(in_listener);
        ASSERT_TRUE(*in_listener) << in_listener->error();
        EXPECT_EQ(**in_listener, "300x200 normal @1");
        ASSERT_TRUE(after_close);
        ASSERT_FALSE(*after_close);
        EXPECT_EQ(after_close->error().code(), nsh::error_code::disposed);
    }

    TEST(nsh_windows, attributes_reach_a_window_from_its_declaration_a_binding_and_its_ref) {
        auto title_bar = std::optional<std::expected<nsh::edge_insets, rei::error>>{};

        auto app = nsh::testing::headless::start([&] -> nsh::windows {
            auto working = nsh::signal{false};

            return nsh::windows()
                .window(
                    nsh::window()
                        .id("palette")
                        .attributes({
                            .title = "Palette",
                            .title_bar =
                                nsh::title_bar{
                                    .style = nsh::title_bar_style::hidden,
                                    .height = 44.0F,
                                    .controls_offset = nsh::point{.x = 12.0F, .y = 14.0F},
                                },
                            .frame = nsh::window_frame::none,
                            .min_size = nsh::size{.width = 200.0F, .height = 100.0F},
                            .max_size = nsh::size{.width = 800.0F, .height = 600.0F},
                            .aspect_ratio = 1.5F,
                            .size_to_content = nsh::size_to_content::width,
                            .resizable = false,
                            .movable = true,
                            .minimizable = false,
                            .maximizable = true,
                            .closable = false,
                            .focusable = true,
                            .activate = false,
                            .close_on_press = true,
                            .close_on_escape = false,
                            .close_on_blur = true,
                            .level = nsh::window_level::above_dock,
                            .taskbar = false,
                            .workspaces = nsh::workspaces::all,
                            .transparent = true,
                            .backdrop = nsh::window_backdrop::hud,
                            .shadow = false,
                        })
                        .attributes([=] -> std::expected<nsh::window_attributes, rei::error> {
                            return working.get().transform([](bool now) -> nsh::window_attributes {
                                if (!now) {
                                    return {.progress = std::optional<nsh::window_progress>{}};
                                }

                                return {
                                    .progress = nsh::window_progress{.value = 0.25F,
                                                                     .state = nsh::progress_state::paused},
                                };
                            });
                        })
                        .content([&, working] -> std::expected<nsh::view, rei::error> {
                            return nsh::current_window().transform([&](nsh::window_ref window) -> nsh::view {
                                return nsh::view()
                                    .child(tests::pressable(
                                        "work",
                                        [=] -> std::expected<void, rei::error> { return working.set(true); }))
                                    .child(tests::pressable("change",
                                                            [&, window] -> std::expected<void, rei::error> {
                                                                title_bar = window.title_bar();
                                                                return window.set({
                                                                    .title = "Renamed",
                                                                    .max_size = std::optional<nsh::size>{},
                                                                    .closable = true,
                                                                    .level = nsh::window_level::floating,
                                                                });
                                                            }));
                            });
                        }))
                .window(nsh::window()
                            .id("glass")
                            .backdrop(nsh::window_backdrop::sidebar)
                            .content([] -> nsh::text { return nsh::text("glass content"); }));
        });
        ASSERT_TRUE(app) << app.error();
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        auto declared = app->window_attributes("palette");
        ASSERT_TRUE(declared) << declared.error();
        EXPECT_EQ(declared->title, "Palette");
        ASSERT_TRUE(declared->title_bar);
        EXPECT_EQ(declared->title_bar->style, nsh::title_bar_style::hidden);
        EXPECT_EQ(declared->title_bar->height, 44.0F);
        ASSERT_TRUE(declared->title_bar->controls_offset);
        EXPECT_EQ(declared->title_bar->controls_offset->x, 12.0F);
        EXPECT_EQ(declared->title_bar->controls_offset->y, 14.0F);
        EXPECT_EQ(declared->frame, nsh::window_frame::none);
        ASSERT_TRUE(declared->min_size && *declared->min_size);
        EXPECT_EQ((*declared->min_size)->width, 200.0F);
        EXPECT_EQ((*declared->min_size)->height, 100.0F);
        ASSERT_TRUE(declared->max_size && *declared->max_size);
        EXPECT_EQ((*declared->max_size)->width, 800.0F);
        EXPECT_EQ((*declared->max_size)->height, 600.0F);
        EXPECT_EQ(declared->aspect_ratio, std::optional{std::optional{1.5F}});
        EXPECT_EQ(declared->size_to_content, nsh::size_to_content::width);
        EXPECT_EQ(declared->resizable, false);
        EXPECT_EQ(declared->movable, true);
        EXPECT_EQ(declared->minimizable, false);
        EXPECT_EQ(declared->maximizable, true);
        EXPECT_EQ(declared->closable, false);
        EXPECT_EQ(declared->focusable, true);
        EXPECT_EQ(declared->activate, false);
        EXPECT_EQ(declared->close_on_press, true);
        EXPECT_EQ(declared->close_on_escape, false);
        EXPECT_EQ(declared->close_on_blur, true);
        EXPECT_EQ(declared->level, nsh::window_level::above_dock);
        EXPECT_EQ(declared->taskbar, false);
        EXPECT_EQ(declared->workspaces, nsh::workspaces::all);
        EXPECT_EQ(declared->transparent, true);
        EXPECT_EQ(declared->backdrop, nsh::window_backdrop::hud);
        EXPECT_EQ(declared->shadow, false);
        ASSERT_TRUE(declared->progress);
        EXPECT_FALSE(*declared->progress);

        auto glass = app->window_attributes("glass");
        ASSERT_TRUE(glass) << glass.error();
        EXPECT_EQ(glass->backdrop, nsh::window_backdrop::sidebar);
        EXPECT_EQ(glass->title, "");
        EXPECT_EQ(glass->closable, true);
        ASSERT_TRUE(glass->max_size);
        EXPECT_FALSE(*glass->max_size);
        EXPECT_EQ(glass->level, nsh::window_level::normal);

        step = app->press("work");
        ASSERT_TRUE(step) << step.error();
        auto bound = app->window_attributes("palette");
        ASSERT_TRUE(bound) << bound.error();
        ASSERT_TRUE(bound->progress && *bound->progress);
        EXPECT_EQ((*bound->progress)->value, 0.25F);
        EXPECT_EQ((*bound->progress)->state, nsh::progress_state::paused);
        EXPECT_EQ(bound->backdrop, nsh::window_backdrop::hud);

        step = app->press_window_close("palette");
        ASSERT_FALSE(step);
        EXPECT_NE(step.error().detail().find("closable"), std::string::npos) << step.error();

        step = app->press("change");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(title_bar);
        EXPECT_TRUE(*title_bar) << title_bar->error();
        auto changed = app->window_attributes("palette");
        ASSERT_TRUE(changed) << changed.error();
        EXPECT_EQ(changed->title, "Renamed");
        ASSERT_TRUE(changed->max_size);
        EXPECT_FALSE(*changed->max_size);
        EXPECT_EQ(changed->closable, true);
        EXPECT_EQ(changed->level, nsh::window_level::floating);
        EXPECT_EQ(changed->aspect_ratio, std::optional{std::optional{1.5F}});
        EXPECT_EQ(changed->shadow, false);

        step = app->press_window_close("palette");
        ASSERT_TRUE(step) << step.error();
        auto ids = app->window_ids();
        ASSERT_TRUE(ids) << ids.error();
        EXPECT_EQ(*ids, std::vector<std::string>{"glass"});

        auto missing = app->window_attributes("nowhere");
        ASSERT_FALSE(missing);
        EXPECT_EQ(missing.error().code(), nsh::error_code::step);
    }

    TEST(nsh_windows, views_take_the_window_chrome_roles) {
        auto chrome = std::optional<std::optional<rei::error>>{};
        auto app = nsh::testing::headless::start([&] -> nsh::view {
            auto bar = nsh::view()
                           .window_drag(true)
                           .child(nsh::view().window_control(nsh::window_control::close))
                           .child(nsh::view().window_resize(nsh::resize_edge::bottom_right))
                           .child(nsh::text("title").window_drag([] -> bool { return false; }));
            chrome = bar.error();
            return bar;
        });
        ASSERT_TRUE(app) << app.error();
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(chrome);
        EXPECT_FALSE(*chrome) << **chrome;
        step = app->shows("title");
        EXPECT_TRUE(step) << step.error();
    }
} // namespace rei::nsh::tests
