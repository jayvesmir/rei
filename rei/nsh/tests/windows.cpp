#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <string>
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
} // namespace rei::nsh::tests
