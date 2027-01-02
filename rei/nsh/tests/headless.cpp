#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/nsh/nsh.hpp"
#include "rei/nsh/testing.hpp"

namespace rei::nsh::tests {
    static_assert(!std::is_copy_constructible_v<nsh::element> &&
                  std::is_nothrow_move_constructible_v<nsh::element>);
    static_assert(std::convertible_to<nsh::view, nsh::element> &&
                  std::convertible_to<nsh::text, nsh::element>);

    TEST(nsh_headless, a_press_runs_its_listener_and_returns_its_failure) {
        auto presses = std::atomic<std::int32_t>{0};
        auto inside = std::expected<void, rei::error>{};
        auto app = std::optional<nsh::testing::headless>{};

        auto started = nsh::testing::headless::start([&] -> nsh::view {
            return nsh::view()
                .child(nsh::view()
                           .on_press([&] -> void {
                               presses++;
                               inside = app->press("add");
                           })
                           .child(nsh::text("add")))
                .child(nsh::view()
                           .on_press([] -> std::expected<void, rei::error> {
                               return std::unexpected(
                                   rei::error{std::make_error_code(std::errc::invalid_argument), "refused"});
                           })
                           .child(nsh::text("refuse")));
        });
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));

        auto shown = app->wait_for("add");
        ASSERT_TRUE(shown) << shown.error();
        auto pressed = app->press("add");
        ASSERT_TRUE(pressed) << pressed.error();
        EXPECT_EQ(presses, 1);
        ASSERT_FALSE(inside);
        EXPECT_EQ(inside.error().code(), nsh::error_code::on_engine_thread);

        auto refused = app->press("refuse");
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().code(), std::make_error_code(std::errc::invalid_argument));
        EXPECT_EQ(refused.error().detail(), "refused");

        pressed = app->press("add");
        EXPECT_TRUE(pressed) << pressed.error();
        EXPECT_EQ(presses, 2);

        auto missing = app->press("missing");
        ASSERT_FALSE(missing);
        EXPECT_EQ(missing.error().code(), nsh::error_code::step);
        EXPECT_NE(missing.error().detail().find("`missing`"), std::string::npos) << missing.error();
    }

    TEST(nsh_headless, a_listener_that_takes_the_value_of_a_failure_fails_with_that_failure) {
        auto unread = std::expected<std::int32_t, rei::error>{
            std::unexpect, rei::error{std::make_error_code(std::errc::io_error), "unread"}};
        auto app = nsh::testing::headless::start([&] -> nsh::view {
            return nsh::view()
                .on_press([&] -> void { std::ignore = unread.value(); })
                .child(nsh::text("read"));
        });
        ASSERT_TRUE(app) << app.error();

        auto step = app->wait_for("read");
        ASSERT_TRUE(step) << step.error();
        step = app->press("read");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), unread.error().code());
        EXPECT_EQ(step.error().detail(), unread.error().detail());
        EXPECT_EQ(step.error().location().line(), unread.error().location().line());
    }

    TEST(nsh_headless, the_screen_follows_a_signal) {
        auto app = nsh::testing::headless::start([] -> nsh::view {
            auto count = nsh::signal{0};
            auto label = nsh::signal<std::string>{"before"};

            return nsh::view()
                .child(nsh::text([=] -> std::expected<std::string, rei::error> {
                    return count.with(
                        [](std::int32_t value) -> std::string { return std::format("count {}", value); });
                }))
                .child(nsh::text(
                    [=] -> std::string { return std::format("{:x>64}", count.get().value_or(-1)); }))
                .child(nsh::text(label))
                .child(nsh::view()
                           .on_press([=] -> std::expected<void, rei::error> {
                               return count.update([](std::int32_t& value) -> void { value++; })
                                   .and_then(
                                       [=] -> std::expected<void, rei::error> { return label.set("after"); });
                           })
                           .child(nsh::text("add")));
        });
        ASSERT_TRUE(app) << app.error();

        auto step = app->wait_for("count 0");
        ASSERT_TRUE(step) << step.error();
        step = app->shows(std::format("{:x>64}", 0));
        EXPECT_TRUE(step) << step.error();
        step = app->shows("before");
        EXPECT_TRUE(step) << step.error();

        step = app->press("add");
        ASSERT_TRUE(step) << step.error();
        step = app->wait_for("count 1");
        ASSERT_TRUE(step) << step.error();
        step = app->shows(std::format("{:x>64}", 1));
        EXPECT_TRUE(step) << step.error();
        step = app->shows("after");
        EXPECT_TRUE(step) << step.error();
    }

    TEST(nsh_headless, a_root_failure_stays_with_its_app) {
        auto entered = std::atomic<bool>{false};
        auto failing = nsh::testing::headless::start([&entered] -> nsh::view {
            auto label = nsh::text("given twice");
            auto first = nsh::view().child(std::move(label));
            entered = true;
            entered.notify_one();
            return nsh::view().child(std::move(label));
        });
        ASSERT_TRUE(failing) << failing.error();
        entered.wait(false);

        auto other = nsh::testing::headless::start([] -> nsh::text { return nsh::text("other"); });
        ASSERT_TRUE(other) << other.error();
        auto shown = other->wait_for("other");
        EXPECT_TRUE(shown) << shown.error();
        shown = other->shows("other");
        EXPECT_TRUE(shown) << shown.error();
        auto absent = other->shows("given twice");
        ASSERT_FALSE(absent);
        EXPECT_EQ(absent.error().code(), nsh::error_code::step);

        auto failed = failing->first_render();
        ASSERT_FALSE(failed);
        EXPECT_EQ(failed.error().code(), nsh::error_code::empty_element);
    }

    template <typename Kind>
    concept takes_builder_calls = requires(Kind made) { std::move(made).tw("p-4"); } ||
                                  requires(Kind made) { std::move(made).style("width", 1); } ||
                                  requires(Kind made) { std::move(made).child(nsh::view()); } ||
                                  requires(Kind made) { std::move(made).on_press([] -> void {}); };

    static_assert(takes_builder_calls<nsh::view> && takes_builder_calls<nsh::element> &&
                  !takes_builder_calls<nsh::region>);
    static_assert(std::convertible_to<nsh::region, nsh::element> &&
                  !std::is_copy_constructible_v<nsh::region>);

    class unreadable_source {
      private:
      public:
        operator std::string_view() const { throw std::runtime_error("no source"); }
    };

    TEST(nsh_element, an_element_carries_its_error_instead_of_undefined_behavior) {
        auto label = nsh::text("given twice");
        auto first = nsh::view().child(std::move(label));
        auto second = nsh::view().child(std::move(label));
        auto outer = nsh::view().child(std::move(second));

        EXPECT_FALSE(first.error());
        ASSERT_TRUE(outer.error());
        EXPECT_EQ(outer.error()->code(), nsh::error_code::empty_element);

        auto moved = nsh::view();
        auto kept = std::move(moved);
        moved.tw("p-4");
        EXPECT_FALSE(kept.error());
        ASSERT_TRUE(moved.error());
        EXPECT_EQ(moved.error()->code(), nsh::error_code::empty_element);

        auto branch = nsh::when(true, [] -> nsh::text { return nsh::text("branch"); });
        EXPECT_FALSE(branch.error());

        auto elements = std::vector<nsh::element>{};
        elements.push_back(nsh::view());
        elements.push_back(nsh::text("text"));
        elements.push_back(std::move(branch));
        elements.emplace_back(nsh::dynamic([] -> nsh::view { return {}; }));
        for (const auto& held : elements) {
            EXPECT_FALSE(held.error()) << *held.error();
        }

        nsh::element converted = nsh::catch_error([] -> nsh::view { return {}; },
                                                  [](const rei::error&) -> nsh::view { return {}; });
        converted.tw("p-4");
        ASSERT_TRUE(converted.error());
        EXPECT_EQ(converted.error()->code(), nsh::error_code::failed);
        EXPECT_NE(converted.error()->detail().find("region"), std::string::npos) << *converted.error();

        nsh::element restyled = nsh::dynamic([] -> nsh::view { return {}; });
        restyled.style("width", 10);
        ASSERT_TRUE(restyled.error());
        EXPECT_EQ(restyled.error()->code(), nsh::error_code::failed);

        auto parent = nsh::view().child(nsh::when(false, [] -> nsh::text { return nsh::text("never"); }));
        EXPECT_FALSE(parent.error());

        auto unreadable = nsh::image(unreadable_source{});
        ASSERT_TRUE(unreadable.error());
        EXPECT_EQ(unreadable.error()->code(), nsh::error_code::failed);
        EXPECT_NE(unreadable.error()->detail().find("no source"), std::string::npos) << *unreadable.error();
    }

    TEST(nsh_element, an_element_nests_to_its_limit_and_what_a_region_builds_counts_anew) {
        auto nested = [](nsh::element inner, std::size_t views) -> nsh::element {
            for (auto i = 0uz; i < views; i++) {
                inner = nsh::view().child(std::move(inner));
            }

            return inner;
        };
        auto pages = [](std::size_t stacks) -> nsh::element {
            auto inner = nsh::element{nsh::text("inner")};
            for (auto i = 0uz; i < stacks; i++) {
                inner = nsh::nav_stack().child(nsh::nav_page().child(std::move(inner)));
            }

            return inner;
        };
        auto too_deep = std::vector<std::optional<rei::error>>{};

        auto app = nsh::testing::headless::start([&] -> nsh::element {
            too_deep.push_back(nested(nsh::text("inner"), 128).error());
            too_deep.push_back(pages(64).error());

            return nested(nsh::dynamic([nested] -> nsh::element { return nested(nsh::text("inner"), 127); }),
                          127);
        });
        ASSERT_TRUE(app) << app.error();

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        step = app->shows("inner");
        EXPECT_TRUE(step) << step.error();

        ASSERT_FALSE(too_deep.empty());
        for (const auto& refused : too_deep) {
            ASSERT_TRUE(refused);
            EXPECT_EQ(refused->code(), nsh::error_code::limit_exceeded);
            EXPECT_EQ(refused->code(), std::errc::value_too_large);
        }
    }

    TEST(nsh_element, listeners_hear_their_events) {
        auto heard = std::vector<std::string>{};
        auto pressed = std::optional<nsh::press_event>{};
        auto entered = std::optional<nsh::mouse_event>{};
        auto laid = std::optional<nsh::bounds>{};

        auto app = nsh::testing::headless::start([&] -> nsh::view {
            return nsh::view()
                .style("paddingLeft", 30)
                .style("paddingTop", 20)
                .child(
                    nsh::view()
                        .style("width", 80)
                        .style("height", 40)
                        .on_press_down([&heard] -> void { heard.emplace_back("down"); })
                        .on_press_up([&heard](const nsh::press_event&) -> void { heard.emplace_back("up"); })
                        .on_press([&heard, &pressed](const nsh::press_event& event) -> void {
                            heard.emplace_back("press");
                            pressed = event;
                        })
                        .on_long_press([&heard] -> void { heard.emplace_back("long"); })
                        .on_layout([&laid](const nsh::bounds& placed) -> void { laid = placed; })
                        .child(nsh::text("target").style("height", 40)))
                .child(nsh::view()
                           .style("width", 60)
                           .style("height", 30)
                           .on_mouse_enter([&heard, &entered](const nsh::mouse_event& event) -> void {
                               heard.emplace_back("enter");
                               entered = event;
                           })
                           .on_mouse_leave([&heard] -> std::expected<void, rei::error> {
                               heard.emplace_back("leave");
                               return {};
                           })
                           .child(nsh::text("hovered").style("height", 30)))
                .child(nsh::text("elsewhere"));
        });
        ASSERT_TRUE(app) << app.error();

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(laid);
        EXPECT_EQ(laid->x, 30.0F);
        EXPECT_EQ(laid->y, 20.0F);
        EXPECT_EQ(laid->width, 80.0F);
        EXPECT_EQ(laid->height, 40.0F);

        step = app->press("target");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(heard, (std::vector<std::string>{"down", "up", "press"}));
        ASSERT_TRUE(pressed);
        EXPECT_EQ(pressed->position.x, 40.0F);
        EXPECT_EQ(pressed->position.y, 20.0F);
        EXPECT_EQ(pressed->page_position.x, 70.0F);
        EXPECT_EQ(pressed->page_position.y, 40.0F);
        EXPECT_EQ(pressed->clicks, 1U);
        EXPECT_FALSE(pressed->modifiers.ctrl || pressed->modifiers.alt || pressed->modifiers.shift ||
                     pressed->modifiers.cmd || pressed->modifiers.alt_graph);

        step = app->press("target");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(pressed->clicks, 2U);

        heard.clear();
        step = app->long_press("target");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(heard, (std::vector<std::string>{"down", "long", "up"}));

        heard.clear();
        step = app->hover("hovered");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(heard, (std::vector<std::string>{"enter"}));
        ASSERT_TRUE(entered);
        EXPECT_EQ(entered->position.x, 30.0F);
        EXPECT_EQ(entered->position.y, 15.0F);
        EXPECT_EQ(entered->page_position.x, 60.0F);
        EXPECT_EQ(entered->page_position.y, 75.0F);

        step = app->hover("elsewhere");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(heard, (std::vector<std::string>{"enter", "leave"}));

        auto missing = app->hover("missing");
        ASSERT_FALSE(missing);
        EXPECT_EQ(missing.error().code(), nsh::error_code::step);
        missing = app->long_press("missing");
        ASSERT_FALSE(missing);
        EXPECT_EQ(missing.error().code(), nsh::error_code::step);
    }
} // namespace rei::nsh::tests
