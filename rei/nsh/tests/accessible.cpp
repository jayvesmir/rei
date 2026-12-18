#include <chrono>
#include <expected>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/nsh/nsh.hpp"
#include "rei/nsh/testing.hpp"

namespace rei::nsh::tests {
    namespace {
        template <typename Kind>
        concept takes_every_kind_setter = requires(Kind made) {
            std::move(made).test_id("id");
            std::move(made).focusable(true);
            std::move(made).tooltip(nsh::text("tip"));
            std::move(made).accessibility_label("label");
            std::move(made).accessibility_description("description");
            std::move(made).accessibility_value(nsh::accessibility_value{.now = 1.0F});
        };

        template <typename Kind>
        concept takes_view_accessibility = requires(Kind made) {
            std::move(made).accessible(true);
            std::move(made).accessibility_hint("hint");
            std::move(made).accessibility_role(nsh::accessibility_role::button);
            std::move(made).accessibility_state(nsh::accessibility_state{.selected = true});
            std::move(made).accessibility_hidden(true);
        };

        template <typename Kind>
        concept takes_disabled = requires(Kind made) { std::move(made).disabled(true); };

        static_assert(takes_every_kind_setter<nsh::view> && takes_every_kind_setter<nsh::input> &&
                      takes_every_kind_setter<nsh::button> && takes_every_kind_setter<nsh::progress>);
        static_assert(takes_view_accessibility<nsh::view> && takes_view_accessibility<nsh::image> &&
                      !takes_view_accessibility<nsh::button> && !takes_view_accessibility<nsh::slider>);
        static_assert(takes_disabled<nsh::view> && takes_disabled<nsh::text> &&
                      takes_disabled<nsh::switch_> && !takes_disabled<nsh::progress>);
    } // namespace

    TEST(nsh_accessible, a_view_is_named_described_and_given_a_role_state_and_value) {
        auto presses = 0;
        auto app = nsh::testing::headless::start([&] -> nsh::view {
            auto joined = nsh::signal{false};

            return nsh::view()
                .child(nsh::view()
                           .test_id("wifi")
                           .accessible(true)
                           .accessibility_role(nsh::accessibility_role::switch_)
                           .accessibility_label("Wi-Fi")
                           .accessibility_description("Joins known networks")
                           .accessibility_hint("Double tap to toggle")
                           .accessibility_state([=] -> std::expected<nsh::accessibility_state, rei::error> {
                               return joined.get().transform([](bool now) -> nsh::accessibility_state {
                                   return {
                                       .checked = now ? nsh::tristate::on : nsh::tristate::off,
                                       .expanded = now,
                                   };
                               });
                           })
                           .accessibility_value(
                               [=] -> std::expected<std::optional<nsh::accessibility_value>, rei::error> {
                                   return joined.get().transform(
                                       [](bool now) -> std::optional<nsh::accessibility_value> {
                                           if (!now) {
                                               return std::nullopt;
                                           }

                                           return nsh::accessibility_value{
                                               .min = 0.0F,
                                               .max = 4.0F,
                                               .now = 3.0F,
                                               .text = "three bars",
                                           };
                                       });
                               })
                           .on_press([=] -> std::expected<void, rei::error> { return joined.set(true); })
                           .child(nsh::text("wifi row")))
                .child(nsh::text("Chapter one")
                           .test_id("chapter")
                           .accessibility_role(
                               [] -> nsh::accessibility_role { return nsh::accessibility_role::tab_panel; })
                           .accessibility_state(nsh::accessibility_state{
                               .selected = true,
                               .busy = true,
                               .pressed = nsh::tristate::mixed,
                               .current = nsh::accessibility_current::step,
                               .has_popup = true,
                               .invalid = true,
                           }))
                .child(nsh::button()
                           .test_id("save")
                           .accessibility_label("Save")
                           .accessibility_description("Writes the file")
                           .accessibility_value(nsh::accessibility_value{.text = "unsaved"})
                           .child(nsh::text("disk")))
                .child(
                    nsh::view().test_id("decoration").accessibility_hidden(true).child(nsh::text("flourish")))
                .child(nsh::view()
                           .test_id("locked")
                           .disabled(true)
                           .on_press([&presses] -> void { presses++; })
                           .child(nsh::text("locked row")));
        });
        ASSERT_TRUE(app) << app.error();
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        auto wifi = app->accessibility("id:wifi");
        ASSERT_TRUE(wifi) << wifi.error();
        EXPECT_EQ(wifi->role, nsh::accessibility_role::switch_);
        EXPECT_EQ(wifi->label, "Wi-Fi");
        EXPECT_EQ(wifi->name, "Wi-Fi");
        EXPECT_EQ(wifi->description, "Joins known networks");
        EXPECT_FALSE(wifi->value);
        auto state = app->accessibility_state("id:wifi");
        ASSERT_TRUE(state) << state.error();
        EXPECT_EQ(state->checked, nsh::tristate::off);
        EXPECT_EQ(state->expanded, false);
        EXPECT_FALSE(state->pressed);
        EXPECT_FALSE(state->current);
        EXPECT_FALSE(state->selected || state->disabled);

        step = app->press("id:wifi");
        ASSERT_TRUE(step) << step.error();
        wifi = app->accessibility("id:wifi");
        ASSERT_TRUE(wifi) << wifi.error();
        EXPECT_EQ(wifi->value, "three bars");
        state = app->accessibility_state("id:wifi");
        ASSERT_TRUE(state) << state.error();
        EXPECT_EQ(state->checked, nsh::tristate::on);
        EXPECT_EQ(state->expanded, true);

        auto chapter = app->accessibility("id:chapter");
        ASSERT_TRUE(chapter) << chapter.error();
        EXPECT_EQ(chapter->role, nsh::accessibility_role::tab_panel);
        EXPECT_FALSE(chapter->label);
        EXPECT_EQ(chapter->name, "Chapter one");
        state = app->accessibility_state("id:chapter");
        ASSERT_TRUE(state) << state.error();
        EXPECT_TRUE(state->selected && state->busy && state->has_popup && state->invalid);
        EXPECT_EQ(state->pressed, nsh::tristate::mixed);
        EXPECT_EQ(state->current, nsh::accessibility_current::step);
        EXPECT_FALSE(state->checked);

        auto save = app->accessibility("id:save");
        ASSERT_TRUE(save) << save.error();
        EXPECT_EQ(save->role, nsh::accessibility_role::button);
        EXPECT_EQ(save->label, "Save");
        EXPECT_EQ(save->description, "Writes the file");
        EXPECT_EQ(save->value, "unsaved");

        auto decoration = app->layout("id:decoration");
        EXPECT_TRUE(decoration) << decoration.error();

        state = app->accessibility_state("id:locked");
        ASSERT_TRUE(state) << state.error();
        EXPECT_TRUE(state->disabled);
        step = app->press("id:locked");
        EXPECT_FALSE(step);
        EXPECT_EQ(presses, 0);
    }

    TEST(nsh_accessible, focus_stops_follow_focusable_and_a_tooltip_shows_while_the_pointer_rests) {
        auto heard = std::vector<std::string>{};
        auto app = nsh::testing::headless::start(
            [&] -> nsh::view {
                auto stop = [&heard](std::string_view name) -> nsh::view {
                    return nsh::view()
                        .on_focus([&heard, name] -> void { heard.push_back(std::format("{} focus", name)); })
                        .child(nsh::text(name));
                };

                return nsh::view()
                    .child(stop("chart").focusable(true))
                    .child(stop("backdrop").on_press([] -> void {}).focusable(false))
                    .child(stop("card").on_press([] -> void {}))
                    .child(nsh::view()
                               .test_id("tipped")
                               .tooltip(nsh::text("view tip"))
                               .child(nsh::text("rest here")))
                    .child(
                        nsh::button().test_id("help").tooltip(nsh::text("button tip")).child(nsh::text("?")));
            },
            nsh::testing::clock::manual);
        ASSERT_TRUE(app) << app.error();
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        step = app->press_key("tab");
        ASSERT_TRUE(step) << step.error();
        step = app->press_key("tab");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(heard, (std::vector<std::string>{"chart focus", "card focus"}));

        EXPECT_FALSE(app->shows("view tip"));
        step = app->hover("id:tipped");
        ASSERT_TRUE(step) << step.error();
        step = app->run_for(std::chrono::seconds{1});
        ASSERT_TRUE(step) << step.error();
        step = app->shows("view tip");
        EXPECT_TRUE(step) << step.error();
        EXPECT_FALSE(app->shows("button tip"));

        step = app->hover("id:help");
        ASSERT_TRUE(step) << step.error();
        step = app->run_for(std::chrono::seconds{1});
        ASSERT_TRUE(step) << step.error();
        step = app->shows("button tip");
        EXPECT_TRUE(step) << step.error();
        EXPECT_FALSE(app->shows("view tip"));
    }
} // namespace rei::nsh::tests
