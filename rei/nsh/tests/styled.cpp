#include <cstdint>
#include <expected>
#include <string_view>
#include <utility>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/nsh/nsh.hpp"
#include "rei/nsh/testing.hpp"

namespace rei::nsh::tests {
    namespace {
        template <typename Kind, typename Value>
        concept pads_with = requires(Kind made, Value value) { std::move(made).p(value); };

        template <typename Kind, typename Value>
        concept rounds_with = requires(Kind made, Value value) { std::move(made).rounded(value); };

        static_assert(pads_with<nsh::view, nsh::definite_length> && !pads_with<nsh::view, nsh::length>);
        static_assert(!pads_with<nsh::view, float>);
        static_assert(rounds_with<nsh::button, nsh::absolute_length> &&
                      !rounds_with<nsh::button, nsh::definite_length>);
        static_assert(pads_with<nsh::styles, nsh::definite_length> && !pads_with<nsh::styles, nsh::length>);

        auto block(std::string_view label) -> nsh::text {
            return nsh::text(label).size(nsh::px(10.0F));
        }

        auto row(std::string_view first, std::string_view second) -> nsh::view {
            return nsh::view().flex_row().w(nsh::px(200.0F)).child(block(first)).child(block(second));
        }

        auto bounds_of(nsh::testing::headless& app, std::string_view selector) -> nsh::bounds {
            auto placed = app.layout(selector);
            EXPECT_TRUE(placed) << selector << ": " << placed.error();
            return placed.value_or(nsh::bounds{});
        }
    } // namespace

    TEST(nsh_styled, lengths_lay_out_in_the_units_and_keys_they_name) {
        auto app = nsh::testing::headless::start([] -> nsh::view {
            return nsh::view()
                .items_start()
                .pl(nsh::px(30.0F))
                .pt(nsh::rems(1.25F))
                .child(nsh::text("sized").w(nsh::px(120.0F)).h(nsh::rems(2.0F)))
                .child(nsh::view().w(nsh::px(200.0F)).child(nsh::text("half").w(nsh::relative(0.5F))))
                .child(nsh::view().w(nsh::px(200.0F)).child(nsh::text("fifth").w(nsh::percentage(0.2F))))
                .child(nsh::text("padded").size(nsh::px(0.0F)).p(nsh::px(7.0F)))
                .child(nsh::text("sides")
                           .size(nsh::px(0.0F))
                           .pt(nsh::px(1.0F))
                           .pr(nsh::px(2.0F))
                           .pb(nsh::px(3.0F))
                           .pl(nsh::px(4.0F)))
                .child(nsh::text("axes").size(nsh::px(0.0F)).px(nsh::px(5.0F)).py(nsh::px(6.0F)))
                .child(nsh::text("raised")
                           .w(nsh::px(50.0F))
                           .min_w(nsh::px(80.0F))
                           .h(nsh::px(200.0F))
                           .max_h(nsh::px(9.0F)))
                .child(nsh::text("capped")
                           .w(nsh::px(300.0F))
                           .max_w(nsh::px(90.0F))
                           .h(nsh::px(1.0F))
                           .min_h(nsh::px(12.0F)))
                .child(nsh::view()
                           .flex_row()
                           .child(block("left").ml(nsh::px(3.0F)).mr(nsh::px(7.0F)))
                           .child(block("right").mt(nsh::px(4.0F))))
                .child(nsh::view()
                           .flex_row()
                           .child(block("all").m(nsh::px(2.0F)))
                           .child(block("wide").mx(nsh::px(5.0F)).my(nsh::px(3.0F)))
                           .child(block("plain")))
                .child(nsh::view().child(block("above").mb(nsh::px(9.0F))).child(block("below")))
                .child(nsh::view().flex_row().w(nsh::px(200.0F)).child(block("centered").mx(nsh::auto_())))
                .child(row("gap one", "gap two").gap(nsh::px(4.0F)))
                .child(row("column one", "column two").gap_x(nsh::px(6.0F)))
                .child(nsh::view().gap_y(nsh::px(5.0F)).child(block("row one")).child(block("row two")))
                .child(nsh::view()
                           .flex_row()
                           .w(nsh::px(200.0F))
                           .child(nsh::text("based").basis(nsh::px(70.0F)).h(nsh::px(10.0F))));
        });
        ASSERT_TRUE(app) << app.error();
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        auto sized = bounds_of(*app, "sized");
        EXPECT_EQ(sized.x, 30.0F);
        EXPECT_EQ(sized.y, 20.0F);
        EXPECT_EQ(sized.width, 120.0F);
        EXPECT_EQ(sized.height, 32.0F);
        EXPECT_EQ(bounds_of(*app, "half").width, 100.0F);
        EXPECT_EQ(bounds_of(*app, "fifth").width, 40.0F);

        auto padded = bounds_of(*app, "padded");
        EXPECT_EQ(padded.width, 14.0F);
        EXPECT_EQ(padded.height, 14.0F);
        auto sides = bounds_of(*app, "sides");
        EXPECT_EQ(sides.width, 6.0F);
        EXPECT_EQ(sides.height, 4.0F);
        auto axes = bounds_of(*app, "axes");
        EXPECT_EQ(axes.width, 10.0F);
        EXPECT_EQ(axes.height, 12.0F);

        auto raised = bounds_of(*app, "raised");
        EXPECT_EQ(raised.width, 80.0F);
        EXPECT_EQ(raised.height, 9.0F);
        auto capped = bounds_of(*app, "capped");
        EXPECT_EQ(capped.width, 90.0F);
        EXPECT_EQ(capped.height, 12.0F);

        auto left = bounds_of(*app, "left");
        auto right = bounds_of(*app, "right");
        EXPECT_EQ(left.x, 33.0F);
        EXPECT_EQ(right.x - left.x, 17.0F);
        EXPECT_EQ(right.y - left.y, 4.0F);
        auto all = bounds_of(*app, "all");
        auto wide = bounds_of(*app, "wide");
        auto plain = bounds_of(*app, "plain");
        EXPECT_EQ(all.x, 32.0F);
        EXPECT_EQ(all.y - plain.y, 2.0F);
        EXPECT_EQ(wide.x - all.x, 17.0F);
        EXPECT_EQ(plain.x - wide.x, 15.0F);
        EXPECT_EQ(wide.y - plain.y, 3.0F);
        EXPECT_EQ(bounds_of(*app, "below").y - bounds_of(*app, "above").y, 19.0F);
        EXPECT_EQ(bounds_of(*app, "centered").x, 125.0F);

        EXPECT_EQ(bounds_of(*app, "gap two").x - bounds_of(*app, "gap one").x, 14.0F);
        EXPECT_EQ(bounds_of(*app, "column two").x - bounds_of(*app, "column one").x, 16.0F);
        EXPECT_EQ(bounds_of(*app, "row two").y - bounds_of(*app, "row one").y, 15.0F);
        EXPECT_EQ(bounds_of(*app, "based").width, 70.0F);
    }

    TEST(nsh_styled, flex_methods_place_children_as_their_keywords_do) {
        auto app = nsh::testing::headless::start([] -> nsh::view {
            auto lined = [](std::string_view first, std::string_view second) -> nsh::view {
                return nsh::view()
                    .flex_row()
                    .w(nsh::px(200.0F))
                    .child(nsh::text(first).w(nsh::px(10.0F)).h(nsh::px(100.0F)))
                    .child(block(second));
            };

            return nsh::view()
                .items_start()
                .pl(nsh::px(30.0F))
                .child(nsh::view().flex_row().child(block("across one")).child(block("across two")))
                .child(nsh::view().flex_row().flex_col().child(block("down one")).child(block("down two")))
                .child(nsh::view()
                           .flex_row()
                           .flex_wrap()
                           .w(nsh::px(25.0F))
                           .child(block("wrap one"))
                           .child(block("wrap two"))
                           .child(block("wrap three")))
                .child(nsh::view()
                           .flex_row()
                           .w(nsh::px(200.0F))
                           .child(nsh::text("grow one").basis(nsh::px(0.0F)).flex_grow(1))
                           .child(nsh::text("grow three").basis(nsh::px(0.0F)).flex_grow(3.0F)))
                .child(nsh::view()
                           .flex_row()
                           .w(nsh::px(200.0F))
                           .child(nsh::text("kept").w(nsh::px(150.0F)).flex_shrink(0.0F))
                           .child(nsh::text("given").w(nsh::px(150.0F)).flex_shrink(1.0F)))
                .child(nsh::view()
                           .flex_row()
                           .w(nsh::px(200.0F))
                           .child(nsh::text("rigid").w(nsh::px(20.0F)).flex_grow(1.0F).flex_none())
                           .child(nsh::text("free").w(nsh::px(20.0F)).flex_grow(1.0F)))
                .child(nsh::view()
                           .flex_row()
                           .h(nsh::px(100.0F))
                           .items_start()
                           .child(nsh::text("top").w(nsh::px(20.0F))))
                .child(lined("middle mark", "middle").items_center())
                .child(lined("bottom mark", "bottom").items_end())
                .child(nsh::view()
                           .flex_row()
                           .h(nsh::px(100.0F))
                           .items_stretch()
                           .child(nsh::text("stretched").w(nsh::px(20.0F))))
                .child(row("start one", "start two").justify_start())
                .child(row("center one", "center two").justify_center())
                .child(row("end one", "end two").justify_end())
                .child(row("between one", "between two").justify_between())
                .child(row("around one", "around two").justify_around())
                .child(row("evenly one", "evenly two").justify_evenly());
        });
        ASSERT_TRUE(app) << app.error();
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        auto across = bounds_of(*app, "across two");
        EXPECT_EQ(across.x - bounds_of(*app, "across one").x, 10.0F);
        EXPECT_EQ(across.y, bounds_of(*app, "across one").y);
        auto down = bounds_of(*app, "down two");
        EXPECT_EQ(down.y - bounds_of(*app, "down one").y, 10.0F);
        EXPECT_EQ(down.x, bounds_of(*app, "down one").x);
        auto wrapped = bounds_of(*app, "wrap three");
        EXPECT_EQ(wrapped.y - bounds_of(*app, "wrap one").y, 10.0F);
        EXPECT_EQ(wrapped.x, bounds_of(*app, "wrap one").x);

        EXPECT_EQ(bounds_of(*app, "grow one").width, 50.0F);
        EXPECT_EQ(bounds_of(*app, "grow three").width, 150.0F);
        EXPECT_EQ(bounds_of(*app, "kept").width, 150.0F);
        EXPECT_EQ(bounds_of(*app, "given").width, 50.0F);
        EXPECT_EQ(bounds_of(*app, "rigid").width, 20.0F);
        EXPECT_EQ(bounds_of(*app, "free").width, 180.0F);

        EXPECT_LT(bounds_of(*app, "top").height, 100.0F);
        EXPECT_EQ(bounds_of(*app, "middle").y - bounds_of(*app, "middle mark").y, 45.0F);
        EXPECT_EQ(bounds_of(*app, "bottom").y - bounds_of(*app, "bottom mark").y, 90.0F);
        EXPECT_EQ(bounds_of(*app, "stretched").height, 100.0F);

        EXPECT_EQ(bounds_of(*app, "start one").x, 30.0F);
        EXPECT_EQ(bounds_of(*app, "center one").x, 120.0F);
        EXPECT_EQ(bounds_of(*app, "end one").x, 210.0F);
        EXPECT_EQ(bounds_of(*app, "between two").x, 220.0F);
        EXPECT_EQ(bounds_of(*app, "around one").x, 75.0F);
        EXPECT_EQ(bounds_of(*app, "evenly one").x, 90.0F);
    }

    TEST(nsh_styled, colours_borders_opacity_and_text_draw_and_follow_their_bindings) {
        EXPECT_EQ(nsh::hsla(0.0F, 1.0F, 0.5F, 1.0F).packed(), 0xff0000ffU);
        EXPECT_EQ(nsh::hsla(1.0F / 3.0F, 1.0F, 0.25F, 0.5F).packed(), 0x00800080U);

        auto app = nsh::testing::headless::start([] -> nsh::view {
            auto wide = nsh::signal{false};
            auto pick = [wide](auto when_wide, auto when_narrow) -> auto {
                return [=] -> std::expected<decltype(when_wide), rei::error> {
                    return wide.get().transform(
                        [=](bool now) -> decltype(when_wide) { return now ? when_wide : when_narrow; });
                };
            };

            return nsh::view()
                .child(nsh::text("painted")
                           .bg(nsh::rgb(0x336699))
                           .border(nsh::px(2.0F))
                           .border_color(nsh::rgba(0x11223344))
                           .rounded(nsh::rems(0.5F))
                           .opacity(0.5F)
                           .text_color(nsh::hsla(0.0F, 1.0F, 0.5F, 1.0F))
                           .text_size(nsh::rems(1.5F)))
                .child(
                    nsh::view()
                        .w(nsh::px(200.0F))
                        .child(nsh::text("bound")
                                   .w(pick(nsh::definite_length{nsh::px(120.0F)}, nsh::relative(0.5F)))
                                   .bg(pick(nsh::rgb(0x00ff00), nsh::rgb(0xff0000)))
                                   .border_color(pick(nsh::rgb(0x0000ff), nsh::rgb(0xffffff)))
                                   .border(pick(nsh::px(3.0F), nsh::px(1.0F)))
                                   .rounded(pick(nsh::px(4.0F), nsh::px(2.0F)))
                                   .opacity(pick(1.0F, 0.25F))
                                   .text_color(pick(nsh::rgb(0x000000), nsh::rgb(0x808080)))
                                   .text_size(pick(nsh::definite_length{nsh::px(20.0F)}, nsh::rems(1.0F)))))
                .child(nsh::view()
                           .w(nsh::px(200.0F))
                           .child(nsh::button()
                                      .selected(true)
                                      .selected_style(nsh::styles()
                                                          .bg(nsh::rgb(0x336699))
                                                          .pl(nsh::px(4.0F))
                                                          .w(pick(nsh::definite_length{nsh::px(120.0F)},
                                                                  nsh::relative(0.5F))))
                                      .child(nsh::text("chosen"))))
                .child(nsh::view()
                           .on_press([wide] -> std::expected<void, rei::error> { return wide.set(true); })
                           .child(nsh::text("widen")));
        });
        ASSERT_TRUE(app) << app.error();
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        auto painted = app->drawn("painted");
        ASSERT_TRUE(painted) << painted.error();
        EXPECT_EQ(painted->background, 0x336699ffU);
        EXPECT_EQ(painted->border_width, 2.0F);
        EXPECT_EQ(painted->border_color, 0x11223344U);
        EXPECT_EQ(painted->radius, 8.0F);
        EXPECT_FLOAT_EQ(painted->opacity, 0.5F);
        EXPECT_EQ(painted->text_color, 0xff0000ffU);
        EXPECT_EQ(painted->text_size, 24.0F);

        auto narrow = app->drawn("bound");
        ASSERT_TRUE(narrow) << narrow.error();
        EXPECT_EQ(bounds_of(*app, "bound").width, 100.0F);
        EXPECT_EQ(narrow->background, 0xff0000ffU);
        EXPECT_EQ(narrow->border_color, 0xffffffffU);
        EXPECT_EQ(narrow->border_width, 1.0F);
        EXPECT_EQ(narrow->radius, 2.0F);
        EXPECT_FLOAT_EQ(narrow->opacity, 0.25F);
        EXPECT_EQ(narrow->text_color, 0x808080ffU);
        EXPECT_EQ(narrow->text_size, 16.0F);
        auto chosen = app->drawn("role:button[chosen]");
        ASSERT_TRUE(chosen) << chosen.error();
        EXPECT_EQ(chosen->background, 0x336699ffU);
        auto button_box = bounds_of(*app, "role:button[chosen]");
        EXPECT_EQ(button_box.width, 100.0F);
        EXPECT_EQ(bounds_of(*app, "chosen").x - button_box.x, 4.0F);

        step = app->press("widen");
        ASSERT_TRUE(step) << step.error();
        auto widened = app->drawn("bound");
        ASSERT_TRUE(widened) << widened.error();
        EXPECT_EQ(bounds_of(*app, "bound").width, 120.0F);
        EXPECT_EQ(widened->background, 0x00ff00ffU);
        EXPECT_EQ(widened->border_color, 0x0000ffffU);
        EXPECT_EQ(widened->border_width, 3.0F);
        EXPECT_EQ(widened->radius, 4.0F);
        EXPECT_FLOAT_EQ(widened->opacity, 1.0F);
        EXPECT_EQ(widened->text_color, 0x000000ffU);
        EXPECT_EQ(widened->text_size, 20.0F);
        EXPECT_EQ(bounds_of(*app, "role:button[chosen]").width, 120.0F);
    }
} // namespace rei::nsh::tests
