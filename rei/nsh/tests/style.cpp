#include <expected>
#include <string>
#include <utility>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/nsh/nsh.hpp"
#include "rei/nsh/testing.hpp"

namespace rei::nsh::tests {
    TEST(nsh_style, static_and_bound_styles_reach_the_screen) {
        auto app = nsh::testing::headless::start([] -> nsh::view {
            auto wide = nsh::signal{false};
            auto height = nsh::signal{40.0F};

            return nsh::view()
                .style("paddingLeft", 30)
                .style("paddingTop", 20)
                .child(nsh::text("classes").tw("w-32 h-8"))
                .child(nsh::text("bound classes").tw([=] -> std::expected<std::string, rei::error> {
                    return wide.with(
                        [](bool grown) -> std::string { return grown ? "w-64 h-8" : "w-16 h-8"; });
                }))
                .child(nsh::view()
                           .style("width", 200)
                           .child(nsh::text("half").style("width", "50%").style("height", 10)))
                .child(nsh::text("mixed").style("width", 120).style("height", height))
                .child(nsh::view()
                           .on_press([=] -> std::expected<void, rei::error> {
                               return wide.set(true).and_then(
                                   [=] -> std::expected<void, rei::error> { return height.set(80.0F); });
                           })
                           .child(nsh::text("change")));
        });
        ASSERT_TRUE(app) << app.error();
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        auto classes = app->layout("classes");
        ASSERT_TRUE(classes) << classes.error();
        EXPECT_EQ(classes->x, 30.0F);
        EXPECT_EQ(classes->y, 20.0F);
        EXPECT_EQ(classes->width, 128.0F);
        EXPECT_EQ(classes->height, 32.0F);

        auto bound = app->layout("bound classes");
        ASSERT_TRUE(bound) << bound.error();
        EXPECT_EQ(bound->width, 64.0F);

        auto half = app->layout("half");
        ASSERT_TRUE(half) << half.error();
        EXPECT_EQ(half->width, 100.0F);
        EXPECT_EQ(half->height, 10.0F);

        auto mixed = app->layout("mixed");
        ASSERT_TRUE(mixed) << mixed.error();
        EXPECT_EQ(mixed->width, 120.0F);
        EXPECT_EQ(mixed->height, 40.0F);

        step = app->press("change");
        ASSERT_TRUE(step) << step.error();

        bound = app->layout("bound classes");
        ASSERT_TRUE(bound) << bound.error();
        EXPECT_EQ(bound->width, 256.0F);

        mixed = app->layout("mixed");
        ASSERT_TRUE(mixed) << mixed.error();
        EXPECT_EQ(mixed->width, 120.0F);
        EXPECT_EQ(mixed->height, 80.0F);

        auto missing = app->layout("missing");
        ASSERT_FALSE(missing);
        EXPECT_EQ(missing.error().code(), nsh::error_code::step);
    }

    TEST(nsh_style, a_style_that_cannot_apply_fails_where_it_is_found) {
        auto unknown_key = nsh::text("key").style("widht", 10);
        ASSERT_TRUE(unknown_key.error());
        EXPECT_EQ(unknown_key.error()->code(), nsh::error_code::invalid_style);
        EXPECT_NE(unknown_key.error()->detail().find("widht"), std::string::npos) << *unknown_key.error();

        auto unknown_bound_key = nsh::view().style("widht", [] -> float { return 10.0F; });
        ASSERT_TRUE(unknown_bound_key.error());
        EXPECT_EQ(unknown_bound_key.error()->code(), nsh::error_code::invalid_style);

        auto wrong_form = nsh::view().style("width", "wide").tw("p-4");
        ASSERT_TRUE(wrong_form.error());
        EXPECT_EQ(wrong_form.error()->code(), nsh::error_code::invalid_style);
        EXPECT_NE(wrong_form.error()->detail().find("wide"), std::string::npos) << *wrong_form.error();

        auto bound_form = nsh::testing::headless::start([] -> nsh::view {
            auto broken = nsh::signal{false};
            return nsh::view()
                .child(nsh::text("bound form")
                           .style("width",
                                  [=] -> std::expected<std::string, rei::error> {
                                      return broken.with(
                                          [](bool wrong) -> std::string { return wrong ? "wide" : "50%"; });
                                  }))
                .child(nsh::view()
                           .on_press([=] -> std::expected<void, rei::error> { return broken.set(true); })
                           .child(nsh::text("break")));
        });
        ASSERT_TRUE(bound_form) << bound_form.error();
        auto step = bound_form->first_render();
        ASSERT_TRUE(step) << step.error();
        step = bound_form->press("break");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), nsh::error_code::invalid_style);
        EXPECT_NE(step.error().detail().find("wide"), std::string::npos) << step.error();

        auto unknown_class = nsh::testing::headless::start([] -> nsh::view {
            auto named = nsh::signal<std::string>{"w-8"};
            return nsh::view()
                .child(nsh::text("static class").tw("w-8 no-such-class"))
                .child(nsh::text("bound class").tw(named))
                .child(nsh::view()
                           .on_press([=] -> std::expected<void, rei::error> {
                               return named.set("w-8 other-class");
                           })
                           .child(nsh::text("rename")));
        });
        ASSERT_TRUE(unknown_class) << unknown_class.error();
        step = unknown_class->first_render();
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), nsh::error_code::invalid_style);
        EXPECT_NE(step.error().detail().find("no-such-class"), std::string::npos) << step.error();

        step = unknown_class->shows("static class");
        EXPECT_TRUE(step) << step.error();
        step = unknown_class->press("rename");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), nsh::error_code::invalid_style);
        EXPECT_NE(step.error().detail().find("other-class"), std::string::npos) << step.error();
    }
} // namespace rei::nsh::tests
