#include <expected>
#include <format>
#include <string>
#include <string_view>
#include <utility>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/nsh/nsh.hpp"
#include "rei/nsh/testing.hpp"

namespace rei::nsh::tests {
    namespace {
        template <typename Action> auto pressable(std::string_view name, Action action) -> nsh::view {
            return nsh::view().on_press(std::move(action)).child(nsh::text(name));
        }
    } // namespace

    TEST(nsh_environment, the_appearance_and_the_users_settings_are_read_and_follow_changes) {
        auto outside = nsh::dark();
        ASSERT_FALSE(outside);
        EXPECT_EQ(outside.error().code(), nsh::error_code::off_engine_thread);

        auto app = nsh::testing::headless::start([] -> nsh::view {
            auto themed = nsh::signal{false};

            return nsh::view()
                .child(nsh::text([] -> std::expected<std::string, rei::error> {
                    auto dark = nsh::dark();
                    auto reduced = nsh::reduce_motion();
                    auto reader = nsh::screen_reader();
                    auto scale = nsh::font_scale();
                    if (!dark || !reduced || !reader || !scale) {
                        return std::unexpected(rei::error{nsh::error_code::failed, "a setting was not read"});
                    }

                    return std::format("dark {} reduced {} reader {} scale {}", *dark, *reduced, *reader,
                                       *scale);
                }))
                .child(tests::pressable("force dark",
                                        [] -> std::expected<void, rei::error> {
                                            return nsh::set_color_scheme(nsh::color_scheme::dark);
                                        }))
                .child(tests::pressable("follow the system",
                                        [] -> std::expected<void, rei::error> {
                                            return nsh::set_color_scheme(nsh::color_scheme::system);
                                        }))
                .child(nsh::text("themed").tw([=] -> std::expected<std::string, rei::error> {
                    return themed.with([](bool now) -> std::string { return now ? "bg-primary" : ""; });
                }))
                .child(tests::pressable("red theme",
                                        [] -> std::expected<void, rei::error> {
                                            return nsh::set_tokens(
                                                R"({"cssVars": {"theme": {"primary": "#ff0000"}}})");
                                        }))
                .child(tests::pressable("use the theme",
                                        [=] -> std::expected<void, rei::error> { return themed.set(true); }))
                .child(tests::pressable("blue theme",
                                        [] -> std::expected<void, rei::error> {
                                            return nsh::set_tokens(
                                                R"({"cssVars": {"theme": {"primary": "#0000ff"}}})");
                                        }))
                .child(tests::pressable(
                    "break", [] -> std::expected<void, rei::error> { return nsh::set_tokens("{"); }));
        });
        ASSERT_TRUE(app) << app.error();
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        step = app->shows("dark false reduced false reader false scale 1");
        EXPECT_TRUE(step) << step.error();

        step = app->set_environment({
            .dark = true,
            .reduce_motion = true,
            .screen_reader = true,
            .font_scale = 1.5F,
        });
        ASSERT_TRUE(step) << step.error();
        step = app->shows("dark true reduced true reader true scale 1.5");
        EXPECT_TRUE(step) << step.error();
        step = app->set_environment({});
        ASSERT_TRUE(step) << step.error();
        step = app->shows("dark false reduced false reader false scale 1");
        EXPECT_TRUE(step) << step.error();

        step = app->press("force dark");
        ASSERT_TRUE(step) << step.error();
        step = app->shows("dark true reduced false reader false scale 1");
        EXPECT_TRUE(step) << step.error();
        step = app->press("follow the system");
        ASSERT_TRUE(step) << step.error();
        step = app->shows("dark false reduced false reader false scale 1");
        EXPECT_TRUE(step) << step.error();

        step = app->press("red theme");
        ASSERT_TRUE(step) << step.error();
        step = app->press("use the theme");
        ASSERT_TRUE(step) << step.error();
        auto themed = app->drawn("themed");
        ASSERT_TRUE(themed) << themed.error();
        EXPECT_EQ(themed->background, 0xff0000ffU);
        step = app->press("blue theme");
        ASSERT_TRUE(step) << step.error();
        themed = app->drawn("themed");
        ASSERT_TRUE(themed) << themed.error();
        EXPECT_EQ(themed->background, 0x0000ffffU);

        step = app->press("break");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), nsh::error_code::failed);
        EXPECT_NE(step.error().detail().find("JSON"), std::string::npos) << step.error();
    }
} // namespace rei::nsh::tests
