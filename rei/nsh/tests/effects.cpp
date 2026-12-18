#include <cstdint>
#include <expected>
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
        concept filters_behind = requires(Kind made) {
            std::move(made).backdrop_filter(nsh::blur(nsh::px(1.0F)), nsh::saturate(2.0F));
            std::move(made).filter();
        };

        template <typename Kind>
        concept takes_platform_backdrops = requires(Kind made) {
            std::move(made).macos_backdrop(nsh::macos_backdrop{});
            std::move(made).windows_backdrop(nsh::windows_material::blur);
        };

        static_assert(filters_behind<nsh::view> && filters_behind<nsh::button> &&
                      filters_behind<nsh::styles>);
        static_assert(takes_platform_backdrops<nsh::view> && takes_platform_backdrops<nsh::image> &&
                      !takes_platform_backdrops<nsh::button> && !takes_platform_backdrops<nsh::slider>);

        auto drawn_of(nsh::testing::headless& app, std::string_view selector) -> nsh::testing::drawn_view {
            auto seen = app.drawn(selector);
            EXPECT_TRUE(seen) << selector << ": " << seen.error();
            return std::move(seen).value_or(nsh::testing::drawn_view{});
        }
    } // namespace

    TEST(nsh_effects, filter_lists_reach_a_view_in_order_and_the_later_list_replaces_the_earlier) {
        auto app = nsh::testing::headless::start([] -> nsh::view {
            auto strong = nsh::signal{false};

            return nsh::view()
                .child(nsh::text("own").filter(
                    nsh::blur(nsh::px(4.0F)), nsh::brightness(1.25F), nsh::contrast(0.5F),
                    nsh::grayscale(0.25F), nsh::hue_rotate(90.0F), nsh::invert(1.0F), nsh::opacity(0.75F),
                    nsh::saturate(1.5F), nsh::sepia(0.5F),
                    nsh::drop_shadow(nsh::px(1.0F), nsh::px(2.0F), nsh::px(3.0F), nsh::rgba(0x11223380))))
                .child(nsh::text("behind").backdrop_filter(nsh::blur(nsh::rems(0.75F)), nsh::saturate(1.5F)))
                .child(nsh::text("replaced")
                           .backdrop_filter(nsh::blur(nsh::px(8.0F)))
                           .backdrop_filter(nsh::invert(1.0F)))
                .child(nsh::text("cleared").filter(nsh::blur(nsh::px(8.0F))).filter())
                .child(nsh::text("bound").backdrop_filter(
                    [=] -> std::expected<std::vector<nsh::filter>, rei::error> {
                        return strong.get().transform([](bool now) -> std::vector<nsh::filter> {
                            if (now) {
                                return {nsh::blur(nsh::px(20.0F)), nsh::brightness(0.5F)};
                            }

                            return {};
                        });
                    }))
                .child(nsh::view()
                           .on_press([=] -> std::expected<void, rei::error> { return strong.set(true); })
                           .child(nsh::text("strengthen")));
        });
        ASSERT_TRUE(app) << app.error();
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        auto own = drawn_of(*app, "own");
        EXPECT_TRUE(own.backdrop_filters.empty());
        ASSERT_EQ(own.filters.size(), 10uz);
        for (auto i = 0uz; i < own.filters.size(); i++) {
            EXPECT_EQ(std::to_underlying(own.filters.at(i).kind), static_cast<std::int32_t>(i));
        }
        EXPECT_EQ(own.filters.at(0).amount, 4.0F);
        EXPECT_EQ(own.filters.at(1).amount, 1.25F);
        EXPECT_NEAR(own.filters.at(4).amount, 90.0F, 0.001F);
        EXPECT_EQ(own.filters.at(8).amount, 0.5F);
        EXPECT_EQ(own.filters.at(9).offset_x, 1.0F);
        EXPECT_EQ(own.filters.at(9).offset_y, 2.0F);
        EXPECT_EQ(own.filters.at(9).amount, 3.0F);
        EXPECT_EQ(own.filters.at(9).color, 0x11223380U);

        auto behind = drawn_of(*app, "behind");
        EXPECT_TRUE(behind.filters.empty());
        ASSERT_EQ(behind.backdrop_filters.size(), 2uz);
        EXPECT_EQ(behind.backdrop_filters.at(0).kind, nsh::filter_kind::blur);
        EXPECT_EQ(behind.backdrop_filters.at(0).amount, 12.0F);
        EXPECT_EQ(behind.backdrop_filters.at(1).kind, nsh::filter_kind::saturate);

        auto replaced = drawn_of(*app, "replaced");
        ASSERT_EQ(replaced.backdrop_filters.size(), 1uz);
        EXPECT_EQ(replaced.backdrop_filters.at(0).kind, nsh::filter_kind::invert);
        EXPECT_TRUE(drawn_of(*app, "cleared").filters.empty());

        EXPECT_TRUE(drawn_of(*app, "bound").backdrop_filters.empty());
        step = app->press("strengthen");
        ASSERT_TRUE(step) << step.error();
        auto bound = drawn_of(*app, "bound");
        ASSERT_EQ(bound.backdrop_filters.size(), 2uz);
        EXPECT_EQ(bound.backdrop_filters.at(0).amount, 20.0F);
        EXPECT_EQ(bound.backdrop_filters.at(1).kind, nsh::filter_kind::brightness);
    }

    TEST(nsh_effects, every_blend_mode_and_glass_effect_is_a_name_nsh_takes) {
        for (auto i = 0uz; i <= std::to_underlying(nsh::blend_mode::plus_lighter); i++) {
            auto blended = nsh::view().mix_blend_mode(static_cast<nsh::blend_mode>(i));
            EXPECT_FALSE(blended.error()) << i << ": " << *blended.error();
        }
        for (auto i = 0uz; i <= std::to_underlying(nsh::glass_effect::clear); i++) {
            auto glazed = nsh::styles()
                              .glass_effect(static_cast<nsh::glass_effect>(i))
                              .glass_tint_color(nsh::rgba(0xffffff40));
            EXPECT_FALSE(glazed.error()) << i << ": " << *glazed.error();
        }

        auto bound = nsh::view()
                         .mix_blend_mode([] -> nsh::blend_mode { return nsh::blend_mode::color_dodge; })
                         .glass_effect([] -> nsh::glass_effect { return nsh::glass_effect::regular; });
        EXPECT_FALSE(bound.error()) << *bound.error();
    }

    TEST(nsh_effects, a_platform_backdrop_is_set_changed_and_taken_away) {
        auto app = nsh::testing::headless::start([] -> nsh::view {
            auto shown = nsh::signal{true};

            return nsh::view()
                .child(nsh::text("sidebar").macos_backdrop(nsh::macos_backdrop{
                    .material = nsh::macos_material::sidebar,
                    .blending = nsh::macos_blending::behind_window,
                    .state = nsh::macos_backdrop_state::follows_window,
                }))
                .child(nsh::text("defaults")
                           .macos_backdrop(nsh::macos_backdrop{})
                           .windows_backdrop(nsh::windows_material::blur))
                .child(
                    nsh::text("toggled")
                        .macos_backdrop([=] -> std::expected<std::optional<nsh::macos_backdrop>, rei::error> {
                            return shown.get().transform([](bool now) -> std::optional<nsh::macos_backdrop> {
                                if (!now) {
                                    return std::nullopt;
                                }

                                return nsh::macos_backdrop{.material = nsh::macos_material::hud_window};
                            });
                        })
                        .windows_backdrop(
                            [=] -> std::expected<std::optional<nsh::windows_material>, rei::error> {
                                return shown.get().transform(
                                    [](bool now) -> std::optional<nsh::windows_material> {
                                        if (!now) {
                                            return std::nullopt;
                                        }

                                        return nsh::windows_material::blur;
                                    });
                            }))
                .child(nsh::text("plain"))
                .child(nsh::view()
                           .on_press([=] -> std::expected<void, rei::error> { return shown.set(false); })
                           .child(nsh::text("take away")));
        });
        ASSERT_TRUE(app) << app.error();
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        auto sidebar = drawn_of(*app, "sidebar");
        ASSERT_TRUE(sidebar.macos_backdrop);
        EXPECT_EQ(sidebar.macos_backdrop->material, nsh::macos_material::sidebar);
        EXPECT_EQ(sidebar.macos_backdrop->blending, nsh::macos_blending::behind_window);
        EXPECT_EQ(sidebar.macos_backdrop->state, nsh::macos_backdrop_state::follows_window);
        EXPECT_FALSE(sidebar.windows_backdrop);

        auto defaults = drawn_of(*app, "defaults");
        ASSERT_TRUE(defaults.macos_backdrop);
        EXPECT_EQ(defaults.macos_backdrop->material, nsh::macos_material::popover);
        EXPECT_EQ(defaults.macos_backdrop->blending, nsh::macos_blending::within_window);
        EXPECT_EQ(defaults.macos_backdrop->state, nsh::macos_backdrop_state::active);
        EXPECT_EQ(defaults.windows_backdrop, nsh::windows_material::blur);

        auto plain = drawn_of(*app, "plain");
        EXPECT_FALSE(plain.macos_backdrop);
        EXPECT_FALSE(plain.windows_backdrop);

        auto toggled = drawn_of(*app, "toggled");
        ASSERT_TRUE(toggled.macos_backdrop);
        EXPECT_EQ(toggled.macos_backdrop->material, nsh::macos_material::hud_window);
        EXPECT_TRUE(toggled.windows_backdrop);
        step = app->press("take away");
        ASSERT_TRUE(step) << step.error();
        toggled = drawn_of(*app, "toggled");
        EXPECT_FALSE(toggled.macos_backdrop);
        EXPECT_FALSE(toggled.windows_backdrop);
    }
} // namespace rei::nsh::tests
