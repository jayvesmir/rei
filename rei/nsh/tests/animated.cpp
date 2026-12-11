#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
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
        template <listener_of<press_event> Listener>
        auto pressable(std::string_view label, Listener listener) -> nsh::view {
            return nsh::view().on_press(std::move(listener)).child(nsh::text(label));
        }

        class counted {
          private:
          public:
            static inline auto alive = std::atomic<std::int32_t>{0};

            counted() { alive++; }
            counted([[maybe_unused]] const counted& other) { alive++; }
            counted([[maybe_unused]] counted&& other) noexcept { alive++; }
            ~counted() { alive--; }

            auto operator=(const counted&) -> counted& = default;
            auto operator=(counted&&) noexcept -> counted& = default;
        };

        constexpr auto quick = nsh::timing{.duration = std::chrono::milliseconds{40}};
        constexpr auto stiff = nsh::spring{.stiffness = 1000.0F, .damping = 64.0F};
        constexpr auto never_soon = nsh::timing{.duration = std::chrono::milliseconds{10'000}};
    } // namespace

    TEST(nsh_animated, bindings_draw_what_their_values_and_curves_say) {
        auto all_kinds = std::array{
            nsh::transform_kind::translate_x, nsh::transform_kind::translate_y, nsh::transform_kind::scale,
            nsh::transform_kind::scale_x,     nsh::transform_kind::scale_y,     nsh::transform_kind::rotate,
            nsh::transform_kind::rotate_x,    nsh::transform_kind::rotate_y,    nsh::transform_kind::skew_x,
            nsh::transform_kind::skew_y,      nsh::transform_kind::perspective,
        };

        auto app = nsh::testing::headless::start(
            [&] -> nsh::view {
                auto fade = nsh::animated_value{0.25F};
                auto slide = nsh::animated_value{0.0F};
                auto depth = nsh::animated_value{100.0F};
                auto half = nsh::animated_value{0.5F};
                auto quarter = nsh::animated_value{0.25F};
                auto below = nsh::animated_value{-1.0F};
                auto above = nsh::animated_value{2.0F};
                auto unit = std::array{0.0F, 1.0F};
                auto percent = std::array{0.0F, 100.0F};
                auto linear = nsh::animated_value{0.0F};
                auto delayed = nsh::animated_value{0.0F};
                auto eased = nsh::animated_value{0.0F};
                auto sprung = nsh::animated_value{0.0F};
                auto pushed = nsh::animated_value{0.0F};
                auto heavy = nsh::animated_value{0.0F};

                auto kinds = nsh::text("kinds");
                for (auto at = 0uz; at < all_kinds.size(); at++) {
                    kinds.bind_transform(all_kinds[at], nsh::animated_value{static_cast<float>(at + 1)});
                }

                return nsh::view()
                    .child(nsh::text("faded").bind_opacity(fade))
                    .child(nsh::text("plain").style("opacity", 0.5F))
                    .child(nsh::view().bind_opacity(fade).child(nsh::text("within").style("opacity", 0.5F)))
                    .child(std::move(kinds))
                    .child(nsh::text("curves")
                               .bind_translate_x(half.interpolate(
                                   unit, percent, {.easing = nsh::easing::bezier(0.2F, 0.9F, 0.6F, 0.3F)}))
                               .bind_translate_y(half.interpolate({0.0F, 1.0F}, {0.0F, 100.0F},
                                                                  {.easing = nsh::easing::ease_in}))
                               .bind_rotate(half.interpolate({0.0F, 1.0F}, {0.0F, 100.0F},
                                                             {.easing = nsh::easing::ease_out}))
                               .bind_scale(half.interpolate({0.0F, 1.0F}, {0.0F, 100.0F},
                                                            {.easing = nsh::easing::ease}))
                               .bind_transform(nsh::transform_kind::skew_x,
                                               half.interpolate({0.0F, 1.0F}, {0.0F, 100.0F}))
                               .bind_transform(nsh::transform_kind::skew_y,
                                               quarter.interpolate({0.0F, 1.0F}, {0.0F, 100.0F}))
                               .bind_transform(nsh::transform_kind::perspective,
                                               quarter.interpolate({0.0F, 1.0F}, {0.0F, 100.0F},
                                                                   {.easing = nsh::easing::ease_in_out})))
                    .child(nsh::text("edges")
                               .bind_translate_x(
                                   below.interpolate({0.0F, 1.0F}, {10.0F, 20.0F},
                                                     {.extrapolate_left = nsh::extrapolate::identity}))
                               .bind_translate_y(
                                   above.interpolate({0.0F, 1.0F}, {10.0F, 20.0F},
                                                     {.extrapolate_right = nsh::extrapolate::extend}))
                               .bind_rotate(above.interpolate({0.0F, 1.0F}, {10.0F, 20.0F}))
                               .bind_scale(below.interpolate({0.0F, 1.0F}, {10.0F, 20.0F}))
                               .bind_transform(nsh::transform_kind::skew_y,
                                               depth.interpolate({0.0F, 1.0F}, {0.0F, 2.0F})))
                    .child(nsh::text("moving")
                               .style("opacity", 0.5F)
                               .bind_translate_x(slide)
                               .bind_transform(nsh::transform_kind::perspective, depth))
                    .child(pressable("move",
                                     [=] -> std::expected<void, rei::error> {
                                         return fade.timing(0.75F, quick)
                                             .and_then([=] -> std::expected<void, rei::error> {
                                                 return slide.spring(30.0F, stiff);
                                             })
                                             .and_then([=] -> std::expected<void, rei::error> {
                                                 return depth.set(300.0F);
                                             });
                                     }))
                    .child(nsh::text("linear").bind_translate_x(linear))
                    .child(nsh::text("delayed").bind_translate_x(delayed))
                    .child(nsh::text("eased").bind_translate_x(eased))
                    .child(nsh::text("sprung").bind_translate_x(sprung))
                    .child(nsh::text("pushed").bind_translate_x(pushed))
                    .child(nsh::text("heavy").bind_translate_x(heavy))
                    .child(pressable("pace", [=] -> std::expected<void, rei::error> {
                        return nsh::spawn([=] -> nsh::task {
                                   auto second = std::chrono::milliseconds{1000};
                                   co_await linear.timing(
                                       100.0F, {.duration = second, .easing = nsh::easing::linear});
                                   co_await delayed.timing(100.0F,
                                                           {
                                                               .duration = second,
                                                               .easing = nsh::easing::linear,
                                                               .delay = std::chrono::milliseconds{250},
                                                           });
                                   co_await eased.timing(
                                       100.0F, {
                                                   .duration = second,
                                                   .easing = nsh::easing::bezier(0.2F, 0.9F, 0.6F, 0.3F),
                                               });
                                   co_await sprung.spring(100.0F, {.stiffness = 16.0F, .damping = 8.0F});
                                   co_await pushed.spring(
                                       100.0F, {.stiffness = 16.0F, .damping = 8.0F, .velocity = 400.0F});
                                   co_await heavy.spring(
                                       100.0F, {.stiffness = 64.0F, .damping = 32.0F, .mass = 4.0F});

                                   auto paced = std::array{linear, delayed, eased, sprung, pushed, heavy};
                                   co_await nsh::timer(std::chrono::milliseconds{500});
                                   for (const auto& value : paced) {
                                       co_await value.stop();
                                   }
                               })
                            .transform([](nsh::spawned made) -> void { made.detach(); });
                    }));
            },
            nsh::testing::clock::manual);
        ASSERT_TRUE(app) << app.error();
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        auto faded = app->drawn("faded");
        ASSERT_TRUE(faded) << faded.error();
        EXPECT_FLOAT_EQ(faded->opacity, 0.25F);
        EXPECT_FLOAT_EQ(faded->effective_opacity, 0.25F);
        EXPECT_TRUE(faded->transform.empty());

        auto plain = app->drawn("plain");
        ASSERT_TRUE(plain) << plain.error();
        EXPECT_FLOAT_EQ(plain->opacity, 0.5F);
        auto within = app->drawn("within");
        ASSERT_TRUE(within) << within.error();
        EXPECT_FLOAT_EQ(within->opacity, 0.5F);
        EXPECT_FLOAT_EQ(within->effective_opacity, 0.125F);

        auto kinds = app->drawn("kinds");
        ASSERT_TRUE(kinds) << kinds.error();
        ASSERT_EQ(kinds->transform.size(), all_kinds.size());
        for (auto at = 0uz; at < all_kinds.size(); at++) {
            EXPECT_EQ(kinds->transform[at].kind, all_kinds[at]) << at;
            EXPECT_FLOAT_EQ(kinds->transform[at].value, static_cast<float>(at + 1)) << at;
        }

        auto curves = app->drawn("curves");
        ASSERT_TRUE(curves) << curves.error();
        ASSERT_EQ(curves->transform.size(), 7uz);
        auto curve_kinds = std::array{
            nsh::transform_kind::translate_x, nsh::transform_kind::translate_y, nsh::transform_kind::rotate,
            nsh::transform_kind::scale,       nsh::transform_kind::skew_x,      nsh::transform_kind::skew_y,
            nsh::transform_kind::perspective,
        };
        for (auto at = 0uz; at < curve_kinds.size(); at++) {
            EXPECT_EQ(curves->transform[at].kind, curve_kinds[at]) << at;
        }
        EXPECT_NEAR(curves->transform[0].value, 59.55F, 0.05F);
        EXPECT_NEAR(curves->transform[1].value, 31.54F, 0.05F);
        EXPECT_NEAR(curves->transform[2].value, 68.46F, 0.05F);
        EXPECT_NEAR(curves->transform[3].value, 80.24F, 0.05F);
        EXPECT_FLOAT_EQ(curves->transform[4].value, 50.0F);
        EXPECT_FLOAT_EQ(curves->transform[5].value, 25.0F);
        EXPECT_NEAR(curves->transform[6].value, 12.92F, 0.05F);

        auto edges = app->drawn("edges");
        ASSERT_TRUE(edges) << edges.error();
        ASSERT_EQ(edges->transform.size(), 5uz);
        EXPECT_FLOAT_EQ(edges->transform[0].value, -1.0F);
        EXPECT_FLOAT_EQ(edges->transform[1].value, 30.0F);
        EXPECT_FLOAT_EQ(edges->transform[2].value, 20.0F);
        EXPECT_FLOAT_EQ(edges->transform[3].value, 10.0F);
        EXPECT_FLOAT_EQ(edges->transform[4].value, 2.0F);

        step = app->press("move");
        ASSERT_TRUE(step) << step.error();

        faded = app->drawn("faded");
        ASSERT_TRUE(faded) << faded.error();
        EXPECT_FLOAT_EQ(faded->opacity, 0.75F);
        within = app->drawn("within");
        ASSERT_TRUE(within) << within.error();
        EXPECT_FLOAT_EQ(within->effective_opacity, 0.375F);

        auto moving = app->drawn("moving");
        ASSERT_TRUE(moving) << moving.error();
        EXPECT_FLOAT_EQ(moving->opacity, 0.5F);
        ASSERT_EQ(moving->transform.size(), 2uz);
        EXPECT_EQ(moving->transform[0].kind, nsh::transform_kind::translate_x);
        EXPECT_FLOAT_EQ(moving->transform[0].value, 30.0F);
        EXPECT_EQ(moving->transform[1].kind, nsh::transform_kind::perspective);
        EXPECT_FLOAT_EQ(moving->transform[1].value, 300.0F);

        step = app->press("pace");
        ASSERT_TRUE(step) << step.error();
        step = app->run_for(std::chrono::seconds{1});
        ASSERT_TRUE(step) << step.error();
        auto paced = [&](std::string_view name) -> float {
            auto seen = app->drawn(name);
            EXPECT_TRUE(seen && seen->transform.size() == 1uz) << name;
            return seen && !seen->transform.empty() ? seen->transform[0].value : -1.0F;
        };
        EXPECT_NEAR(paced("linear"), 50.0F, 0.05F);
        EXPECT_NEAR(paced("delayed"), 25.0F, 0.05F);
        EXPECT_NEAR(paced("eased"), 59.55F, 0.05F);
        EXPECT_NEAR(paced("sprung"), 100.0F - (300.0F * std::exp(-2.0F)), 0.05F);
        EXPECT_NEAR(paced("pushed"), 100.0F - (100.0F * std::exp(-2.0F)), 0.05F);
        EXPECT_NEAR(paced("heavy"), 100.0F - (300.0F * std::exp(-2.0F)), 0.05F);

        auto missing = app->drawn("missing");
        ASSERT_FALSE(missing);
        EXPECT_EQ(missing.error().code(), nsh::error_code::step);
    }

    TEST(nsh_animated, an_animation_reports_its_end_and_a_read_where_its_value_is) {
        auto baseline = counted::alive.load();
        auto ends = std::vector<std::pair<std::string, bool>>{};
        auto read = std::optional<float>{};
        auto refused = std::vector<std::expected<void, rei::error>>{};

        auto app = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start(
            [&] -> nsh::view {
                auto fade = nsh::animated_value{0.0F};
                auto slide = nsh::animated_value{0.0F};
                auto ended = [&ends](std::string name) -> auto {
                    return [&ends, name = std::move(name), kept = counted{}](bool finished) -> void {
                        ends.emplace_back(name, finished);
                    };
                };

                return nsh::view()
                    .child(nsh::text("faded").bind_opacity(fade))
                    .child(nsh::text("moving").bind_translate_x(slide))
                    .child(pressable("finish",
                                     [=] -> std::expected<void, rei::error> {
                                         return fade.timing(1.0F, quick, ended("timing"))
                                             .and_then([=] -> std::expected<void, rei::error> {
                                                 return slide.spring(20.0F, stiff, ended("spring"));
                                             });
                                     }))
                    .child(pressable("interrupt",
                                     [=] -> std::expected<void, rei::error> {
                                         return fade.timing(0.0F, never_soon, ended("stopped"))
                                             .and_then([=] -> std::expected<void, rei::error> {
                                                 return fade.stop();
                                             })
                                             .and_then([=] -> std::expected<void, rei::error> {
                                                 return slide.timing(0.0F, never_soon, ended("replaced"));
                                             })
                                             .and_then([=] -> std::expected<void, rei::error> {
                                                 return slide.spring(5.0F, stiff, ended("replacing"));
                                             });
                                     }))
                    .child(pressable("read",
                                     [=, &read] -> std::expected<void, rei::error> {
                                         return fade.set(0.5F).and_then(
                                             [=, &read] -> std::expected<void, rei::error> {
                                                 return fade.value([&read, kept = counted{}](
                                                                       float now) -> void { read = now; });
                                             });
                                     }))
                    .child(pressable("fail end",
                                     [=] -> std::expected<void, rei::error> {
                                         return fade.timing(
                                             0.25F, quick,
                                             [kept = counted{}](bool) -> std::expected<void, rei::error> {
                                                 return std::unexpected(rei::error{
                                                     std::make_error_code(std::errc::io_error), "end"});
                                             });
                                     }))
                    .child(pressable("fail read",
                                     [=] -> std::expected<void, rei::error> {
                                         return fade.value(
                                             [kept = counted{}](float) -> std::expected<void, rei::error> {
                                                 return std::unexpected(rei::error{
                                                     std::make_error_code(std::errc::io_error), "read"});
                                             });
                                     }))
                    .child(pressable("negative", [=, &refused] -> void {
                        refused.push_back(fade.timing(1.0F, {.duration = std::chrono::milliseconds{-1}},
                                                      ended("negative duration")));
                        refused.push_back(fade.timing(1.0F,
                                                      {
                                                          .duration = std::chrono::milliseconds{40},
                                                          .delay = std::chrono::milliseconds{-1},
                                                      },
                                                      ended("negative delay")));
                    }));
            },
            nsh::testing::clock::manual);
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        step = app->press("finish");
        ASSERT_TRUE(step) << step.error();
        ASSERT_EQ(ends.size(), 2uz);
        EXPECT_EQ(ends[0], std::pair(std::string{"timing"}, true));
        EXPECT_EQ(ends[1], std::pair(std::string{"spring"}, true));

        step = app->press("interrupt");
        ASSERT_TRUE(step) << step.error();
        ASSERT_EQ(ends.size(), 5uz);
        EXPECT_EQ(ends[2], std::pair(std::string{"stopped"}, false));
        EXPECT_EQ(ends[3], std::pair(std::string{"replaced"}, false));
        EXPECT_EQ(ends[4], std::pair(std::string{"replacing"}, true));
        auto faded = app->drawn("faded");
        ASSERT_TRUE(faded) << faded.error();
        EXPECT_FLOAT_EQ(faded->opacity, 1.0F);
        auto moving = app->drawn("moving");
        ASSERT_TRUE(moving) << moving.error();
        ASSERT_EQ(moving->transform.size(), 1uz);
        EXPECT_FLOAT_EQ(moving->transform[0].value, 5.0F);

        step = app->press("read");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(read);
        EXPECT_FLOAT_EQ(*read, 0.5F);

        step = app->press("fail end");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), std::make_error_code(std::errc::io_error));
        EXPECT_EQ(step.error().detail(), "end");

        step = app->press("fail read");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), std::make_error_code(std::errc::io_error));
        EXPECT_EQ(step.error().detail(), "read");

        step = app->press("negative");
        ASSERT_TRUE(step) << step.error();
        ASSERT_EQ(refused.size(), 2uz);
        ASSERT_FALSE(refused[0]);
        EXPECT_EQ(refused[0].error().code(), std::make_error_code(std::errc::invalid_argument));
        EXPECT_EQ(refused[0].error().detail(), "a timing's duration is not negative");
        ASSERT_FALSE(refused[1]);
        EXPECT_EQ(refused[1].error().code(), std::make_error_code(std::errc::invalid_argument));
        EXPECT_EQ(refused[1].error().detail(), "a timing's delay is not negative");
        EXPECT_EQ(ends.size(), 5uz);
        faded = app->drawn("faded");
        ASSERT_TRUE(faded) << faded.error();
        EXPECT_FLOAT_EQ(faded->opacity, 0.25F);

        EXPECT_EQ(counted::alive, baseline);

        app.reset();
        EXPECT_EQ(counted::alive, baseline);
    }

    TEST(nsh_animated, handles_answer_for_their_owner) {
        auto baseline = counted::alive.load();
        auto inner = std::optional<nsh::animated_value>{};
        auto inner_ended = std::optional<bool>{};
        auto stale = std::vector<std::expected<void, rei::error>>{};
        auto stale_binds = std::vector<std::optional<rei::error>>{};
        auto unmade_bind = std::optional<rei::error>{};
        auto foreign = std::optional<nsh::animated_value>{};

        auto unmade = nsh::animated_value{1.0F};
        auto unmade_set = unmade.set(2.0F);
        ASSERT_FALSE(unmade_set);
        EXPECT_EQ(unmade_set.error().code(), nsh::error_code::off_engine_thread);
        EXPECT_EQ(unmade_set.error().detail(), "when it was made");

        auto app = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start(
            [&] -> nsh::view {
                auto shown = nsh::signal{true};
                foreign = nsh::animated_value{0.0F};
                unmade_bind =
                    nsh::text("unmade").bind_opacity(unmade.interpolate({0.0F, 1.0F}, {0.0F, 1.0F})).error();

                return nsh::view()
                    .child(nsh::when(
                        shown,
                        [&, shown] -> nsh::view {
                            inner = nsh::animated_value{0.5F};
                            auto made = *inner;
                            return pressable(
                                "dispose", [&inner_ended, made, shown] -> std::expected<void, rei::error> {
                                    return made
                                        .timing(0.0F, never_soon,
                                                [&inner_ended, kept = counted{}](bool finished) -> void {
                                                    inner_ended = finished;
                                                })
                                        .and_then(
                                            [=] -> std::expected<void, rei::error> { return made.stop(); })
                                        .and_then([=] -> std::expected<void, rei::error> {
                                            return shown.set(false);
                                        });
                                });
                        }))
                    .child(pressable("stale", [&] -> void {
                        stale.push_back(inner->set(1.0F));
                        stale.push_back(inner->stop());
                        stale.push_back(inner->timing(1.0F, quick, [kept = counted{}](bool) -> void {}));
                        stale.push_back(inner->spring(1.0F, stiff, [kept = counted{}](bool) -> void {}));
                        stale.push_back(inner->value([kept = counted{}](float) -> void {}));
                        stale_binds.push_back(nsh::text("a").bind_opacity(*inner).error());
                        stale_binds.push_back(nsh::text("b")
                                                  .bind_rotate(inner->interpolate({0.0F, 1.0F}, {0.0F, 1.0F}))
                                                  .error());
                    }));
            },
            nsh::testing::clock::manual);
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        ASSERT_TRUE(unmade_bind);
        EXPECT_EQ(unmade_bind->code(), nsh::error_code::off_engine_thread);
        auto outside = foreign->set(1.0F);
        ASSERT_FALSE(outside);
        EXPECT_EQ(outside.error().code(), nsh::error_code::off_engine_thread);

        step = app->press("dispose");
        ASSERT_TRUE(step) << step.error();
        EXPECT_FALSE(inner_ended);
        EXPECT_EQ(counted::alive, baseline);

        step = app->press("stale");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(counted::alive, baseline);
        ASSERT_EQ(stale.size(), 5uz);
        for (const auto& refused : stale) {
            ASSERT_FALSE(refused);
            EXPECT_EQ(refused.error().code(), nsh::error_code::disposed);
        }
        ASSERT_EQ(stale_binds.size(), 2uz);
        for (const auto& refused : stale_binds) {
            ASSERT_TRUE(refused);
            EXPECT_EQ(refused->code(), nsh::error_code::disposed);
        }
    }
} // namespace rei::nsh::tests
