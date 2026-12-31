#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <limits>
#include <map>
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
#if defined(__linux__)
        constexpr auto keys_open_menus = true;
#else
        constexpr auto keys_open_menus = false;
#endif

        template <listener_of<press_event> Listener>
        auto pressable(std::string_view label, Listener listener) -> nsh::view {
            return nsh::view().on_press(std::move(listener)).child(nsh::text(label));
        }

        auto failure(std::errc code, std::string_view detail) -> rei::error {
            return rei::error{std::make_error_code(code), std::string{detail}};
        }

        struct touched {
            nsh::touch_phase phase;
            std::vector<nsh::touch_point> points;
            double milliseconds;
        };

        struct responded {
            std::string phase;
            nsh::responder_event event;
        };
    } // namespace

    TEST(nsh_surface, events_reach_their_listeners_with_every_field) {
        auto moves = std::vector<nsh::mouse_event>{};
        auto ups = std::vector<nsh::mouse_event>{};
        auto wheels = std::vector<nsh::wheel_event>{};
        auto menus = std::vector<nsh::context_menu_event>{};
        auto drops = std::vector<nsh::file_drop_event>{};
        auto touches = std::vector<touched>{};
        auto pans = std::vector<std::pair<std::string, nsh::pan_event>>{};
        auto responders = std::vector<responded>{};
        auto rejected = std::vector<nsh::responder_event>{};
        auto captured = std::vector<std::string>{};
        auto pad_box = std::optional<nsh::bounds>{};
        auto board_box = std::optional<nsh::bounds>{};

        auto app = nsh::testing::headless::start([&] -> nsh::view {
            auto heard =
                [&responders](std::string phase) -> std::function<void(const nsh::responder_event&)> {
                return [&responders, phase = std::move(phase)](const nsh::responder_event& event) -> void {
                    responders.push_back(responded{.phase = phase, .event = event});
                };
            };

            return nsh::view()
                .style("padding", 8)
                .child(
                    nsh::view()
                        .style("width", 100)
                        .style("height", 60)
                        .on_layout([&pad_box](const nsh::bounds& placed) -> void { pad_box = placed; })
                        .on_mouse_move(
                            [&moves](const nsh::mouse_event& event) -> void { moves.push_back(event); })
                        .on_mouse_up([&ups](const nsh::mouse_event& event) -> void { ups.push_back(event); })
                        .on_wheel(
                            [&wheels](const nsh::wheel_event& event) -> void { wheels.push_back(event); })
                        .on_context_menu([&menus](const nsh::context_menu_event& event) -> void {
                            menus.push_back(event);
                        })
                        .on_file_drop(
                            [&drops](const nsh::file_drop_event& event) -> void { drops.push_back(event); })
                        .on_press([] -> void {})
                        .child(nsh::text("pad")))
                .child(nsh::view()
                           .style("width", 80)
                           .style("height", 40)
                           .on_layout([&board_box](const nsh::bounds& placed) -> void { board_box = placed; })
                           .on_touch([&touches](const nsh::touch_event& event) -> void {
                               touches.push_back(touched{
                                   .phase = event.phase,
                                   .points = {event.points.begin(), event.points.end()},
                                   .milliseconds = event.timestamp.count(),
                               });
                           })
                           .child(nsh::text("board")))
                .child(nsh::view()
                           .style("width", 80)
                           .style("height", 40)
                           .on_pan_start([&pans](const nsh::pan_event& event) -> void {
                               pans.emplace_back("start", event);
                           })
                           .on_pan_end([&pans](const nsh::pan_event& event) -> void {
                               pans.emplace_back("end", event);
                           })
                           .child(nsh::text("handle")))
                .child(nsh::view()
                           .style("padding", 10)
                           .claim_touches({.phase = nsh::claim_phase::on_move})
                           .on_responder_reject([&rejected](const nsh::responder_event& event) -> void {
                               rejected.push_back(event);
                           })
                           .child(nsh::view()
                                      .style("width", 80)
                                      .style("height", 40)
                                      .claim_touches({.phase = nsh::claim_phase::on_start})
                                      .keep_touches(true)
                                      .on_responder_grant(heard("grant"))
                                      .on_responder_start(heard("start"))
                                      .on_responder_move(heard("move"))
                                      .on_responder_end(heard("end"))
                                      .on_responder_release(heard("release"))
                                      .on_responder_terminate(heard("terminate"))
                                      .child(nsh::text("holder"))))
                .child(nsh::view()
                           .claim_touches(
                               {.phase = nsh::claim_phase::on_start, .capture = true, .block_native = false})
                           .on_responder_grant([&captured] -> void { captured.emplace_back("outer"); })
                           .child(nsh::view()
                                      .claim_touches({.phase = nsh::claim_phase::on_start})
                                      .on_responder_grant(
                                          [&captured] -> void { captured.emplace_back("inner"); })
                                      .child(nsh::text("captured"))));
        });
        ASSERT_TRUE(app) << app.error();

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(pad_box && board_box);
        auto label = app->layout("pad");
        ASSERT_TRUE(label) << label.error();
        auto middle = nsh::point{
            .x = label->x + (label->width / 2.0F),
            .y = label->y + (label->height / 2.0F),
        };

        step = app->hold_keys("shift");
        ASSERT_TRUE(step) << step.error();
        step = app->hover("pad");
        ASSERT_TRUE(step) << step.error();
        ASSERT_FALSE(moves.empty());
        EXPECT_EQ(moves.back().position.x, middle.x - pad_box->x);
        EXPECT_EQ(moves.back().position.y, middle.y - pad_box->y);
        EXPECT_EQ(moves.back().page_position.x, middle.x);
        EXPECT_EQ(moves.back().page_position.y, middle.y);
        EXPECT_TRUE(moves.back().modifiers.shift);
        EXPECT_FALSE(moves.back().pressed_button);
        EXPECT_FALSE(moves.back().button);
        EXPECT_EQ(moves.back().pointer_type, nsh::pointer_type::mouse);
        EXPECT_EQ(moves.back().pressure, 0.0F);
        EXPECT_EQ(moves.back().tilt_x, 0.0F);
        EXPECT_EQ(moves.back().tilt_y, 0.0F);
        EXPECT_TRUE(ups.empty());
        ASSERT_EQ(moves.size(), 1U);
        step = app->hover("pad");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(moves.size(), 2U);

        step = app->wheel("pad", nsh::point{.x = 3.0F, .y = 30.0F});
        ASSERT_TRUE(step) << step.error();
        step = app->release_keys("shift");
        ASSERT_TRUE(step) << step.error();
        ASSERT_EQ(wheels.size(), 1U);
        EXPECT_EQ(wheels.back().delta.x, 3.0F);
        EXPECT_EQ(wheels.back().delta.y, 30.0F);
        EXPECT_EQ(wheels.back().mode, nsh::wheel_mode::points);
        EXPECT_EQ(wheels.back().position.x, middle.x - pad_box->x);
        EXPECT_EQ(wheels.back().position.y, middle.y - pad_box->y);
        EXPECT_EQ(wheels.back().page_position.x, middle.x);
        EXPECT_EQ(wheels.back().page_position.y, middle.y);
        EXPECT_TRUE(wheels.back().modifiers.shift);

        step = app->right_click("pad");
        ASSERT_TRUE(step) << step.error();
        ASSERT_EQ(menus.size(), 1U);
        EXPECT_EQ(menus.back().pointer_type, nsh::pointer_type::mouse);
        EXPECT_FALSE(menus.back().modifiers.shift);
        EXPECT_EQ(menus.back().position.x, middle.x - pad_box->x);
        EXPECT_EQ(menus.back().position.y, middle.y - pad_box->y);
        EXPECT_EQ(menus.back().page_position.x, middle.x);
        EXPECT_EQ(menus.back().page_position.y, middle.y);
        ASSERT_EQ(ups.size(), 1U);
        EXPECT_EQ(ups.back().button, nsh::mouse_button::right);
        EXPECT_FALSE(ups.back().pressed_button);
        EXPECT_EQ(ups.back().position.x, middle.x - pad_box->x);

        step = app->press_key("tab");
        ASSERT_TRUE(step) << step.error();
        step = app->press_key("shift+f10");
        ASSERT_TRUE(step) << step.error();
        if constexpr (keys_open_menus) {
            ASSERT_EQ(menus.size(), 2U);
            EXPECT_FALSE(menus.back().pointer_type);
            EXPECT_TRUE(menus.back().modifiers.shift);
            EXPECT_EQ(menus.back().position.x, 0.0F);
            EXPECT_EQ(menus.back().position.y, 60.0F);
            EXPECT_EQ(menus.back().page_position.y, pad_box->y + 60.0F);
        } else {
            EXPECT_EQ(menus.size(), 1U);
        }

        auto files = std::vector<std::string>{
            "file:///tmp/notes.txt",
            "https://example.com/tmp/photo.png",
            "file:///tmp/my%20gr%C3%BCn.png",
        };
        step = app->drop_files("pad", files);
        ASSERT_TRUE(step) << step.error();
        ASSERT_EQ(drops.size(), 1U);
        EXPECT_EQ(drops.back().uris, files);
        EXPECT_EQ(drops.back().paths,
                  (std::vector<std::filesystem::path>{u8"/tmp/notes.txt", u8"/tmp/my gr\u00FCn.png"}));
        ASSERT_TRUE(drops.back().page_position);
        EXPECT_EQ(drops.back().page_position->x, middle.x);
        EXPECT_EQ(drops.back().page_position->y, middle.y);

        auto corner = nsh::point{.x = 2.0F, .y = 4.0F};
        step = app->touch(std::vector<nsh::testing::touch_pointer>{
            {
                .id = 1,
                .actions =
                    {
                        nsh::testing::touch_down{.target = "board", .position = std::nullopt},
                        nsh::testing::touch_move{.position = {.x = 20.0F, .y = 30.0F}},
                        nsh::testing::touch_up{},
                    },
            },
            {
                .id = 7,
                .actions =
                    {
                        nsh::testing::touch_down{.target = "board", .position = corner},
                        nsh::testing::touch_pause{.duration = std::chrono::milliseconds{50}},
                        nsh::testing::touch_cancel{},
                    },
            },
        });
        ASSERT_TRUE(step) << step.error();
        ASSERT_GE(touches.size(), 3U);
        EXPECT_EQ(touches.front().phase, nsh::touch_phase::start);
        ASSERT_EQ(touches.front().points.size(), 2U);
        EXPECT_EQ(touches.front().points[0].id, 1U);
        EXPECT_EQ(touches.front().points[1].id, 7U);
        EXPECT_TRUE(touches.front().points[0].changed && touches.front().points[1].changed);
        EXPECT_EQ(touches.front().points[1].page.x, board_box->x + 2.0F);
        EXPECT_EQ(touches.front().points[1].page.y, board_box->y + 4.0F);
        EXPECT_EQ(touches.front().points[0].pointer_type, nsh::pointer_type::touch);
        EXPECT_EQ(touches.front().points[0].pressure, 0.5F);
        EXPECT_EQ(touches[1].phase, nsh::touch_phase::move);
        EXPECT_TRUE(touches[1].points[0].changed);
        EXPECT_FALSE(touches[1].points[1].changed);
        EXPECT_EQ(touches[1].points[0].location.x, 20.0F);
        EXPECT_EQ(touches[1].points[0].location.y, 30.0F);
        EXPECT_GT(touches[1].milliseconds, touches.front().milliseconds);
        EXPECT_EQ(touches[2].phase, nsh::touch_phase::end);
        EXPECT_EQ(touches.back().phase, nsh::touch_phase::cancel);

        step = app->drag("handle", nsh::point{.x = 40.0F, .y = 0.0F});
        ASSERT_TRUE(step) << step.error();
        ASSERT_EQ(pans.size(), 2U);
        EXPECT_EQ(pans[0].first, "start");
        EXPECT_EQ(pans[1].first, "end");
        EXPECT_FALSE(pans[1].second.cancelled);
        EXPECT_EQ(pans[1].second.translation.x, 40.0F);
        EXPECT_EQ(pans[1].second.translation.y, 0.0F);
        EXPECT_LT(pans[0].second.translation.x, pans[1].second.translation.x);
        EXPECT_GT(pans[1].second.velocity_x, 0.0F);

        auto grip = nsh::point{.x = 40.0F, .y = 20.0F};
        step = app->touch(std::vector<nsh::testing::touch_pointer>{
            {
                .id = 3,
                .actions =
                    {
                        nsh::testing::touch_down{.target = "holder", .position = grip},
                        nsh::testing::touch_move{.position = {.x = 60.0F, .y = 25.0F}},
                        nsh::testing::touch_up{},
                    },
            },
        });
        ASSERT_TRUE(step) << step.error();
        auto phases = std::vector<std::string>{};
        for (const auto& seen : responders) {
            phases.push_back(seen.phase);
        }
        EXPECT_EQ(phases, (std::vector<std::string>{"grant", "start", "move", "end", "release"}));
        ASSERT_EQ(responders.size(), 5U);
        EXPECT_EQ(responders[2].event.location.x, 60.0F);
        EXPECT_EQ(responders[2].event.location.y, 25.0F);
        EXPECT_EQ(responders[2].event.gesture.delta.x, 20.0F);
        EXPECT_EQ(responders[2].event.gesture.delta.y, 5.0F);
        EXPECT_EQ(responders[2].event.gesture.active_touches, 1U);
        EXPECT_GT(responders[2].event.timestamp, responders[0].event.timestamp);
        EXPECT_FALSE(rejected.empty());

        responders.clear();
        step = app->touch(std::vector<nsh::testing::touch_pointer>{
            {
                .id = 4,
                .actions =
                    {
                        nsh::testing::touch_down{.target = "holder", .position = std::nullopt},
                        nsh::testing::touch_cancel{},
                    },
            },
        });
        ASSERT_TRUE(step) << step.error();
        ASSERT_FALSE(responders.empty());
        EXPECT_EQ(responders.back().phase, "terminate");

        step = app->touch(std::vector<nsh::testing::touch_pointer>{
            {
                .id = 5,
                .actions =
                    {
                        nsh::testing::touch_down{.target = "captured", .position = std::nullopt},
                        nsh::testing::touch_up{},
                    },
            },
        });
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(captured, (std::vector<std::string>{"outer"}));
    }

    TEST(nsh_surface, props_styles_and_a_renderer_reach_what_nsh_shows) {
        auto selections = std::vector<nsh::selection>{};
        auto sizes = std::vector<nsh::size>{};
        auto thumbs = std::vector<bool>{};
        auto slider_box = std::optional<nsh::bounds>{};

        auto app = nsh::testing::headless::start([&] -> nsh::view {
            auto first_text = nsh::signal<std::string>{"pick"};
            auto range = [] -> std::expected<nsh::selection, rei::error> {
                return nsh::selection{.start = 1, .end = 3};
            };

            return nsh::view()
                .child(nsh::input()
                           .placeholder("notes")
                           .default_value("draft")
                           .multiline(true)
                           .selected_range(range)
                           .on_content_size_change(
                               [&sizes](const nsh::size& now) -> void { sizes.push_back(now); }))
                .child(nsh::input().placeholder("fixed").readonly(true).default_value("still"))
                .child(nsh::input()
                           .placeholder("first")
                           .default_value(first_text)
                           .auto_focus(true)
                           .select_text_on_focus(true)
                           .on_selection_change([&selections](const nsh::selection& now) -> void {
                               selections.push_back(now);
                           }))
                .child(pressable(
                    "rename",
                    [first_text] -> std::expected<void, rei::error> { return first_text.set("other"); }))
                .child(nsh::button().busy(true).has_popup(false).child(nsh::text("busy one")))
                .child(nsh::button().busy(false).has_popup(true).child(nsh::text("menu one")))
                .child(nsh::checkbox()
                           .invalid(true)
                           .hit_slop(nsh::edge_insets{.top = 13, .right = 14, .bottom = 15, .left = 16})
                           .child(nsh::text("terms")))
                .child(nsh::view()
                           .hit_slop(nsh::edge_insets{.top = 1, .right = 2, .bottom = 3, .left = 4})
                           .on_press([] -> void {})
                           .child(nsh::text("small")))
                .child(nsh::button()
                           .hit_slop([] -> nsh::edge_insets {
                               return nsh::edge_insets{.top = 5, .right = 6, .bottom = 7, .left = 8};
                           })
                           .child(nsh::text("slop button")))
                .child(nsh::button()
                           .selected(true)
                           .selected_style(nsh::styles().style("opacity", 0.5))
                           .child(nsh::text("chosen")))
                .child(nsh::switch_()
                           .checked(true)
                           .hit_slop(nsh::edge_insets{.top = 9, .right = 10, .bottom = 11, .left = 12})
                           .checked_style(nsh::styles().style("opacity", 0.25))
                           .track_style(nsh::styles().style("height", 44))
                           .thumb_style(nsh::styles()
                                            .style("width", 16)
                                            .style("height", 16)
                                            .style("backgroundColor", "#00ff00"))
                           .child(nsh::text("lights")))
                .child(nsh::progress()
                           .value(0.5F)
                           .track_style(nsh::styles().style("height", 30))
                           .indicator_style(
                               nsh::styles().style("height", 30).style("backgroundColor", "#ffff00")))
                .child(nsh::checkbox()
                           .checked(true)
                           .checked_style(nsh::styles().style("opacity", 0.5))
                           .indicator_style(nsh::styles().style("opacity", [] -> float { return 0.5F; }))
                           .indicator(nsh::text("mark")))
                .child(nsh::checkbox()
                           .indeterminate(true)
                           .indeterminate_style(nsh::styles().style("opacity", 0.25))
                           .indicator(nsh::text("partly")))
                .child(
                    nsh::slider()
                        .value(nsh::slider_range{.start = 20.0, .end = 60.0})
                        .track_style(nsh::styles().style("height", 26))
                        .indicator_style(nsh::styles().style("opacity", 0.25).style("height", 20))
                        .range_style(nsh::styles().style("backgroundColor", "#222222"))
                        .thumb_style(
                            nsh::styles().style("opacity", 0.5).style("width", 20).style("height", 20))
                        .on_layout([&slider_box](const nsh::bounds& placed) -> void { slider_box = placed; })
                        .render_thumb([&thumbs](const nsh::slider_thumb& thumb) -> nsh::text {
                            thumbs.push_back(thumb.start);
                            return nsh::text(thumb.start ? "from" : "to");
                        }));
        });
        ASSERT_TRUE(app) << app.error();

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        for (const auto* shown : {"text:draft", "text:still", "text:pick"}) {
            auto placed = app->layout(shown);
            EXPECT_TRUE(placed) << placed.error();
        }
        auto draft = app->drawn("text:draft");
        ASSERT_TRUE(draft) << draft.error();
        EXPECT_EQ(draft->selection, (nsh::selection{.start = 1, .end = 3}));
        auto still = app->drawn("text:still");
        ASSERT_TRUE(still) << still.error();
        EXPECT_FALSE(still->selection);

        EXPECT_EQ(selections, (std::vector<nsh::selection>{{.start = 0, .end = 4}}));
        step = app->press_key("x");
        ASSERT_TRUE(step) << step.error();
        auto typed = app->layout("text:x");
        EXPECT_TRUE(typed) << typed.error();
        EXPECT_FALSE(app->layout("text:pick"));
        EXPECT_EQ(selections.back(), (nsh::selection{.start = 1, .end = 1}));

        step = app->type_text("still", "more");
        ASSERT_FALSE(step);
        EXPECT_NE(step.error().detail().find("not editable"), std::string::npos) << step.error();

        step = app->press("rename");
        ASSERT_TRUE(step) << step.error();
        EXPECT_TRUE(app->layout("text:x"));
        EXPECT_FALSE(app->layout("text:other"));
        auto kept = app->layout("text:still");
        EXPECT_TRUE(kept) << kept.error();

        auto first_height = sizes.empty() ? 0.0F : sizes.back().height;
        step = app->type_text("draft", "draft\nsecond line");
        ASSERT_TRUE(step) << step.error();
        ASSERT_GE(sizes.size(), 2U);
        EXPECT_GT(sizes.back().height, first_height);
        EXPECT_EQ(sizes.back().height, 2.0F * sizes.front().height);

        auto busy = app->accessibility_state("role:button[busy one]");
        ASSERT_TRUE(busy) << busy.error();
        EXPECT_TRUE(busy->busy);
        EXPECT_FALSE(busy->has_popup);
        EXPECT_FALSE(busy->invalid);
        auto menu = app->accessibility_state("role:button[menu one]");
        ASSERT_TRUE(menu) << menu.error();
        EXPECT_FALSE(menu->busy);
        EXPECT_TRUE(menu->has_popup);
        auto terms = app->accessibility_state("role:checkbox[terms]");
        ASSERT_TRUE(terms) << terms.error();
        EXPECT_TRUE(terms->invalid);
        EXPECT_FALSE(terms->busy);

        auto opacity = [&](std::string_view selector) -> float {
            auto seen = app->drawn(selector);
            EXPECT_TRUE(seen) << selector << ": " << seen.error();
            return seen ? seen->effective_opacity : -1.0F;
        };
        EXPECT_EQ(opacity("chosen"), 0.5F);
        EXPECT_EQ(opacity("lights"), 0.25F);
        EXPECT_EQ(opacity("mark"), 0.25F);
        EXPECT_EQ(opacity("partly"), 0.25F);
        EXPECT_EQ(thumbs.size(), 2U);
        EXPECT_EQ(std::ranges::count(thumbs, true), 1);
        ASSERT_TRUE(slider_box);
        EXPECT_EQ(slider_box->height, 26.0F);

        auto lights = app->layout("role:switch[lights]");
        auto beside = app->layout("lights");
        ASSERT_TRUE(lights && beside);
        EXPECT_EQ(lights->height - beside->height, 44.0F);
        auto bar = app->layout("role:progressbar");
        ASSERT_TRUE(bar) << bar.error();
        EXPECT_EQ(bar->height, 30.0F);

        auto slop = [&](std::string_view selector) -> nsh::edge_insets {
            auto seen = app->drawn(selector);
            EXPECT_TRUE(seen) << selector << ": " << seen.error();
            return seen ? seen->hit_slop : nsh::edge_insets{.top = -1, .right = -1, .bottom = -1, .left = -1};
        };
        auto edges = [](const nsh::edge_insets& insets) -> std::vector<float> {
            return {insets.top, insets.right, insets.bottom, insets.left};
        };
        auto small = app->drawn("small");
        ASSERT_TRUE(small && small->parent);
        EXPECT_EQ(edges(slop(*small->parent)), (std::vector{1.0F, 2.0F, 3.0F, 4.0F}));
        EXPECT_EQ(edges(slop("role:button[slop button]")), (std::vector{5.0F, 6.0F, 7.0F, 8.0F}));
        EXPECT_EQ(edges(slop("role:switch[lights]")), (std::vector{9.0F, 10.0F, 11.0F, 12.0F}));
        EXPECT_EQ(edges(slop("role:checkbox[terms]")), (std::vector{13.0F, 14.0F, 15.0F, 16.0F}));
        EXPECT_EQ(edges(slop("small")), (std::vector{0.0F, 0.0F, 0.0F, 0.0F}));

        auto switched = app->drawn("role:switch[lights]");
        ASSERT_TRUE(switched && !switched->children.empty());
        auto track = app->drawn(switched->children.front());
        ASSERT_TRUE(track && track->children.size() == 1U);
        EXPECT_EQ(track->background, 0U);
        auto knob = app->drawn(track->children.front());
        ASSERT_TRUE(knob) << knob.error();
        EXPECT_EQ(knob->background, 0x00ff00ffU);
        auto progressed = app->drawn("role:progressbar");
        ASSERT_TRUE(progressed && progressed->children.size() == 1U);
        auto groove = app->drawn(progressed->children.front());
        ASSERT_TRUE(groove && groove->children.size() == 1U);
        EXPECT_EQ(groove->background, 0U);
        auto indicator = app->drawn(groove->children.front());
        ASSERT_TRUE(indicator) << indicator.error();
        EXPECT_EQ(indicator->background, 0xffff00ffU);

        auto thumb = app->drawn("role:adjustable >> nth=1");
        ASSERT_TRUE(thumb && thumb->parent);
        EXPECT_EQ(thumb->opacity, 0.5F);
        EXPECT_EQ(thumb->effective_opacity, 0.125F);
        auto rail = app->drawn(*thumb->parent);
        ASSERT_TRUE(rail && rail->children.size() == 3U);
        EXPECT_EQ(rail->opacity, 0.25F);
        auto range = app->drawn(rail->children.front());
        ASSERT_TRUE(range) << range.error();
        EXPECT_EQ(range->background, 0x222222ffU);
        EXPECT_EQ(range->opacity, 1.0F);
    }

    TEST(nsh_surface, a_fallback_resets_its_boundary_and_misuse_is_refused) {
        auto fallbacks = std::atomic<std::int32_t>{0};
        auto kept_reset = std::optional<nsh::reset>{};
        auto from_cleanup = std::optional<std::expected<void, rei::error>>{};
        auto late = std::optional<std::expected<void, rei::error>>{};
        auto refusals = std::map<std::string, std::optional<rei::error>, std::less<>>{};

        auto masked = nsh::testing::run_in_memory(
            [] -> nsh::view {
                return nsh::view()
                    .child(nsh::input().masked(true).default_value("abc"))
                    .on_layout([] -> std::expected<void, rei::error> { return nsh::quit(); });
            },
            20, 3);
        if (masked) {
            EXPECT_NE(masked->find("\u2022\u2022\u2022"), std::string::npos) << *masked;
            EXPECT_EQ(masked->find("abc"), std::string::npos) << *masked;
        } else {
            EXPECT_EQ(masked.error().code(), nsh::error_code::no_backend) << masked.error();
        }

        auto app = nsh::testing::headless::start([&] -> nsh::view {
            auto broken = nsh::signal{true};
            auto shown = nsh::signal{true};

            return nsh::view()
                .child(nsh::when(
                    shown,
                    [&fallbacks, &kept_reset, &from_cleanup, broken] -> nsh::region {
                        return nsh::catch_error(
                            [broken] -> nsh::text {
                                return nsh::text([broken] -> std::expected<std::string, rei::error> {
                                    return broken.get().and_then(
                                        [](bool now) -> std::expected<std::string, rei::error> {
                                            if (now) {
                                                return std::unexpected(
                                                    tests::failure(std::errc::io_error, "broken"));
                                            }

                                            return "mended";
                                        });
                                });
                            },
                            [&fallbacks, &kept_reset, &from_cleanup,
                             broken](const rei::error& error,
                                     nsh::reset again) -> std::expected<nsh::view, rei::error> {
                                fallbacks++;
                                kept_reset = again;
                                return nsh::cleanup(
                                           [again, &from_cleanup] -> void { from_cleanup = again(); })
                                    .transform([&error, again, broken] -> nsh::view {
                                        return nsh::view()
                                            .child(nsh::text(error.detail()))
                                            .child(pressable(
                                                "again", [again, broken] -> std::expected<void, rei::error> {
                                                    return broken.set(false).and_then(
                                                        [again] -> std::expected<void, rei::error> {
                                                            return again();
                                                        });
                                                }));
                                    });
                            });
                    }))
                .child(nsh::catch_error(
                    [] -> nsh::slider {
                        return nsh::slider().render_thumb(
                            [](const nsh::slider_thumb&) -> std::expected<nsh::text, rei::error> {
                                return std::unexpected(tests::failure(std::errc::bad_message, "thumb"));
                            });
                    },
                    [](const rei::error& error) -> nsh::text {
                        return nsh::text("caught " + error.detail());
                    }))
                .child(pressable("hide",
                                 [shown] -> std::expected<void, rei::error> { return shown.set(false); }))
                .child(pressable("late",
                                 [&late, &kept_reset] -> void {
                                     if (kept_reset) {
                                         late = (*kept_reset)();
                                     }
                                 }))
                .child(pressable("misuse", [&refusals] -> void {
                    auto wide = nsh::input().selected_range(nsh::selection{
                        .start = 0,
                        .end = std::size_t{std::numeric_limits<std::uint32_t>::max()} + 1,
                    });
                    refusals.insert_or_assign("range", wide.error());
                    auto widest = nsh::input().selected_range(nsh::selection{
                        .start = std::numeric_limits<std::uint32_t>::max(),
                        .end = std::numeric_limits<std::uint32_t>::max(),
                    });
                    refusals.insert_or_assign("widest", widest.error());
                    auto unknown = nsh::styles().style("widht", 3);
                    refusals.insert_or_assign("styles", unknown.error());
                    auto carried = nsh::switch_().track_style(std::move(unknown));
                    refusals.insert_or_assign("carried", carried.error());
                    auto wrong = nsh::element{nsh::progress()};
                    auto thumb = std::move(wrong).hit_slop(nsh::edge_insets{});
                    refusals.insert_or_assign("hit_slop", thumb.error());
                }));
        });
        ASSERT_TRUE(app) << app.error();

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        for (const auto* shown : {"broken", "caught thumb"}) {
            step = app->shows(shown);
            EXPECT_TRUE(step) << step.error();
        }
        EXPECT_EQ(fallbacks, 1);

        step = app->press("again");
        ASSERT_TRUE(step) << step.error();
        step = app->shows("mended");
        EXPECT_TRUE(step) << step.error();
        EXPECT_FALSE(app->shows("again"));

        step = app->press("misuse");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(refusals.at("range"));
        EXPECT_EQ(refusals.at("range")->code(), std::make_error_code(std::errc::invalid_argument));
        EXPECT_FALSE(refusals.at("widest"));
        ASSERT_TRUE(refusals.at("styles"));
        EXPECT_EQ(refusals.at("styles")->code(), nsh::error_code::invalid_style);
        ASSERT_TRUE(refusals.at("carried"));
        EXPECT_EQ(refusals.at("carried")->code(), nsh::error_code::invalid_style);
        ASSERT_TRUE(refusals.at("hit_slop"));
        EXPECT_EQ(refusals.at("hit_slop")->code(), nsh::error_code::failed);

        ASSERT_TRUE(from_cleanup);
        ASSERT_FALSE(*from_cleanup);
        EXPECT_EQ(from_cleanup->error().code(), nsh::error_code::disposed);
        step = app->press("late");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(late);
        ASSERT_FALSE(*late);
        EXPECT_EQ(late->error().code(), nsh::error_code::disposed);

        step = app->press("hide");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(kept_reset);
        auto outside = (*kept_reset)();
        ASSERT_FALSE(outside);
        EXPECT_EQ(outside.error().code(), nsh::error_code::off_engine_thread);
    }
} // namespace rei::nsh::tests
