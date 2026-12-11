#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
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
        constexpr auto views_hear_keys = true;
#else
        constexpr auto views_hear_keys = false;
#endif

        auto all_held(const nsh::modifiers& held) -> bool {
            return held.ctrl && held.alt && held.shift && held.cmd && !held.alt_graph;
        }

        auto none_held(const nsh::modifiers& held) -> bool {
            return !held.ctrl && !held.alt && !held.shift && !held.cmd && !held.alt_graph;
        }

        auto held_names(const nsh::key_event& event) -> std::string {
            auto named = event.key;
            for (auto [name, held] : {
                     std::pair{" ctrl", event.modifiers.ctrl},
                     std::pair{" alt", event.modifiers.alt},
                     std::pair{" shift", event.modifiers.shift},
                     std::pair{" cmd", event.modifiers.cmd},
                     std::pair{" alt_graph", event.modifiers.alt_graph},
                 }) {
                if (held) {
                    named += name;
                }
            }
            if (!event.code.empty() || event.repeat) {
                named += " code or repeat";
            }

            return named;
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

        struct counted_flag {
            counted tally;
            bool raised;

            operator bool() const { return raised; }
        };

        template <listener_of<press_event> Listener>
        auto pressable(std::string_view label, Listener listener) -> nsh::view {
            return nsh::view().on_press(std::move(listener)).child(nsh::text(label));
        }

        template <typename Kind>
        concept takes_children = requires(Kind made) { std::move(made).child(nsh::view()); };

        template <typename Kind>
        concept takes_presses =
            requires(Kind made) { std::move(made).on_press([](const nsh::press_event&) -> void {}); };

        template <typename Kind>
        concept takes_keys = requires(Kind made) { std::move(made).on_key_down([] -> void {}); };

        template <typename Kind>
        concept takes_layout = requires(Kind made) { std::move(made).on_layout([] -> void {}); };

        static_assert(!takes_children<nsh::image> && !takes_children<nsh::input> &&
                      takes_children<nsh::scroll> && takes_children<nsh::switch_> &&
                      takes_children<nsh::element>);
        static_assert(takes_presses<nsh::image> && takes_presses<nsh::input> && !takes_presses<nsh::button> &&
                      !takes_presses<nsh::slider> && takes_presses<nsh::element>);
        static_assert(takes_keys<nsh::scroll> && !takes_keys<nsh::checkbox> && !takes_keys<nsh::progress>);
        static_assert(takes_layout<nsh::progress> && takes_layout<nsh::button>);
        static_assert(std::convertible_to<nsh::slider, nsh::element> &&
                      std::convertible_to<nsh::image, nsh::element>);
        static_assert(std::is_trivially_copy_constructible_v<nsh::element_ref> &&
                      std::is_trivially_destructible_v<nsh::element_ref>);
    } // namespace

    TEST(nsh_controls, text_entry_follows_keys_and_focus) {
        auto heard = std::vector<std::string>{};
        auto submitted = std::vector<std::string>{};
        auto downs = std::vector<nsh::key_event>{};
        auto ups = std::vector<nsh::key_event>{};
        auto pressed = std::optional<nsh::press_event>{};
        auto entered = std::optional<nsh::mouse_event>{};

        auto app = nsh::testing::headless::start([&] -> nsh::view {
            auto message = nsh::signal<std::string>{""};
            auto port = nsh::signal<std::string>{"80"};

            return nsh::view()
                .child(
                    nsh::input()
                        .placeholder("message")
                        .value(message)
                        .submit_behavior(nsh::submit_behavior::submit)
                        .on_focus([&heard] -> void { heard.emplace_back("message focus"); })
                        .on_blur([&heard] -> void { heard.emplace_back("message blur"); })
                        .on_key_press([&heard](std::string_view key) -> void {
                            heard.emplace_back(std::format("key {}", key));
                        })
                        .on_change([=](std::string_view now) -> std::expected<void, rei::error> {
                            return message.set(std::string{now});
                        })
                        .on_submit([=, &submitted](std::string_view sent) -> std::expected<void, rei::error> {
                            submitted.emplace_back(sent);
                            return message.set("");
                        }))
                .child(nsh::text([=] -> std::expected<std::string, rei::error> {
                    return message.with(
                        [](const std::string& now) -> std::string { return std::format("[{}]", now); });
                }))
                .child(nsh::input()
                           .placeholder("port")
                           .value(port)
                           .max_length(5)
                           .submit_behavior(nsh::submit_behavior::blur_and_submit)
                           .on_blur([&heard] -> void { heard.emplace_back("port blur"); })
                           .on_change([=](std::string_view now) -> std::expected<void, rei::error> {
                               return port.set(std::string{now});
                           }))
                .child(nsh::view()
                           .on_press([] -> void {})
                           .on_focus([&heard] -> void { heard.emplace_back("stop focus"); })
                           .on_blur([&heard] -> void { heard.emplace_back("stop blur"); })
                           .on_key_down(
                               [&downs](const nsh::key_event& event) -> void { downs.push_back(event); })
                           .on_key_up([&ups](const nsh::key_event& event) -> void { ups.push_back(event); })
                           .child(nsh::text("stop")))
                .child(nsh::view()
                           .on_press([&pressed](const nsh::press_event& event) -> void { pressed = event; })
                           .on_mouse_enter(
                               [&entered](const nsh::mouse_event& event) -> void { entered = event; })
                           .child(nsh::text("modified")));
        });
        ASSERT_TRUE(app) << app.error();

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        step = app->type_text("message", "hi");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(heard, (std::vector<std::string>{"message focus", "key h", "key i"}));
        step = app->shows("[hi]");
        EXPECT_TRUE(step) << step.error();

        heard.clear();
        step = app->press_key("enter");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(submitted, (std::vector<std::string>{"hi"}));
        EXPECT_EQ(heard, (std::vector<std::string>{"key Enter"}));
        step = app->shows("[]");
        EXPECT_TRUE(step) << step.error();
        auto empty = app->layout("text:message");
        EXPECT_TRUE(empty) << empty.error();

        step = app->press_key("y");
        ASSERT_TRUE(step) << step.error();
        step = app->shows("[y]");
        EXPECT_TRUE(step) << step.error();
        EXPECT_EQ(heard, (std::vector<std::string>{"key Enter", "key y"}));
        step = app->submit("text:y");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(submitted, (std::vector<std::string>{"hi", "y"}));
        step = app->shows("[]");
        EXPECT_TRUE(step) << step.error();

        heard.clear();
        step = app->type_text("text:80", "1234567");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(heard, (std::vector<std::string>{"message blur"}));
        auto held = app->layout("text:80123");
        EXPECT_TRUE(held) << held.error();
        step = app->submit("text:80123");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(heard, (std::vector<std::string>{"message blur", "port blur"}));
        step = app->type_text("text:80123", "");
        ASSERT_TRUE(step) << step.error();

        heard.clear();
        step = app->press_key("tab");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(heard, (std::vector<std::string>{"port blur", "stop focus"}));

        for (const auto* keys : {"ctrl+k", "alt+k", "shift+k", "meta+k"}) {
            step = app->press_key(keys);
            ASSERT_TRUE(step) << step.error();
        }
        if constexpr (views_hear_keys) {
            ASSERT_EQ(downs.size(), 4U);
            ASSERT_EQ(ups.size(), 4U);
            auto seen = std::vector<std::string>{};
            for (const auto& event : downs) {
                seen.push_back(held_names(event));
            }
            EXPECT_EQ(seen, (std::vector<std::string>{"k ctrl", "k alt", "K shift", "k cmd"}));
            seen.clear();
            for (const auto& event : ups) {
                seen.push_back(held_names(event));
            }
            EXPECT_EQ(seen, (std::vector<std::string>{"k ctrl", "k alt", "K shift", "k cmd"}));
        } else {
            EXPECT_TRUE(downs.empty());
        }

        heard.clear();
        step = app->press_key("tab");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(heard, (std::vector<std::string>{"stop blur"}));
        if constexpr (views_hear_keys) {
            ASSERT_EQ(downs.size(), 5U);
            EXPECT_EQ(downs.back().key, "Tab");
            EXPECT_EQ(ups.size(), 4U);
        }

        step = app->hold_keys("ctrl+alt+shift+meta");
        ASSERT_TRUE(step) << step.error();
        step = app->press("modified");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(pressed);
        EXPECT_TRUE(all_held(pressed->modifiers));
        step = app->hover("modified");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(entered);
        EXPECT_TRUE(all_held(entered->modifiers));

        step = app->release_keys("ctrl+alt+shift+meta");
        ASSERT_TRUE(step) << step.error();
        step = app->press("modified");
        ASSERT_TRUE(step) << step.error();
        EXPECT_TRUE(none_held(pressed->modifiers));
    }

    TEST(nsh_controls, toggles_and_the_button_report_and_show_what_the_app_owns) {
        auto baseline = counted::alive.load();
        auto heard = std::vector<std::string>{};

        auto refused = std::optional<rei::error>{};
        auto flagged = std::optional<rei::error>{};
        auto placed = std::optional<nsh::bounds>{};
        auto misstyled_error = std::optional<rei::error>{};
        auto leaked = std::optional<std::int32_t>{};

        auto app = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start([&] -> nsh::view {
            auto before = counted::alive.load();
            nsh::element erased = nsh::switch_();
            erased.on_press([kept = counted{}] -> void {});
            refused = erased.error();
            auto raised = nsh::switch_().disabled(counted_flag{.tally = counted{}, .raised = true});
            flagged = raised.error();
            auto misstyled =
                nsh::switch_().style("widht", 1).checked([kept = counted{}] -> bool { return true; });
            misstyled_error = misstyled.error();
            leaked = counted::alive.load() - before;

            auto chosen = nsh::signal{false};
            auto locked = nsh::signal{false};
            auto powered = nsh::signal{false};
            auto ticked = nsh::signal{true};
            auto mixed = nsh::signal{true};

            return nsh::view()
                .child(nsh::button()
                           .accessibility_label("save")
                           .selected(chosen)
                           .disabled([locked, kept = counted{}] -> std::expected<bool, rei::error> {
                               return locked.get();
                           })
                           .tw("self-start w-10 h-10 selected:w-20")
                           .style("height", 44)
                           .on_press_down([&heard, kept = counted{}] -> void { heard.emplace_back("down"); })
                           .on_press_up([&heard] -> void { heard.emplace_back("up"); })
                           .on_press([=, &heard] -> std::expected<void, rei::error> {
                               heard.emplace_back("press");
                               return chosen.update([](bool& now) -> void { now = !now; });
                           })
                           .child(nsh::text("save it")))
                .child(pressable("lock", [=] -> std::expected<void, rei::error> { return locked.set(true); }))
                .child(nsh::switch_()
                           .accessibility_label("wifi")
                           .checked(powered)
                           .disabled(false)
                           .track_class("w-12 p-1")
                           .thumb_class("w-5 h-7")
                           .tw("self-start checked:pb-4")
                           .on_layout([&placed](const nsh::bounds& laid) -> void { placed = laid; })
                           .on_change([=, &heard](bool next) -> std::expected<void, rei::error> {
                               heard.push_back(std::format("switch {}", next));
                               return powered.set(next);
                           }))
                .child(nsh::checkbox()
                           .accessibility_label("agree")
                           .checked(ticked)
                           .indeterminate(mixed)
                           .disabled(false)
                           .indicator_class("p-3")
                           .indicator(nsh::text("mark"))
                           .tw("self-start")
                           .on_change([=, &heard](bool next) -> std::expected<void, rei::error> {
                               heard.push_back(std::format("checkbox {}", next));
                               return nsh::batch([=] -> std::expected<void, rei::error> {
                                   return ticked.set(next).and_then(
                                       [=] -> std::expected<void, rei::error> { return mixed.set(false); });
                               });
                           })
                           .child(nsh::text("terms")));
        });
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(counted::alive, baseline + 2);
        ASSERT_TRUE(refused);
        EXPECT_EQ(refused->code(), nsh::error_code::failed);
        EXPECT_NE(refused->detail().find("on_press"), std::string::npos) << *refused;
        EXPECT_FALSE(flagged) << *flagged;
        ASSERT_TRUE(misstyled_error);
        EXPECT_EQ(misstyled_error->code(), nsh::error_code::invalid_style);
        EXPECT_EQ(leaked, 0);

        auto saved = app->layout("label:save");
        ASSERT_TRUE(saved) << saved.error();
        EXPECT_EQ(saved->width, 40.0F);
        EXPECT_EQ(saved->height, 44.0F);
        step = app->press("label:save");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(heard, (std::vector<std::string>{"down", "up", "press"}));
        saved = app->layout("label:save");
        ASSERT_TRUE(saved) << saved.error();
        EXPECT_EQ(saved->width, 80.0F);
        step = app->long_press("label:save");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(heard, (std::vector<std::string>{"down", "up", "press", "down", "up"}));

        step = app->press("lock");
        ASSERT_TRUE(step) << step.error();
        step = app->press("label:save");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), nsh::error_code::step);
        EXPECT_EQ(heard.size(), 5U);

        auto wifi = app->layout("label:wifi");
        ASSERT_TRUE(wifi) << wifi.error();
        EXPECT_EQ(wifi->width, 48.0F);
        EXPECT_EQ(wifi->height, 36.0F);
        ASSERT_TRUE(placed);
        EXPECT_EQ(placed->y, wifi->y);
        EXPECT_EQ(placed->height, 36.0F);
        step = app->press("label:wifi");
        ASSERT_TRUE(step) << step.error();
        wifi = app->layout("label:wifi");
        ASSERT_TRUE(wifi) << wifi.error();
        EXPECT_EQ(wifi->height, 52.0F);
        step = app->press("label:wifi");
        ASSERT_TRUE(step) << step.error();
        wifi = app->layout("label:wifi");
        ASSERT_TRUE(wifi) << wifi.error();
        EXPECT_EQ(wifi->height, 36.0F);

        auto agree = app->layout("label:agree");
        auto mark = app->layout("mark");
        ASSERT_TRUE(agree && mark);
        EXPECT_EQ(mark->x - agree->x, 12.0F);
        EXPECT_EQ(mark->y - agree->y, 12.0F);
        step = app->press("label:agree");
        ASSERT_TRUE(step) << step.error();
        step = app->press("label:agree");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(heard, (std::vector<std::string>{"down", "up", "press", "down", "up", "switch true",
                                                   "switch false", "checkbox true", "checkbox false"}));

        app.reset();
        EXPECT_EQ(counted::alive, baseline);

        auto outside = nsh::switch_();
        ASSERT_TRUE(outside.error());
        EXPECT_EQ(outside.error()->code(), nsh::error_code::off_engine_thread);
    }

    TEST(nsh_controls, a_slider_and_a_progress_follow_their_values) {
        auto changes = std::vector<nsh::slider_value>{};
        auto ends = std::vector<nsh::slider_value>{};
        auto ranged = std::vector<nsh::slider_value>{};

        auto app = nsh::testing::headless::start([&changes, &ends, &ranged] -> nsh::view {
            auto level = nsh::signal<nsh::slider_value>{nsh::slider_value{40.0}};
            auto percent = nsh::signal{25.0F};

            return nsh::view()
                .child(
                    nsh::slider()
                        .accessibility_label("volume")
                        .value(level)
                        .min(-50)
                        .max(150)
                        .step(10)
                        .disabled(false)
                        .track_class("h-6 justify-center")
                        .indicator_class("w-50 h-2")
                        .thumb_class("w-4 h-4")
                        .range_class("h-2")
                        .on_change(
                            [=, &changes](const nsh::slider_value& now) -> std::expected<void, rei::error> {
                                changes.push_back(now);
                                return level.set(now);
                            })
                        .on_change_end([&ends](const nsh::slider_value& now) -> void { ends.push_back(now); })
                        .child(nsh::text("under volume")))
                .child(nsh::slider()
                           .accessibility_label("high")
                           .start_accessibility_label("low")
                           .default_value(nsh::slider_range{.start = 20, .end = 60})
                           .step(5)
                           .indicator_class("w-50 h-2")
                           .thumb_class("w-4 h-4")
                           .on_change_end(
                               [&ranged](const nsh::slider_value& now) -> void { ranged.push_back(now); }))
                .child(nsh::slider()
                           .accessibility_label("log")
                           .scale(nsh::slider_scale::logarithmic)
                           .min(1)
                           .max(1000)
                           .step(0)
                           .default_value(10)
                           .indicator_class("w-60 h-2")
                           .thumb_class("w-4 h-4"))
                .child(nsh::slider()
                           .accessibility_label("tall")
                           .axis(nsh::axis::vertical)
                           .default_value(25)
                           .indicator_class("w-2 h-40")
                           .thumb_class("w-4 h-4")
                           .child(nsh::text("tall end")))
                .child(nsh::progress()
                           .accessibility_label("download")
                           .value(percent)
                           .track_class("w-40")
                           .indicator_class("aspect-square"))
                .child(nsh::progress()
                           .accessibility_label("waiting")
                           .value(50)
                           .indeterminate(true)
                           .track_class("w-40")
                           .indicator_class("aspect-square"))
                .child(pressable(
                    "reset",
                    [=] -> std::expected<void, rei::error> { return level.set(nsh::slider_value{-50.0}); }))
                .child(
                    pressable("more", [=] -> std::expected<void, rei::error> { return percent.set(75.0F); }));
        });
        ASSERT_TRUE(app) << app.error();

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        auto volume = app->layout("label:volume");
        auto under = app->layout("under volume");
        ASSERT_TRUE(volume && under);
        EXPECT_EQ(volume->width, 16.0F);
        EXPECT_EQ(volume->x, 90.0F);
        EXPECT_EQ(under->y, 24.0F);

        step = app->drag("label:volume", nsh::point{.x = 33.0F, .y = 0.0F});
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(changes, (std::vector<nsh::slider_value>{50.0, 60.0, 70.0}));
        EXPECT_EQ(ends, (std::vector<nsh::slider_value>{70.0}));
        volume = app->layout("label:volume");
        ASSERT_TRUE(volume) << volume.error();
        EXPECT_EQ(volume->x, 120.0F);

        step = app->press("reset");
        ASSERT_TRUE(step) << step.error();
        volume = app->layout("label:volume");
        ASSERT_TRUE(volume) << volume.error();
        EXPECT_EQ(volume->x, 0.0F);

        auto low = app->layout("label:low");
        auto high = app->layout("label:high");
        ASSERT_TRUE(low && high);
        EXPECT_EQ(low->x, 40.0F);
        EXPECT_EQ(high->x, 120.0F);
        EXPECT_EQ(low->y, high->y);
        step = app->drag("label:high", nsh::point{.x = 20.0F, .y = 0.0F});
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(ranged, (std::vector<nsh::slider_value>{nsh::slider_range{.start = 20, .end = 70}}));

        auto logged = app->layout("label:log");
        ASSERT_TRUE(logged) << logged.error();
        EXPECT_NEAR(logged->x, 80.0F, 0.01F);

        auto tall = app->layout("label:tall");
        auto bottom = app->layout("tall end");
        ASSERT_TRUE(tall && bottom);
        EXPECT_EQ(tall->x, 4.0F);
        EXPECT_EQ(bottom->y - tall->y, 40.0F);

        auto download = app->layout("label:download");
        ASSERT_TRUE(download) << download.error();
        EXPECT_EQ(download->height, 40.0F);
        step = app->press("more");
        ASSERT_TRUE(step) << step.error();
        download = app->layout("label:download");
        ASSERT_TRUE(download) << download.error();
        EXPECT_EQ(download->height, 120.0F);

        auto waiting = app->layout("label:waiting");
        ASSERT_TRUE(waiting) << waiting.error();
        EXPECT_EQ(waiting->height, 160.0F);

        auto unknown = nsh::testing::headless::start([] -> nsh::view {
            return nsh::view().child(nsh::slider().range_class("no-such-range").child(nsh::text("ranged")));
        });
        ASSERT_TRUE(unknown) << unknown.error();
        step = unknown->first_render();
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), nsh::error_code::invalid_style);
        EXPECT_NE(step.error().detail().find("no-such-range"), std::string::npos) << step.error();
    }

    TEST(nsh_controls, a_scroll_follows_its_growing_content_and_an_image_reports_its_failure) {
        auto baseline = counted::alive.load();
        auto offsets = std::vector<nsh::scroll_event>{};
        auto sideways = std::vector<nsh::scroll_event>{};
        auto viewport = std::optional<nsh::bounds>{};
        auto pictured = std::optional<nsh::bounds>{};
        auto errors = std::vector<std::string>{};
        auto refusals = std::vector<std::expected<void, rei::error>>{};
        auto kept_end = std::optional<nsh::element_ref>{};

        auto app = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start([&] -> nsh::view {
            auto rows = nsh::signal{2};
            auto shown = nsh::signal{true};
            auto source = nsh::signal<std::string>{"https://example.com/b.png"};
            auto end = nsh::element_ref{};
            auto plain = nsh::element_ref{};
            auto unused = nsh::element_ref{};
            auto dropped = nsh::element_ref{};
            auto inner = std::make_shared<std::optional<nsh::element_ref>>();
            kept_end = end;

            return nsh::view()
                .child(nsh::scroll()
                           .element_ref(end)
                           .style("height", 100)
                           .on_layout([&viewport](const nsh::bounds& placed) -> void { viewport = placed; })
                           .on_scroll([&offsets, kept = counted{}](const nsh::scroll_event& moved) -> void {
                               offsets.push_back(moved);
                           })
                           .child(nsh::each(
                               [=] -> std::expected<std::vector<std::int32_t>, rei::error> {
                                   return rows.get().transform(
                                       [](std::int32_t count) -> std::vector<std::int32_t> {
                                           auto listed = std::vector<std::int32_t>{};
                                           for (auto i = 0; i < count; i++) {
                                               listed.push_back(i);
                                           }

                                           return listed;
                                       });
                               },
                               [](std::int32_t row) -> std::int32_t { return row; },
                               [](nsh::read_signal<std::int32_t> row,
                                  nsh::read_signal<std::size_t>) -> nsh::text {
                                   return nsh::text([row] -> std::expected<std::string, rei::error> {
                                              return row.with([](std::int32_t place) -> std::string {
                                                  return std::format("row {}", place);
                                              });
                                          })
                                       .style("height", 40);
                               })))
                .child(nsh::view().element_ref(plain).child(nsh::text("plain")))
                .child(nsh::when(shown,
                                 [=] -> nsh::scroll {
                                     auto made = nsh::element_ref{};
                                     *inner = made;
                                     return nsh::scroll()
                                         .element_ref(made)
                                         .element_ref(dropped)
                                         .style("height", 10)
                                         .child(nsh::text("temporary"));
                                 }))
                .child(nsh::scroll()
                           .horizontal()
                           .style("width", 100)
                           .on_scroll([&sideways](const nsh::scroll_event& moved) -> void {
                               sideways.push_back(moved);
                           })
                           .child(nsh::view().tw("flex-row").child(nsh::text("wide").style("width", 400))))
                .child(nsh::image("https://example.com/a.png")
                           .style("width", 20)
                           .style("height", 24)
                           .on_layout([&pictured](const nsh::bounds& placed) -> void { pictured = placed; })
                           .on_error(
                               [&errors](std::string_view message) -> void { errors.emplace_back(message); }))
                .child(nsh::image([source, kept = counted{}] -> std::expected<std::string, rei::error> {
                           return source.get();
                       }).on_error([&errors](std::string_view message) -> void {
                    errors.emplace_back(message);
                }))
                .child(pressable("grow", [=] -> std::expected<void, rei::error> { return rows.set(10); }))
                .child(pressable("follow",
                                 [=] -> std::expected<void, rei::error> { return end.scroll_to_end(false); }))
                .child(pressable("hide", [=] -> std::expected<void, rei::error> { return shown.set(false); }))
                .child(pressable("swap",
                                 [=] -> std::expected<void, rei::error> {
                                     return source.set("https://example.com/c.png");
                                 }))
                .child(pressable("misuse", [=, &refusals] -> void {
                    refusals.push_back(plain.scroll_to_end(false));
                    refusals.push_back(unused.scroll_to_end(false));
                    refusals.push_back(dropped.scroll_to_end(false));
                    refusals.push_back(inner->value().scroll_to_end(false));
                }));
        });
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(counted::alive, baseline + 2);
        ASSERT_TRUE(viewport);
        EXPECT_EQ(viewport->height, 100.0F);
        ASSERT_TRUE(pictured);
        EXPECT_EQ(pictured->width, 20.0F);
        EXPECT_EQ(pictured->height, 24.0F);

        step = app->press("grow");
        ASSERT_TRUE(step) << step.error();
        auto last = app->layout("row 9");
        ASSERT_TRUE(last) << last.error();
        EXPECT_GT(last->y, viewport->y + viewport->height);

        step = app->scroll("row 0", 60.0F);
        ASSERT_TRUE(step) << step.error();
        ASSERT_FALSE(offsets.empty());
        EXPECT_EQ(offsets.back().offset.x, 0.0F);
        EXPECT_EQ(offsets.back().offset.y, 60.0F);
        EXPECT_EQ(offsets.back().content_size.height, 400.0F);
        EXPECT_EQ(offsets.back().size.height, 100.0F);
        EXPECT_EQ(offsets.back().size.width, viewport->width);

        step = app->press("follow");
        ASSERT_TRUE(step) << step.error();
        last = app->layout("row 9");
        ASSERT_TRUE(last) << last.error();
        EXPECT_EQ(last->y + last->height, viewport->y + viewport->height);

        auto outside = kept_end->scroll_to_end(false);
        ASSERT_FALSE(outside);
        EXPECT_EQ(outside.error().code(), nsh::error_code::off_engine_thread);
        auto unmade = nsh::element_ref{}.scroll_to_end(false);
        ASSERT_FALSE(unmade);
        EXPECT_EQ(unmade.error().code(), nsh::error_code::off_engine_thread);
        auto carried = nsh::view().element_ref(nsh::element_ref{});
        ASSERT_TRUE(carried.error());
        EXPECT_EQ(carried.error()->code(), nsh::error_code::off_engine_thread);

        step = app->press("hide");
        ASSERT_TRUE(step) << step.error();
        step = app->press("misuse");
        ASSERT_TRUE(step) << step.error();
        ASSERT_EQ(refusals.size(), 4U);
        ASSERT_FALSE(refusals[0]);
        EXPECT_EQ(refusals[0].error().code(), nsh::error_code::failed);
        EXPECT_NE(refusals[0].error().detail().find("takes no `scroll_to_end`"), std::string::npos)
            << refusals[0].error();
        ASSERT_FALSE(refusals[1]);
        EXPECT_EQ(refusals[1].error().code(), nsh::error_code::disposed);
        EXPECT_NE(refusals[1].error().detail().find("no element"), std::string::npos) << refusals[1].error();
        ASSERT_FALSE(refusals[2]);
        EXPECT_EQ(refusals[2].error().code(), nsh::error_code::disposed);
        EXPECT_NE(refusals[2].error().detail().find("no element"), std::string::npos) << refusals[2].error();
        ASSERT_FALSE(refusals[3]);
        EXPECT_EQ(refusals[3].error().code(), nsh::error_code::disposed);
        EXPECT_EQ(refusals[3].error().detail(), "");

        step = app->scroll("wide", 50.0F);
        ASSERT_TRUE(step) << step.error();
        ASSERT_FALSE(sideways.empty());
        EXPECT_EQ(sideways.back().offset.x, 50.0F);
        EXPECT_EQ(sideways.back().offset.y, 0.0F);
        EXPECT_EQ(sideways.back().content_size.width, 400.0F);

        step = app->fail_images("https://example.com/a.png");
        ASSERT_TRUE(step) << step.error();
        step = app->press("swap");
        ASSERT_TRUE(step) << step.error();
        step = app->fail_images("https://example.com/c.png");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(errors, (std::vector<std::string>{"failed to load https://example.com/a.png",
                                                    "failed to load https://example.com/c.png"}));

        app.reset();
        EXPECT_EQ(counted::alive, baseline);

        nsh::element picture = nsh::image("https://example.com/d.png");
        picture.child(nsh::text("inside"));
        ASSERT_TRUE(picture.error());
        EXPECT_EQ(picture.error()->code(), nsh::error_code::failed);
        EXPECT_NE(picture.error()->detail().find("child"), std::string::npos) << *picture.error();
    }
} // namespace rei::nsh::tests
