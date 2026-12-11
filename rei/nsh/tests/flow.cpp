#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <initializer_list>
#include <map>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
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
            std::int32_t m_value;

          public:
            static inline auto alive = std::atomic<std::int32_t>{0};

            explicit counted(std::int32_t value) : m_value(value) { alive++; }
            counted(const counted& other) : m_value(other.m_value) { alive++; }
            counted(counted&& other) noexcept : m_value(other.m_value) { alive++; }
            ~counted() { alive--; }

            auto operator=(const counted&) -> counted& = default;
            auto operator=(counted&&) noexcept -> counted& = default;

            auto operator==(const counted& other) const -> bool { return m_value == other.m_value; }

            [[nodiscard]] auto value() const -> std::int32_t { return m_value; }
        };

        struct theme {
            std::string name;
        };

        struct entry {
            std::int32_t id;
            std::string label;
            counted tally{0};

            auto operator==(const entry& other) const -> bool {
                if (label == "boom" || other.label == "boom") {
                    throw std::runtime_error("boom");
                }

                return id == other.id && label == other.label;
            }
        };

        struct listing {
            std::vector<entry> entries;
        };

        auto refused(std::string_view detail) -> std::expected<void, rei::error> {
            return std::unexpected(
                rei::error{std::make_error_code(std::errc::invalid_argument), std::string{detail}});
        }
    } // namespace

    TEST(nsh_flow, a_failure_reaches_the_nearest_boundary_as_its_original_error) {
        auto caught = std::map<std::string, rei::error, std::less<>>{};

        auto app = nsh::testing::headless::start([&caught] -> nsh::view {
            auto broken = nsh::signal{false};
            auto failing = nsh::computed{[=] -> std::expected<std::int32_t, rei::error> {
                return broken.get().and_then([](bool now) -> std::expected<std::int32_t, rei::error> {
                    if (now) {
                        return std::unexpected(rei::error{std::make_error_code(std::errc::io_error), "memo"});
                    }

                    return 1;
                });
            }};

            auto boundary = [&caught]<typename View>(std::string_view name, View view) -> nsh::region {
                return nsh::catch_error(
                    std::move(view),
                    [&caught, name = std::string{name}](const rei::error& error) -> nsh::text {
                        caught.insert_or_assign(name, error);
                        return nsh::text(name + " caught");
                    });
            };

            return nsh::view()
                .child(boundary("listener",
                                [] -> nsh::view {
                                    return pressable("refuse", [] -> std::expected<void, rei::error> {
                                        return refused("refused");
                                    });
                                }))
                .child(boundary("binding",
                                [=] -> nsh::text {
                                    return nsh::text([=] -> std::expected<std::string, rei::error> {
                                        return failing.with([](std::int32_t value) -> std::string {
                                            return std::format("bound {}", value);
                                        });
                                    });
                                }))
                .child(boundary("effect",
                                [=] -> std::expected<nsh::text, rei::error> {
                                    return nsh::effect([=] -> std::expected<void, rei::error> {
                                               return broken.get().transform([](bool now) -> void {
                                                   if (now) {
                                                       throw std::system_error(
                                                           std::make_error_code(std::errc::timed_out),
                                                           "late");
                                                   }
                                               });
                                           })
                                        .transform([] -> nsh::text { return nsh::text("watching"); });
                                }))
                .child(boundary("thrown",
                                [] -> nsh::view {
                                    return pressable("throw",
                                                     [] -> void { throw std::runtime_error("thrown"); });
                                }))
                .child(boundary(
                    "anything",
                    [] -> nsh::view { return pressable("throw anything", [] -> void { throw 7; }); }))
                .child(boundary("outer",
                                [=] -> nsh::view {
                                    return nsh::view()
                                        .child(boundary("inner",
                                                        [] -> nsh::view {
                                                            return pressable(
                                                                "inner",
                                                                [] -> std::expected<void, rei::error> {
                                                                    return refused("inner");
                                                                });
                                                        }))
                                        .child(pressable("outer", [] -> std::expected<void, rei::error> {
                                            return refused("outer");
                                        }));
                                }))
                .child(boundary("row",
                                [] -> nsh::region {
                                    return nsh::each([] -> std::vector<std::int32_t> { return {1}; },
                                                     [](std::int32_t value) -> std::int32_t { return value; },
                                                     [](nsh::read_signal<std::int32_t>,
                                                        nsh::read_signal<std::size_t>) -> nsh::view {
                                                         return pressable(
                                                             "row", [] -> std::expected<void, rei::error> {
                                                                 return refused("row");
                                                             });
                                                     });
                                }))
                .child(boundary(
                    "row builder",
                    [] -> nsh::region {
                        return nsh::each(
                            [] -> std::vector<std::int32_t> { return {1, 2}; },
                            [](std::int32_t value) -> std::int32_t { return value; },
                            [](nsh::read_signal<std::int32_t> item,
                               nsh::read_signal<std::size_t>) -> std::expected<nsh::text, rei::error> {
                                return item.get_untracked().and_then(
                                    [](std::int32_t value) -> std::expected<nsh::text, rei::error> {
                                        if (value == 2) {
                                            return std::unexpected(rei::error{
                                                std::make_error_code(std::errc::bad_message), "second row"});
                                        }

                                        return nsh::text("first row");
                                    });
                            });
                    }))
                .child(boundary(
                    "condition",
                    [=] -> nsh::region {
                        return nsh::when(
                            [=] -> std::expected<bool, rei::error> {
                                return broken.get().and_then([](bool now) -> std::expected<bool, rei::error> {
                                    if (now) {
                                        return std::unexpected(rei::error{
                                            std::make_error_code(std::errc::bad_message), "condition"});
                                    }

                                    return true;
                                });
                            },
                            [] -> nsh::text { return nsh::text("guarded"); });
                    }))
                .child(boundary("builder",
                                [] -> std::expected<nsh::text, rei::error> {
                                    return std::unexpected(
                                        rei::error{std::make_error_code(std::errc::bad_message), "builder"});
                                }))
                .child(boundary("branch",
                                [] -> nsh::region {
                                    return nsh::when(true, [] -> nsh::view {
                                        return pressable("branch", [] -> std::expected<void, rei::error> {
                                            return refused("branch");
                                        });
                                    });
                                }))
                .child(nsh::view()
                           .style("width", 200)
                           .tw("flex-row")
                           .child(nsh::text("quarter").style("width", "25%").style("height", 10))
                           .child(boundary(
                               "sized",
                               [] -> nsh::text {
                                   return nsh::text("half").style("width", "50%").style("height", 10);
                               })))
                .child(pressable("unguarded",
                                 [] -> std::expected<void, rei::error> {
                                     return std::unexpected(
                                         rei::error{std::make_error_code(std::errc::io_error), "unguarded"});
                                 }))
                .child(
                    pressable("break", [=] -> std::expected<void, rei::error> { return broken.set(true); }));
        });
        ASSERT_TRUE(app) << app.error();

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        step = app->shows("bound 1");
        EXPECT_TRUE(step) << step.error();
        step = app->shows("guarded");
        EXPECT_TRUE(step) << step.error();
        step = app->shows("row builder caught");
        EXPECT_TRUE(step) << step.error();
        ASSERT_TRUE(caught.contains("row builder"));
        EXPECT_EQ(caught.at("row builder").code(), std::make_error_code(std::errc::bad_message));
        EXPECT_EQ(caught.at("row builder").detail(), "second row");
        step = app->shows("builder caught");
        EXPECT_TRUE(step) << step.error();
        ASSERT_TRUE(caught.contains("builder"));
        EXPECT_EQ(caught.at("builder").code(), std::make_error_code(std::errc::bad_message));
        EXPECT_EQ(caught.at("builder").detail(), "builder");

        auto quarter = app->layout("quarter");
        auto half = app->layout("half");
        ASSERT_TRUE(quarter && half);
        EXPECT_EQ(quarter->width, 50.0F);
        EXPECT_EQ(half->width, 100.0F);
        EXPECT_EQ(half->x, quarter->x + 50.0F);
        EXPECT_EQ(half->y, quarter->y);

        step = app->press("refuse");
        ASSERT_TRUE(step) << step.error();
        step = app->shows("listener caught");
        EXPECT_TRUE(step) << step.error();
        ASSERT_TRUE(caught.contains("listener"));
        EXPECT_EQ(caught.at("listener").code(), std::make_error_code(std::errc::invalid_argument));
        EXPECT_EQ(caught.at("listener").detail(), "refused");

        step = app->press("throw");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(caught.contains("thrown"));
        EXPECT_EQ(caught.at("thrown").code(), nsh::error_code::exception);
        EXPECT_EQ(caught.at("thrown").detail(), "thrown");

        step = app->press("throw anything");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(caught.contains("anything"));
        EXPECT_EQ(caught.at("anything").code(), nsh::error_code::exception);
        EXPECT_EQ(caught.at("anything").detail(), "");

        step = app->press("inner");
        ASSERT_TRUE(step) << step.error();
        step = app->shows("inner caught");
        EXPECT_TRUE(step) << step.error();
        EXPECT_FALSE(caught.contains("outer"));
        step = app->press("outer");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(caught.contains("outer"));
        EXPECT_EQ(caught.at("outer").detail(), "outer");

        step = app->press("row");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(caught.contains("row"));
        EXPECT_EQ(caught.at("row").detail(), "row");
        step = app->press("branch");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(caught.contains("branch"));
        EXPECT_EQ(caught.at("branch").detail(), "branch");

        step = app->press("break");
        ASSERT_TRUE(step) << step.error();
        step = app->shows("binding caught");
        EXPECT_TRUE(step) << step.error();
        ASSERT_TRUE(caught.contains("binding") && caught.contains("effect"));
        EXPECT_EQ(caught.at("binding").code(), std::make_error_code(std::errc::io_error));
        EXPECT_EQ(caught.at("binding").detail(), "memo");
        EXPECT_EQ(caught.at("effect").code(), std::make_error_code(std::errc::timed_out));
        EXPECT_NE(caught.at("effect").detail().find("late"), std::string::npos) << caught.at("effect");
        step = app->shows("condition caught");
        EXPECT_TRUE(step) << step.error();
        ASSERT_TRUE(caught.contains("condition"));
        EXPECT_EQ(caught.at("condition").code(), std::make_error_code(std::errc::bad_message));
        EXPECT_EQ(caught.at("condition").detail(), "condition");

        ::testing::internal::CaptureStderr();
        step = app->press("unguarded");
        auto printed = ::testing::internal::GetCapturedStderr();
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), std::make_error_code(std::errc::io_error));
        EXPECT_EQ(step.error().detail(), "unguarded");
        EXPECT_EQ(printed.find("panicked"), std::string::npos) << printed;

        step = app->press("unguarded");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().detail(), "unguarded");
        step = app->shows("sized caught");
        EXPECT_FALSE(step);
    }

    TEST(nsh_flow, a_region_disposes_what_its_dropped_run_made_and_sees_the_context_above_it) {
        auto baseline = counted::alive.load();
        auto then_runs = std::atomic<std::int32_t>{0};
        auto seen = std::map<std::string, std::optional<std::string>, std::less<>>{};
        auto foreign = std::optional<std::expected<std::optional<std::int32_t>, rei::error>>{};
        auto provided = std::optional<std::expected<std::optional<std::int32_t>, rei::error>>{};
        auto named_rows = std::atomic<std::int32_t>{0};
        auto labels = std::vector<std::string>{"alpha", "beta"};

        auto app = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start([&] -> std::expected<nsh::view, rei::error> {
            auto shown = nsh::signal{true};
            auto round = nsh::signal{0};
            auto misbuilt = nsh::signal{false};
            auto names = nsh::signal<std::vector<std::string>>{{"x", "y"}};
            auto note = [&seen](std::string_view where) -> std::expected<void, rei::error> {
                return nsh::use_context<theme>().transform(
                    [&seen, where](const std::optional<theme>& found) -> void {
                        seen.insert_or_assign(
                            std::string{where},
                            found.transform([](const theme& held) -> std::string { return held.name; }));
                    });
            };

            return nsh::provide_context(theme{"dark"}).transform([&] -> nsh::view {
                return nsh::view()
                    .child(nsh::when(
                        shown,
                        [&then_runs, note] -> std::expected<nsh::text, rei::error> {
                            then_runs++;
                            auto kept = nsh::signal{counted{1}};
                            return note("then").transform([kept] -> nsh::text {
                                return nsh::text([kept] -> std::expected<std::string, rei::error> {
                                    return kept.with([](const counted& held) -> std::string {
                                        return std::format("then {}", held.value());
                                    });
                                });
                            });
                        },
                        [] -> nsh::text { return nsh::text("otherwise"); }))
                    .child(nsh::dynamic([=, &foreign, &provided] -> std::expected<nsh::view, rei::error> {
                        return round.get().and_then([&](std::int32_t now)
                                                        -> std::expected<nsh::view, rei::error> {
                            auto kept = nsh::signal{counted{now}};
                            foreign = nsh::use_context<std::int32_t>();
                            return nsh::provide_context(theme{"light"})
                                .and_then([now] -> std::expected<void, rei::error> {
                                    return nsh::provide_context(counted{10 + now});
                                })
                                .transform([&] -> nsh::view {
                                    return nsh::view()
                                        .child(nsh::text([kept] -> std::expected<std::string, rei::error> {
                                            return kept.with([](const counted& held) -> std::string {
                                                return std::format("round {}", held.value());
                                            });
                                        }))
                                        .child(nsh::when(
                                            true, [note, &provided] -> std::expected<nsh::text, rei::error> {
                                                provided = nsh::use_context<counted>().transform(
                                                    [](const std::optional<counted>& found)
                                                        -> std::optional<std::int32_t> {
                                                        return found.transform(
                                                            [](const counted& held) -> std::int32_t {
                                                                return held.value();
                                                            });
                                                    });
                                                return note("inside").transform(
                                                    [] -> nsh::text { return nsh::text("inside"); });
                                            }));
                                });
                        });
                    }))
                    .child(nsh::catch_error(
                        [note] -> std::expected<nsh::text, rei::error> {
                            return note("bounded").transform(
                                [] -> nsh::text { return nsh::text("bounded"); });
                        },
                        [](const rei::error&) -> nsh::text { return nsh::text("failed"); }))
                    .child(nsh::when([] -> bool { return false; },
                                     [] -> nsh::text { return nsh::text("never"); },
                                     [] -> nsh::text { return nsh::text("captureless"); }))
                    .child(nsh::dynamic([=] -> std::expected<nsh::view, rei::error> {
                        return misbuilt.get().transform([](bool wrong) -> nsh::view {
                            auto label = nsh::text("given");
                            auto first = nsh::view().child(std::move(label));
                            return wrong ? nsh::view().child(std::move(label)) : std::move(first);
                        });
                    }))
                    .child(nsh::each(
                        [=] -> std::expected<std::vector<std::string>, rei::error> { return names.get(); },
                        [](const std::string& name) -> std::string { return name; },
                        [&named_rows](nsh::read_signal<std::string> name,
                                      nsh::read_signal<std::size_t> index) -> nsh::text {
                            named_rows++;
                            return nsh::text([=] -> std::expected<std::string, rei::error> {
                                return name.get().and_then(
                                    [=](const std::string& now) -> std::expected<std::string, rei::error> {
                                        return index().transform([&now](std::size_t place) -> std::string {
                                            return std::format("{} at {}", now, place);
                                        });
                                    });
                            });
                        }))
                    .child(nsh::each(
                        [round, &labels] -> std::expected<std::span<std::string>, rei::error> {
                            return round.get().transform(
                                [&labels](std::int32_t) -> std::span<std::string> { return labels; });
                        },
                        [](const std::string& label) -> std::string { return label; },
                        [](nsh::read_signal<std::string> label, nsh::read_signal<std::size_t>) -> nsh::text {
                            return nsh::text(label);
                        }))
                    .child(pressable("swap",
                                     [=] -> std::expected<void, rei::error> {
                                         return names.update([](std::vector<std::string>& now) -> void {
                                             std::ranges::reverse(now);
                                         });
                                     }))
                    .child(pressable("flip",
                                     [=] -> std::expected<void, rei::error> {
                                         return shown.update([](bool& now) -> void { now = !now; });
                                     }))
                    .child(pressable("next",
                                     [=] -> std::expected<void, rei::error> {
                                         return round.update([](std::int32_t& now) -> void { now++; });
                                     }))
                    .child(pressable("misbuild",
                                     [=] -> std::expected<void, rei::error> { return misbuilt.set(true); }));
            });
        });
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));

        auto outside = nsh::use_context<theme>();
        ASSERT_FALSE(outside);
        EXPECT_EQ(outside.error().code(), nsh::error_code::off_engine_thread);
        auto unprovided = nsh::provide_context(counted{3});
        ASSERT_FALSE(unprovided);
        EXPECT_EQ(unprovided.error().code(), nsh::error_code::off_engine_thread);
        EXPECT_EQ(counted::alive, baseline);

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        for (const auto* shown : {"then 1", "round 0", "inside", "bounded", "captureless", "given"}) {
            step = app->shows(shown);
            EXPECT_TRUE(step) << step.error();
        }
        EXPECT_EQ(then_runs, 1);
        EXPECT_EQ(counted::alive, baseline + 3);
        EXPECT_EQ(seen["then"], "dark");
        EXPECT_EQ(seen["inside"], "light");
        EXPECT_EQ(seen["bounded"], "dark");
        ASSERT_TRUE(foreign && *foreign) << foreign->error();
        EXPECT_FALSE(**foreign);
        ASSERT_TRUE(provided && *provided && **provided) << provided->error();
        EXPECT_EQ(**provided, 10);
        EXPECT_EQ(named_rows, 2);
        EXPECT_EQ(labels, (std::vector<std::string>{"alpha", "beta"}));

        step = app->shows("x at 0");
        EXPECT_TRUE(step) << step.error();
        step = app->press("swap");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(named_rows, 2);
        step = app->shows("x at 1");
        EXPECT_TRUE(step) << step.error();

        step = app->press("flip");
        ASSERT_TRUE(step) << step.error();
        step = app->shows("otherwise");
        EXPECT_TRUE(step) << step.error();
        EXPECT_EQ(counted::alive, baseline + 2);

        step = app->press("next");
        ASSERT_TRUE(step) << step.error();
        step = app->shows("round 1");
        EXPECT_TRUE(step) << step.error();
        EXPECT_EQ(counted::alive, baseline + 2);
        EXPECT_EQ(**provided, 11);
        step = app->shows("alpha");
        EXPECT_TRUE(step) << step.error();
        EXPECT_EQ(labels, (std::vector<std::string>{"alpha", "beta"}));

        step = app->press("flip");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(then_runs, 2);
        EXPECT_EQ(counted::alive, baseline + 3);

        step = app->press("misbuild");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), nsh::error_code::empty_element);
        step = app->shows("round 1");
        EXPECT_TRUE(step) << step.error();

        app.reset();
        EXPECT_EQ(counted::alive, baseline);
    }

    TEST(nsh_flow, each_keeps_a_row_per_key_and_frees_every_item) {
        auto baseline = counted::alive.load();
        auto made_rows = std::atomic<std::int32_t>{0};

        auto app = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start([&made_rows] -> nsh::view {
            auto list = nsh::signal{listing{
                .entries =
                    {
                        entry{.id = 1, .label = "a"},
                        entry{.id = 2, .label = "b"},
                        entry{.id = 3, .label = "c"},
                    },
            }};
            auto change = [list](std::string_view label, auto edit) -> nsh::view {
                return pressable(label, [list, edit] -> std::expected<void, rei::error> {
                    return list.update([&edit](listing& now) -> void { edit(now.entries); });
                });
            };

            return nsh::view()
                .child(nsh::each(
                    [list] -> std::expected<std::vector<entry>, rei::error> {
                        return list.with(
                            [](const listing& now) -> std::vector<entry> { return now.entries; });
                    },
                    [](const entry& held) -> std::expected<std::int32_t, rei::error> {
                        if (held.id < 0) {
                            return std::unexpected(
                                rei::error{std::make_error_code(std::errc::bad_message), "key"});
                        }

                        return held.id;
                    },
                    [&made_rows](nsh::read_signal<entry> item, nsh::read_signal<std::size_t> index)
                        -> std::expected<nsh::view, rei::error> {
                        made_rows++;
                        return item.get_untracked().and_then(
                            [=](const entry& first) -> std::expected<nsh::view, rei::error> {
                                if (first.label == "fail") {
                                    return std::unexpected(
                                        rei::error{std::make_error_code(std::errc::bad_message), "row"});
                                }

                                return nsh::view()
                                    .child(nsh::text([=] -> std::expected<std::string, rei::error> {
                                        return nsh::with(
                                            [](const entry& held, std::size_t place) -> std::string {
                                                return std::format("{}: {}", place, held.label);
                                            },
                                            item, index);
                                    }))
                                    .child(nsh::text([=] -> std::expected<std::string, rei::error> {
                                        return item.get_untracked().transform(
                                            [](const entry& held) -> std::string {
                                                return std::format("was {}", held.label);
                                            });
                                    }));
                            });
                    }))
                .child(change("reorder",
                              [](std::vector<entry>& entries) -> void {
                                  std::ranges::rotate(entries, entries.end() - 1);
                              }))
                .child(change("rename", [](std::vector<entry>& entries) -> void { entries[1].label = "A"; }))
                .child(change("insert",
                              [](std::vector<entry>& entries) -> void {
                                  entries.insert(entries.begin() + 1, entry{.id = 4, .label = "d"});
                              }))
                .child(change("remove",
                              [](std::vector<entry>& entries) -> void { entries.erase(entries.begin()); }))
                .child(change("boom", [](std::vector<entry>& entries) -> void { entries[2].label = "boom"; }))
                .child(change("calm", [](std::vector<entry>& entries) -> void { entries[2].label = "B"; }))
                .child(change("bad key",
                              [](std::vector<entry>& entries) -> void {
                                  entries.push_back(entry{.id = -1, .label = "x"});
                              }))
                .child(change("bad row",
                              [](std::vector<entry>& entries) -> void {
                                  entries.back() = entry{.id = 9, .label = "fail"};
                              }))
                .child(change("good row", [](std::vector<entry>& entries) -> void { entries.pop_back(); }));
        });
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));

        auto shows_all = [&app](std::initializer_list<std::string_view> rows) -> void {
            for (auto row : rows) {
                auto step = app->shows(row);
                EXPECT_TRUE(step) << step.error();
            }
        };

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        shows_all({"0: a", "1: b", "2: c"});
        EXPECT_EQ(made_rows, 3);
        EXPECT_EQ(counted::alive, baseline + 6);

        step = app->press("reorder");
        ASSERT_TRUE(step) << step.error();
        shows_all({"0: c", "1: a", "2: b"});
        EXPECT_EQ(made_rows, 3);

        step = app->press("rename");
        ASSERT_TRUE(step) << step.error();
        shows_all({"0: c", "1: A", "2: b", "was a"});
        EXPECT_FALSE(app->shows("was A"));
        EXPECT_EQ(made_rows, 3);

        step = app->press("insert");
        ASSERT_TRUE(step) << step.error();
        shows_all({"0: c", "1: d", "2: A", "3: b"});
        EXPECT_EQ(made_rows, 4);
        EXPECT_EQ(counted::alive, baseline + 8);

        step = app->press("remove");
        ASSERT_TRUE(step) << step.error();
        shows_all({"0: d", "1: A", "2: b"});
        EXPECT_FALSE(app->shows("0: c"));
        EXPECT_EQ(made_rows, 4);
        EXPECT_EQ(counted::alive, baseline + 6);

        step = app->press("boom");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), nsh::error_code::exception);
        EXPECT_EQ(step.error().detail(), "boom");
        shows_all({"0: d", "1: A", "2: boom"});
        step = app->press("calm");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().detail(), "boom");
        shows_all({"0: d", "1: A", "2: B"});
        EXPECT_EQ(made_rows, 4);
        EXPECT_EQ(counted::alive, baseline + 6);

        step = app->press("bad key");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), std::make_error_code(std::errc::bad_message));
        EXPECT_EQ(step.error().detail(), "key");
        EXPECT_EQ(counted::alive, baseline + 7);

        step = app->press("bad row");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().detail(), "row");
        shows_all({"0: d", "1: A", "2: B"});
        EXPECT_EQ(made_rows, 5);
        EXPECT_EQ(counted::alive, baseline + 8);

        step = app->press("good row");
        ASSERT_TRUE(step) << step.error();
        shows_all({"0: d", "1: A", "2: B"});
        EXPECT_EQ(made_rows, 5);
        EXPECT_EQ(counted::alive, baseline + 6);

        app.reset();
        EXPECT_EQ(counted::alive, baseline);
    }
} // namespace rei::nsh::tests
