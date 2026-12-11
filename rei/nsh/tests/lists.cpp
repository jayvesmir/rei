#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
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

        auto numbered(std::string_view prefix, std::size_t count) -> std::vector<std::string> {
            auto made = std::vector<std::string>{};
            for (auto i = 0uz; i < count; i++) {
                made.push_back(std::format("{}{}", prefix, i));
            }

            return made;
        }

        auto labelled(std::string_view prefix, nsh::position place) -> nsh::text {
            return nsh::text([prefix, place] -> std::expected<std::string, rei::error> {
                       return place.index().transform([prefix](std::size_t index) -> std::string {
                           return std::format("{} {}", prefix, index);
                       });
                   })
                .style("height", 20);
        }

        auto failure(std::errc code, std::string_view detail) -> rei::error {
            return rei::error{std::make_error_code(code), std::string{detail}};
        }
    } // namespace

    TEST(nsh_lists, a_virtual_list_recycles_rows_that_follow_their_positions) {
        auto baseline = counted::alive.load();
        auto made_rows = std::atomic<std::int32_t>{0};
        auto loads = std::atomic<std::int32_t>{0};
        auto reports = std::vector<nsh::viewable_items>{};
        auto scrolled = std::vector<nsh::scroll_event>{};
        auto chat_box = std::optional<nsh::bounds>{};
        auto chat_presses = std::atomic<std::int32_t>{0};
        auto follow_box = std::optional<nsh::bounds>{};
        auto feed_box = std::optional<nsh::bounds>{};

        auto app = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start([&] -> nsh::view {
            auto names = nsh::signal{numbered("n", 30)};
            auto messages = nsh::signal<std::size_t>{3};
            auto lines = nsh::signal<std::size_t>{10};

            return nsh::view()
                .child(nsh::virtual_list(
                           [names, kept = counted{}] -> std::expected<std::size_t, rei::error> {
                               return names.with([](const std::vector<std::string>& now) -> std::size_t {
                                   return now.size();
                               });
                           },
                           [names, &made_rows,
                            kept = counted{}](nsh::position place) -> std::expected<nsh::view, rei::error> {
                               made_rows++;
                               auto built = place.index().and_then(
                                   [names](std::size_t index) -> std::expected<std::string, rei::error> {
                                       return names.get_untracked().transform(
                                           [index](const std::vector<std::string>& now) -> std::string {
                                               return now.at(index);
                                           });
                                   });
                               return built.transform([names, place](const std::string& first) -> nsh::view {
                                   auto shown =
                                       nsh::text([names, place] -> std::expected<std::string, rei::error> {
                                           return nsh::with(
                                               [place](const std::vector<std::string>& now)
                                                   -> std::expected<std::string, rei::error> {
                                                   return place.index().and_then(
                                                       [&](std::size_t index)
                                                           -> std::expected<std::string, rei::error> {
                                                           return place.count().transform(
                                                               [&](std::size_t all) -> std::string {
                                                                   auto name = index < now.size()
                                                                                   ? now[index]
                                                                                   : std::string{"?"};
                                                                   return std::format("{}/{} {}", index, all,
                                                                                      name);
                                                               });
                                                       });
                                               },
                                               names);
                                       });
                                   return nsh::view()
                                       .tw("flex-row")
                                       .style("height", 20)
                                       .child(std::move(shown))
                                       .child(nsh::text(std::format("built {}", first)));
                               });
                           })
                           .keys([names,
                                  kept = counted{}] -> std::expected<std::vector<std::string>, rei::error> {
                               return names.get();
                           })
                           .estimated_item_size(20)
                           .style("height", 100)
                           .header(nsh::text("top").style("height", 10))
                           .footer(nsh::text("bottom").style("height", 10))
                           .empty(nsh::text("none"))
                           .on_load_more([&loads] -> void { loads++; })
                           .on_viewable_items_change([&reports](const nsh::viewable_items& items) -> void {
                               reports.push_back(items);
                           })
                           .on_scroll([&scrolled](const nsh::scroll_event& moved) -> void {
                               scrolled.push_back(moved);
                           })
                           .on_layout([&feed_box](const nsh::bounds& placed) -> void { feed_box = placed; }))
                .child(nsh::virtual_list(3,
                                         [](nsh::position place) -> nsh::text {
                                             return tests::labelled("side", place).style("width", 50);
                                         })
                           .horizontal()
                           .style("height", 20))
                .child(nsh::virtual_list(
                           messages,
                           [](nsh::position place) -> nsh::text { return tests::labelled("message", place); })
                           .alignment(nsh::list_alignment::bottom)
                           .style("height", 100)
                           .on_press([&chat_presses] -> void { chat_presses++; })
                           .on_layout([&chat_box](const nsh::bounds& placed) -> void { chat_box = placed; }))
                .child(
                    nsh::virtual_list(
                        lines,
                        [](nsh::position place) -> nsh::text { return tests::labelled("line", place); })
                        .follow_end(30)
                        .estimated_item_size(20)
                        .style("height", 100)
                        .on_layout([&follow_box](const nsh::bounds& placed) -> void { follow_box = placed; }))
                .child(pressable("prepend",
                                 [names] -> std::expected<void, rei::error> {
                                     return names.update([](std::vector<std::string>& now) -> void {
                                         now.insert(now.begin(), "new");
                                     });
                                 }))
                .child(pressable("clear",
                                 [names] -> std::expected<void, rei::error> {
                                     return names.set(std::vector<std::string>{});
                                 }))
                .child(pressable("say",
                                 [messages] -> std::expected<void, rei::error> {
                                     return messages.update([](std::size_t& now) -> void { now++; });
                                 }))
                .child(pressable("add line", [lines] -> std::expected<void, rei::error> {
                    return lines.update([](std::size_t& now) -> void { now++; });
                }));
        });
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(counted::alive, baseline + 3);
        for (const auto* shown : {"top", "0/30 n0", "4/30 n4", "built n4", "message 2", "line 0"}) {
            step = app->shows(shown);
            EXPECT_TRUE(step) << step.error();
        }
        EXPECT_FALSE(app->shows("29/30 n29"));
        auto first_made = made_rows.load();
        EXPECT_LT(first_made, 30);
        ASSERT_FALSE(reports.empty());
        EXPECT_EQ(reports.back().viewable, (nsh::row_range{.first = 0, .last = 4}));
        EXPECT_FALSE(reports.back().previous);

        ASSERT_TRUE(feed_box);
        auto header = app->layout("top");
        auto head_row = app->layout("0/30 n0");
        ASSERT_TRUE(header && head_row);
        EXPECT_EQ(header->y, feed_box->y);
        EXPECT_EQ(head_row->y, feed_box->y + 10.0F);
        auto left = app->layout("side 0");
        auto right = app->layout("side 1");
        ASSERT_TRUE(left && right);
        EXPECT_EQ(right->x, left->x + 50.0F);
        EXPECT_EQ(right->y, left->y);

        ASSERT_TRUE(chat_box);
        auto newest = app->layout("message 2");
        auto oldest = app->layout("message 0");
        ASSERT_TRUE(newest && oldest);
        EXPECT_EQ(newest->y + newest->height, chat_box->y + chat_box->height);
        EXPECT_EQ(oldest->y, chat_box->y + 40.0F);
        step = app->press("message 1");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(chat_presses, 1);
        step = app->press("say");
        ASSERT_TRUE(step) << step.error();
        oldest = app->layout("message 0");
        ASSERT_TRUE(oldest) << oldest.error();
        EXPECT_EQ(oldest->y, chat_box->y + 20.0F);

        step = app->press("prepend");
        ASSERT_TRUE(step) << step.error();
        step = app->shows("0/31 new");
        EXPECT_TRUE(step) << step.error();
        EXPECT_EQ(made_rows, first_made);
        for (auto [name, built] : {std::pair{"1/31 n0", "built n0"}, std::pair{"2/31 n1", "built n1"}}) {
            auto row = app->layout(name);
            auto cell = app->layout(built);
            ASSERT_TRUE(row && cell);
            EXPECT_EQ(row->y, cell->y) << name;
        }

        step = app->scroll("top", 20.0F);
        ASSERT_TRUE(step) << step.error();
        ASSERT_FALSE(scrolled.empty());
        EXPECT_EQ(scrolled.back().offset.y, 20.0F);
        EXPECT_EQ(scrolled.back().content_size.height, 640.0F);
        EXPECT_EQ(scrolled.back().size.height, 100.0F);
        EXPECT_EQ(loads, 0);

        step = app->scroll("top", 600.0F);
        ASSERT_TRUE(step) << step.error();
        step = app->shows("30/31 n29");
        EXPECT_TRUE(step) << step.error();
        EXPECT_GE(loads, 1);
        EXPECT_EQ(made_rows, first_made);
        ASSERT_TRUE(reports.back().viewable && reports.back().previous);
        EXPECT_EQ(reports.back().viewable->last, 30U);
        EXPECT_LT(reports.back().previous->first, reports.back().viewable->first);

        step = app->press("clear");
        ASSERT_TRUE(step) << step.error();
        step = app->shows("none");
        EXPECT_TRUE(step) << step.error();
        EXPECT_FALSE(app->shows("30/31 n29"));

        ASSERT_TRUE(follow_box);
        step = app->scroll("line 0", 80.0F);
        ASSERT_TRUE(step) << step.error();
        step = app->press("add line");
        ASSERT_TRUE(step) << step.error();
        auto added = app->layout("line 10");
        ASSERT_TRUE(added) << added.error();
        EXPECT_EQ(added->y + added->height, follow_box->y + follow_box->height);

        app.reset();
        EXPECT_EQ(counted::alive, baseline);
    }

    TEST(nsh_lists, a_reference_focuses_scrolls_and_measures_its_element) {
        auto baseline = counted::alive.load();
        auto heard = std::vector<std::string>{};
        auto offsets = std::vector<nsh::point>{};
        auto sideways = std::vector<nsh::point>{};
        auto pane_box = std::optional<nsh::bounds>{};
        auto rows_box = std::optional<nsh::bounds>{};
        auto measured = std::vector<std::optional<nsh::measurement>>{};
        auto positions = std::vector<std::optional<nsh::list_scroll_position>>{};
        auto refusals = std::vector<std::expected<void, rei::error>>{};
        auto kept_field = std::optional<nsh::element_ref>{};
        auto answered_late = std::atomic<std::int32_t>{0};

        auto app = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start([&] -> nsh::view {
            auto open = nsh::signal{true};
            auto field = nsh::element_ref{};
            auto pane = nsh::element_ref{};
            auto deep = nsh::element_ref{};
            auto rows = nsh::element_ref{};
            auto unused = nsh::element_ref{};
            auto across = nsh::element_ref{};
            kept_field = field;

            auto column = nsh::view();
            for (auto i = 0; i < 10; i++) {
                auto label = nsh::text(std::format("p {}", i)).style("height", 40);
                if (i == 8) {
                    label.element_ref(deep);
                }
                column.child(std::move(label));
            }

            auto strip = nsh::view().tw("flex-row");
            for (auto i = 0; i < 10; i++) {
                auto label = nsh::text(std::format("h {}", i)).style("width", 40);
                if (i == 5) {
                    label.element_ref(across);
                }
                strip.child(std::move(label));
            }

            return nsh::view()
                .child(nsh::input()
                           .placeholder("field")
                           .element_ref(field)
                           .on_focus([&heard] -> void { heard.emplace_back("focus"); })
                           .on_blur([&heard] -> void { heard.emplace_back("blur"); })
                           .on_change([&heard](std::string_view now) -> void {
                               heard.push_back(std::format("change {}", now));
                           }))
                .child(nsh::scroll()
                           .horizontal()
                           .style("width", 100)
                           .on_scroll([&sideways](const nsh::scroll_event& moved) -> void {
                               sideways.push_back(moved.offset);
                           })
                           .child(std::move(strip)))
                .child(nsh::scroll()
                           .element_ref(pane)
                           .style("height", 100)
                           .on_layout([&pane_box](const nsh::bounds& placed) -> void { pane_box = placed; })
                           .on_scroll([&offsets](const nsh::scroll_event& moved) -> void {
                               offsets.push_back(moved.offset);
                           })
                           .child(std::move(column)))
                .child(nsh::virtual_list(
                           50, [](nsh::position place) -> nsh::text { return tests::labelled("r", place); })
                           .estimated_item_size(20)
                           .element_ref(rows)
                           .style("height", 100)
                           .on_layout([&rows_box](const nsh::bounds& placed) -> void { rows_box = placed; }))
                .child(
                    pressable("focus", [field] -> std::expected<void, rei::error> { return field.focus(); }))
                .child(pressable("blur", [field] -> std::expected<void, rei::error> { return field.blur(); }))
                .child(pressable("scroll",
                                 [pane] -> std::expected<void, rei::error> {
                                     return pane.scroll_to(nsh::point{.x = 0.0F, .y = 120.0F}, false);
                                 }))
                .child(pressable("reveal default",
                                 [deep, across] -> std::expected<void, rei::error> {
                                     return deep.reveal().and_then(
                                         [across] -> std::expected<void, rei::error> {
                                             return across.reveal();
                                         });
                                 }))
                .child(pressable("reveal",
                                 [deep] -> std::expected<void, rei::error> {
                                     return deep.reveal({
                                         .vertical = nsh::scroll_alignment::center,
                                         .horizontal = nsh::scroll_alignment::nearest,
                                         .animated = false,
                                     });
                                 }))
                .child(pressable("index",
                                 [rows] -> std::expected<void, rei::error> {
                                     return rows.scroll_to_index(20, 0.5F, 10.0F, false);
                                 }))
                .child(pressable("list to",
                                 [rows] -> std::expected<void, rei::error> {
                                     return rows.scroll_to(nsh::point{.x = 0.0F, .y = 200.0F}, false);
                                 }))
                .child(pressable(
                    "end", [rows] -> std::expected<void, rei::error> { return rows.scroll_to_end(false); }))
                .child(pressable("measure",
                                 [&, deep, rows] -> std::expected<void, rei::error> {
                                     return deep
                                         .measure([&measured, kept = counted{}](
                                                      const std::optional<nsh::measurement>& found) -> void {
                                             measured.push_back(found);
                                         })
                                         .and_then([&, rows] -> std::expected<void, rei::error> {
                                             return rows.measure_scroll_position(
                                                 [&positions](
                                                     const std::optional<nsh::list_scroll_position>& found)
                                                     -> void { positions.push_back(found); });
                                         });
                                 }))
                .child(nsh::when(open,
                                 [&answered_late, open, field] -> nsh::view {
                                     return pressable(
                                         "ask and close",
                                         [&answered_late, open, field] -> std::expected<void, rei::error> {
                                             return field
                                                 .measure(
                                                     [&answered_late, kept = counted{}](
                                                         const std::optional<nsh::measurement>&) -> void {
                                                         answered_late++;
                                                     })
                                                 .and_then([open] -> std::expected<void, rei::error> {
                                                     return open.set(false);
                                                 });
                                         });
                                 }))
                .child(pressable("misuse", [&, pane, field, rows, unused] -> void {
                    refusals.push_back(pane.scroll_to_index(1, 0.0F, 0.0F, false));
                    refusals.push_back(field.scroll_to(nsh::point{.x = 0.0F, .y = 1.0F}, false));
                    refusals.push_back(unused.focus());
                    refusals.push_back(rows.scroll_to_index(
                        std::size_t{std::numeric_limits<std::uint32_t>::max()} + 1, 0.0F, 0.0F, false));
                    refusals.push_back(unused.measure([kept = counted{}] -> void {}));
                    refusals.push_back(
                        rows.scroll_to_index(std::numeric_limits<std::uint32_t>::max(), 0.0F, 0.0F, false));
                    refusals.push_back(field.measure_scroll_position([kept = counted{}] -> void {}));
                }));
        });
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        step = app->press("focus");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(heard, (std::vector<std::string>{"focus"}));
        step = app->press_key("x");
        ASSERT_TRUE(step) << step.error();
        step = app->press("blur");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(heard, (std::vector<std::string>{"focus", "change x", "blur"}));

        ASSERT_TRUE(pane_box);
        step = app->press("scroll");
        ASSERT_TRUE(step) << step.error();
        ASSERT_FALSE(offsets.empty());
        EXPECT_EQ(offsets.back().y, 120.0F);
        auto third = app->layout("p 3");
        ASSERT_TRUE(third) << third.error();
        EXPECT_EQ(third->y, pane_box->y);

        step = app->press("reveal");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(offsets.back().y, 290.0F);

        step = app->press("reveal default");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(offsets.back().y, 300.0F);
        ASSERT_FALSE(sideways.empty());
        EXPECT_EQ(sideways.back().x, 140.0F);

        ASSERT_TRUE(rows_box);
        step = app->press("index");
        ASSERT_TRUE(step) << step.error();
        auto twentieth = app->layout("r 20");
        ASSERT_TRUE(twentieth) << twentieth.error();
        EXPECT_EQ(twentieth->y, rows_box->y + 50.0F);

        step = app->press("measure");
        ASSERT_TRUE(step) << step.error();
        auto eighth = app->layout("p 8");
        ASSERT_TRUE(eighth) << eighth.error();
        ASSERT_EQ(measured.size(), 1U);
        ASSERT_TRUE(measured.back());
        EXPECT_EQ(measured.back()->frame.x, 0.0F);
        EXPECT_EQ(measured.back()->frame.y, 320.0F);
        EXPECT_EQ(measured.back()->frame.width, eighth->width);
        EXPECT_EQ(measured.back()->frame.height, 40.0F);
        EXPECT_EQ(measured.back()->page.x, eighth->x);
        EXPECT_EQ(measured.back()->page.y, eighth->y);
        ASSERT_EQ(positions.size(), 1U);
        ASSERT_TRUE(positions.back());
        EXPECT_EQ(positions.back()->index, 17U);
        EXPECT_EQ(positions.back()->offset, 10.0F);

        step = app->press("list to");
        ASSERT_TRUE(step) << step.error();
        auto tenth = app->layout("r 10");
        ASSERT_TRUE(tenth) << tenth.error();
        EXPECT_EQ(tenth->y, rows_box->y);

        step = app->press("end");
        ASSERT_TRUE(step) << step.error();
        auto last = app->layout("r 49");
        ASSERT_TRUE(last) << last.error();
        EXPECT_EQ(last->y + last->height, rows_box->y + rows_box->height);

        step = app->press("misuse");
        ASSERT_TRUE(step) << step.error();
        ASSERT_EQ(refusals.size(), 7U);
        ASSERT_FALSE(refusals[0]);
        EXPECT_EQ(refusals[0].error().code(), nsh::error_code::failed);
        EXPECT_NE(refusals[0].error().detail().find("scroll_to_index"), std::string::npos)
            << refusals[0].error();
        ASSERT_FALSE(refusals[1]);
        EXPECT_EQ(refusals[1].error().code(), nsh::error_code::failed);
        EXPECT_NE(refusals[1].error().detail().find("scroll_to"), std::string::npos) << refusals[1].error();
        ASSERT_FALSE(refusals[2]);
        EXPECT_EQ(refusals[2].error().code(), nsh::error_code::disposed);
        ASSERT_FALSE(refusals[3]);
        EXPECT_EQ(refusals[3].error().code(), std::make_error_code(std::errc::invalid_argument));
        ASSERT_FALSE(refusals[4]);
        EXPECT_EQ(refusals[4].error().code(), nsh::error_code::disposed);
        EXPECT_TRUE(refusals[5]) << refusals[5].error();
        ASSERT_FALSE(refusals[6]);
        EXPECT_EQ(refusals[6].error().code(), nsh::error_code::failed);
        EXPECT_EQ(counted::alive, baseline);

        step = app->press("ask and close");
        ASSERT_TRUE(step) << step.error();
        EXPECT_FALSE(app->shows("ask and close"));
        EXPECT_EQ(answered_late, 0);
        EXPECT_EQ(counted::alive, baseline);

        auto outside = kept_field->focus();
        ASSERT_FALSE(outside);
        EXPECT_EQ(outside.error().code(), nsh::error_code::off_engine_thread);
        auto unmade = nsh::element_ref{}.measure([kept = counted{}] -> void {});
        ASSERT_FALSE(unmade);
        EXPECT_EQ(unmade.error().code(), nsh::error_code::off_engine_thread);
        EXPECT_EQ(counted::alive, baseline);

        app.reset();
        EXPECT_EQ(counted::alive, baseline);
    }

    TEST(nsh_lists, a_failing_count_row_or_answer_reaches_a_boundary_or_the_next_step) {
        auto caught = std::map<std::string, rei::error, std::less<>>{};
        auto from_cleanup = std::vector<std::expected<std::size_t, rei::error>>{};
        auto kept_place = std::optional<nsh::position>{};

        auto app = nsh::testing::headless::start([&] -> nsh::view {
            auto shown = nsh::signal{true};
            auto keyed = nsh::signal{true};
            auto counting = nsh::signal{true};
            auto field = nsh::element_ref{};
            auto boundary = [&caught]<typename View>(std::string_view name, View view) -> nsh::region {
                return nsh::catch_error(
                    std::move(view),
                    [&caught, name = std::string{name}](const rei::error& error) -> nsh::text {
                        caught.insert_or_assign(name, error);
                        return nsh::text(name + " caught");
                    });
            };

            return nsh::view()
                .child(boundary("count",
                                [] -> nsh::virtual_list {
                                    return nsh::virtual_list(
                                               [] -> std::expected<std::size_t, rei::error> {
                                                   return std::unexpected(
                                                       tests::failure(std::errc::io_error, "count"));
                                               },
                                               [](nsh::position place) -> nsh::text {
                                                   return tests::labelled("counted", place);
                                               })
                                        .style("height", 40);
                                }))
                .child(boundary(
                    "row",
                    [] -> nsh::virtual_list {
                        return nsh::virtual_list(
                                   3,
                                   [](nsh::position place) -> std::expected<nsh::text, rei::error> {
                                       return place.index().and_then(
                                           [place](
                                               std::size_t index) -> std::expected<nsh::text, rei::error> {
                                               if (index == 1) {
                                                   return std::unexpected(
                                                       tests::failure(std::errc::bad_message, "row one"));
                                               }

                                               return tests::labelled("fine", place);
                                           });
                                   })
                            .style("height", 60);
                    }))
                .child(boundary(
                    "keys",
                    [keyed] -> nsh::virtual_list {
                        return nsh::virtual_list(2,
                                                 [](nsh::position place) -> nsh::text {
                                                     return tests::labelled("keyed", place);
                                                 })
                            .keys([keyed] -> std::expected<std::vector<std::int32_t>, rei::error> {
                                return keyed.get().and_then(
                                    [](bool now) -> std::expected<std::vector<std::int32_t>, rei::error> {
                                        if (!now) {
                                            return std::unexpected(
                                                tests::failure(std::errc::bad_message, "keys"));
                                        }

                                        return std::vector<std::int32_t>{7, 8};
                                    });
                            })
                            .style("height", 50);
                    }))
                .child(nsh::when(shown,
                                 [&from_cleanup, &kept_place] -> nsh::virtual_list {
                                     return nsh::virtual_list(
                                                3,
                                                [&from_cleanup, &kept_place](nsh::position place)
                                                    -> std::expected<nsh::text, rei::error> {
                                                    kept_place = place;
                                                    return nsh::cleanup([place, &from_cleanup] -> void {
                                                               from_cleanup.push_back(place.index());
                                                           })
                                                        .transform([place] -> nsh::text {
                                                            return tests::labelled("item", place);
                                                        });
                                                })
                                         .style("height", 100);
                                 }))
                .child(nsh::virtual_list(
                           [counting] -> std::expected<std::size_t, rei::error> {
                               return counting.get().and_then(
                                   [](bool now) -> std::expected<std::size_t, rei::error> {
                                       if (!now) {
                                           return std::unexpected(
                                               tests::failure(std::errc::io_error, "recount"));
                                       }

                                       return 2;
                                   });
                           },
                           [](nsh::position place) -> nsh::text { return tests::labelled("kept", place); })
                           .style("height", 40))
                .child(nsh::input().placeholder("field").element_ref(field))
                .child(pressable(
                    "recount", [counting] -> std::expected<void, rei::error> { return counting.set(false); }))
                .child(pressable("rekey",
                                 [keyed] -> std::expected<void, rei::error> { return keyed.set(false); }))
                .child(pressable("hide",
                                 [shown] -> std::expected<void, rei::error> { return shown.set(false); }))
                .child(pressable("measure", [field] -> std::expected<void, rei::error> {
                    return field.measure(
                        [](const std::optional<nsh::measurement>&) -> std::expected<void, rei::error> {
                            return std::unexpected(tests::failure(std::errc::timed_out, "answer"));
                        });
                }));
        });
        ASSERT_TRUE(app) << app.error();

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        for (const auto* shown : {"count caught", "row caught", "keyed 1", "item 2"}) {
            step = app->shows(shown);
            EXPECT_TRUE(step) << step.error();
        }
        ASSERT_TRUE(caught.contains("count") && caught.contains("row"));
        EXPECT_EQ(caught.at("count").code(), std::make_error_code(std::errc::io_error));
        EXPECT_EQ(caught.at("count").detail(), "count");
        EXPECT_EQ(caught.at("row").code(), std::make_error_code(std::errc::bad_message));
        EXPECT_EQ(caught.at("row").detail(), "row one");

        step = app->press("recount");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), std::make_error_code(std::errc::io_error));
        EXPECT_EQ(step.error().detail(), "recount");
        step = app->shows("kept 1");
        EXPECT_TRUE(step) << step.error();

        step = app->press("rekey");
        ASSERT_TRUE(step) << step.error();
        step = app->shows("keys caught");
        EXPECT_TRUE(step) << step.error();
        ASSERT_TRUE(caught.contains("keys"));
        EXPECT_EQ(caught.at("keys").code(), std::make_error_code(std::errc::bad_message));
        EXPECT_EQ(caught.at("keys").detail(), "keys");

        step = app->press("measure");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), std::make_error_code(std::errc::timed_out));
        EXPECT_EQ(step.error().detail(), "answer");

        step = app->press("hide");
        ASSERT_TRUE(step) << step.error();
        ASSERT_EQ(from_cleanup.size(), 3U);
        for (const auto& read : from_cleanup) {
            ASSERT_FALSE(read);
            EXPECT_EQ(read.error().code(), nsh::error_code::disposed);
        }
        ASSERT_TRUE(kept_place);
        auto outside = kept_place->count();
        ASSERT_FALSE(outside);
        EXPECT_EQ(outside.error().code(), nsh::error_code::off_engine_thread);
    }
} // namespace rei::nsh::tests
