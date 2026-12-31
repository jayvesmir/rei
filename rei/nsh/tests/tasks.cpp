#include <algorithm>
#include <atomic>
#include <chrono>
#include <concepts>
#include <coroutine>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <future>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/nsh/nsh.hpp"
#include "rei/nsh/testing.hpp"

namespace rei::nsh::tests {
    using namespace std::chrono_literals;

    constexpr auto runs_in_a_terminal = REI_NSH_BACKEND == 1;

    static_assert(std::constructible_from<nsh::failure_handler, decltype([](const rei::error&) -> void {})>);
    static_assert(std::constructible_from<nsh::failure_handler,
                                          decltype([] -> std::expected<void, rei::error> { return {}; })>);
    static_assert(!std::constructible_from<nsh::failure_handler, decltype([](std::int32_t) -> void {})>);
    static_assert(!std::copy_constructible<nsh::spawned> && std::move_constructible<nsh::spawned>);

    template <typename Waited>
    concept awaited_by_a_task = requires(nsh::task::promise_type& promise, Waited waited) {
        promise.await_transform(std::move(waited));
    };
    static_assert(awaited_by_a_task<decltype(nsh::next_frame())> &&
                  awaited_by_a_task<std::expected<bool, rei::error>>);
    static_assert(!awaited_by_a_task<std::suspend_always>);

    class token {
      private:
      public:
        static inline auto alive = std::atomic<std::int32_t>{0};

        token() { alive++; }
        token([[maybe_unused]] const token& other) { alive++; }
        token([[maybe_unused]] token&& other) noexcept { alive++; }
        ~token() { alive--; }

        auto operator=(const token&) -> token& = default;
        auto operator=(token&&) noexcept -> token& = default;
    };

    class brittle {
      private:
      public:
        auto operator==([[maybe_unused]] const brittle& other) const -> bool {
            throw std::runtime_error("a comparison gave up");
        }
    };

    auto shown(std::string_view label, nsh::signal<std::int32_t> value) -> nsh::text {
        return nsh::text([label, value] -> std::expected<std::string, rei::error> {
            return value.with(
                [label](std::int32_t now) -> std::string { return std::format("{} {}", label, now); });
        });
    }

    auto added(nsh::signal<std::int32_t> value) -> std::expected<void, rei::error> {
        return value.update([](std::int32_t& now) -> void { now++; });
    }

    auto file_text(const std::filesystem::path& file) -> std::string {
        auto read = std::ifstream{file};
        return {std::istreambuf_iterator<char>{read}, std::istreambuf_iterator<char>{}};
    }

    auto times_in(std::string_view text, std::string_view part) -> std::size_t {
        auto count = 0uz;
        for (auto at = text.find(part); at != std::string_view::npos;
             at = text.find(part, at + part.size())) {
            count++;
        }

        return count;
    }

    auto measured_after_it_went(std::vector<std::string>& seen, nsh::element_ref shown) -> nsh::task {
        auto local = token{};
        co_await shown.measure();
        seen.emplace_back("a measure resumed a task that was gone");
    }

    auto ended_after_it_went(std::vector<std::string>& seen, nsh::animated_value fade) -> nsh::task {
        auto local = token{};
        co_await nsh::answer<bool>(
            [fade](const nsh::answering<bool>& done) -> std::expected<void, rei::error> {
                return fade.timing(0.5F, {.duration = 50ms}, done);
            });
        seen.emplace_back("an end resumed a task that was gone");
    }

    TEST(nsh_tasks, timers_run_on_the_drivers_clock_until_their_handle_or_their_owner_ends) {
        auto baseline = token::alive.load();
        auto interval = std::optional<nsh::spawned>{};
        auto timeout = std::optional<nsh::spawned>{};
        auto in_branch = std::optional<nsh::spawned>{};
        auto after_its_owner = std::optional<std::expected<void, rei::error>>{};

        auto app = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start(
            [&, held = token{}] -> std::expected<nsh::view, rei::error> {
                auto ticks = nsh::signal{std::int32_t{0}};
                auto once = nsh::signal{std::int32_t{0}};
                auto kept = nsh::signal{std::int32_t{0}};
                auto refused = nsh::signal{std::int32_t{0}};
                auto failing = nsh::signal{false};
                auto branch = nsh::signal{true};

                auto ticking =
                    nsh::set_interval(100ms, [ticks, held = token{}] -> std::expected<void, rei::error> {
                        return tests::added(ticks);
                    });
                auto later =
                    nsh::set_timeout(250ms, [once, held = token{}] -> std::expected<void, rei::error> {
                        return tests::added(once);
                    });
                auto detached =
                    nsh::set_interval(100ms, [kept, held = token{}] -> std::expected<void, rei::error> {
                        return tests::added(kept);
                    });
                auto refusing =
                    nsh::set_interval(100ms, [refused, failing] -> std::expected<void, rei::error> {
                        return failing.get_untracked().and_then(
                            [&](bool fails) -> std::expected<void, rei::error> {
                                if (!fails) {
                                    return {};
                                }

                                return tests::added(refused).and_then([] -> std::expected<void, rei::error> {
                                    return std::unexpected(rei::error{
                                        std::make_error_code(std::errc::io_error), "tick refused"});
                                });
                            });
                    });
                if (!ticking || !later || !detached || !refusing) {
                    return std::unexpected(rei::error{nsh::error_code::failed, "a timer was not made"});
                }

                interval.emplace(std::move(*ticking));
                timeout.emplace(std::move(*later));
                detached->detach();
                refusing->detach();

                return nsh::view()
                    .child(tests::shown("ticks", ticks))
                    .child(tests::shown("once", once))
                    .child(tests::shown("kept", kept))
                    .child(tests::shown("refused", refused))
                    .child(nsh::when(branch,
                                     [&in_branch, held = token{}] -> std::expected<nsh::text, rei::error> {
                                         auto made = nsh::set_interval(100ms, [held = token{}] -> void {});
                                         if (!made) {
                                             return std::unexpected(std::move(made.error()));
                                         }

                                         in_branch.emplace(std::move(*made));
                                         return nsh::text("branch");
                                     }))
                    .child(nsh::view()
                               .on_press([&interval] -> void { interval.reset(); })
                               .child(nsh::text("stop")))
                    .child(nsh::view()
                               .on_press(
                                   [branch] -> std::expected<void, rei::error> { return branch.set(false); })
                               .child(nsh::text("drop")))
                    .child(nsh::view()
                               .on_press([&] -> void { after_its_owner = in_branch->cancel(); })
                               .child(nsh::text("cancel")))
                    .child(nsh::view()
                               .on_press(
                                   [failing] -> std::expected<void, rei::error> { return failing.set(true); })
                               .child(nsh::text("fail")));
            },
            nsh::testing::clock::manual);
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        for (const auto* text : {"ticks 0", "once 0", "kept 0", "branch"}) {
            step = app->shows(text);
            EXPECT_TRUE(step) << step.error();
        }

        step = app->run_for(200ms);
        ASSERT_TRUE(step) << step.error();
        for (const auto* text : {"ticks 2", "once 0", "kept 2"}) {
            step = app->shows(text);
            EXPECT_TRUE(step) << step.error();
        }

        auto before_it_fired = token::alive.load();
        step = app->run_for(100ms);
        ASSERT_TRUE(step) << step.error();
        for (const auto* text : {"ticks 3", "once 1"}) {
            step = app->shows(text);
            EXPECT_TRUE(step) << step.error();
        }
        EXPECT_EQ(token::alive, before_it_fired - 1);

        step = app->run_for(500ms);
        ASSERT_TRUE(step) << step.error();
        for (const auto* text : {"ticks 8", "once 1", "kept 8"}) {
            step = app->shows(text);
            EXPECT_TRUE(step) << step.error();
        }

        auto outside = timeout->cancel();
        ASSERT_FALSE(outside);
        EXPECT_EQ(outside.error().code(), nsh::error_code::off_engine_thread);

        auto before_the_stop = token::alive.load();
        step = app->press("stop");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(token::alive, before_the_stop - 1);
        step = app->run_for(300ms);
        ASSERT_TRUE(step) << step.error();
        for (const auto* text : {"ticks 8", "kept 11"}) {
            step = app->shows(text);
            EXPECT_TRUE(step) << step.error();
        }

        auto before_the_drop = token::alive.load();
        step = app->press("drop");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(token::alive, before_the_drop - 1);
        step = app->press("cancel");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(after_its_owner);
        ASSERT_FALSE(*after_its_owner);
        EXPECT_EQ(after_its_owner->error().code(), nsh::error_code::disposed);

        step = app->press("fail");
        ASSERT_TRUE(step) << step.error();
        step = app->run_for(200ms);
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), std::make_error_code(std::errc::io_error));
        EXPECT_EQ(step.error().detail(), "tick refused");
        step = app->shows("refused 2");
        EXPECT_TRUE(step) << step.error();
        step = app->run_for(100ms);
        ASSERT_FALSE(step);
        step = app->shows("refused 3");
        EXPECT_TRUE(step) << step.error();

        auto unmade = nsh::set_timeout(10ms, [held = token{}] -> void {});
        ASSERT_FALSE(unmade);
        EXPECT_EQ(unmade.error().code(), nsh::error_code::off_engine_thread);
        auto backwards = nsh::set_timeout(-1ms, [held = token{}] -> void {});
        ASSERT_FALSE(backwards);
        EXPECT_EQ(backwards.error().code(), std::make_error_code(std::errc::invalid_argument));
        auto stuck = nsh::set_interval(0ms, [held = token{}] -> void {});
        ASSERT_FALSE(stuck);
        EXPECT_EQ(stuck.error().code(), std::make_error_code(std::errc::invalid_argument));

        auto system = nsh::testing::headless::start([] -> nsh::view {
            return nsh::view()
                .on_press([] -> std::expected<void, rei::error> {
                    return nsh::spawn([] -> nsh::task { co_await nsh::timer(-1ms); })
                        .transform([](nsh::spawned made) -> void { made.detach(); });
                })
                .child(nsh::text("negative timer"));
        });
        ASSERT_TRUE(system) << system.error();
        step = system->run_for(10ms);
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), nsh::error_code::step);
        EXPECT_NE(step.error().detail().find("testing::clock::manual"), std::string::npos) << step.error();
        step = system->run_for(-1ms);
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), std::make_error_code(std::errc::invalid_argument));
        step = system->first_render();
        ASSERT_TRUE(step) << step.error();
        step = system->press("negative timer");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), std::make_error_code(std::errc::invalid_argument));

        app.reset();
        EXPECT_EQ(token::alive, baseline);
    }

    TEST(nsh_tasks, a_failure_nobody_caught_reaches_on_error_once_and_can_close_the_app) {
        if constexpr (!runs_in_a_terminal) {
            GTEST_SKIP() << "testing::run_in_memory needs the terminal backend";
        }

        auto baseline = token::alive.load();
        auto log_file = std::filesystem::path{::testing::TempDir()} / "nsh_tasks_failures.log";
        std::filesystem::remove(log_file);
        auto heard = std::vector<rei::error>{};
        auto queue = std::optional<nsh::dispatcher>{};
        auto expected = std::vector<std::pair<std::error_code, std::string>>{
            {std::make_error_code(std::errc::invalid_argument), "a binding failed: it gave up"},
            {std::make_error_code(std::errc::io_error), "a timer gave up"},
            {std::make_error_code(std::errc::timed_out), "a task gave up"},
            {std::make_error_code(std::errc::broken_pipe), "a post gave up"},
            {nsh::error_code::exception, "a comparison gave up"},
            {std::make_error_code(std::errc::operation_not_permitted), "a cleanup failed: it stopped"},
            {std::make_error_code(std::errc::no_link), "an end gave up"},
            {std::make_error_code(std::errc::not_connected), "a read gave up"},
            {std::make_error_code(std::errc::protocol_error), "a measure gave up"},
        };

        auto raised = std::make_shared<std::size_t>(0);
        auto handled = nsh::testing::run_in_memory(
            [&queue, raised, count = expected.size(),
             held = token{}] -> std::expected<nsh::view, rei::error> {
                auto step = nsh::signal{std::int32_t{0}};
                auto looping = nsh::signal{std::int32_t{0}};
                auto shaky = nsh::signal{brittle{}};
                auto looped = nsh::effect([looping] -> std::expected<void, rei::error> {
                    return looping.get().and_then([&](std::int32_t now) -> std::expected<void, rei::error> {
                        return looping.set(now + 1);
                    });
                });
                auto stepping =
                    nsh::set_timeout(0ms, [step] -> std::expected<void, rei::error> { return step.set(1); });
                auto refusing =
                    nsh::set_timeout(0ms, [raised, held = token{}] -> std::expected<void, rei::error> {
                        (*raised)++;
                        return std::unexpected(
                            rei::error{std::make_error_code(std::errc::io_error), "a timer gave up"});
                    });
                auto comparing = nsh::set_timeout(0ms, [shaky, raised] -> std::expected<void, rei::error> {
                    (*raised)++;
                    return shaky.set(brittle{});
                });
                auto working = nsh::spawn([raised, held = token{}] -> nsh::task {
                    (*raised)++;
                    co_await std::expected<void, rei::error>{
                        std::unexpect,
                        rei::error{std::make_error_code(std::errc::timed_out), "a task gave up"}};
                });
                if (!looped || !stepping || !refusing || !comparing || !working) {
                    return std::unexpected(rei::error{nsh::error_code::failed, "the root was not made"});
                }

                stepping->detach();
                refusing->detach();
                comparing->detach();
                working->detach();
                auto posted =
                    queue.emplace().post([raised, held = token{}] -> std::expected<void, rei::error> {
                        (*raised)++;
                        return std::unexpected(
                            rei::error{std::make_error_code(std::errc::broken_pipe), "a post gave up"});
                    });
                auto closing = nsh::spawn([raised, count] -> nsh::task {
                    for (auto frames = 0; frames < 120 && *raised < count; frames++) {
                        co_await nsh::next_frame();
                    }
                    co_await nsh::next_frame();
                    co_await nsh::quit();
                });
                auto probe_ref = nsh::element_ref{};
                auto probe = nsh::text("probe");
                probe.element_ref(probe_ref);
                auto probing = nsh::set_timeout(0ms, [raised, probe_ref] -> std::expected<void, rei::error> {
                    auto fading = nsh::animated_value{0.0F};
                    return fading
                        .timing(1.0F, {.duration = std::chrono::milliseconds{1}},
                                [raised](bool) -> std::expected<void, rei::error> {
                                    (*raised)++;
                                    return std::unexpected(rei::error{
                                        std::make_error_code(std::errc::no_link), "an end gave up"});
                                })
                        .and_then([&] -> std::expected<void, rei::error> {
                            return fading.value([raised](float) -> std::expected<void, rei::error> {
                                (*raised)++;
                                return std::unexpected(rei::error{
                                    std::make_error_code(std::errc::not_connected), "a read gave up"});
                            });
                        })
                        .and_then([&] -> std::expected<void, rei::error> {
                            return probe_ref.measure([raised](const std::optional<nsh::measurement>&)
                                                         -> std::expected<void, rei::error> {
                                (*raised)++;
                                return std::unexpected(rei::error{
                                    std::make_error_code(std::errc::protocol_error), "a measure gave up"});
                            });
                        });
                });
                if (!probing) {
                    return std::unexpected(std::move(probing.error()));
                }

                probing->detach();
                if (!posted || !closing) {
                    return std::unexpected(
                        rei::error{nsh::error_code::failed, "the post or the closer was not made"});
                }

                closing->detach();
                auto cleaning = [raised] -> std::expected<nsh::text, rei::error> {
                    return nsh::cleanup([raised] -> std::expected<void, rei::error> {
                               (*raised)++;
                               return std::unexpected(
                                   rei::error{std::make_error_code(std::errc::operation_not_permitted),
                                              "a cleanup failed: it stopped"});
                           })
                        .transform([] -> nsh::text { return nsh::text("cleaning"); });
                };
                auto before_the_step = [step] -> std::expected<bool, rei::error> {
                    return step.with([](std::int32_t now) -> bool { return now == 0; });
                };

                return nsh::view()
                    .child(std::move(probe))
                    .child(nsh::when(before_the_step, cleaning))
                    .child(nsh::text([step, raised] -> std::expected<std::string, rei::error> {
                        return step.with(
                            [raised](std::int32_t now) -> std::expected<std::string, rei::error> {
                                if (now == 1) {
                                    (*raised)++;
                                    return std::unexpected(
                                        rei::error{std::make_error_code(std::errc::invalid_argument),
                                                   "a binding failed: it gave up"});
                                }

                                return std::format("step {}", now);
                            });
                    }));
            },
            30, 4,
            {
                .log_file = log_file,
                .on_error = [&heard,
                             held = token{}](const rei::error& failure) -> std::expected<void, rei::error> {
                    heard.push_back(failure);
                    if (heard.size() == 1) {
                        return std::unexpected(rei::error{nsh::error_code::failed, "the handler gave up"});
                    }

                    return {};
                },
            });

        ASSERT_TRUE(handled) << handled.error();
        EXPECT_EQ(*raised, expected.size());
        EXPECT_EQ(heard.size(), expected.size());
        for (const auto& [code, detail] : expected) {
            auto found = std::ranges::find(heard, detail, &rei::error::detail);
            ASSERT_NE(found, heard.end()) << detail;
            EXPECT_EQ(found->code(), code) << detail;
        }

        auto logged = tests::file_text(log_file);
        for (const auto* line : {
                 "a binding failed: it gave up",
                 "a cleanup failed: it stopped",
                 "a timer failed: ",
                 "rei_nsh: a task failed: ",
                 "a posted callable failed: ",
                 "a comparison failed: ",
                 "an animation's end failed: ",
                 "an animated value's read failed: ",
                 "a callback of a task failed: ",
                 "the failure handler failed: nsh failed (rei.nsh): the handler gave up",
                 "potential infinite loop",
             }) {
            EXPECT_EQ(tests::times_in(logged, line), 1uz) << line << "\n" << logged;
        }
        queue.reset();
        EXPECT_EQ(token::alive, baseline);

        auto ticks = std::make_shared<std::int32_t>(0);
        auto ended_by_itself = std::make_shared<bool>(false);
        auto closed = nsh::testing::run_in_memory(
            [ticks, ended_by_itself, held = token{}] -> std::expected<nsh::view, rei::error> {
                auto refusing =
                    nsh::set_interval(1ms, [ticks, held = token{}] -> std::expected<void, rei::error> {
                        (*ticks)++;
                        return std::unexpected(rei::error{std::make_error_code(std::errc::io_error),
                                                          std::format("tick {}", *ticks)});
                    });
                if (!refusing) {
                    return std::unexpected(std::move(refusing.error()));
                }

                auto ending = nsh::spawn([ended_by_itself] -> nsh::task {
                    for (auto frames = 0; frames < 30; frames++) {
                        co_await nsh::next_frame();
                    }
                    *ended_by_itself = true;
                    co_await nsh::quit();
                });
                if (!ending) {
                    return std::unexpected(std::move(ending.error()));
                }

                refusing->detach();
                ending->detach();
                return nsh::view().child(nsh::text("closing"));
            },
            20, 4, {.log_file = log_file, .quit_on_error = true});

        ASSERT_FALSE(closed);
        EXPECT_EQ(closed.error().code(), std::make_error_code(std::errc::io_error));
        EXPECT_EQ(closed.error().detail(), "tick 1");
        EXPECT_GE(*ticks, 1);
        EXPECT_FALSE(*ended_by_itself) << "quit_on_error did not close the app";
        EXPECT_EQ(token::alive, baseline);
        std::filesystem::remove(log_file);
    }

    TEST(nsh_tasks, a_spawned_task_awaits_the_driver_and_ends_with_a_failure_its_handle_or_its_owner) {
        auto baseline = token::alive.load();
        auto at_spawn = std::optional<std::string>{};
        auto waiting = std::optional<nsh::spawned>{};
        auto finished = std::optional<nsh::spawned>{};
        auto after_it_ended = std::optional<std::expected<void, rei::error>>{};
        auto parked = std::optional<nsh::answering<void>>{};
        auto answered_again = std::optional<std::expected<void, rei::error>>{};
        auto late = std::optional<nsh::answering<std::int32_t>>{};
        auto answered_late = std::optional<std::expected<void, rei::error>>{};
        auto answered_twice = std::optional<std::expected<void, rei::error>>{};

        auto app = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start(
            [&, held = token{}] -> std::expected<nsh::view, rei::error> {
                auto steps = nsh::signal<std::string>{"before"};
                auto answers = nsh::signal<std::string>{"unanswered"};
                auto branch = nsh::signal{true};

                auto stepping = nsh::spawn([steps, held = token{}] -> nsh::task {
                    auto local = token{};
                    co_await nsh::next_frame();
                    co_await steps.set("one frame");
                    co_await nsh::next_frame();
                    co_await steps.set("two frames");
                    co_await nsh::timer(100ms);
                    auto now = co_await steps.get();
                    co_await steps.set(now + " and timed");
                    co_await std::expected<void, rei::error>{
                        std::unexpect,
                        rei::error{std::make_error_code(std::errc::io_error), "the task gave up"}};
                    co_await steps.set("never");
                });
                auto sleeping = nsh::spawn([held = token{}] -> nsh::task {
                    auto local = token{};
                    co_await nsh::timer(1000ms);
                });
                auto answering = nsh::spawn([answers, &parked, &answered_again] -> nsh::task {
                    auto given = co_await nsh::answer<std::int32_t>(
                        [&answered_again](
                            const nsh::answering<std::int32_t>& done) -> std::expected<void, rei::error> {
                            return nsh::set_timeout(
                                       20ms,
                                       [done, &answered_again] -> std::expected<void, rei::error> {
                                           return done(42).transform(
                                               [&] -> void { answered_again = done(43); });
                                       })
                                .transform([](nsh::spawned made) -> void { made.detach(); });
                        });
                    co_await answers.set(std::format("answered {}", given));
                    co_await nsh::answer<void>(
                        [&parked](nsh::answering<void> done) -> void { parked.emplace(std::move(done)); });
                    co_await answers.set("never answered");
                });
                if (!stepping || !sleeping || !answering) {
                    return std::unexpected(rei::error{nsh::error_code::failed, "a task was not made"});
                }

                at_spawn = steps.get_untracked().value_or("unread");
                finished.emplace(std::move(*stepping));
                waiting.emplace(std::move(*sleeping));
                answering->detach();

                return nsh::view()
                    .child(nsh::text(steps))
                    .child(nsh::text(answers))
                    .child(nsh::when(branch,
                                     [] -> std::expected<nsh::text, rei::error> {
                                         auto made = nsh::spawn([held = token{}] -> nsh::task {
                                             auto local = token{};
                                             co_await nsh::timer(1000ms);
                                         });
                                         if (!made) {
                                             return std::unexpected(std::move(made.error()));
                                         }

                                         made->detach();
                                         return nsh::text("branch");
                                     }))
                    .child(nsh::view()
                               .on_press([&waiting] -> void { waiting.reset(); })
                               .child(nsh::text("stop")))
                    .child(nsh::view()
                               .on_press(
                                   [branch] -> std::expected<void, rei::error> { return branch.set(false); })
                               .child(nsh::text("drop")))
                    .child(nsh::view()
                               .on_press([&] -> void { after_it_ended = finished->cancel(); })
                               .child(nsh::text("cancel")))
                    .child(nsh::view()
                               .on_press([] -> std::expected<void, rei::error> {
                                   return nsh::spawn([] -> nsh::task {
                                              co_await nsh::timer(0ms);
                                              throw std::runtime_error("thrown in a task");
                                          })
                                       .transform([](nsh::spawned made) -> void { made.detach(); });
                               })
                               .child(nsh::text("throw")))
                    .child(nsh::view()
                               .on_press([&late] -> std::expected<void, rei::error> {
                                   return nsh::spawn([&late] -> nsh::task {
                                              co_await nsh::answer<std::int32_t>(
                                                  [&late](const nsh::answering<std::int32_t>& done)
                                                      -> std::expected<void, rei::error> {
                                                      late.emplace(done);
                                                      return std::unexpected(rei::error{
                                                          nsh::error_code::failed, "the call refused"});
                                                  });
                                          })
                                       .transform([](nsh::spawned made) -> void { made.detach(); });
                               })
                               .child(nsh::text("refuse")))
                    .child(nsh::view()
                               .on_press([&] -> void {
                                   answered_late = (*late)(2);
                                   answered_twice = (*late)(3);
                               })
                               .child(nsh::text("late")))
                    .child(nsh::view()
                               .on_press([&parked] -> void { parked.reset(); })
                               .child(nsh::text("abandon")));
            },
            nsh::testing::clock::manual);
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(at_spawn, "before");
        for (const auto* text : {"two frames", "answered 42"}) {
            step = app->shows(text);
            EXPECT_TRUE(step) << step.error();
        }
        EXPECT_TRUE(parked);
        ASSERT_TRUE(answered_again);
        ASSERT_FALSE(*answered_again);
        EXPECT_EQ(answered_again->error().code(), nsh::error_code::disposed);

        step = app->run_for(50ms);
        ASSERT_TRUE(step) << step.error();

        auto before_it_failed = token::alive.load();
        step = app->run_for(100ms);
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), std::make_error_code(std::errc::io_error));
        EXPECT_EQ(step.error().detail(), "the task gave up");
        step = app->shows("two frames and timed");
        EXPECT_TRUE(step) << step.error();
        EXPECT_EQ(token::alive, before_it_failed - 2);

        step = app->press("cancel");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(after_it_ended);
        EXPECT_TRUE(*after_it_ended) << after_it_ended->error();

        auto before_the_stop = token::alive.load();
        step = app->press("stop");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(token::alive, before_the_stop - 2);

        auto before_the_drop = token::alive.load();
        step = app->press("drop");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(token::alive, before_the_drop - 2);

        ASSERT_TRUE(parked);
        auto outside = (*parked)();
        ASSERT_FALSE(outside);
        EXPECT_EQ(outside.error().code(), nsh::error_code::off_engine_thread);
        step = app->press("abandon");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), nsh::error_code::disposed);
        step = app->shows("answered 42");
        EXPECT_TRUE(step) << step.error();

        step = app->press("refuse");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), nsh::error_code::failed);
        EXPECT_EQ(step.error().detail(), "the call refused");
        step = app->press("late");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(answered_late);
        EXPECT_TRUE(*answered_late) << answered_late->error();
        ASSERT_TRUE(answered_twice);
        ASSERT_FALSE(*answered_twice);
        EXPECT_EQ(answered_twice->error().code(), nsh::error_code::disposed);

        step = app->press("throw");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), nsh::error_code::exception);
        EXPECT_EQ(step.error().detail(), "thrown in a task");

        auto unmade = nsh::spawn([held = token{}] -> nsh::task { co_return; });
        ASSERT_FALSE(unmade);
        EXPECT_EQ(unmade.error().code(), nsh::error_code::off_engine_thread);

        app.reset();
        EXPECT_EQ(token::alive, baseline);
    }

    TEST(nsh_tasks, a_call_that_another_thread_drops_unanswered_ends_its_task) {
        auto parked = std::optional<nsh::answering<std::string>>{};
        auto ended = std::future<void>{};
        auto app = nsh::testing::headless::start([&] -> std::expected<nsh::text, rei::error> {
            auto shown = nsh::signal<std::string>{"waiting"};
            auto ending = std::make_shared<std::promise<void>>();
            ended = ending->get_future();

            return nsh::spawn([&parked, shown, held = std::move(ending)] -> nsh::task {
                       auto given = co_await nsh::answer<std::string>(
                           [&parked](nsh::answering<std::string> done) -> void {
                               parked.emplace(std::move(done));
                           });
                       co_await shown.set(given);
                   })
                .transform([shown](nsh::spawned made) -> nsh::text {
                    made.detach();
                    return nsh::text(shown);
                });
        });
        ASSERT_TRUE(app) << app.error();

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(parked);

        auto refused = std::expected<void, rei::error>{};
        std::thread{[&] -> void {
            refused = (*parked)("from another thread");
            parked.reset();
        }}.join();
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().code(), nsh::error_code::off_engine_thread);

        ASSERT_EQ(ended.wait_for(10s), std::future_status::ready);
        step = app->shows("waiting");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), nsh::error_code::disposed);
        step = app->shows("waiting");
        EXPECT_TRUE(step) << step.error();
    }

    TEST(nsh_tasks, a_task_awaits_references_and_animations_and_an_answer_nobody_awaits_is_dropped) {
        auto baseline = token::alive.load();
        auto measured = std::optional<nsh::measurement>{};
        auto position = std::optional<nsh::list_scroll_position>{};
        auto unmounted = std::optional<std::optional<nsh::measurement>>{};
        auto seen = std::vector<std::string>{};
        auto awaiting = std::vector<nsh::spawned>{};
        auto off_thread = nsh::element_ref{};

        auto app = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start(
            [&] -> nsh::view {
                auto shown = nsh::element_ref{};
                auto late = nsh::element_ref{};
                auto rows = nsh::element_ref{};
                auto open = nsh::signal{false};
                auto branch = nsh::signal{true};
                auto fade = nsh::animated_value{0.0F};

                return nsh::view()
                    .style("padding", 10)
                    .child(nsh::text("shown").element_ref(shown))
                    .child(
                        nsh::when(open, [late] -> nsh::text { return nsh::text("late").element_ref(late); }))
                    .child(nsh::virtual_list(
                               50,
                               [](nsh::position place) -> nsh::text {
                                   return nsh::text([place] -> std::expected<std::string, rei::error> {
                                              return place.index().transform(
                                                  [](std::size_t index) -> std::string {
                                                      return std::format("r {}", index);
                                                  });
                                          })
                                       .style("height", 20);
                               })
                               .estimated_item_size(20)
                               .element_ref(rows)
                               .style("height", 100))
                    .child(nsh::view()
                               .on_press([&measured, &position, &seen, shown, rows,
                                          fade] -> std::expected<void, rei::error> {
                                   return nsh::spawn([&measured, &position, &seen, shown, rows,
                                                      fade] -> nsh::task {
                                              measured = co_await shown.measure();
                                              co_await rows.scroll_to(nsh::point{.x = 0.0F, .y = 210.0F},
                                                                      false);
                                              position = co_await rows.measure_scroll_position();
                                              auto ended = co_await nsh::answer<bool>(
                                                  [fade](const nsh::answering<bool>& done)
                                                      -> std::expected<void, rei::error> {
                                                      return fade.timing(1.0F, {.duration = 100ms}, done);
                                                  });
                                              auto now = co_await nsh::answer<float>(
                                                  [fade](const nsh::answering<float>& done)
                                                      -> std::expected<void, rei::error> {
                                                      return fade.value(done);
                                                  });
                                              seen.push_back(std::format("ended {}, read {}", ended, now));
                                          })
                                       .transform([](nsh::spawned made) -> void { made.detach(); });
                               })
                               .child(nsh::text("measure")))
                    .child(nsh::view()
                               .on_press([&seen, late, open] -> std::expected<void, rei::error> {
                                   return nsh::spawn([&seen, late, open] -> nsh::task {
                                              co_await open.set(true);
                                              co_await late.measure();
                                              seen.emplace_back("measured before it was mounted");
                                          })
                                       .transform([](nsh::spawned made) -> void { made.detach(); });
                               })
                               .child(nsh::text("open")))
                    .child(nsh::view()
                               .on_press([&unmounted, late, open] -> std::expected<void, rei::error> {
                                   auto measuring = nsh::spawn([&unmounted, late] -> nsh::task {
                                       unmounted = co_await late.measure();
                                   });
                                   auto closing =
                                       nsh::spawn([open] -> nsh::task { co_await open.set(false); });
                                   if (!measuring || !closing) {
                                       return std::unexpected(
                                           rei::error{nsh::error_code::failed, "not spawned"});
                                   }

                                   measuring->detach();
                                   closing->detach();
                                   return {};
                               })
                               .child(nsh::text("unmount")))
                    .child(nsh::view()
                               .on_press([&seen, &off_thread] -> std::expected<void, rei::error> {
                                   return nsh::spawn([&seen, &off_thread] -> nsh::task {
                                              co_await off_thread.measure();
                                              seen.emplace_back("measured off the thread");
                                          })
                                       .transform([](nsh::spawned made) -> void { made.detach(); });
                               })
                               .child(nsh::text("off thread")))
                    .child(nsh::view()
                               .on_press([&seen, &awaiting, shown, fade] -> std::expected<void, rei::error> {
                                   auto measuring = nsh::spawn([&seen, shown, held = token{}] -> nsh::task {
                                       return tests::measured_after_it_went(seen, shown);
                                   });
                                   auto ending = nsh::spawn([&seen, fade, held = token{}] -> nsh::task {
                                       return tests::ended_after_it_went(seen, fade);
                                   });
                                   auto cancelling = nsh::spawn([&awaiting] -> nsh::task {
                                       awaiting.clear();
                                       co_return;
                                   });
                                   if (!measuring || !ending || !cancelling) {
                                       return std::unexpected(
                                           rei::error{nsh::error_code::failed, "not spawned"});
                                   }

                                   awaiting.push_back(std::move(*measuring));
                                   awaiting.push_back(std::move(*ending));
                                   cancelling->detach();
                                   return {};
                               })
                               .child(nsh::text("cancel")))
                    .child(nsh::when(branch, [&seen, branch, shown, fade] -> nsh::view {
                        return nsh::view()
                            .on_press([&seen, branch, shown, fade] -> std::expected<void, rei::error> {
                                auto measuring = nsh::spawn([&seen, shown, held = token{}] -> nsh::task {
                                    return tests::measured_after_it_went(seen, shown);
                                });
                                auto ending = nsh::spawn([&seen, fade, held = token{}] -> nsh::task {
                                    return tests::ended_after_it_went(seen, fade);
                                });
                                auto closing =
                                    nsh::spawn([branch] -> nsh::task { co_await branch.set(false); });
                                if (!measuring || !ending || !closing) {
                                    return std::unexpected(
                                        rei::error{nsh::error_code::failed, "not spawned"});
                                }

                                measuring->detach();
                                ending->detach();
                                closing->detach();
                                return {};
                            })
                            .child(nsh::text("close"));
                    }));
            },
            nsh::testing::clock::manual);
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        step = app->press("measure");
        ASSERT_TRUE(step) << step.error();
        auto box = app->layout("shown");
        ASSERT_TRUE(box) << box.error();
        ASSERT_TRUE(measured);
        EXPECT_EQ(measured->page.x, box->x);
        EXPECT_EQ(measured->page.y, box->y);
        EXPECT_EQ(measured->frame.width, box->width);
        EXPECT_EQ(measured->frame.height, box->height);
        ASSERT_TRUE(position);
        EXPECT_EQ(position->index, 10U);
        EXPECT_EQ(position->offset, 10.0F);
        EXPECT_EQ(seen, (std::vector<std::string>{"ended true, read 1"}));

        step = app->press("open");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), nsh::error_code::disposed);
        EXPECT_EQ(step.error().detail(), "no element on screen carries the reference");
        step = app->shows("late");
        EXPECT_TRUE(step) << step.error();
        step = app->press("unmount");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(unmounted);
        EXPECT_FALSE(*unmounted);
        EXPECT_FALSE(app->shows("late"));

        step = app->press("off thread");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), nsh::error_code::off_engine_thread);

        auto before_the_cancel = token::alive.load();
        step = app->press("cancel");
        ASSERT_TRUE(step) << step.error();
        EXPECT_TRUE(awaiting.empty());
        EXPECT_EQ(token::alive, before_the_cancel);

        auto before_the_close = token::alive.load();
        step = app->press("close");
        ASSERT_TRUE(step) << step.error();
        EXPECT_FALSE(app->shows("close"));
        EXPECT_EQ(token::alive, before_the_close);
        EXPECT_EQ(seen, (std::vector<std::string>{"ended true, read 1"}));

        app.reset();
        EXPECT_EQ(token::alive, baseline);
    }

} // namespace rei::nsh::tests
