#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <expected>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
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
#include "rei/nsh/main.hpp"
#include "rei/nsh/nsh.hpp"
#include "rei/nsh/testing.hpp"

namespace rei::nsh::tests {
    enum class built_backend : std::int32_t {
        none,
        tui,
        gtk,
        appkit,
        win32,
    };

    constexpr auto backend = static_cast<built_backend>(REI_NSH_BACKEND);
    constexpr auto in_terminal = backend == built_backend::tui;
    constexpr auto keeps_the_main_thread = backend == built_backend::gtk || backend == built_backend::appkit;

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

    class fragile {
      private:
      public:
        auto operator==([[maybe_unused]] const fragile& other) const -> bool {
            throw std::runtime_error("unequal");
        }
    };

    auto contents(const std::filesystem::path& file) -> std::string {
        auto read = std::ifstream{file};
        return {std::istreambuf_iterator<char>{read}, std::istreambuf_iterator<char>{}};
    }

    TEST(nsh_app, a_terminal_run_shows_its_root_and_logs_what_nobody_caught) {
        if constexpr (!in_terminal) {
            GTEST_SKIP() << "this build has no terminal backend";
        }

        auto baseline = counted::alive.load();
        auto log_file = std::filesystem::path{::testing::TempDir()} / "nsh_app_terminal.log";
        std::filesystem::remove(log_file);

        auto made = std::optional<nsh::dispatcher>{};
        auto label = std::optional<nsh::signal<std::string>>{};
        auto shaky = std::optional<nsh::signal<fragile>>{};
        auto ready = std::atomic<bool>{false};
        auto beside = std::optional<std::expected<std::string, rei::error>>{};
        auto posts = std::vector<std::expected<void, rei::error>>{};

        auto worker = std::thread{[&] -> void {
            ready.wait(false);
            beside = nsh::testing::run_in_memory([held = counted{}] -> nsh::view { return {}; }, 20, 4);
            posts.push_back(made->post([] -> std::expected<void, rei::error> {
                return std::unexpected(rei::error{nsh::error_code::failed, "a refused post"});
            }));
            posts.push_back(
                made->post([shaky = *shaky] -> std::expected<void, rei::error> { return shaky.set({}); }));
            posts.push_back(made->post(
                [shown = *label] -> std::expected<void, rei::error> { return shown.set("boom"); }));
            posts.push_back(made->post([shown = *label, held = counted{}] -> std::expected<void, rei::error> {
                return shown.set("posted").and_then(
                    [] -> std::expected<void, rei::error> { return nsh::quit(); });
            }));
        }};

        ::testing::internal::CaptureStderr();
        auto shown = nsh::testing::run_in_memory(
            [&, held = counted{}] -> nsh::view {
                auto current = nsh::signal<std::string>{"waiting"};
                made = nsh::dispatcher{};
                label = current;
                shaky = nsh::signal{fragile{}};
                ready = true;
                ready.notify_one();

                return nsh::view()
                    .child(nsh::text("terminal root").tw("not-a-real-class"))
                    .child(nsh::text(current))
                    .child(nsh::text([current] -> std::expected<std::string, rei::error> {
                        return current.with(
                            [](const std::string& now) -> std::expected<std::string, rei::error> {
                                if (now == "boom") {
                                    return std::unexpected(
                                        rei::error{nsh::error_code::failed, "a binding gave up"});
                                }

                                return "bound " + now;
                            });
                    }));
            },
            40, 6, {.log_file = log_file});
        auto named = ::testing::internal::GetCapturedStderr();
        worker.join();

        ASSERT_TRUE(shown) << shown.error();
        EXPECT_NE(shown->find("terminal root"), std::string::npos) << *shown;
        EXPECT_NE(shown->find("bound posted"), std::string::npos) << *shown;
        EXPECT_EQ(counted::alive, baseline);
        for (const auto& posted : posts) {
            EXPECT_TRUE(posted) << posted.error();
        }

        ASSERT_TRUE(beside);
        ASSERT_FALSE(*beside);
        EXPECT_EQ(beside->error().code(), nsh::error_code::platform);
        EXPECT_EQ(beside->error().detail(), "an app is already running in this process");

        auto logged = contents(log_file);
        EXPECT_NE(logged.find("a posted callable failed: nsh failed (rei.nsh): a refused post"),
                  std::string::npos)
            << logged;
        EXPECT_NE(logged.find("a comparison failed: an exception was thrown (rei.nsh): unequal"),
                  std::string::npos)
            << logged;
        EXPECT_NE(logged.find("ERROR: a callback failed: nsh failed (rei.nsh): a binding gave up"),
                  std::string::npos)
            << logged;
        EXPECT_NE(logged.find("WARN nsh_core"), std::string::npos) << logged;
        EXPECT_NE(logged.find("unknown classes: not-a-real-class"), std::string::npos) << logged;
        EXPECT_NE(named.find(log_file.string()), std::string::npos) << named;

        auto closed = made->post([held = counted{}] -> void {});
        ASSERT_FALSE(closed);
        EXPECT_EQ(closed.error().code(), nsh::error_code::closed);
        EXPECT_EQ(counted::alive, baseline);

        ::testing::internal::CaptureStderr();
        auto again = nsh::testing::run_in_memory(
            [] -> nsh::view {
                return nsh::view()
                    .child(nsh::text("second run"))
                    .child(nsh::text([] -> std::expected<std::string, rei::error> {
                        return std::unexpected(
                            rei::error{std::make_error_code(std::errc::io_error), "again"});
                    }))
                    .on_layout([] -> std::expected<void, rei::error> { return nsh::quit(); });
            },
            20, 4);
        auto temporary = ::testing::internal::GetCapturedStderr();

        ASSERT_TRUE(again) << again.error();
        EXPECT_NE(again->find("second run"), std::string::npos) << *again;
        auto marker = temporary.find(" lines logged to ");
        ASSERT_NE(marker, std::string::npos) << temporary;
        auto default_file =
            std::filesystem::path{temporary.substr(marker + 17, temporary.find('\n', marker) - marker - 17)};
        EXPECT_TRUE(default_file.filename().string().starts_with("rei-nsh-")) << default_file;
        EXPECT_NE(contents(default_file).find("again"), std::string::npos) << default_file;
        std::filesystem::remove(default_file);
    }

    TEST(nsh_app, a_message_handler_replaces_the_log_file_and_leaves_it_what_it_cannot_take) {
        if constexpr (!in_terminal) {
            GTEST_SKIP() << "this build has no terminal backend";
        }

        auto baseline = counted::alive.load();
        auto root = [] -> nsh::view {
            return nsh::view()
                .tw("no-class-for-the-handler")
                .child(nsh::text([] -> std::expected<std::string, rei::error> {
                    return std::unexpected(rei::error{nsh::error_code::failed, "a binding gave up"});
                }))
                .on_layout([] -> std::expected<void, rei::error> { return nsh::quit(); });
        };

        auto heard = std::vector<std::pair<nsh::message_level, std::string>>{};
        auto has_heard = [&](nsh::message_level level, std::string_view text) -> bool {
            return std::ranges::any_of(heard, [&](const auto& said) -> bool {
                return said.first == level && said.second.contains(text);
            });
        };

        ::testing::internal::CaptureStderr();
        auto shown = nsh::testing::run_in_memory(
            root, 20, 4, {.on_message = [&heard, held = counted{}](const nsh::message& said) -> void {
                heard.emplace_back(said.level, said.text);
            }});
        auto named = ::testing::internal::GetCapturedStderr();

        ASSERT_TRUE(shown) << shown.error();
        EXPECT_TRUE(has_heard(nsh::message_level::warning, "unknown classes: no-class-for-the-handler"));
        EXPECT_TRUE(has_heard(nsh::message_level::error, "a binding gave up"));
        EXPECT_EQ(named.find(" lines logged to "), std::string::npos) << named;
        EXPECT_EQ(counted::alive, baseline);

        auto log_file = std::filesystem::path{::testing::TempDir()} / "nsh_app_messages.log";
        std::filesystem::remove(log_file);
        heard.clear();
        shown = nsh::testing::run_in_memory(
            root, 20, 4,
            {
                .log_file = log_file,
                .on_message = [&heard](const nsh::message& said) -> void {
                    heard.emplace_back(said.level, said.text);
                    constexpr auto nested = std::string_view{"said while the handler runs"};
                    rei_nsh_log_failure({.data = nested.data(), .size = nested.size()});
                    throw std::runtime_error("the handler gave up");
                },
            });
        ASSERT_TRUE(shown) << shown.error();
        EXPECT_FALSE(has_heard(nsh::message_level::error, "said while the handler runs"));

        auto logged = contents(log_file);
        for (const auto* line : {"a binding gave up", "said while the handler runs", "the handler gave up"}) {
            EXPECT_NE(logged.find(line), std::string::npos) << line << " is not in " << logged;
        }
        std::filesystem::remove(log_file);
    }

    TEST(nsh_app, a_run_that_cannot_start_frees_its_root_and_says_why) {
        auto baseline = counted::alive.load();
        auto ran = std::atomic<bool>{false};
        auto when_terminating = std::get_terminate();

        if constexpr (backend == built_backend::none || in_terminal) {
            auto refused = nsh::run_app([&ran, held = counted{}] -> nsh::text {
                ran = true;
                return nsh::text("never");
            });
            ASSERT_FALSE(refused);
            EXPECT_FALSE(ran);
            EXPECT_EQ(counted::alive, baseline);
            EXPECT_EQ(std::get_terminate(), when_terminating);
            if constexpr (in_terminal) {
                EXPECT_EQ(refused.error().code(), nsh::error_code::platform);
                EXPECT_NE(refused.error().detail().find("terminal"), std::string::npos) << refused.error();
            } else {
                EXPECT_EQ(refused.error().code(), nsh::error_code::no_backend);
                EXPECT_NE(refused.error().detail().find("--@rei//rei/nsh:backend"), std::string::npos)
                    << refused.error();
            }
        }

        if constexpr (!in_terminal) {
            auto memory = nsh::testing::run_in_memory(
                [&ran, held = counted{}] -> nsh::text {
                    ran = true;
                    return nsh::text("never");
                },
                20, 4);
            ASSERT_FALSE(memory);
            EXPECT_EQ(memory.error().code(), nsh::error_code::no_backend);
            EXPECT_NE(memory.error().detail().find("--@rei//rei/nsh:backend"), std::string::npos)
                << memory.error();
            EXPECT_FALSE(ran);
            EXPECT_EQ(counted::alive, baseline);
        }

        {
            auto given = nsh::root{[held = counted{}] -> nsh::view { return {}; }};
            auto taken = std::move(given);
            auto empty = nsh::run_app(std::move(given));
            ASSERT_FALSE(empty);
            EXPECT_EQ(empty.error().code(), nsh::error_code::failed);
            EXPECT_EQ(counted::alive, baseline + 1);

            auto other = nsh::root{[held = counted{}] -> nsh::view { return {}; }};
            taken = std::move(other);
        }
        EXPECT_EQ(counted::alive, baseline);

        auto outside = nsh::quit();
        ASSERT_FALSE(outside);
        EXPECT_EQ(outside.error().code(), nsh::error_code::off_engine_thread);

        auto inside = std::optional<std::expected<void, rei::error>>{};
        auto app = nsh::testing::headless::start([&inside] -> nsh::view {
            return nsh::view()
                .on_press([&inside] -> void {
                    inside = nsh::run_app([held = counted{}] -> nsh::view { return {}; });
                })
                .child(nsh::text("run"));
        });
        ASSERT_TRUE(app) << app.error();

        auto step = app->wait_for("run");
        ASSERT_TRUE(step) << step.error();
        step = app->press("run");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(inside);
        ASSERT_FALSE(*inside);
        EXPECT_EQ(inside->error().code(), nsh::error_code::on_engine_thread);
        EXPECT_EQ(counted::alive, baseline);
    }

    TEST(nsh_app, a_run_is_refused_before_the_platform_when_its_options_or_thread_cannot_work) {
        auto baseline = counted::alive.load();
        auto ran = std::atomic<bool>{false};
        auto refusal = [&](const nsh::app_options& options) -> std::expected<void, rei::error> {
            return nsh::run_app(
                [&ran, held = counted{}] -> nsh::text {
                    ran = true;
                    return nsh::text("never");
                },
                options);
        };

        auto unusable = std::array{
            nsh::size{.width = 0.0F, .height = 300.0F},
            nsh::size{.width = 400.0F, .height = 0.5F},
            nsh::size{.width = 400.0F, .height = std::numeric_limits<float>::infinity()},
            nsh::size{.width = std::numeric_limits<float>::quiet_NaN(), .height = 300.0F},
        };
        for (const auto& size : unusable) {
            auto refused = refusal({.size = size});
            ASSERT_FALSE(refused);
            EXPECT_EQ(refused.error().code(), std::make_error_code(std::errc::invalid_argument));
            EXPECT_EQ(counted::alive, baseline);

            auto memory = nsh::testing::run_in_memory(
                [&ran, held = counted{}] -> nsh::text {
                    ran = true;
                    return nsh::text("never");
                },
                20, 4, {.size = size});
            ASSERT_FALSE(memory);
            EXPECT_EQ(memory.error().code(), std::make_error_code(std::errc::invalid_argument));
            EXPECT_EQ(counted::alive, baseline);
        }

        if constexpr (keeps_the_main_thread) {
            auto elsewhere = std::optional<std::expected<void, rei::error>>{};
            std::thread{[&] -> void { elsewhere = refusal({.title = "elsewhere"}); }}.join();
            ASSERT_TRUE(elsewhere);
            ASSERT_FALSE(*elsewhere);
            EXPECT_EQ(elsewhere->error().code(), nsh::error_code::not_main_thread);
            EXPECT_EQ(counted::alive, baseline);
        }

        if constexpr (backend == built_backend::gtk) {
            auto unnamed = refusal({.app_id = "not an app id"});
            ASSERT_FALSE(unnamed);
            EXPECT_EQ(unnamed.error().code(), nsh::error_code::platform);
            EXPECT_NE(unnamed.error().detail().find("`not an app id`"), std::string::npos) << unnamed.error();
            EXPECT_EQ(counted::alive, baseline);
        }

        EXPECT_FALSE(ran);
    }

    TEST(nsh_app, posts_run_on_the_engine_thread_until_their_dispatcher_closes) {
        auto baseline = counted::alive.load();
        auto made = std::optional<nsh::dispatcher>{};
        auto label = std::optional<nsh::signal<std::string>>{};
        auto engine = std::thread::id{};
        auto inside = std::optional<std::expected<void, rei::error>>{};
        auto branched = std::optional<nsh::dispatcher>{};

        auto app = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start([&, held = counted{}] -> nsh::view {
            auto shown = nsh::signal<std::string>{"waiting"};
            auto branch = nsh::signal{true};
            auto posting = nsh::dispatcher{};
            auto token = counted{};
            made = posting;
            label = shown;
            engine = std::this_thread::get_id();

            return nsh::view()
                .child(nsh::text(shown))
                .child(nsh::when(branch,
                                 [&branched] -> nsh::text {
                                     branched = nsh::dispatcher{};
                                     return nsh::text("branch");
                                 }))
                .child(
                    nsh::view()
                        .on_press([branch] -> std::expected<void, rei::error> { return branch.set(false); })
                        .child(nsh::text("drop")))
                .child(nsh::view()
                           .on_press([=, &inside] -> void {
                               inside = posting.post([shown, token] -> std::expected<void, rei::error> {
                                   return shown.set("inside");
                               });
                           })
                           .child(nsh::text("post")));
        });
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));

        auto step = app->wait_for("waiting");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(made && label);

        auto ran_on = std::thread::id{};
        auto worker = std::thread::id{};
        auto posted = std::expected<void, rei::error>{};
        std::thread{[&] -> void {
            worker = std::this_thread::get_id();
            posted =
                made->post([shown = *label, &ran_on, held = counted{}] -> std::expected<void, rei::error> {
                    ran_on = std::this_thread::get_id();
                    return shown.set("posted");
                });
        }}.join();
        ASSERT_TRUE(posted) << posted.error();

        step = app->wait_for("posted");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(ran_on, engine);
        EXPECT_NE(ran_on, worker);

        step = app->press("post");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(inside);
        EXPECT_TRUE(*inside) << inside->error();
        step = app->wait_for("inside");
        ASSERT_TRUE(step) << step.error();

        auto failing = made->post([] -> std::expected<void, rei::error> {
            return std::unexpected(rei::error{std::make_error_code(std::errc::invalid_argument), "refused"});
        });
        ASSERT_TRUE(failing) << failing.error();
        auto after = made->post(
            [shown = *label] -> std::expected<void, rei::error> { return shown.set("after a failure"); });
        ASSERT_TRUE(after) << after.error();

        step = app->wait_for("after a failure");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), std::make_error_code(std::errc::invalid_argument));
        EXPECT_EQ(step.error().detail(), "refused");
        step = app->shows("after a failure");
        EXPECT_TRUE(step) << step.error();
        EXPECT_EQ(counted::alive, baseline + 2);

        step = app->press("drop");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(branched);
        auto dropped = branched->post([held = counted{}] -> void {});
        ASSERT_FALSE(dropped);
        EXPECT_EQ(dropped.error().code(), nsh::error_code::closed);

        auto outside = nsh::dispatcher{};
        auto unmade = outside.post([held = counted{}] -> void {});
        ASSERT_FALSE(unmade);
        EXPECT_EQ(unmade.error().code(), nsh::error_code::off_engine_thread);
        EXPECT_EQ(unmade.error().detail(), "when it was made");
        EXPECT_EQ(counted::alive, baseline + 2);

        app.reset();
        EXPECT_EQ(counted::alive, baseline);

        auto closed = made->post([held = counted{}] -> void {});
        ASSERT_FALSE(closed);
        EXPECT_EQ(closed.error().code(), nsh::error_code::closed);
        EXPECT_EQ(counted::alive, baseline);
    }

    TEST(nsh_app, main_turns_a_refusal_into_a_log_line_and_an_exit_status) {
        auto unusable = nsh::app_options{.size = nsh::size{.width = 0.0F, .height = 0.0F}};

        ::testing::internal::CaptureStderr();
        auto status =
            detail::main_status(nsh::app{.root = [] -> nsh::view { return {}; }, .options = unusable});
        auto said = ::testing::internal::GetCapturedStderr();
        auto expected = nsh::run_app([] -> nsh::view { return {}; }, unusable);

        EXPECT_EQ(status, EXIT_FAILURE);
        ASSERT_FALSE(expected);
        EXPECT_EQ(said, "rei::nsh: " + detail::failure_text(expected.error()) + "\n");
    }
} // namespace rei::nsh::tests
