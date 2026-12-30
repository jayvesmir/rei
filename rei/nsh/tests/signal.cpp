#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/nsh/nsh.hpp"
#include "rei/nsh/testing.hpp"

namespace rei::nsh::tests {
    static_assert(std::is_trivially_copy_constructible_v<nsh::signal<std::string>> &&
                  std::is_trivially_destructible_v<nsh::signal<std::string>> &&
                  std::is_trivially_copy_constructible_v<nsh::computed<std::string>> &&
                  std::is_trivially_destructible_v<nsh::computed<std::string>>);

    struct opaque {
        std::int32_t value;
    };

    struct opaque_list {
        std::vector<opaque> items;

        [[nodiscard]] auto begin() const -> std::vector<opaque>::const_iterator { return items.begin(); }
        [[nodiscard]] auto end() const -> std::vector<opaque>::const_iterator { return items.end(); }

        auto operator==(const opaque_list& other) const -> bool { return items.size() == other.items.size(); }
    };

    static_assert(detail::is_comparable<opaque_list> &&
                  detail::is_comparable<std::map<std::string, std::vector<std::int32_t>>> &&
                  detail::is_comparable<std::filesystem::path> &&
                  !detail::is_comparable<std::map<std::string, opaque>> &&
                  !detail::is_comparable<std::array<opaque, 2>> &&
                  !detail::is_comparable<std::optional<std::vector<std::vector<opaque>>>>);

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
    };

    class fragile {
      private:
      public:
        auto operator==([[maybe_unused]] const fragile& other) const -> bool {
            throw std::runtime_error("unequal");
        }
    };

    template <yields<void> Listener> auto pressable(std::string_view label, Listener listener) -> nsh::view {
        return nsh::view().on_press(std::move(listener)).child(nsh::text(label));
    }

    TEST(nsh_signal, a_write_notifies_only_what_it_changed) {
        auto name_runs = std::atomic<std::int32_t>{0};
        auto length_runs = std::atomic<std::int32_t>{0};
        auto length_reads = std::atomic<std::int32_t>{0};
        auto opaque_runs = std::atomic<std::int32_t>{0};
        auto copied_runs = std::atomic<std::int32_t>{0};
        auto fragile_runs = std::atomic<std::int32_t>{0};
        auto mirror_runs = std::atomic<std::int32_t>{0};
        auto thrown = std::optional<std::expected<std::int32_t, rei::error>>{};

        auto app = nsh::testing::headless::start([&] -> nsh::view {
            auto name = nsh::signal<std::string>{"a"};
            auto length = nsh::computed{[=, &length_runs] -> std::expected<std::size_t, rei::error> {
                length_runs++;
                return name.with([](const std::string& value) -> std::size_t { return value.size(); });
            }};
            auto plain = nsh::signal{opaque{1}};
            auto mirror = nsh::signal<std::size_t>{0};
            auto copied = nsh::computed{[=] -> std::expected<opaque, rei::error> { return plain.get(); }};
            auto shaky = nsh::signal{fragile{}};

            auto watched = nsh::effect([=, &name_runs] -> std::expected<void, rei::error> {
                name_runs++;
                return name.with([](const std::string&) -> void {});
            });
            EXPECT_TRUE(watched) << watched.error();
            watched = nsh::effect([=, &length_reads] -> std::expected<void, rei::error> {
                length_reads++;
                return length.with([](std::size_t) -> void {});
            });
            EXPECT_TRUE(watched) << watched.error();
            watched = nsh::effect([=, &opaque_runs] -> std::expected<void, rei::error> {
                opaque_runs++;
                return plain.with([](const opaque&) -> void {});
            });
            EXPECT_TRUE(watched) << watched.error();
            watched = nsh::effect([=, &copied_runs] -> std::expected<void, rei::error> {
                copied_runs++;
                return copied.with([](const opaque&) -> void {});
            });
            EXPECT_TRUE(watched) << watched.error();
            watched = nsh::effect([=, &fragile_runs] -> std::expected<void, rei::error> {
                fragile_runs++;
                return shaky.with([](const fragile&) -> void {});
            });
            EXPECT_TRUE(watched) << watched.error();
            watched = nsh::effect([=, &mirror_runs] -> std::expected<void, rei::error> {
                mirror_runs++;
                return name.with([](const std::string& value) -> std::size_t { return value.size(); })
                    .and_then([=](std::size_t size) -> std::expected<void, rei::error> {
                        return mirror.update([size](std::size_t& value) -> void { value = size; });
                    });
            });
            EXPECT_TRUE(watched) << watched.error();

            return nsh::view()
                .child(pressable("poke", [=] -> std::expected<void, rei::error> { return mirror.set(99); }))
                .child(pressable("same", [=] -> std::expected<void, rei::error> { return name.set("a"); }))
                .child(pressable("grow", [=] -> std::expected<void, rei::error> { return name.set("b"); }))
                .child(
                    pressable("longer", [=] -> std::expected<void, rei::error> { return name.set("ccc"); }))
                .child(pressable("touch",
                                 [=] -> std::expected<void, rei::error> { return plain.set(opaque{1}); }))
                .child(pressable("shake",
                                 [=, &thrown] -> std::expected<void, rei::error> {
                                     thrown = name.with([](const std::string&) -> std::int32_t {
                                         throw std::runtime_error("read");
                                     });
                                     return shaky.set(fragile{});
                                 }))
                .child(pressable("unchanged",
                                 [=] -> std::expected<void, rei::error> {
                                     return name.update([](std::string&) -> void {});
                                 }))
                .child(pressable("refused", [=] -> std::expected<void, rei::error> {
                    return name.update([](std::string& value) -> std::expected<void, rei::error> {
                        value = "refused";
                        return std::unexpected(
                            rei::error{std::make_error_code(std::errc::invalid_argument), "no"});
                    });
                }));
        });
        ASSERT_TRUE(app) << app.error();

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(name_runs, 1);
        EXPECT_EQ(length_runs, 1);
        EXPECT_EQ(length_reads, 1);
        EXPECT_EQ(opaque_runs, 1);
        EXPECT_EQ(copied_runs, 1);
        EXPECT_EQ(fragile_runs, 1);
        EXPECT_EQ(mirror_runs, 1);

        step = app->press("poke");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(mirror_runs, 1);

        step = app->press("same");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(name_runs, 1);
        EXPECT_EQ(length_runs, 1);

        step = app->press("grow");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(name_runs, 2);
        EXPECT_EQ(length_runs, 2);
        EXPECT_EQ(length_reads, 1);

        step = app->press("longer");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(name_runs, 3);
        EXPECT_EQ(length_runs, 3);
        EXPECT_EQ(length_reads, 2);

        step = app->press("touch");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(opaque_runs, 2);
        EXPECT_EQ(copied_runs, 2);

        step = app->press("shake");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), nsh::error_code::exception);
        EXPECT_EQ(fragile_runs, 2);
        ASSERT_TRUE(thrown && !*thrown);
        EXPECT_EQ(thrown->error().code(), nsh::error_code::exception);

        step = app->press("unchanged");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(name_runs, 3);

        step = app->press("refused");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), std::make_error_code(std::errc::invalid_argument));
        EXPECT_EQ(step.error().detail(), "no");
        EXPECT_EQ(name_runs, 3);
        EXPECT_EQ(length_runs, 3);
    }

    TEST(nsh_signal, a_list_whose_items_have_no_equality_always_notifies) {
        auto list_runs = std::atomic<std::int32_t>{0};
        auto copied_runs = std::atomic<std::int32_t>{0};

        auto app = nsh::testing::headless::start([&] -> nsh::view {
            auto list = nsh::signal{std::vector{opaque{1}}};
            auto copied = nsh::computed{
                [=] -> std::expected<std::vector<opaque>, rei::error> { return list.get(); },
            };

            auto watched = nsh::effect([=, &list_runs] -> std::expected<void, rei::error> {
                list_runs++;
                return list.with([](const std::vector<opaque>&) -> void {});
            });
            EXPECT_TRUE(watched) << watched.error();
            watched = nsh::effect([=, &copied_runs] -> std::expected<void, rei::error> {
                copied_runs++;
                return copied.with([](const std::vector<opaque>&) -> void {});
            });
            EXPECT_TRUE(watched) << watched.error();

            return pressable(
                "same", [=] -> std::expected<void, rei::error> { return list.set(std::vector{opaque{1}}); });
        });
        ASSERT_TRUE(app) << app.error();

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(list_runs, 1);
        EXPECT_EQ(copied_runs, 1);

        step = app->press("same");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(list_runs, 2);
        EXPECT_EQ(copied_runs, 2);
    }

    TEST(nsh_signal, a_failed_compute_is_the_memo_value_until_its_inputs_change) {
        auto computes = std::atomic<std::int32_t>{0};
        auto reads = std::atomic<std::int32_t>{0};
        auto combined = std::atomic<std::int32_t>{0};
        auto seen = std::optional<std::expected<std::int32_t, rei::error>>{};
        auto pressed = std::optional<std::expected<std::int32_t, rei::error>>{};
        auto both = std::optional<std::expected<std::int32_t, rei::error>>{};
        auto all = std::optional<std::expected<std::int32_t, rei::error>>{};

        auto app = nsh::testing::headless::start([&] -> nsh::view {
            auto input = nsh::signal{-1};
            auto doubled = nsh::computed{[=, &computes] -> std::expected<std::int32_t, rei::error> {
                computes++;
                return input.get().and_then(
                    [](std::int32_t value) -> std::expected<std::int32_t, rei::error> {
                        if (value < -9) {
                            return std::unexpected(rei::error{
                                std::make_error_code(std::errc::invalid_argument), "far negative"});
                        }
                        if (value < 0) {
                            return std::unexpected(
                                rei::error{std::make_error_code(std::errc::invalid_argument), "negative"});
                        }

                        return value * 2;
                    });
            }};
            auto refusing = nsh::computed{[] -> std::expected<std::int32_t, rei::error> {
                return std::unexpected(rei::error{std::make_error_code(std::errc::io_error), "always"});
            }};

            auto watched = nsh::effect([=, &reads, &seen] -> void {
                reads++;
                seen = doubled.get();
            });
            EXPECT_TRUE(watched) << watched.error();

            auto read_together = [=, &combined, &both, &all] -> void {
                auto sum = [&combined](std::int32_t raw, std::int32_t twice) -> std::int32_t {
                    combined++;
                    return (raw * 10) + twice;
                };
                both = nsh::with(sum, input, doubled);
                all = nsh::with([&sum](std::int32_t raw, std::int32_t twice,
                                       std::int32_t) -> std::int32_t { return sum(raw, twice); },
                                input, doubled, refusing);
            };

            return nsh::view()
                .child(pressable("read", [=, &pressed] -> void { pressed = doubled.get(); }))
                .child(pressable("together", read_together))
                .child(pressable("still negative",
                                 [=] -> std::expected<void, rei::error> { return input.set(-2); }))
                .child(pressable("far", [=] -> std::expected<void, rei::error> { return input.set(-20); }))
                .child(pressable("fix", [=] -> std::expected<void, rei::error> { return input.set(3); }));
        });
        ASSERT_TRUE(app) << app.error();

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(seen && !*seen);
        EXPECT_EQ(seen->error().code(), std::make_error_code(std::errc::invalid_argument));
        EXPECT_EQ(seen->error().detail(), "negative");

        step = app->press("read");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(pressed && !*pressed);
        EXPECT_EQ(pressed->error().code(), std::make_error_code(std::errc::invalid_argument));
        EXPECT_EQ(pressed->error().detail(), "negative");
        EXPECT_EQ(computes, 1);

        step = app->press("together");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(both && !*both && all && !*all);
        EXPECT_EQ(both->error().detail(), "negative");
        EXPECT_EQ(all->error().detail(), "negative");
        EXPECT_EQ(combined, 0);

        step = app->press("still negative");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(computes, 2);
        EXPECT_EQ(reads, 1);

        step = app->press("far");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(computes, 3);
        EXPECT_EQ(reads, 2);
        ASSERT_TRUE(seen && !*seen);
        EXPECT_EQ(seen->error().detail(), "far negative");

        step = app->press("fix");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(computes, 4);
        EXPECT_EQ(reads, 3);
        ASSERT_TRUE(seen && *seen) << seen->error();
        EXPECT_EQ(**seen, 6);

        step = app->press("together");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(both && *both) << both->error();
        EXPECT_EQ(**both, 36);
        ASSERT_TRUE(all && !*all);
        EXPECT_EQ(all->error().detail(), "always");
        EXPECT_EQ(combined, 1);
    }

    TEST(nsh_signal, batch_notifies_once_after_it_and_untracked_reads_subscribe_nothing) {
        auto sums = std::atomic<std::int32_t>{0};
        auto during = std::atomic<std::int32_t>{-1};
        auto hidden_runs = std::atomic<std::int32_t>{0};
        auto refused = std::optional<std::expected<void, rei::error>>{};

        auto app = nsh::testing::headless::start([&] -> nsh::view {
            auto first = nsh::signal{0};
            auto second = nsh::signal{0};
            auto quiet = nsh::signal{0};
            auto loud = nsh::signal{0};

            auto watched = nsh::effect([=, &sums] -> std::expected<void, rei::error> {
                sums++;
                return nsh::with([](std::int32_t, std::int32_t) -> void {}, first, second);
            });
            EXPECT_TRUE(watched) << watched.error();
            watched = nsh::effect([=, &hidden_runs] -> std::expected<void, rei::error> {
                hidden_runs++;
                return quiet.get_untracked()
                    .and_then([=](std::int32_t) -> std::expected<std::int32_t, rei::error> {
                        return nsh::untracked(
                            [=] -> std::expected<std::int32_t, rei::error> { return first.get(); });
                    })
                    .and_then(
                        [=](std::int32_t) -> std::expected<std::int32_t, rei::error> { return loud.get(); })
                    .transform([](std::int32_t) -> void {});
            });
            EXPECT_TRUE(watched) << watched.error();

            return nsh::view()
                .child(pressable(
                    "both",
                    [=, &sums, &during] -> std::expected<void, rei::error> {
                        return nsh::batch([=, &sums, &during] -> std::expected<void, rei::error> {
                            return first.set(1)
                                .and_then([=] -> std::expected<void, rei::error> { return second.set(1); })
                                .transform([&] -> void { during = sums.load(); });
                        });
                    }))
                .child(pressable("refused",
                                 [&refused] -> void {
                                     refused = nsh::batch([] -> std::expected<void, rei::error> {
                                         return std::unexpected(
                                             rei::error{std::make_error_code(std::errc::io_error), "batch"});
                                     });
                                 }))
                .child(pressable("quiet",
                                 [=] -> std::expected<void, rei::error> {
                                     return quiet.set(1).and_then(
                                         [=] -> std::expected<void, rei::error> { return first.set(2); });
                                 }))
                .child(pressable("loud", [=] -> std::expected<void, rei::error> { return loud.set(1); }));
        });
        ASSERT_TRUE(app) << app.error();

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(sums, 1);
        EXPECT_EQ(hidden_runs, 1);

        step = app->press("both");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(during, 1);
        EXPECT_EQ(sums, 2);

        step = app->press("refused");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(refused && !*refused);
        EXPECT_EQ(refused->error().detail(), "batch");

        step = app->press("quiet");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(hidden_runs, 1);
        EXPECT_EQ(sums, 3);

        step = app->press("loud");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(hidden_runs, 2);
    }

    TEST(nsh_signal, effects_report_failures_as_callbacks_and_cleanups_run_before_a_rerun) {
        auto baseline = counted::alive.load();
        auto made_failing = std::optional<std::expected<void, rei::error>>{};
        auto made_late = std::optional<std::expected<void, rei::error>>{};
        auto cleanups = std::atomic<std::int32_t>{0};
        auto in_cleanup = std::optional<std::expected<std::int32_t, rei::error>>{};

        auto app = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start([&] -> nsh::view {
            auto round = nsh::signal{0};

            made_failing = nsh::effect([] -> std::expected<void, rei::error> {
                return std::unexpected(rei::error{std::make_error_code(std::errc::io_error), "first run"});
            });
            auto watched = nsh::effect([=, &cleanups, &in_cleanup] -> std::expected<void, rei::error> {
                return round.get().and_then(
                    [&cleanups, &in_cleanup](std::int32_t current) -> std::expected<void, rei::error> {
                        auto inner = nsh::signal{current};
                        return nsh::cleanup([&cleanups, &in_cleanup, inner, kept = counted{1}] -> void {
                            cleanups++;
                            in_cleanup = inner.get();
                        });
                    });
            });
            EXPECT_TRUE(watched) << watched.error();

            return nsh::view()
                .child(pressable("next",
                                 [=] -> std::expected<void, rei::error> {
                                     return round.update([](std::int32_t& value) -> void { value++; });
                                 }))
                .child(pressable("late", [&made_late] -> void {
                    made_late = nsh::effect([] -> std::expected<void, rei::error> {
                        return std::unexpected(rei::error{std::make_error_code(std::errc::io_error), "late"});
                    });
                }));
        });
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));

        auto step = app->first_render();
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().detail(), "first run");
        ASSERT_TRUE(made_failing);
        EXPECT_TRUE(*made_failing) << made_failing->error();
        EXPECT_EQ(counted::alive, baseline + 1);

        step = app->press("next");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(cleanups, 1);
        EXPECT_EQ(counted::alive, baseline + 1);
        ASSERT_TRUE(in_cleanup && !*in_cleanup);
        EXPECT_EQ(in_cleanup->error().code(), nsh::error_code::disposed);

        step = app->press("late");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().detail(), "late");
        ASSERT_TRUE(made_late);
        EXPECT_TRUE(*made_late) << made_late->error();

        app.reset();
        EXPECT_EQ(cleanups, 1);
        EXPECT_EQ(counted::alive, baseline);
    }

    TEST(nsh_signal, a_value_lives_as_long_as_its_owner) {
        auto baseline = counted::alive.load();
        auto latest = std::optional<nsh::signal<counted>>{};
        auto previous = std::optional<nsh::signal<counted>>{};
        auto stale_read = std::optional<std::expected<counted, rei::error>>{};
        auto stale_write = std::optional<std::expected<void, rei::error>>{};
        auto unmade_read = std::optional<std::expected<counted, rei::error>>{};

        auto unmade = nsh::signal{counted{5}};
        EXPECT_EQ(counted::alive, baseline);

        auto outside = std::array{
            nsh::effect([] -> void {}),
            nsh::cleanup([] -> void {}),
            nsh::batch([] -> void {}),
            nsh::untracked([] -> void {}),
            nsh::computed{[] -> std::int32_t { return 1; }}.get().transform([](std::int32_t) -> void {}),
        };
        for (const auto& refused : outside) {
            ASSERT_FALSE(refused);
            EXPECT_EQ(refused.error().code(), nsh::error_code::off_engine_thread);
        }

        auto app = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start([&] -> nsh::view {
            auto round = nsh::signal{0};
            auto made = nsh::effect([=, &latest, &previous] -> std::expected<void, rei::error> {
                return round.get().transform([&](std::int32_t current) -> void {
                    previous = latest;
                    latest = nsh::signal{counted{current}};
                });
            });
            EXPECT_TRUE(made) << made.error();

            return nsh::view()
                .child(pressable("next",
                                 [=] -> std::expected<void, rei::error> {
                                     return round.update([](std::int32_t& value) -> void { value++; });
                                 }))
                .child(pressable("same",
                                 [&] -> std::expected<void, rei::error> { return latest->set(counted{1}); }))
                .child(pressable("stale",
                                 [&] -> void {
                                     stale_read = previous->get();
                                     stale_write = previous->set(counted{7});
                                 }))
                .child(pressable("unmade", [&] -> void { unmade_read = unmade.get(); }));
        });
        ASSERT_TRUE(started) << started.error();
        app.emplace(*std::move(started));

        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(counted::alive, baseline + 1);

        step = app->press("next");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(counted::alive, baseline + 1);
        auto current = latest->get();
        ASSERT_FALSE(current);
        EXPECT_EQ(current.error().code(), nsh::error_code::off_engine_thread);

        step = app->press("same");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(counted::alive, baseline + 1);

        step = app->press("stale");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(stale_read && stale_write);
        ASSERT_FALSE(*stale_read);
        EXPECT_EQ(stale_read->error().code(), nsh::error_code::disposed);
        ASSERT_FALSE(*stale_write);
        EXPECT_EQ(stale_write->error().code(), nsh::error_code::disposed);
        EXPECT_EQ(counted::alive, baseline + 1);

        step = app->press("unmade");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(unmade_read && !*unmade_read);
        EXPECT_EQ(unmade_read->error().code(), nsh::error_code::off_engine_thread);
        EXPECT_EQ(unmade_read->error().detail(), "when it was made");

        app.reset();
        EXPECT_EQ(counted::alive, baseline);
    }

    TEST(nsh_signal, a_handle_reads_only_in_the_app_that_made_it) {
        auto made = std::optional<nsh::signal<std::int32_t>>{};
        auto foreign = std::optional<std::expected<std::int32_t, rei::error>>{};

        auto first = nsh::testing::headless::start([&] -> nsh::text {
            made = nsh::signal{1};
            return nsh::text("first");
        });
        ASSERT_TRUE(first) << first.error();
        auto step = first->first_render();
        ASSERT_TRUE(step) << step.error();

        auto second = nsh::testing::headless::start([&] -> nsh::view {
            auto own = nsh::signal{2};
            return pressable("read", [&, own] -> std::expected<void, rei::error> {
                foreign = made->get();
                return own.get().transform([](std::int32_t) -> void {});
            });
        });
        ASSERT_TRUE(second) << second.error();
        step = second->wait_for("read");
        ASSERT_TRUE(step) << step.error();
        step = second->press("read");
        ASSERT_TRUE(step) << step.error();

        ASSERT_TRUE(foreign);
        ASSERT_FALSE(*foreign) << **foreign;
        EXPECT_EQ(foreign->error().code(), nsh::error_code::disposed);
    }
} // namespace rei::nsh::tests
