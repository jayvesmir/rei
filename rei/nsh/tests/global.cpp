#include <atomic>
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
        template <yields<void> Listener>
        auto pressable(std::string_view label, Listener listener) -> nsh::view {
            return nsh::view().on_press(std::move(listener)).child(nsh::text(label));
        }

        struct apples {
            std::int32_t count = 0;

            auto operator==(const apples&) const -> bool = default;
        };

        struct pears {
            std::int32_t count = 0;
        };

        class counted {
          private:
          public:
            static inline auto alive = std::atomic<std::int32_t>{0};
            static inline auto defaulted = std::atomic<std::int32_t>{0};

            std::int32_t value = 0;

            counted() {
                alive++;
                defaulted++;
            }
            counted(const counted& other) : value(other.value) { alive++; }
            counted(counted&& other) noexcept : value(other.value) { alive++; }
            ~counted() { alive--; }

            auto operator=(const counted&) -> counted& = default;
            auto operator=(counted&&) noexcept -> counted& = default;
        };

        auto value_of(const counted& held) -> std::int32_t {
            return held.value;
        }
    } // namespace

    TEST(nsh_global, a_global_starts_at_its_default_and_is_one_signal_per_type_that_every_write_notifies) {
        auto runs = std::atomic<std::int32_t>{0};

        auto app = nsh::testing::headless::start([&] -> nsh::view {
            auto made = nsh::effect([&] -> std::expected<void, rei::error> {
                return nsh::global<apples>().get().transform([&](const apples&) -> void { runs++; });
            });
            EXPECT_TRUE(made) << made.error();
            auto listed = nsh::signal<std::vector<std::int32_t>>{{}};
            EXPECT_EQ(listed.get_untracked(), std::vector<std::int32_t>{});

            return nsh::view()
                .child(nsh::text([] -> std::expected<std::string, rei::error> {
                    return nsh::with(
                        [](const apples& counted_apples, const pears& counted_pears) -> std::string {
                            return std::to_string(counted_apples.count) + " apples, " +
                                   std::to_string(counted_pears.count) + " pears";
                        },
                        nsh::global<apples>(), nsh::global<pears>());
                }))
                .child(pressable("add",
                                 [] -> std::expected<void, rei::error> {
                                     return nsh::global<apples>().update(
                                         [](apples& counted_apples) -> void { counted_apples.count++; });
                                 }))
                .child(pressable("same", [] -> std::expected<void, rei::error> {
                    auto kept = nsh::global<apples>();
                    return kept.get_untracked().and_then(
                        [&](apples current) -> std::expected<void, rei::error> { return kept.set(current); });
                }));
        });
        ASSERT_TRUE(app) << app.error();
        auto step = app->wait_for("0 apples, 0 pears");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(runs, 1);

        step = app->press("add");
        ASSERT_TRUE(step) << step.error();
        step = app->wait_for("1 apples, 0 pears");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(runs, 2);

        step = app->press("same");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(runs, 3);
    }

    TEST(nsh_global, each_app_keeps_its_own_globals_for_as_long_as_it_lives) {
        auto baseline = counted::alive.load();
        auto defaulted = counted::defaulted.load();
        auto first_kept = std::optional<nsh::signal<counted>>{};
        auto foreign = std::optional<std::expected<std::int32_t, rei::error>>{};
        auto own = std::optional<std::expected<std::int32_t, rei::error>>{};

        auto outside = nsh::global<counted>();
        EXPECT_EQ(counted::alive, baseline);
        EXPECT_EQ(counted::defaulted, defaulted);
        auto outside_read = outside.get();
        ASSERT_FALSE(outside_read);
        EXPECT_EQ(outside_read.error().code(), nsh::error_code::off_engine_thread);
        EXPECT_EQ(outside_read.error().detail(), "when it was made");

        auto first = std::optional<nsh::testing::headless>{};
        auto started = nsh::testing::headless::start([&] -> nsh::view {
            auto round = nsh::signal{0};
            auto made = nsh::effect([=, &first_kept] -> std::expected<void, rei::error> {
                return round.get().and_then([&](std::int32_t) -> std::expected<void, rei::error> {
                    first_kept = nsh::global<counted>();
                    return first_kept->update([](counted& held) -> void { held.value++; });
                });
            });
            EXPECT_TRUE(made) << made.error();

            return nsh::view()
                .child(nsh::text([] -> std::expected<std::string, rei::error> {
                    return nsh::global<counted>().get().transform([](const counted& held) -> std::string {
                        return "first " + std::to_string(held.value);
                    });
                }))
                .child(pressable("again", [=] -> std::expected<void, rei::error> {
                    return round.update([](std::int32_t& current) -> void { current++; });
                }));
        });
        ASSERT_TRUE(started) << started.error();
        first.emplace(*std::move(started));
        auto step = first->wait_for("first 1");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(counted::alive, baseline + 1);
        EXPECT_EQ(counted::defaulted, defaulted + 1);

        step = first->press("again");
        ASSERT_TRUE(step) << step.error();
        step = first->wait_for("first 2");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(counted::alive, baseline + 1);
        EXPECT_EQ(counted::defaulted, defaulted + 1);

        auto second = std::optional<nsh::testing::headless>{};
        started = nsh::testing::headless::start([&] -> nsh::view {
            return pressable("read", [&] -> void {
                foreign = first_kept->get().transform(value_of);
                own = nsh::global<counted>().get().transform(value_of);
            });
        });
        ASSERT_TRUE(started) << started.error();
        second.emplace(*std::move(started));
        step = second->wait_for("read");
        ASSERT_TRUE(step) << step.error();
        step = second->press("read");
        ASSERT_TRUE(step) << step.error();
        ASSERT_TRUE(foreign && own);
        ASSERT_FALSE(*foreign) << **foreign;
        EXPECT_EQ(foreign->error().code(), nsh::error_code::disposed);
        ASSERT_TRUE(*own) << own->error();
        EXPECT_EQ(**own, 0);
        EXPECT_EQ(counted::alive, baseline + 2);
        EXPECT_EQ(counted::defaulted, defaulted + 2);

        first.reset();
        EXPECT_EQ(counted::alive, baseline + 1);
        step = second->press("read");
        ASSERT_TRUE(step) << step.error();
        ASSERT_FALSE(*foreign) << **foreign;
        EXPECT_EQ(foreign->error().code(), nsh::error_code::disposed);

        second.reset();
        EXPECT_EQ(counted::alive, baseline);
    }
} // namespace rei::nsh::tests
