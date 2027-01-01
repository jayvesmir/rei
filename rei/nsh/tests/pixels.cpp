#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/nsh/nsh.hpp"
#include "rei/nsh/testing.hpp"

namespace rei::nsh::tests {
    namespace {
        auto filled(std::uint32_t width, std::uint32_t height) -> std::vector<std::byte> {
            return std::vector<std::byte>(std::size_t{width} * height * 4, std::byte{0x80});
        }

        template <typename Listener> auto pressable(std::string_view label, Listener listener) -> nsh::view {
            return nsh::view().on_press(std::move(listener)).child(nsh::text(label));
        }

        auto children_of(nsh::testing::headless& app, std::string_view selector)
            -> std::expected<std::vector<std::string>, rei::error> {
            return app.drawn(selector).transform(
                [](nsh::testing::drawn_view seen) -> std::vector<std::string> {
                    return std::move(seen.children);
                });
        }
    } // namespace

    TEST(nsh_pixels, pixels_refuse_what_they_cannot_fill_and_free_their_bytes_once) {
        constexpr auto widest = std::numeric_limits<std::uint32_t>::max();
        auto refused = std::array{
            nsh::pixels::make(0, 4, {}),
            nsh::pixels::make(2, 2, std::vector<std::byte>(15)),
            nsh::pixels::make(2, 2, std::vector<std::byte>(17)),
            nsh::pixels::make(widest, widest, std::vector<std::byte>(16)),
        };
        for (const auto& made : refused) {
            ASSERT_FALSE(made);
            EXPECT_EQ(made.error().code(), std::errc::invalid_argument);
        }

        auto picture = nsh::pixels::make(2, 2, tests::filled(2, 2));
        ASSERT_TRUE(picture) << picture.error();
        auto copy = *picture;
        EXPECT_EQ(copy, *picture);
        EXPECT_NE(copy, nsh::pixels::make(2, 2, tests::filled(2, 2)));

        auto bytes = tests::filled(2, 2);
        auto dropped = std::atomic<std::int32_t>{0};
        auto lent = [&](std::size_t size) -> rei_nsh_pixel_bytes {
            return rei_nsh_pixel_bytes{
                .data = bytes.data(),
                .size = size,
                .owner = &dropped,
                .drop = [](void* owner) noexcept -> void {
                    (*static_cast<std::atomic<std::int32_t>*>(owner))++;
                },
            };
        };
        auto made = std::optional<std::expected<detail::pixels_box, rei::error>>{};
        std::thread{[&] -> void {
            made = detail::make<detail::pixels_box>(rei_nsh_pixels_make, 2, 2, lent(bytes.size()));
        }}.join();
        ASSERT_TRUE(*made) << made->error();
        EXPECT_EQ(dropped.load(), 0);
        std::thread{[&] -> void { made.reset(); }}.join();
        EXPECT_EQ(dropped.load(), 1);

        auto unfilled = detail::make<detail::pixels_box>(rei_nsh_pixels_make, 2, 2, lent(bytes.size() - 1));
        ASSERT_FALSE(unfilled);
        EXPECT_EQ(unfilled.error().code(), nsh::error_code::failed);
        EXPECT_EQ(unfilled.error().detail(), "15 bytes do not fill a 2x2 RGBA picture");
        EXPECT_EQ(dropped.load(), 2);
    }

    TEST(nsh_pixels, an_image_shows_the_last_picture_set_and_hears_it_load) {
        auto pictures = std::array{
            nsh::pixels::make(2, 1, tests::filled(2, 1)),
            nsh::pixels::make(3, 1, tests::filled(3, 1)),
            nsh::pixels::make(4, 1, tests::filled(4, 1)),
        };
        for (const auto& made : pictures) {
            ASSERT_TRUE(made) << made.error();
        }

        auto width = 0.0F;
        auto heard = std::vector<std::pair<std::int32_t, std::int32_t>>{};
        auto app = nsh::testing::headless::start(
            [&] -> nsh::view {
                auto shown = nsh::signal<nsh::pixels>{*pictures[0]};
                return nsh::view()
                    .tw("items-start")
                    .child(nsh::text("caption"))
                    .child(
                        nsh::image(shown)
                            .on_layout([&width](const nsh::bounds& placed) -> void { width = placed.width; })
                            .on_load([&heard](const nsh::pixel_size& loaded) -> void {
                                heard.emplace_back(loaded.width, loaded.height);
                            }))
                    .child(tests::pressable("swap", [shown, &pictures] -> std::expected<void, rei::error> {
                        return shown.set(*pictures[1]).and_then([&] -> std::expected<void, rei::error> {
                            return shown.set(*pictures[2]);
                        });
                    }));
            },
            nsh::testing::clock::manual);
        ASSERT_TRUE(app) << app.error();
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        EXPECT_FLOAT_EQ(width, 2.0F);

        step = app->press("swap");
        ASSERT_TRUE(step) << step.error();
        EXPECT_FLOAT_EQ(width, 4.0F);
        EXPECT_TRUE(heard.empty());

        auto caption = app->drawn("caption");
        ASSERT_TRUE(caption && caption->parent) << (caption ? "no parent" : caption.error().detail());
        auto kids = tests::children_of(*app, *caption->parent);
        ASSERT_TRUE(kids) << kids.error();
        ASSERT_EQ(kids->size(), 3uz);
        step = app->load_image(kids->at(1), {.width = 8, .height = 2});
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(heard, (std::vector<std::pair<std::int32_t, std::int32_t>>{{8, 2}}));
    }

    TEST(nsh_pixels, a_steady_image_hands_its_filter_to_both_of_its_pictures) {
        auto app = nsh::testing::headless::start([] -> nsh::view {
            auto strong = nsh::signal{false};

            return nsh::view()
                .child(nsh::text("fixed"))
                .child(nsh::steady_image("red.png").tw("w-8 h-8").filter(nsh::blur(nsh::px(6.0F)),
                                                                         nsh::grayscale(1.0F)))
                .child(nsh::steady_image("red.png")
                           .filter([=] -> std::expected<std::vector<nsh::filter>, rei::error> {
                               return strong.get().transform([](bool now) -> std::vector<nsh::filter> {
                                   return {nsh::blur(nsh::px(now ? 20.0F : 2.0F))};
                               });
                           })
                           .tw("w-8 h-8"))
                .child(tests::pressable("strengthen",
                                        [=] -> std::expected<void, rei::error> { return strong.set(true); }));
        });
        ASSERT_TRUE(app) << app.error();
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        auto caption = app->drawn("fixed");
        ASSERT_TRUE(caption && caption->parent) << (caption ? "no parent" : caption.error().detail());
        auto outer = tests::children_of(*app, *caption->parent);
        ASSERT_TRUE(outer && outer->size() == 4uz);
        auto filters_of = [&](std::size_t steady) -> std::vector<std::vector<nsh::filter>> {
            auto found = std::vector<std::vector<nsh::filter>>{};
            auto frame = app->drawn(outer->at(steady));
            auto inner = tests::children_of(*app, outer->at(steady));
            if (!frame || !inner || inner->size() != 1uz) {
                return found;
            }

            found.push_back(frame->filters);
            auto images = tests::children_of(*app, inner->front());
            for (const auto& image : images.value_or(std::vector<std::string>{})) {
                auto seen = app->drawn(image);
                found.push_back(seen ? seen->filters : std::vector<nsh::filter>{});
            }

            return found;
        };
        auto same = [](const nsh::filter& left, const nsh::filter& right) -> bool {
            return left.kind == right.kind && left.amount == right.amount;
        };
        auto shows = [&](std::size_t steady, std::vector<nsh::filter> wanted) -> bool {
            auto found = filters_of(steady);
            return found.size() == 3uz && found.at(0).empty() &&
                   std::ranges::equal(found.at(1), wanted, same) &&
                   std::ranges::equal(found.at(2), wanted, same);
        };

        EXPECT_TRUE(shows(1uz, {nsh::blur(nsh::px(6.0F)), nsh::grayscale(1.0F)}));
        EXPECT_TRUE(shows(2uz, {nsh::blur(nsh::px(2.0F))}));
        step = app->press("strengthen");
        ASSERT_TRUE(step) << step.error();
        EXPECT_TRUE(shows(2uz, {nsh::blur(nsh::px(20.0F))}));
    }

    TEST(nsh_pixels, a_steady_image_shows_only_loaded_pictures_and_goes_on_to_the_newest) {
        auto said = std::vector<std::string>{};
        auto app = nsh::testing::headless::start(
            [&] -> nsh::view {
                auto source = nsh::signal<std::string>{"red.png"};
                auto showing = [source](std::string_view named) -> nsh::view {
                    return tests::pressable(named, [source, named] -> std::expected<void, rei::error> {
                        return source.set(std::string{named});
                    });
                };
                return nsh::view()
                    .tw("items-start")
                    .child(nsh::text("caption"))
                    .child(nsh::steady_image(
                               source,
                               [&said](std::string_view failed) -> std::expected<void, rei::error> {
                                   said.emplace_back(failed);
                                   return std::unexpected(
                                       rei::error{std::make_error_code(std::errc::io_error), "kept"});
                               })
                               .tw("w-8 h-8"))
                    .child(showing("blue.png"))
                    .child(showing("green.png"))
                    .child(showing("yellow.png"))
                    .child(showing("broken.png"))
                    .child(showing("white.png"));
            },
            nsh::testing::clock::manual);
        ASSERT_TRUE(app) << app.error();
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        auto caption = app->drawn("caption");
        ASSERT_TRUE(caption && caption->parent) << (caption ? "no parent" : caption.error().detail());
        auto outer = tests::children_of(*app, *caption->parent);
        ASSERT_TRUE(outer && outer->size() == 7uz);
        auto inner = tests::children_of(*app, outer->at(1));
        ASSERT_TRUE(inner && inner->size() == 1uz);
        auto images = tests::children_of(*app, inner->front());
        ASSERT_TRUE(images && images->size() == 2uz);
        auto front = [&] -> std::optional<std::size_t> {
            for (auto index = 0uz; index < images->size(); index++) {
                auto drawn = app->drawn(images->at(index));
                if (drawn && drawn->opacity == 1.0F) {
                    return index;
                }
            }

            return std::nullopt;
        };
        auto load = [&](std::size_t index) -> std::expected<void, rei::error> {
            return app->load_image(images->at(index), {.width = 8, .height = 8});
        };

        step = app->fail_images("red.png");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), std::errc::io_error);
        EXPECT_EQ(said, std::vector<std::string>{"failed to load red.png"});
        EXPECT_EQ(front(), 0uz);
        step = app->fail_images("green.png");
        ASSERT_TRUE(step) << step.error();

        step = app->press("blue.png")
                   .and_then([&] -> std::expected<void, rei::error> { return app->press("green.png"); })
                   .and_then([&] -> std::expected<void, rei::error> { return app->press("yellow.png"); });
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(front(), 0uz);
        step = load(1);
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(front(), 1uz);
        step = load(0);
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(front(), 0uz);
        EXPECT_EQ(said.size(), 1uz);

        step = app->press("blue.png");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(front(), 1uz);
        step = app->press("broken.png").and_then([&] -> std::expected<void, rei::error> {
            return app->press("white.png");
        });
        ASSERT_TRUE(step) << step.error();
        step = app->fail_images("broken.png");
        ASSERT_FALSE(step);
        EXPECT_EQ(step.error().code(), std::errc::io_error);
        EXPECT_EQ(said, (std::vector<std::string>{"failed to load red.png", "failed to load broken.png"}));
        EXPECT_EQ(front(), 1uz);
        step = load(0);
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(front(), 0uz);
    }

    TEST(nsh_pixels, sizes_and_states_can_be_printed) {
        EXPECT_EQ(std::format("{} {}", nsh::pixel_size{.width = 640, .height = 480},
                              nsh::size{.width = 12.5F, .height = 7.0F}),
                  "640x480 12.5x7");
        EXPECT_EQ(std::format("{} {} {}", nsh::player_state::playing, nsh::close_cause::escape,
                              nsh::blend_mode::color_dodge),
                  "playing escape color_dodge");
    }
} // namespace rei::nsh::tests
