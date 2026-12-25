#include <chrono>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/log/log.hpp"
#include "rei/nsh/main.hpp"
#include "rei/nsh/nsh.hpp"

namespace rei::nsh::tests {
    const auto press_label = std::format("{} {}", "add", 1);

    auto alive = std::int32_t{0};
    auto refusal = std::string{"run_app was not tried"};
    auto system = std::string{"the system was not asked"};

    class counted {
      private:
      public:
        counted() { alive++; }
        counted([[maybe_unused]] const counted& other) { alive++; }
        counted([[maybe_unused]] counted&& other) noexcept { alive++; }
        ~counted() { alive--; }

        auto operator=(const counted&) -> counted& = default;
        auto operator=(counted&&) noexcept -> counted& = default;
    };

    auto refused_run() -> std::string {
        auto ran = nsh::run_app([held = counted{}] -> nsh::view { return {}; });
        if (ran) {
            return "run_app ran";
        }

        return std::format("run_app refused with {} and {} roots alive",
                           ran.error().code() == nsh::error_code::no_backend ? "no_backend" : "another code",
                           alive);
    }

    auto asked_system() -> std::string_view {
        using namespace std::chrono_literals;

        if (std::chrono::system_clock::now() > std::chrono::sys_days{2026y / 1 / 1}) {
            return "the clock reads the page's time";
        }

        return "the clock reads the epoch";
    }

    auto pressed(const nsh::press_event& event) -> std::string {
        const auto& held = event.modifiers;
        return std::format(
            "pressed at {},{} on the page at {},{} with {} clicks and ctrl {} alt {} shift {} cmd {} "
            "alt_graph {}",
            event.position.x, event.position.y, event.page_position.x, event.page_position.y, event.clicks,
            held.ctrl, held.alt, held.shift, held.cmd, held.alt_graph);
    }

    auto told(const nsh::audio_player& song) -> std::string {
        const auto state = song.state();
        const auto position = song.position();
        const auto duration = song.duration();
        const auto failure = song.error();
        if (!state || !position || !duration || !failure) {
            return "the song is closed";
        }

        return std::format("song state {} at {} of {} ns, {}", std::to_underlying(*state), position->count(),
                           duration->value_or(std::chrono::nanoseconds::zero()).count(),
                           *failure ? (*failure)->code().message() : "no error");
    }

    auto nested_run() -> std::string {
        auto ran = nsh::run_app([] -> nsh::view { return {}; });
        if (ran) {
            return "a nested run_app ran";
        }

        return std::format("a nested run_app was refused with {}",
                           ran.error().code() == nsh::error_code::on_engine_thread ? "on_engine_thread"
                                                                                   : "another code");
    }
} // namespace rei::nsh::tests

namespace rei::nsh {
    auto make_app() -> nsh::app {
        tests::refusal = tests::refused_run();
        tests::system = tests::asked_system();

        return nsh::app{
            .root = [] -> nsh::view {
                const auto out = log::logger{"smoke", {}, log::console{}};
                out.info("a logger's line with {count} field", 1);
                log::warning("a free function's line");

                auto count = nsh::signal{std::int32_t{0}};
                auto posted = nsh::signal<std::string>{"nothing posted"};
                auto event = nsh::signal<std::string>{"not pressed"};
                auto posting = nsh::dispatcher{};
                auto click = nsh::sound{"click.wav"};
                auto song = nsh::audio_player{"song.mp3", {.volume = 0.5F}};

                return nsh::view()
                    .child(nsh::text(tests::refusal))
                    .child(nsh::text(tests::system))
                    .child(nsh::text(event))
                    .child(nsh::text([count] -> std::expected<std::string, rei::error> {
                        return count.with(
                            [](std::int32_t value) -> std::string { return std::format("count {}", value); });
                    }))
                    .child(nsh::view()
                               .on_press([count, event](const nsh::press_event& given)
                                             -> std::expected<void, rei::error> {
                                   return event.set(tests::pressed(given))
                                       .and_then([&count] -> std::expected<void, rei::error> {
                                           return count.update([](std::int32_t& value) -> void { value++; });
                                       });
                               })
                               .child(nsh::text(tests::press_label)))
                    .child(nsh::text(posted))
                    .child(nsh::view()
                               .on_press([posting, posted, event] -> std::expected<void, rei::error> {
                                   return event.set(tests::nested_run())
                                       .and_then([&posting, &posted] -> std::expected<void, rei::error> {
                                           return posting.post([posted] -> std::expected<void, rei::error> {
                                               return posted.set("posted from a callback");
                                           });
                                       });
                               })
                               .child(nsh::text("post")))
                    .child(nsh::text([click] -> std::expected<std::string, rei::error> {
                        return click.duration().transform(
                            [](std::optional<std::chrono::nanoseconds> length) -> std::string {
                                return length ? std::format("a click of {} ns", length->count())
                                              : "no click yet";
                            });
                    }))
                    .child(nsh::text([song] -> std::string { return tests::told(song); }))
                    .child(nsh::view()
                               .on_press([click, song] -> std::expected<void, rei::error> {
                                   return click.play({.rate = 2.0F})
                                       .and_then([&song] -> std::expected<void, rei::error> {
                                           return song.play();
                                       });
                               })
                               .child(nsh::text("play")));
            },
            .options = {.title = "rei::nsh smoke", .app_id = "rei.tests.web.smoke"},
        };
    }
} // namespace rei::nsh
