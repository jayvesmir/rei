#include <array>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/nsh/nsh.hpp"
#include "rei/nsh/testing.hpp"

namespace rei::nsh::tests {
    using namespace std::chrono_literals;

    constexpr auto plays_in_a_terminal = REI_NSH_BACKEND == 1;
    constexpr auto player_has_a_rate = REI_NSH_BACKEND != 2;

    constexpr auto song_url = "https://example.com/song.mp3";

    struct tape {
        std::unique_ptr<std::string> label;
        std::shared_ptr<std::vector<std::string>> heard;
    };

    class deck {
      private:
        std::shared_ptr<std::vector<std::string>> m_heard;
        nsh::player_signals m_signals;

        auto _hear(std::string command) -> std::expected<void, rei::error> {
            m_heard->push_back(std::move(command));
            return {};
        }

      public:
        deck(std::shared_ptr<std::vector<std::string>> heard, nsh::player_signals signals)
            : m_heard(std::move(heard)), m_signals(std::move(signals)) {}

        deck(const deck&) = delete;
        auto operator=(const deck&) -> deck& = delete;
        deck(deck&&) noexcept = default;
        auto operator=(deck&&) noexcept -> deck& = default;

        ~deck() {
            if (m_heard) {
                m_heard->emplace_back("destroyed");
            }
        }

        auto play() -> std::expected<void, rei::error> {
            const auto heard = m_heard;
            heard->emplace_back("play");
            return m_signals.state.set(nsh::player_state::playing).transform([&] -> void {
                heard->emplace_back("playing");
            });
        }

        auto preload() -> std::expected<void, rei::error> { return _hear("preload"); }

        auto pause() -> std::expected<void, rei::error> { return _hear("pause"); }

        auto seek(std::chrono::nanoseconds position) -> std::expected<void, rei::error> {
            return _hear(std::format("seek {}", position.count()));
        }

        auto volume(float volume) -> std::expected<void, rei::error> {
            return _hear(std::format("volume {}", volume));
        }

        auto rate(float rate) -> std::expected<void, rei::error> {
            if (rate != 1.0F) {
                return std::unexpected(rei::error{nsh::error_code::not_supported, "a deck has one rate"});
            }

            return _hear("rate 1");
        }

        auto looped(bool looped) -> std::expected<void, rei::error> {
            return _hear(std::format("looped {}", looped));
        }
    };

    struct chirp {
        std::chrono::milliseconds length;
    };

    auto wav(std::chrono::milliseconds length) -> std::vector<std::byte> {
        constexpr auto bytes_a_millisecond = 16U;
        const auto size = static_cast<std::uint32_t>(length.count()) * bytes_a_millisecond;
        auto made = std::vector<std::byte>{};
        auto text = [&](std::string_view name) -> void { made.append_range(std::as_bytes(std::span{name})); };
        auto number = [&](std::uint32_t value, std::size_t bytes) -> void {
            for (auto i = 0uz; i < bytes; i++) {
                made.push_back(static_cast<std::byte>(value >> (8 * i)));
            }
        };

        text("RIFF");
        number(36 + size, 4);
        text("WAVEfmt ");
        number(16, 4);
        number(1, 2);
        number(1, 2);
        number(8'000, 4);
        number(bytes_a_millisecond * 1'000, 4);
        number(2, 2);
        number(16, 2);
        text("data");
        number(size, 4);
        made.resize(made.size() + size);
        return made;
    }
} // namespace rei::nsh::tests

namespace rei::nsh {
    template <> struct played_through<tests::tape> {
        static auto open(tests::tape source, const nsh::player_signals& signals,
                         const nsh::player_settings& settings) -> std::expected<tests::deck, rei::error> {
            if (source.label->empty()) {
                return std::unexpected(
                    rei::error{std::make_error_code(std::errc::no_message), "the tape is blank"});
            }

            source.heard->push_back(
                std::format("open {} at {}, looped {}", *source.label, settings.volume, settings.looped));
            return tests::deck{source.heard, signals};
        }
    };

    template <> struct encoded_from<tests::chirp> {
        static auto encode(const tests::chirp& source) -> std::expected<std::vector<std::byte>, rei::error> {
            return tests::wav(source.length);
        }
    };
} // namespace rei::nsh

namespace rei::nsh::tests {
    template <typename Position>
    concept seeks_to =
        requires(const nsh::audio_player& player, Position position) { player.seek(position); };

    static_assert(std::constructible_from<nsh::sound, std::vector<std::byte>&> &&
                  !std::constructible_from<nsh::sound, std::vector<float>&> &&
                  !std::constructible_from<nsh::sound, std::int32_t> &&
                  !std::constructible_from<nsh::sound, tests::tape>);
    static_assert(std::constructible_from<nsh::audio_player, tests::tape> &&
                  !std::constructible_from<nsh::audio_player, tests::tape&> &&
                  !std::constructible_from<nsh::audio_player, std::vector<std::byte>&>);
    static_assert(tests::seeks_to<std::chrono::seconds> && !tests::seeks_to<std::int32_t>);

    auto write(const std::filesystem::path& file, const std::vector<std::byte>& bytes) -> void {
        auto out = std::ofstream{file, std::ios::binary};
        for (const auto byte : bytes) {
            out.put(static_cast<char>(byte));
        }
    }

    template <typename Run> auto button(std::string_view label, Run run) -> nsh::view {
        return nsh::view().on_press(std::move(run)).child(nsh::text(label));
    }

    auto shown(const nsh::sound& sound) -> nsh::text {
        return nsh::text([sound] -> std::string {
            const auto length = sound.duration();
            if (!length) {
                return "no length: " + length.error().code().message();
            }
            if (!*length) {
                return "no length yet";
            }

            return std::format("{} ms",
                               std::chrono::duration_cast<std::chrono::milliseconds>(**length).count());
        });
    }

    auto told(const nsh::audio_player& player) -> std::string {
        const auto state = player.state();
        const auto position = player.position();
        const auto duration = player.duration();
        if (!state || !position || !duration) {
            return "no player";
        }

        constexpr auto names =
            std::array<std::string_view, 6>{"idle", "loading", "playing", "paused", "ended", "failed"};
        const auto seconds = [](std::chrono::nanoseconds time) -> std::string {
            return std::to_string(std::chrono::duration_cast<std::chrono::seconds>(time).count());
        };
        return std::format("{} at {} of {}", names.at(std::to_underlying(*state)), seconds(*position),
                           duration->transform(seconds).value_or("?"));
    }

    auto code_of(const auto& answer) -> std::error_code {
        return answer ? std::error_code{} : answer.error().code();
    }

    using codes = std::vector<std::error_code>;

    auto codes_of(const nsh::sound& sound) -> tests::codes {
        return {
            tests::code_of(sound.play()),
            tests::code_of(sound.stop()),
            tests::code_of(sound.duration()),
        };
    }

    auto codes_of(const nsh::audio_player& player) -> tests::codes {
        return {
            tests::code_of(player.play()),       tests::code_of(player.preload()),
            tests::code_of(player.pause()),      tests::code_of(player.seek(1s)),
            tests::code_of(player.volume(0.5F)), tests::code_of(player.rate(1.0F)),
            tests::code_of(player.looped(true)), tests::code_of(player.close()),
        };
    }

    auto reads_of(const nsh::audio_player& player) -> tests::codes {
        return {
            tests::code_of(player.state()),
            tests::code_of(player.position()),
            tests::code_of(player.duration()),
            tests::code_of(player.error()),
        };
    }

    auto only(const std::vector<nsh::testing::audio_call>& calls, nsh::testing::audio_command command)
        -> std::vector<nsh::testing::audio_call> {
        auto kept = std::vector<nsh::testing::audio_call>{};
        for (const auto& call : calls) {
            if (call.command == command) {
                kept.push_back(call);
            }
        }

        return kept;
    }

    TEST(sound, play_before_the_load_ends_plays_once_when_ready) {
        auto early = std::vector<std::error_code>{};
        auto first_length =
            std::optional<std::expected<std::optional<std::chrono::nanoseconds>, rei::error>>{};
        auto awaited = std::vector<detail::sound_length>{};

        auto app = nsh::testing::headless::start([&] -> nsh::view {
            auto click = nsh::sound{tests::wav(250ms)};
            auto hushed = nsh::sound{tests::chirp{.length = 500ms}};
            first_length = click.duration();
            early = {
                tests::code_of(click.play({.volume = 0.25F})),
                tests::code_of(click.play()),
                tests::code_of(click.play({.volume = 0.5F, .rate = 1.5F})),
                tests::code_of(hushed.play()),
                tests::code_of(hushed.stop()),
                tests::code_of(nsh::spawn([click, &awaited] -> nsh::task {
                                   awaited.push_back(co_await click.loaded());
                                   awaited.push_back(co_await click.loaded());
                               }).transform([](nsh::spawned waiting) -> void { waiting.detach(); })),
            };

            return nsh::view()
                .child(tests::shown(click))
                .child(tests::shown(hushed))
                .child(tests::button("play",
                                     [click] -> std::expected<void, rei::error> { return click.play(); }))
                .child(tests::button("stop",
                                     [click] -> std::expected<void, rei::error> { return click.stop(); }));
        });
        ASSERT_TRUE(app) << app.error();

        for (const auto* text : {"250 ms", "500 ms"}) {
            const auto step = app->wait_for(text);
            ASSERT_TRUE(step) << step.error();
        }
        EXPECT_EQ(early, tests::codes(6));
        ASSERT_TRUE(first_length && *first_length);
        EXPECT_FALSE(**first_length);

        auto calls = app->audio_calls();
        ASSERT_TRUE(calls) << calls.error();
        const auto loads = tests::only(*calls, nsh::testing::audio_command::load);
        ASSERT_EQ(loads.size(), 2uz);
        auto plays = tests::only(*calls, nsh::testing::audio_command::play);
        ASSERT_EQ(plays.size(), 1uz);
        EXPECT_EQ(plays[0].source, loads[0].source);
        EXPECT_EQ(plays[0].volume, 0.5F);
        EXPECT_EQ(plays[0].rate, 1.5F);
        EXPECT_EQ(awaited, (std::vector<detail::sound_length>{250ms, 250ms}));

        for (const auto* label : {"play", "stop"}) {
            const auto step = app->press(label);
            ASSERT_TRUE(step) << step.error();
        }
        calls = app->audio_calls();
        ASSERT_TRUE(calls) << calls.error();
        plays = tests::only(*calls, nsh::testing::audio_command::play);
        ASSERT_EQ(plays.size(), 2uz);
        EXPECT_EQ(plays[1].volume, 1.0F);
        EXPECT_EQ(plays[1].rate, 1.0F);
        EXPECT_EQ(calls->back().command, nsh::testing::audio_command::stop);
        EXPECT_EQ(calls->back().source, loads[0].source);
    }

    TEST(sound, a_failed_load_is_what_play_and_loaded_return) {
        const auto failures = std::array{
            std::make_error_code(std::errc::no_such_file_or_directory),
            nsh::make_error_code(nsh::error_code::decode),
            nsh::make_error_code(nsh::error_code::limit_exceeded),
            nsh::make_error_code(nsh::error_code::not_supported),
        };
        auto before = std::vector<tests::codes>{};
        auto after = std::vector<tests::codes>{};
        auto awaited = std::vector<detail::sound_length>{};
        auto app = nsh::testing::headless::start([&] -> std::expected<nsh::view, rei::error> {
            const auto sounds = std::array{
                nsh::sound{"no such sound.wav"},
                nsh::sound{std::as_bytes(std::span{"these bytes are no sound"})},
                nsh::sound{tests::wav(6s)},
                nsh::sound{"data:a URL without its comma"},
            };
            for (const auto& sound : sounds) {
                before.push_back(tests::codes_of(sound));
            }

            return nsh::spawn([=, &awaited, &after] -> nsh::task {
                       for (const auto& sound : sounds) {
                           awaited.push_back(co_await sound.loaded());
                           after.push_back(tests::codes_of(sound));
                       }
                   })
                .transform([&](nsh::spawned waiting) -> nsh::view {
                    waiting.detach();
                    return nsh::view().child(tests::shown(sounds[1]));
                });
        });
        ASSERT_TRUE(app) << app.error();
        const auto step = app->wait_for("no length: the sound cannot be decoded");
        ASSERT_TRUE(step) << step.error();
        const auto calls = app->audio_calls();
        ASSERT_TRUE(calls) << calls.error();
        EXPECT_TRUE(tests::only(*calls, nsh::testing::audio_command::play).empty());

        EXPECT_EQ(before, (std::vector<tests::codes>{
                              tests::codes(3, failures[0]),
                              tests::codes(3),
                              tests::codes(3),
                              tests::codes(3),
                          }));
        ASSERT_EQ(awaited.size(), failures.size());
        for (auto i = 0uz; i < failures.size(); i++) {
            EXPECT_EQ(tests::code_of(awaited[i]), failures.at(i));
            EXPECT_EQ(after.at(i), tests::codes(3, failures.at(i)));
        }
        EXPECT_EQ(awaited[1].error(), std::errc::bad_message);
        EXPECT_NE(awaited[1].error().detail().find("not a WAV file"), std::string::npos)
            << awaited[1].error();
    }

    TEST(sound, a_relative_path_is_read_from_the_working_directory) {
        const auto folder = std::filesystem::path{::testing::TempDir()} / "nsh_sound_folder";
        const auto name = std::filesystem::path{u8"gl\u00F6ckchen.wav"};
        std::filesystem::create_directories(folder);
        tests::write(folder / name, tests::wav(250ms));

        const auto outside = std::filesystem::current_path();
        std::filesystem::current_path(folder);
        const auto found = (std::filesystem::current_path() / name).generic_u8string();
        auto answers = std::vector<tests::codes>{};
        auto app = nsh::testing::headless::start([&] -> nsh::view {
            const auto text = name.u8string();
            const auto by_text = nsh::sound{std::string{text.begin(), text.end()}};
            answers = {
                tests::codes_of(by_text),
                tests::codes_of(nsh::sound{name}),
                tests::codes_of(nsh::audio_player{"no such song.mp3"}),
            };

            static_cast<void>(nsh::audio_player{name});
            return nsh::view().child(tests::shown(by_text));
        });
        const auto step = app ? app->wait_for("250 ms") : std::unexpected(app.error());
        std::filesystem::current_path(outside);
        ASSERT_TRUE(step) << step.error();

        const auto calls = app->audio_calls();
        ASSERT_TRUE(calls) << calls.error();
        ASSERT_EQ(calls->size(), 2uz);
        for (const auto& call : *calls) {
            EXPECT_EQ(call.source, (std::string{found.begin(), found.end()}));
        }
        const auto not_found = std::make_error_code(std::errc::no_such_file_or_directory);
        EXPECT_EQ(answers,
                  (std::vector<tests::codes>{tests::codes(3), tests::codes(3), tests::codes(8, not_found)}));
    }

    TEST(sound, text_with_a_scheme_stays_a_url_and_bytes_need_no_file) {
        const auto urls = std::array{
            "http://example.com/song.mp3",
            "https://example.com/song.mp3",
            "file:///no/such/song.mp3",
            "data:audio/mpeg;base64,SUQz",
        };
        auto app = nsh::testing::headless::start([&] -> nsh::view {
            for (const auto* url : urls) {
                static_cast<void>(nsh::audio_player{url});
            }

            return nsh::view()
                .child(
                    tests::shown(nsh::sound{"data:audio/wav;base64,"
                                            "UklGRmQfAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YUAfAAA="}))
                .child(tests::shown(nsh::sound{tests::wav(250ms)}))
                .child(tests::shown(nsh::sound{tests::chirp{.length = 750ms}}));
        });
        ASSERT_TRUE(app) << app.error();
        for (const auto* length : {"500 ms", "250 ms", "750 ms"}) {
            const auto step = app->wait_for(length);
            EXPECT_TRUE(step) << step.error();
        }

        const auto calls = app->audio_calls();
        ASSERT_TRUE(calls) << calls.error();
        const auto opened = tests::only(*calls, nsh::testing::audio_command::open);
        ASSERT_EQ(opened.size(), urls.size());
        for (auto i = 0uz; i < urls.size(); i++) {
            EXPECT_EQ(opened[i].source, urls.at(i));
        }
    }

    TEST(sound, closes_with_its_component_and_leaves_a_shared_load_alone) {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto file =
            std::filesystem::path{::testing::TempDir()} / std::format("nsh_sound_shared_{}.wav", now);
        const auto shared = tests::wav(250ms);
#if defined(_WIN32)
        tests::write(file, shared);
#else
        ASSERT_EQ(::mkfifo(file.c_str(), 0600), 0);
#endif

        auto click = std::optional<nsh::sound>{};
        auto song = std::optional<nsh::audio_player>{};
        auto closed = std::vector<tests::codes>{};
        auto hasty_states = std::vector<std::expected<nsh::player_state, rei::error>>{};
        auto app = nsh::testing::headless::start([&] -> std::expected<nsh::view, rei::error> {
            const auto hasty = nsh::audio_player{tests::song_url};
            const auto following =
                nsh::effect([=, &hasty_states] -> void { hasty_states.push_back(hasty.state()); });
            const auto closing = nsh::effect([=] -> std::expected<void, rei::error> {
                return hasty.duration().and_then(
                    [&](const auto& duration) -> std::expected<void, rei::error> {
                        return duration ? hasty.close() : hasty.play();
                    });
            });
            if (!following || !closing) {
                return std::unexpected(rei::error{nsh::error_code::failed, "an effect was not made"});
            }

            auto branch = nsh::signal{true};
            return nsh::view()
                .child(nsh::when(branch,
                                 [&] -> nsh::text {
                                     static_cast<void>(nsh::sound{file});
                                     song.emplace(tests::song_url);
                                     return tests::shown(click.emplace(tests::wav(500ms)));
                                 }))
                .child(nsh::dynamic([&] -> nsh::text { return tests::shown(nsh::sound{file}); }))
                .child(tests::button(
                    "drop", [branch] -> std::expected<void, rei::error> { return branch.set(false); }))
                .child(tests::button("ask", [&] -> void {
                    closed = {tests::codes_of(*click), tests::codes_of(*song), tests::reads_of(*song)};
                }));
        });
        ASSERT_TRUE(app) << app.error();
        auto step = app->wait_for("500 ms");
        ASSERT_TRUE(step) << step.error();
        const auto elsewhere = std::vector<tests::codes>{
            tests::codes_of(*click),
            tests::codes_of(*song),
            tests::reads_of(*song),
        };

        step = app->press("drop");
        ASSERT_TRUE(step) << step.error();
#if !defined(_WIN32)
        auto writer = -1;
        for (auto i = 0; i < 5'000 && writer == -1; i++) {
            std::this_thread::sleep_for(1ms);
            writer = ::open(file.c_str(), O_WRONLY | O_NONBLOCK);
        }
        ASSERT_NE(writer, -1) << "nobody reads the file";
        EXPECT_EQ(::write(writer, shared.data(), shared.size()), std::ssize(shared));
        ::close(writer);
#endif
        step = app->wait_for("250 ms");
        EXPECT_TRUE(step) << step.error();
        step = app->press("ask");
        ASSERT_TRUE(step) << step.error();

        const auto calls = app->audio_calls();
        ASSERT_TRUE(calls) << calls.error();
        const auto unloaded = tests::only(*calls, nsh::testing::audio_command::unload);
        ASSERT_EQ(unloaded.size(), 1uz);
        EXPECT_TRUE(unloaded[0].source.starts_with("data:")) << unloaded[0].source;
        EXPECT_EQ(tests::only(*calls, nsh::testing::audio_command::close).size(), 2uz);
        EXPECT_EQ(hasty_states, (std::vector<std::expected<nsh::player_state, rei::error>>{
                                    nsh::player_state::idle,
                                    nsh::player_state::loading,
                                }));

        const auto all = [](nsh::error_code code) -> std::vector<tests::codes> {
            return {tests::codes(3, code), tests::codes(8, code), tests::codes(4, code)};
        };
        EXPECT_EQ(closed, all(nsh::error_code::closed));
        EXPECT_EQ(elsewhere, all(nsh::error_code::off_engine_thread));
    }

    TEST(sound, a_terminal_plays_nothing) {
        if constexpr (!plays_in_a_terminal) {
            GTEST_SKIP() << "this build has no terminal backend";
        }

        auto loaded = std::optional<detail::sound_length>{};
        auto heard = std::vector<std::error_code>{};
        auto ran = nsh::testing::run_in_memory(
            [&] -> std::expected<nsh::view, rei::error> {
                auto click = nsh::sound{tests::wav(250ms)};
                auto song = nsh::audio_player{tests::song_url};
                auto waiting =
                    nsh::spawn([click, &loaded] -> nsh::task { loaded = co_await click.loaded(); });
                auto following = nsh::effect([song, &heard] -> std::expected<void, rei::error> {
                    return song.error().and_then(
                        [&](const std::optional<rei::error>& failure) -> std::expected<void, rei::error> {
                            if (!failure) {
                                return {};
                            }

                            heard.push_back(failure->code());
                            return heard.size() < 3 ? song.play() : std::expected<void, rei::error>{};
                        });
                });
                auto ending = nsh::set_interval(10ms, [&] -> std::expected<void, rei::error> {
                    if (heard.size() < 3 || !loaded) {
                        return {};
                    }

                    return nsh::quit();
                });
                auto limit =
                    nsh::set_timeout(5s, [] -> std::expected<void, rei::error> { return nsh::quit(); });
                if (!waiting || !following || !ending || !limit) {
                    return std::unexpected(rei::error{nsh::error_code::failed, "the root was not made"});
                }

                waiting->detach();
                ending->detach();
                limit->detach();
                return nsh::view().child(nsh::text([song] -> std::string { return tests::told(song); }));
            },
            40, 4);
        ASSERT_TRUE(ran) << ran.error();

        ASSERT_TRUE(loaded);
        EXPECT_EQ(tests::code_of(*loaded), nsh::error_code::unavailable);
        EXPECT_EQ(heard, tests::codes(3, nsh::error_code::unavailable));
        EXPECT_NE(ran->find("failed at 0"), std::string::npos) << *ran;
    }

    TEST(audio_player, bindings_follow_state_position_and_duration) {
        auto at_once = std::string{};
        auto app = nsh::testing::headless::start([&] -> nsh::view {
            const auto song = nsh::audio_player{tests::song_url};
            const auto asks = [song, &at_once](std::string_view label, const auto& command) -> nsh::view {
                return tests::button(label, [=, &at_once] -> std::expected<void, rei::error> {
                    return command().transform([&] -> void { at_once = tests::told(song); });
                });
            };

            return nsh::view()
                .child(nsh::text([song] -> std::string { return tests::told(song); }))
                .child(asks("play", [=] -> std::expected<void, rei::error> { return song.play(); }))
                .child(asks("pause", [=] -> std::expected<void, rei::error> { return song.pause(); }))
                .child(asks("seek", [=] -> std::expected<void, rei::error> { return song.seek(12s); }))
                .child(asks("too far", [=] -> std::expected<void, rei::error> { return song.seek(100s); }))
                .child(asks("loop", [=] -> std::expected<void, rei::error> { return song.looped(true); }));
        });
        ASSERT_TRUE(app) << app.error();
        auto step = app->wait_for("idle at 0 of ?");
        ASSERT_TRUE(step) << step.error();

        struct turn {
            std::string_view press;
            std::string_view at_once;
            std::string_view then;
        };
        const auto run = [&](const std::vector<turn>& turns, std::string_view after_the_end) -> void {
            for (const auto& turn : turns) {
                step = app->press(turn.press);
                ASSERT_TRUE(step) << step.error();
                EXPECT_EQ(at_once, turn.at_once) << turn.press;
                step = app->shows(turn.then);
                EXPECT_TRUE(step) << step.error();
            }

            step = app->end_audio();
            ASSERT_TRUE(step) << step.error();
            step = app->shows(after_the_end);
            EXPECT_TRUE(step) << step.error();
        };
        run(
            {
                {.press = "pause", .at_once = "idle at 0 of ?", .then = "idle at 0 of ?"},
                {.press = "play", .at_once = "loading at 0 of ?", .then = "playing at 0 of 60"},
                {.press = "play", .at_once = "playing at 0 of 60", .then = "playing at 0 of 60"},
                {.press = "pause", .at_once = "paused at 0 of 60", .then = "paused at 0 of 60"},
                {.press = "seek", .at_once = "paused at 12 of 60", .then = "paused at 12 of 60"},
                {.press = "play", .at_once = "loading at 12 of 60", .then = "playing at 12 of 60"},
            },
            "ended at 60 of 60");
        run({{.press = "play", .at_once = "loading at 0 of 60", .then = "playing at 0 of 60"}},
            "ended at 60 of 60");
        run(
            {
                {.press = "too far", .at_once = "paused at 60 of 60", .then = "paused at 60 of 60"},
                {.press = "seek", .at_once = "paused at 12 of 60", .then = "paused at 12 of 60"},
                {.press = "loop", .at_once = "paused at 12 of 60", .then = "paused at 12 of 60"},
                {.press = "play", .at_once = "loading at 12 of 60", .then = "playing at 12 of 60"},
            },
            "playing at 0 of 60");

        const auto calls = app->audio_calls();
        ASSERT_TRUE(calls) << calls.error();
        using command = nsh::testing::audio_command;
        const auto expected = std::array{
            command::open,  command::pause, command::resume, command::resume,
            command::pause, command::seek,  command::resume, command::resume,
            command::seek,  command::seek,  command::set,    command::resume,
        };
        ASSERT_EQ(calls->size(), expected.size());
        for (auto i = 0uz; i < expected.size(); i++) {
            EXPECT_EQ(calls->at(i).command, expected.at(i)) << i;
        }
        EXPECT_EQ(calls->at(5).position, 12s);
        EXPECT_FALSE(calls->at(6).position);
        EXPECT_EQ(calls->at(8).position, 60s);

        using kind = rei_nsh_player_event_kind;
        auto states = std::vector<nsh::player_state>{};
        auto failures = std::vector<std::optional<rei::error>>{};
        auto waiting = nsh::testing::headless::start([&] -> std::expected<nsh::view, rei::error> {
            const auto signals = nsh::player_signals{
                .state = nsh::signal{nsh::player_state::idle},
                .position = nsh::signal{std::chrono::nanoseconds::zero()},
                .duration = nsh::signal<std::optional<std::chrono::nanoseconds>>{std::nullopt},
                .error = nsh::signal<std::optional<rei::error>>{std::nullopt},
            };
            auto listener = detail::system_listener{signals};
            const auto hear = [&](kind reported, bool buffering) -> void {
                auto event = rei_nsh_player_event{
                    .kind = reported,
                    .position = 0,
                    .duration = {.kind = rei_nsh_option_kind::absent, .nanoseconds = 0},
                    .buffering = buffering,
                    .status = std::to_underlying(nsh::error_code::network),
                    .text = {.data = "gone", .size = 4},
                };
                EXPECT_TRUE(listener(&event));
                states.push_back(signals.state.get().value());
                failures.push_back(signals.error.get().value());
            };

            hear(kind::playing, false);
            hear(kind::buffer, true);
            hear(kind::buffer, false);
            hear(kind::failed, false);
            return detail::system_engine::open(tests::song_url, signals, {})
                .and_then(
                    [](std::unique_ptr<detail::erased_engine> engine) -> std::expected<void, rei::error> {
                        return engine->play();
                    })
                .transform([&] -> nsh::view {
                    hear(kind::buffer, false);
                    return {};
                });
        });
        ASSERT_TRUE(waiting) << waiting.error();
        step = waiting->first_render();
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(states, (std::vector{
                              nsh::player_state::playing,
                              nsh::player_state::loading,
                              nsh::player_state::playing,
                              nsh::player_state::failed,
                              nsh::player_state::loading,
                          }));
        ASSERT_EQ(failures.size(), 5uz);
        ASSERT_TRUE(failures[3]);
        EXPECT_EQ(failures[3]->code(), nsh::error_code::network);
        EXPECT_EQ(failures[3]->detail(), "gone");
        EXPECT_FALSE(failures[4]);
    }

    TEST(audio_player, rate_is_refused_where_the_engine_has_none) {
        auto plain_answers = tests::codes{};
        auto fast_answers = tests::codes{};
        auto fast_state = std::optional<std::expected<nsh::player_state, rei::error>>{};
        auto rates = std::vector<float>{};
        auto app = nsh::testing::headless::start([&] -> nsh::view {
            auto plain = nsh::audio_player{tests::song_url};
            auto fast = nsh::audio_player{"https://example.com/fast.mp3", {.rate = 1.5F}};
            plain_answers = {tests::code_of(plain.rate(1.0F)), tests::code_of(plain.rate(1.5F))};
            fast_state = fast.state();
            rates = {plain.rate(), fast.rate()};
            fast_answers = tests::codes_of(fast);
            return {};
        });
        ASSERT_TRUE(app) << app.error();
        const auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        const auto calls = app->audio_calls();
        ASSERT_TRUE(calls) << calls.error();
        const auto opened = tests::only(*calls, nsh::testing::audio_command::open);
        const auto changed = tests::only(*calls, nsh::testing::audio_command::set);

        EXPECT_EQ(nsh::make_error_code(nsh::error_code::not_supported), std::errc::not_supported);
        ASSERT_TRUE(fast_state && *fast_state);
        if constexpr (player_has_a_rate) {
            EXPECT_EQ(plain_answers, tests::codes(2));
            EXPECT_EQ(rates, (std::vector{1.5F, 1.5F}));
            ASSERT_EQ(opened.size(), 2uz);
            EXPECT_EQ(opened[1].rate, 1.5F);
            ASSERT_FALSE(changed.empty());
            EXPECT_EQ(changed[0].rate, 1.5F);
            EXPECT_EQ(**fast_state, nsh::player_state::idle);
            EXPECT_EQ(fast_answers, tests::codes(8));
        } else {
            EXPECT_EQ(plain_answers, (tests::codes{{}, nsh::error_code::not_supported}));
            EXPECT_EQ(rates, (std::vector{1.0F, 1.0F}));
            EXPECT_EQ(opened.size(), 1uz);
            EXPECT_TRUE(changed.empty());
            EXPECT_EQ(**fast_state, nsh::player_state::failed);
            EXPECT_EQ(fast_answers, tests::codes(8, nsh::error_code::not_supported));
        }
    }

    TEST(audio_player, the_engine_reports_every_100_ms) {
        EXPECT_EQ(rei_nsh_player_progress_interval(), 100U);
    }

    TEST(audio_player, volume_and_rate_outside_their_range_are_refused) {
        constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
        const auto settings = std::array{
            nsh::player_settings{.volume = -0.25F}, nsh::player_settings{.volume = 1.25F},
            nsh::player_settings{.volume = nan},    nsh::player_settings{.rate = 0.25F},
            nsh::player_settings{.rate = 2.25F},    nsh::player_settings{.rate = nan},
        };
        auto refused = std::vector<tests::codes>{};
        auto states = std::vector<std::expected<nsh::player_state, rei::error>>{};
        auto errors = std::vector<std::expected<std::optional<rei::error>, rei::error>>{};
        auto kept = std::vector<float>{};
        auto accepted = tests::codes{};
        auto app = nsh::testing::headless::start([&] -> nsh::view {
            auto click = nsh::sound{tests::wav(250ms)};
            auto song = nsh::audio_player{tests::song_url};
            for (const auto& each : settings) {
                auto unmade = nsh::audio_player{tests::song_url, each};
                states.push_back(unmade.state());
                errors.push_back(unmade.error());
                refused.push_back(tests::codes_of(unmade));
                refused.push_back({
                    tests::code_of(each.volume == 1.0F ? song.rate(each.rate) : song.volume(each.volume)),
                    tests::code_of(click.play({.volume = each.volume, .rate = each.rate})),
                    tests::code_of(song.seek(-1ns)),
                });
                kept.append_range(std::array{unmade.volume(), unmade.rate(), song.volume(), song.rate()});
            }

            return nsh::view().child(tests::shown(click)).child(tests::button("accept", [&, song] -> void {
                accepted = {
                    tests::code_of(song.volume(0.0F)),
                    tests::code_of(song.volume(1.0F)),
                    tests::code_of(song.seek(0ns)),
                };
                if constexpr (player_has_a_rate) {
                    accepted.push_back(tests::code_of(song.rate(0.5F)));
                    accepted.push_back(tests::code_of(song.rate(2.0F)));
                }
            }));
        });
        ASSERT_TRUE(app) << app.error();
        auto step = app->wait_for("250 ms");
        ASSERT_TRUE(step) << step.error();

        const auto invalid = std::make_error_code(std::errc::invalid_argument);
        for (const auto& codes : refused) {
            EXPECT_EQ(codes, tests::codes(codes.size(), invalid));
        }
        for (const auto& state : states) {
            EXPECT_EQ(state, nsh::player_state::failed);
        }
        for (const auto& error : errors) {
            ASSERT_TRUE(error && *error);
            EXPECT_EQ((*error)->code(), invalid);
        }
        EXPECT_EQ(kept, std::vector<float>(kept.size(), 1.0F));
        auto calls = app->audio_calls();
        ASSERT_TRUE(calls) << calls.error();
        EXPECT_EQ(calls->size(), 2uz);

        step = app->press("accept");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(accepted, tests::codes(player_has_a_rate ? 5 : 3));
        calls = app->audio_calls();
        ASSERT_TRUE(calls) << calls.error();
        const auto changed = tests::only(*calls, nsh::testing::audio_command::set);
        ASSERT_EQ(changed.size(), player_has_a_rate ? 4uz : 2uz);
        EXPECT_EQ(changed[0].volume, 0.0F);
        EXPECT_EQ(changed[1].volume, 1.0F);
    }

    TEST(audio_player, a_source_with_an_engine_of_its_own_brings_it) {
        auto heard = std::make_shared<std::vector<std::string>>();
        const auto made = [&](std::string label) -> tests::tape {
            return tests::tape{.label = std::make_unique<std::string>(std::move(label)), .heard = heard};
        };
        const auto elsewhere = nsh::audio_player{made("a tape off the engine thread")};
        auto elsewhere_says = std::expected<void, rei::error>{};
        auto elsewhere_reads = tests::codes{};
        auto commands = tests::codes{};
        auto closed = tests::codes{};
        auto closed_reads = tests::codes{};
        auto refused = tests::codes{};
        auto states = std::vector<std::expected<nsh::player_state, rei::error>>{};
        auto kept = nsh::player_settings{};

        auto app = nsh::testing::headless::start([&] -> std::expected<nsh::view, rei::error> {
            elsewhere_says = elsewhere.play();
            elsewhere_reads = tests::reads_of(elsewhere);

            auto decks = std::vector{nsh::audio_player{made("side A"), {.volume = 0.5F, .looped = true}}};
            const auto handed_on = std::optional{std::move(decks.front())};
            const auto& deck = decks.front();
            commands = {
                tests::code_of(deck.play()),        tests::code_of(deck.preload()),
                tests::code_of(deck.pause()),       tests::code_of(deck.seek(3s)),
                tests::code_of(deck.volume(0.25F)), tests::code_of(deck.rate(1.0F)),
                tests::code_of(deck.looped(false)), tests::code_of(deck.rate(1.5F)),
                tests::code_of(deck.close()),
            };
            kept = {.volume = deck.volume(), .rate = deck.rate(), .looped = deck.looped()};
            closed = tests::codes_of(*handed_on);
            closed_reads = tests::reads_of(*handed_on);

            const auto blank = nsh::audio_player{made("")};
            states.push_back(blank.state());
            refused = tests::codes_of(blank);

            const auto fleeting = nsh::audio_player{made("side B")};
            auto branch = nsh::signal{true};
            return nsh::effect([=, &states] -> std::expected<void, rei::error> {
                       states.push_back(fleeting.state());
                       return states.back() == nsh::player_state::playing ? fleeting.close()
                                                                          : std::expected<void, rei::error>{};
                   })
                .transform([&] -> nsh::view {
                    return nsh::view()
                        .child(nsh::when(branch,
                                         [made] -> nsh::text {
                                             static_cast<void>(nsh::audio_player{made("side C")});
                                             return nsh::text("a branch");
                                         }))
                        .child(tests::button(
                            "play side B",
                            [fleeting] -> std::expected<void, rei::error> { return fleeting.play(); }))
                        .child(tests::button("drop side C", [branch] -> std::expected<void, rei::error> {
                            return branch.set(false);
                        }));
                });
        });
        ASSERT_TRUE(app) << app.error();
        auto step = app->wait_for("a branch");
        ASSERT_TRUE(step) << step.error();

        EXPECT_EQ(*heard, (std::vector<std::string>{
                              "open side A at 0.5, looped true",
                              "play",
                              "playing",
                              "preload",
                              "pause",
                              "seek 3000000000",
                              "volume 0.25",
                              "rate 1",
                              "looped false",
                              "destroyed",
                              "open side B at 1, looped false",
                              "open side C at 1, looped false",
                          }));
        EXPECT_EQ(commands, (tests::codes{{}, {}, {}, {}, {}, {}, {}, nsh::error_code::not_supported, {}}));
        EXPECT_EQ(kept.volume, 0.25F);
        EXPECT_EQ(kept.rate, 1.0F);
        EXPECT_FALSE(kept.looped);
        EXPECT_EQ(closed, tests::codes(8, nsh::error_code::closed));
        EXPECT_EQ(closed_reads, tests::codes(4, nsh::error_code::closed));
        EXPECT_EQ(refused, tests::codes(8, std::make_error_code(std::errc::no_message)));
        ASSERT_FALSE(elsewhere_says);
        EXPECT_EQ(elsewhere_says.error().code(), nsh::error_code::off_engine_thread);
        EXPECT_EQ(elsewhere_says.error().detail(), "when it was made");
        EXPECT_EQ(elsewhere_reads, tests::codes(4, nsh::error_code::off_engine_thread));

        heard->clear();
        for (const auto* label : {"play side B", "drop side C"}) {
            step = app->press(label);
            ASSERT_TRUE(step) << step.error();
        }
        EXPECT_EQ(*heard, (std::vector<std::string>{"play", "playing", "destroyed", "destroyed"}));
        EXPECT_EQ(states, (std::vector<std::expected<nsh::player_state, rei::error>>{
                              nsh::player_state::failed,
                              nsh::player_state::idle,
                              nsh::player_state::playing,
                          }));
    }
} // namespace rei::nsh::tests
