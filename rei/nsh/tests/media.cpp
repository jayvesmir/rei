#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#if defined(__APPLE__)
#include <CoreAudio/CoreAudio.h>
#elif defined(_WIN32)
#define NOMINMAX 1
#define WIN32_LEAN_AND_MEAN 1
#include <windows.h>

#include <mmeapi.h>
#endif

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/media/audio.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/speaker.hpp"
#include "rei/media/tests/heard.hpp"
#include "rei/media/tracks.hpp"
#include "rei/nsh/media.hpp"
#include "rei/nsh/nsh.hpp"
#include "rei/nsh/testing.hpp"

namespace rei::nsh::tests {
    using namespace std::chrono_literals;

    class silence {
      private:
        media::sound_info m_info;
        media::ticks m_length;
        std::shared_ptr<const std::monostate> m_held;
        media::ticks m_place{};

      public:
        silence(const media::sound_info& info, std::chrono::milliseconds length,
                std::shared_ptr<const std::monostate> held = {})
            : m_info(info), m_length(media::time_base{.denominator = info.rate}.to_ticks(length)),
              m_held(std::move(held)) {}

        [[nodiscard]] auto info() const noexcept -> const media::sound_info& { return m_info; }

        auto read(std::span<float> into) -> std::expected<std::size_t, rei::error> {
            const auto wanted = static_cast<media::ticks>(into.size() / m_info.channels.count);
            const auto given = std::min(wanted, m_length - m_place);
            std::ranges::fill(into, 0.0F);
            m_place += given;
            return static_cast<std::size_t>(given) * m_info.channels.count;
        }

        auto seek(std::chrono::nanoseconds time) -> std::expected<void, rei::error> {
            m_place = std::min(media::time_base{.denominator = m_info.rate}.to_ticks(time), m_length);
            return {};
        }
    };

#if defined(__linux__)
    class unreachable_sound_server {
      private:
        std::optional<std::string> m_before;

      public:
        unreachable_sound_server() {
            if (const auto* const before = std::getenv("PULSE_SERVER")) {
                m_before = before;
            }

            ::setenv("PULSE_SERVER", "unix:/tmp/no-such-folder/native", 1);
        }

        unreachable_sound_server(const unreachable_sound_server&) = delete;
        auto operator=(const unreachable_sound_server&) -> unreachable_sound_server& = delete;

        ~unreachable_sound_server() {
            if (m_before) {
                ::setenv("PULSE_SERVER", m_before->c_str(), 1);
            } else {
                ::unsetenv("PULSE_SERVER");
            }
        }
    };
#endif

    struct overheard_speaker {
        media::speaker speaker;
        std::shared_ptr<std::optional<nsh::player_signals>> signals;
    };
} // namespace rei::nsh::tests

namespace rei::nsh {
    template <> struct played_through<tests::overheard_speaker> {
        static auto open(tests::overheard_speaker source, const nsh::player_signals& signals,
                         const nsh::player_settings& settings)
            -> std::expected<detail::speaker_engine, rei::error> {
            source.signals->emplace(signals);
            return nsh::played_through<media::speaker>::open(std::move(source.speaker), signals, settings);
        }
    };
} // namespace rei::nsh

namespace rei::nsh::tests {
    static_assert(std::constructible_from<nsh::audio_player, media::audio> &&
                  std::constructible_from<nsh::audio_player, media::speaker> &&
                  !std::constructible_from<nsh::audio_player, media::audio&> &&
                  !std::constructible_from<nsh::audio_player, media::sound>);
    static_assert(std::constructible_from<nsh::sound, const media::sound&> &&
                  !std::constructible_from<nsh::sound, media::audio>);

    template <typename Run> auto button(std::string_view label, Run run) -> nsh::view {
        return nsh::view().on_press(std::move(run)).child(nsh::text(label));
    }

    auto told(const nsh::audio_player& player) -> std::string {
        const auto state = player.state();
        const auto position = player.position();
        const auto duration = player.duration();
        const auto error = player.error();
        if (!state || !position || !duration || !error) {
            return "no player";
        }

        constexpr auto names =
            std::array<std::string_view, 6>{"idle", "loading", "playing", "paused", "ended", "failed"};
        const auto milliseconds = [](std::chrono::nanoseconds time) -> std::string {
            return std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(time).count());
        };
        return std::format("{} at {} of {}{}", names.at(std::to_underlying(*state)), milliseconds(*position),
                           duration->transform(milliseconds).value_or("?"),
                           error
                               ->transform([](const rei::error& failed) -> std::string {
                                   return ": " + failed.code().message();
                               })
                               .value_or(""));
    }

    template <typename Condition> auto eventually(const Condition& condition) -> bool {
        const auto limit = std::chrono::steady_clock::now() + 20s;
        while (!condition()) {
            if (std::chrono::steady_clock::now() > limit) {
                return false;
            }

            std::this_thread::sleep_for(1ms);
        }

        return true;
    }

    auto code_of(const std::expected<void, rei::error>& answer) -> std::error_code {
        return answer ? std::error_code{} : answer.error().code();
    }

    TEST(media_player, plays_a_media_audio_to_its_end) {
        REI_RECORD_OR_SKIP(recorder, media::sound_info{});
        const auto rate = recorder->heard().info.rate;
        const auto file = std::filesystem::path{::testing::TempDir()} / "nsh_media_player.wav";
        auto drawn = std::mt19937{};
        auto values = std::vector<float>(std::size_t{rate / 2} * 6 / 10);
        std::ranges::generate(values, [&] -> float { return media::tests::signal(drawn() >> 12U); });
        const auto loudest = std::ranges::max(values);
        const auto saved = media::sound::make({.rate = rate / 2, .channels = media::mono}, std::move(values))
                               .and_then([&](const media::sound& made) -> std::expected<void, rei::error> {
                                   return made.save(file, media::pcm{.format = media::pcm_format::f32le});
                               });
        ASSERT_TRUE(saved) << saved.error();
        auto audio = media::audio::open(file, {.rate = rate, .channels = media::stereo});
        ASSERT_TRUE(audio && audio->seek(100ms));

        auto at_once = std::string{};
        auto now = std::string{};
        auto states = std::vector<nsh::player_state>{};
        auto app = nsh::testing::headless::start(
            [&] -> std::expected<nsh::view, rei::error> {
                const auto player = nsh::audio_player{*std::move(audio), {.volume = 0.25F}};
                const auto asks = [player, &at_once](std::string_view label,
                                                     const auto& command) -> nsh::view {
                    return tests::button(label, [=, &at_once] -> std::expected<void, rei::error> {
                        return command().transform([&] -> void { at_once = tests::told(player); });
                    });
                };

                const auto unpressed = nsh::signal{true};
                return nsh::effect([player, &now] -> void { now = tests::told(player); })
                    .and_then([&] -> std::expected<void, rei::error> {
                        return nsh::effect([player, &states] -> std::expected<void, rei::error> {
                            return player.state().transform(
                                [&](nsh::player_state state) -> void { states.push_back(state); });
                        });
                    })
                    .transform([&] -> nsh::view {
                        return nsh::view()
                            .child(asks("pause",
                                        [=] -> std::expected<void, rei::error> { return player.pause(); }))
                            .child(
                                asks("seek",
                                     [=] -> std::expected<void, rei::error> { return player.seek(200ms); }))
                            .child(nsh::when(unpressed, [=] -> nsh::view {
                                return asks("play", [=] -> std::expected<void, rei::error> {
                                    return player.play().and_then([&] -> std::expected<void, rei::error> {
                                        return unpressed.set(false);
                                    });
                                });
                            }));
                    });
            },
            nsh::testing::clock::manual);
        ASSERT_TRUE(app) << app.error();
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(now, "idle at 100 of 600");

        step = app->press("pause");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(at_once, "idle at 100 of 600");
        step = app->press("play");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(at_once, "loading at 100 of 600");
        EXPECT_TRUE(tests::eventually([&] -> bool {
            step = app->run_for(100ms);
            return !step || states.back() == nsh::player_state::ended;
        })) << now;
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(now, "ended at 600 of 600");
        EXPECT_LE(std::erase(states, nsh::player_state::playing), 1uz);
        EXPECT_EQ(states, (std::vector{
                              nsh::player_state::idle,
                              nsh::player_state::loading,
                              nsh::player_state::ended,
                          }));

        auto recording = recorder->heard();
        ASSERT_TRUE(tests::eventually([&] -> bool {
            recording = recorder->heard();
            const auto sounding =
                std::ranges::count_if(recording.samples, [](float sample) -> bool { return sample != 0.0F; });
            return sounding >= std::int64_t{rate / 2} * recording.info.channels.count;
        }));
        EXPECT_LT(std::ranges::max(recording.samples), loudest / 2);

        step = app->press("seek");
        ASSERT_TRUE(step) << step.error();
        EXPECT_EQ(at_once, "paused at 200 of 600");
    }

    TEST(media_player, the_position_moves_every_100_ms) {
        REI_RECORD_OR_SKIP(recorder, media::sound_info{});
        auto held = std::make_shared<const std::monostate>();
        const auto alive = std::weak_ptr{held};
        auto speaker = media::speaker::make(
            tests::silence{{.rate = recorder->heard().info.rate}, 250ms, std::exchange(held, {})});
        ASSERT_TRUE(speaker) << speaker.error();
        speaker->looped(true);
        speaker->play();
        ASSERT_TRUE(
            tests::eventually([&] -> bool { return speaker->state() == media::speaker_state::playing; }));

        constexpr auto wanted = 20uz;
        auto at_once = std::string{};
        auto moved = std::vector<std::chrono::steady_clock::time_point>{};
        auto moves = std::atomic<std::size_t>{0};
        auto ticks = std::atomic<std::size_t>{0};
        auto app = nsh::testing::headless::start([&] -> std::expected<nsh::view, rei::error> {
            const auto signals = std::make_shared<std::optional<nsh::player_signals>>();
            const auto player = nsh::audio_player{
                tests::overheard_speaker{.speaker = *std::move(speaker), .signals = signals},
                {.looped = true},
            };
            at_once = tests::told(player);
            return nsh::effect([player, &moved, &moves] -> std::expected<void, rei::error> {
                       return player.position().transform([&](std::chrono::nanoseconds) -> void {
                           moved.push_back(std::chrono::steady_clock::now());
                           moves = moved.size();
                       });
                   })
                .and_then([&] -> std::expected<nsh::spawned, rei::error> {
                    return nsh::set_interval(100ms, [&ticks] -> void { ticks++; });
                })
                .transform([&](nsh::spawned timer) -> nsh::view {
                    timer.detach();
                    return nsh::view()
                        .child(nsh::text([player] -> std::string { return tests::told(player); }))
                        .child(tests::button("pause",
                                             [=] -> std::expected<void, rei::error> {
                                                 return player.pause().and_then(
                                                     [&] -> std::expected<void, rei::error> {
                                                         return (*signals)->position.set(1h);
                                                     });
                                             }))
                        .child(tests::button("play once",
                                             [=] -> std::expected<void, rei::error> {
                                                 return player.looped(false).and_then(
                                                     [&] -> std::expected<void, rei::error> {
                                                         return player.play();
                                                     });
                                             }))
                        .child(tests::button("play and close", [=] -> std::expected<void, rei::error> {
                            return player.play().and_then(
                                [&] -> std::expected<void, rei::error> { return player.close(); });
                        }));
                });
        });
        ASSERT_TRUE(app) << app.error();
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        EXPECT_TRUE(at_once.starts_with("playing at ") && at_once.ends_with(" of ?")) << at_once;

        ASSERT_TRUE(tests::eventually([&] -> bool { return moves > wanted; })) << moves;
        step = app->press("pause");
        ASSERT_TRUE(step) << step.error();
        auto apart = std::vector<double>{};
        for (auto i = 1uz; i <= wanted; i++) {
            apart.push_back(std::chrono::duration<double, std::milli>{moved[i] - moved[i - 1]}.count());
        }
        std::ranges::sort(apart);
        std::println("position: {} changes, median {:.1f} ms, at most {:.1f} ms", wanted, apart[wanted / 2],
                     apart.back());
        EXPECT_GT(apart[wanted / 2], 70.0);
        EXPECT_LT(apart[wanted / 2], 180.0);

        const auto paused = ticks.load();
        ASSERT_TRUE(tests::eventually([&] -> bool { return ticks > paused + 3; }));
        step = app->shows("paused at 3600000 of ?");
        EXPECT_TRUE(step) << step.error();
        step = app->press("play once");
        ASSERT_TRUE(step) << step.error();
        step = app->wait_for("ended at 250 of ?");
        EXPECT_TRUE(step) << step.error();

        EXPECT_FALSE(alive.expired());
        step = app->press("play and close");
        EXPECT_TRUE(alive.expired());
        ASSERT_TRUE(step) << step.error();
        const auto closed = ticks.load();
        EXPECT_TRUE(tests::eventually([&] -> bool { return ticks > closed + 2; }));
    }

    TEST(media_player, a_rate_other_than_one_is_not_supported) {
        const auto made = [](const nsh::player_settings& settings) -> nsh::audio_player {
            return nsh::audio_player{media::speaker::make(tests::silence{{}, 100ms}).value(), settings};
        };
        const auto answers_of = [](const nsh::audio_player& player) -> std::vector<std::error_code> {
            return {
                tests::code_of(player.preload()),    tests::code_of(player.rate(1.0F)),
                tests::code_of(player.volume(0.5F)), tests::code_of(player.looped(true)),
                tests::code_of(player.seek(50ms)),   tests::code_of(player.pause()),
            };
        };
        auto said = std::vector<std::string>{};
        auto rates = std::vector<std::error_code>{};
        auto plain_answers = std::vector<std::error_code>{};
        auto fast_answers = std::vector<std::error_code>{};
        auto app = nsh::testing::headless::start([&] -> nsh::view {
            const auto plain = made({});
            const auto fast = made({.rate = 1.5F});
            rates = {tests::code_of(plain.rate(1.5F)), tests::code_of(plain.rate(0.5F))};
            plain_answers = answers_of(plain);
            fast_answers = answers_of(fast);
            said = {tests::told(plain), tests::told(fast), std::format("{}", plain.rate())};
            return {};
        });
        ASSERT_TRUE(app) << app.error();
        const auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();

        const auto refused = media::make_error_code(media::error_code::not_supported);
        EXPECT_EQ(refused, std::errc::not_supported);
        EXPECT_EQ(rates, (std::vector{refused, refused}));
        EXPECT_EQ(plain_answers, std::vector<std::error_code>(6));
        EXPECT_EQ(fast_answers, std::vector(6, refused));
        EXPECT_EQ(said, (std::vector<std::string>{
                            "idle at 50 of ?",
                            "failed at 0 of ?: not supported",
                            "1",
                        }));
    }

    TEST(media_player, without_a_device_state_is_failed_with_the_error) {
#if defined(__APPLE__)
        const auto address = AudioObjectPropertyAddress{
            .mSelector = kAudioHardwarePropertyDefaultOutputDevice,
            .mScope = kAudioObjectPropertyScopeGlobal,
            .mElement = kAudioObjectPropertyElementMain,
        };
        auto device = AudioObjectID{};
        auto size = static_cast<UInt32>(sizeof(device));
        AudioObjectGetPropertyData(kAudioObjectSystemObject, &address, 0, nullptr, &size, &device);
        const auto has_output = device != kAudioObjectUnknown;
#elif defined(_WIN32)
        const auto has_output = waveOutGetNumDevs() > 0;
#else
        const auto server = tests::unreachable_sound_server{};
        const auto has_output = false;
#endif
        if (has_output) {
            GTEST_SKIP() << "this machine has a sound output";
        }

        auto at_once = std::string{};
        auto now = std::string{};
        auto app = nsh::testing::headless::start(
            [&] -> std::expected<nsh::view, rei::error> {
                const auto player =
                    nsh::audio_player{media::speaker::make(tests::silence{{}, 100ms}).value()};
                return nsh::effect([player, &now] -> void { now = tests::told(player); })
                    .transform([&] -> nsh::view {
                        return tests::button("play", [player, &at_once] -> std::expected<void, rei::error> {
                            return player.play().transform([&] -> void { at_once = tests::told(player); });
                        });
                    });
            },
            nsh::testing::clock::manual);
        ASSERT_TRUE(app) << app.error();
        auto step = app->first_render();
        ASSERT_TRUE(step) << step.error();
        constexpr auto failed = std::string_view{"failed at 0 of ?: no sound output"};
        for (auto i = 0; i < 2; i++) {
            step = app->press("play");
            ASSERT_TRUE(step) << step.error();
            EXPECT_TRUE(at_once == "loading at 0 of ?" || at_once == failed) << at_once;
            EXPECT_TRUE(tests::eventually([&] -> bool {
                step = app->run_for(100ms);
                return !step || now == failed;
            })) << now;
            ASSERT_TRUE(step) << step.error();
        }
    }

    TEST(media_sound, loads_with_its_length) {
        const auto file = std::filesystem::path{::testing::TempDir()} / "nsh_media_sound.wav";
        for (const auto& channels : {
                 media::mono,
                 media::stereo,
                 media::surround_5_1,
                 media::channel_layout{.count = 4, .speakers = 0x603},
             }) {
            SCOPED_TRACE(channels.count);
            auto values = std::vector<float>(std::size_t{11'025} * channels.count);
            auto drawn = std::mt19937{};
            std::ranges::generate(values, [&] -> float { return media::tests::signal(drawn()); });
            const auto sound = media::sound::make({.rate = 44'100, .channels = channels}, std::move(values));
            ASSERT_TRUE(sound) << sound.error();

            constexpr auto riff_header = 12uz;
            const auto encoded = nsh::encoded_from<media::sound>::encode(*sound);
            ASSERT_TRUE(encoded) << encoded.error();
            const auto riff_size = std::span{*encoded}.subspan<4, sizeof(std::uint32_t)>();
            auto stated = std::uint32_t{};
            std::ranges::copy(riff_size, std::as_writable_bytes(std::span{&stated, 1}).begin());
            EXPECT_EQ(stated + 8, encoded->size());

            const auto saved = sound->save(file, media::pcm{.format = media::pcm_format::f32le});
            ASSERT_TRUE(saved) << saved.error();
            auto written = std::ifstream{file, std::ios::binary};
            const auto bytes = std::vector<char>{std::istreambuf_iterator<char>{written}, {}};
            const auto chunks = std::span{*encoded}.subspan(riff_header);
            ASSERT_GT(bytes.size(), chunks.size());
            EXPECT_TRUE(std::ranges::equal(std::as_bytes(std::span{bytes}).last(chunks.size()), chunks));

            auto app = nsh::testing::headless::start([&] -> nsh::text {
                return nsh::text([click = nsh::sound{*sound}] -> std::string {
                    const auto length = click.duration();
                    if (!length || !*length) {
                        return "no length";
                    }

                    return std::format("{}", std::chrono::duration<double, std::milli>{**length});
                });
            });
            ASSERT_TRUE(app) << app.error();
            const auto step = app->wait_for("250ms");
            EXPECT_TRUE(step) << step.error();
        }
    }
} // namespace rei::nsh::tests
