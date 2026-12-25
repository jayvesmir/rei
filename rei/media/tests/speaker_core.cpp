#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <semaphore>
#include <span>
#include <stop_token>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/speaker.hpp"
#include "rei/media/speaker/core.hpp"
#include "rei/media/speaker/output.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    namespace {
        using namespace std::chrono_literals;
        using detail::speaker_task;
        using media::speaker_state;
        using tasks = std::vector<detail::speaker_task>;

        auto counted(media::ticks first, media::ticks length, const std::vector<float>& channels = {1})
            -> std::vector<float> {
            auto values = std::vector<float>{};
            for (auto i = first; i < first + length; i++) {
                for (const auto factor : channels) {
                    values.push_back(static_cast<float>(i + 1) * factor);
                }
            }

            return values;
        }

        auto then(std::vector<float> values, const std::vector<float>& more) -> std::vector<float> {
            values.append_range(more);
            return values;
        }

        struct counting_source {
            media::ticks length{};
            std::vector<float> channels{1};
            std::optional<media::ticks> damaged{};
            bool seekable{true};
            media::ticks place{};
            std::vector<std::chrono::nanoseconds> sought{};
            std::function<auto()->void> meanwhile{};

            auto read(std::span<float> into) -> std::expected<std::size_t, rei::error> {
                if (const auto called = std::exchange(meanwhile, {})) {
                    called();
                }
                if (damaged == place) {
                    damaged.reset();
                    return std::unexpected(rei::error{media::error_code::invalid_data});
                }

                const auto wanted = static_cast<media::ticks>(into.size() / channels.size());
                const auto values =
                    counted(place, std::clamp(length - place, media::ticks{}, wanted), channels);
                std::ranges::copy(values, into.begin());
                place += static_cast<media::ticks>(values.size() / channels.size());
                return values.size();
            }

            auto seek(std::chrono::nanoseconds time) -> std::expected<void, rei::error> {
                sought.push_back(time);
                if (!seekable) {
                    return std::unexpected(rei::error{media::error_code::truncated});
                }

                place = time / 1ms;
                return {};
            }
        };

        struct bench {
            tests::counting_source source;
            detail::speaker_core core;
            std::expected<media::channel_layout, rei::error> output;
            std::expected<void, rei::error> start;
            std::chrono::milliseconds latency{30};
            media::ticks dropped{};
            media::ticks asked{};
            detail::speaker_time now;

            explicit bench(tests::counting_source played, const media::channel_layout& channels = media::mono)
                : source(std::move(played)),
                  core(detail::speaker_source{
                      .info = {.rate = 1'000, .channels = channels},
                      .position = {},
                      .read = [this](std::span<float> into) -> std::expected<std::size_t, rei::error> {
                          return source.read(into);
                      },
                      .seek = [this](std::chrono::nanoseconds time) -> std::expected<void, rei::error> {
                          return source.seek(time);
                      },
                  }),
                  output(channels) {}

            auto serve() -> tests::tasks {
                auto done = tests::tasks{};
                for (auto i = 0; i < 1'000; i++) {
                    const auto task = core.next(now);
                    switch (task) {
                    case speaker_task::open:
                        asked = 0;
                        core.opened(output);
                        break;
                    case speaker_task::close:
                        core.closed();
                        break;
                    case speaker_task::start:
                        core.started(start);
                        break;
                    case speaker_task::stop:
                        core.stopped(std::exchange(dropped, 0), now);
                        break;
                    case speaker_task::flush:
                        asked = 0;
                        core.flushed();
                        break;
                    case speaker_task::read:
                        core.read();
                        continue;
                    case speaker_task::wait:
                    case speaker_task::sleep:
                        return done;
                    }

                    done.push_back(task);
                }

                ADD_FAILURE() << "the core never comes to rest";
                return done;
            }

            auto pass(std::chrono::nanoseconds time) -> tests::tasks {
                now += time;
                return serve();
            }

            auto play() -> tests::tasks {
                core.play(now);
                return serve();
            }

            auto block(media::ticks length) -> std::vector<float> {
                auto samples = std::vector<float>(static_cast<std::size_t>(length) * output->count, 7.0f);
                core.heard(asked, now + latency);
                core.fill(samples);
                asked += length;
                return samples;
            }

            auto state() -> media::speaker_state { return core.state(now); }
            [[nodiscard]] auto position() const -> std::chrono::nanoseconds { return core.position(now); }
        };

        TEST(speaker_core, plays_from_the_time_its_first_block_is_due_until_its_last_sample_was_heard) {
            auto device = bench{{.length = 130}};
            device.latency = 30ms;
            EXPECT_EQ(device.state(), speaker_state::paused);
            device.core.play(device.now);
            EXPECT_EQ(device.state(), speaker_state::starting);
            EXPECT_EQ(device.serve(), (tasks{speaker_task::open, speaker_task::start}));

            EXPECT_EQ(device.block(50), counted(0, 50));
            device.pass(29ms);
            EXPECT_EQ(device.state(), speaker_state::starting);
            EXPECT_EQ(device.position(), 0ms);
            device.now += 11ms;
            EXPECT_EQ(device.state(), speaker_state::playing);
            EXPECT_EQ(device.position(), 10ms);

            device.core.heard(0, device.now - 5ms);
            EXPECT_EQ(device.position(), 10ms);
            device.pass(6ms);
            EXPECT_EQ(device.position(), 11ms);
            device.pass(1h);
            EXPECT_EQ(device.position(), 50ms);

            EXPECT_EQ(device.block(100), then(counted(50, 80), std::vector<float>(20)));
            EXPECT_EQ(device.pass(109ms), tasks{});
            EXPECT_EQ(device.state(), speaker_state::playing);
            EXPECT_EQ(device.position(), 129ms);
            EXPECT_EQ(device.pass(1ms), tasks{speaker_task::stop});
            EXPECT_EQ(device.state(), speaker_state::ended);
            EXPECT_EQ(device.position(), 130ms);

            device.core.play(device.now);
            EXPECT_EQ(device.state(), speaker_state::starting);
            EXPECT_EQ(device.position(), 0ms);
            EXPECT_EQ(device.serve(), (tasks{speaker_task::flush, speaker_task::start}));
            EXPECT_EQ(device.block(20), counted(0, 20));
        }

        TEST(speaker_core, a_pause_keeps_the_place_and_hands_dropped_samples_over_again) {
            auto device = bench{{.length = 1'000}};
            device.latency = 30ms;
            device.play();
            for (auto i = 0; i < 3; i++) {
                EXPECT_EQ(device.block(37), counted(i * 37, 37));
                device.pass(37ms);
            }

            device.core.pause(device.now);
            EXPECT_EQ(device.state(), speaker_state::paused);
            device.now += 4ms;
            EXPECT_EQ(device.position(), 81ms);
            device.dropped = 111 - 85;
            EXPECT_EQ(device.serve(), tasks{speaker_task::stop});
            EXPECT_EQ(device.pass(1h), tasks{});
            EXPECT_EQ(device.position(), 81ms);
            EXPECT_EQ(device.block(10), std::vector<float>(10));

            device.core.play(device.now);
            EXPECT_EQ(device.state(), speaker_state::starting);
            EXPECT_EQ(device.serve(), (tasks{speaker_task::flush, speaker_task::start}));
            EXPECT_EQ(device.block(37), counted(85, 37));
            device.pass(40ms);
            EXPECT_EQ(device.state(), speaker_state::playing);
            EXPECT_EQ(device.position(), 95ms);

            device.core.pause(device.now);
            EXPECT_EQ(device.serve(), tasks{speaker_task::stop});
            device.pass(1h);
            EXPECT_EQ(device.play(), tasks{speaker_task::start});
            EXPECT_EQ(device.position(), 95ms);
            EXPECT_EQ(device.block(20), counted(122, 20));
            device.pass(35ms);
            EXPECT_EQ(device.position(), 127ms);

            for (const auto drops : {false, true}) {
                auto hasty = bench{{.length = 100}};
                hasty.play();
                for (auto i = 0; i < 5; i++) {
                    hasty.block(20);
                    hasty.pass(20ms);
                }

                hasty.block(20);
                EXPECT_EQ(hasty.position(), 70ms);
                auto unheard = media::ticks{46};
                auto handed = std::vector<float>(20);
                for (auto i = 0; i < 2; i++) {
                    hasty.core.pause(hasty.now);
                    hasty.now += 4ms;
                    hasty.dropped = drops ? unheard : 0;
                    EXPECT_EQ(hasty.serve(), tasks{speaker_task::stop});
                    hasty.now += 1h;
                    EXPECT_EQ(hasty.position(), i == 0 ? 70ms : 74ms);
                    EXPECT_EQ(hasty.play(), drops ? (tasks{speaker_task::flush, speaker_task::start})
                                                  : tasks{speaker_task::start});
                    EXPECT_EQ(hasty.state(), speaker_state::starting);
                    EXPECT_EQ(hasty.position(), 74ms);
                    hasty.core.fill(handed);
                    hasty.asked += 20;
                    unheard = drops ? 20 : unheard + 20;
                }

                EXPECT_EQ(handed, drops ? counted(74, 20) : std::vector<float>(20));
                hasty.latency = std::chrono::milliseconds{unheard};
                hasty.block(20);
                hasty.pass(25ms);
                EXPECT_EQ(hasty.position(), 99ms);
                EXPECT_EQ(hasty.pass(1ms), tasks{speaker_task::stop});
                EXPECT_EQ(hasty.state(), speaker_state::ended);
            }

            auto forgetful = bench{{.length = 1'000}};
            forgetful.play();
            for (auto i = 0; i < 20; i++) {
                forgetful.block(20);
                forgetful.pass(20ms);
            }

            forgetful.core.pause(forgetful.now);
            forgetful.dropped = 400;
            forgetful.serve();
            forgetful.play();
            const auto again = forgetful.block(20);
            EXPECT_GT(again.front(), 250.0f);
            EXPECT_LE(again.front(), 271.0f);
        }

        TEST(speaker_core, a_seek_moves_the_place_at_once_and_drops_what_was_queued) {
            auto device = bench{{.length = 10'000}};
            device.play();
            device.block(40);
            device.pass(30ms);

            device.core.seek(5s, device.now);
            EXPECT_EQ(device.state(), speaker_state::starting);
            EXPECT_EQ(device.position(), 5s);
            device.dropped = 10;
            EXPECT_EQ(device.serve(), (tasks{speaker_task::stop, speaker_task::flush, speaker_task::start}));
            EXPECT_EQ(device.source.sought, (std::vector<std::chrono::nanoseconds>{0s, 5s}));
            EXPECT_EQ(device.block(20), counted(5'000, 20));
            device.pass(40ms);
            EXPECT_EQ(device.state(), speaker_state::playing);
            EXPECT_EQ(device.position(), 5'010ms);

            device.core.pause(device.now);
            device.core.seek(-1s, device.now);
            EXPECT_EQ(device.position(), 0s);
            device.core.seek(9'990ms, device.now);
            EXPECT_EQ(device.state(), speaker_state::paused);
            EXPECT_EQ(device.position(), 9'990ms);
            EXPECT_EQ(device.serve(), tasks{speaker_task::stop});
            EXPECT_EQ(device.play(), (tasks{speaker_task::flush, speaker_task::start}));
            EXPECT_EQ(device.block(20), then(counted(9'990, 10), std::vector<float>(10)));
            device.pass(40ms);
            EXPECT_EQ(device.state(), speaker_state::ended);
            device.core.changed(rei::error{media::error_code::no_device}, device.now);
            EXPECT_EQ(device.state(), speaker_state::ended);

            device.core.seek(1s, device.now);
            EXPECT_EQ(device.state(), speaker_state::paused);
            EXPECT_EQ(device.position(), 1s);
            device.play();
            EXPECT_EQ(device.block(20), counted(1'000, 20));

            device.source.meanwhile = [&device] -> void { device.core.seek(3s, device.now); };
            device.core.seek(2s, device.now);
            device.serve();
            EXPECT_EQ(device.position(), 3s);
            EXPECT_EQ(device.block(20), counted(3'000, 20));
        }

        TEST(speaker_core, a_lost_device_fails_and_play_opens_it_again) {
            const auto no_device = rei::error{media::error_code::no_device};
            auto device = bench{{.length = 1'000}};
            device.latency = 10ms;
            device.play();
            device.block(20);
            device.pass(20ms);
            device.block(20);
            device.pass(5ms);

            device.core.changed(no_device, device.now);
            EXPECT_EQ(device.state(), speaker_state::failed);
            EXPECT_EQ(device.core.error(), no_device);
            EXPECT_EQ(device.pass(1h), (tasks{speaker_task::stop, speaker_task::close}));
            EXPECT_EQ(device.position(), 15ms);

            device.output = std::unexpected(no_device);
            device.core.play(device.now);
            EXPECT_EQ(device.state(), speaker_state::starting);
            EXPECT_FALSE(device.core.error());
            EXPECT_EQ(device.serve(), tasks{speaker_task::open});
            EXPECT_EQ(device.state(), speaker_state::failed);
            EXPECT_EQ(device.core.error(), no_device);

            const auto broken = rei::error{media::error_code::device_failed};
            device.output = media::mono;
            device.start = std::unexpected(broken);
            EXPECT_EQ(device.play(), (tasks{speaker_task::open, speaker_task::start, speaker_task::close}));
            EXPECT_EQ(device.state(), speaker_state::failed);
            EXPECT_EQ(device.core.error(), broken);
            EXPECT_EQ(device.position(), 15ms);

            device.start = {};
            EXPECT_EQ(device.play(), (tasks{speaker_task::open, speaker_task::start}));
            EXPECT_EQ(device.block(40), counted(15, 40));
            device.pass(20ms);
            EXPECT_EQ(device.state(), speaker_state::playing);
            EXPECT_EQ(device.position(), 25ms);

            device.core.changed(no_device, device.now);
            device.core.play(device.now);
            device.now += 10ms;
            EXPECT_EQ(device.state(), speaker_state::starting);
            EXPECT_EQ(device.position(), 25ms);
            EXPECT_EQ(device.serve(), (tasks{speaker_task::stop, speaker_task::close, speaker_task::open,
                                             speaker_task::start}));
            EXPECT_EQ(device.block(20), counted(25, 20));

            device.core.pause(device.now);
            device.core.changed(no_device, device.now);
            device.core.seek(500ms, device.now);
            EXPECT_EQ(device.state(), speaker_state::failed);
            EXPECT_EQ(device.core.error(), no_device);
            EXPECT_EQ(device.position(), 500ms);
            device.serve();
            EXPECT_EQ(device.play(), (tasks{speaker_task::open, speaker_task::start}));
            EXPECT_EQ(device.block(20), counted(500, 20));

            device.core.pause(device.now);
            device.serve();
            device.core.seek(700ms, device.now);
            device.core.play(device.now);
            ASSERT_EQ(device.core.next(device.now), speaker_task::flush);
            device.core.pause(device.now);
            device.core.flushed();
            device.core.changed(no_device, device.now);
            EXPECT_EQ(device.position(), 700ms);
            EXPECT_EQ(device.play(), (tasks{speaker_task::close, speaker_task::open, speaker_task::start}));
            EXPECT_EQ(device.block(20), counted(700, 20));
        }

        TEST(speaker_core, another_output_goes_on_from_what_was_heard_in_its_own_channels) {
            auto device = bench{{.length = 1'000, .channels = {1, 3}}, media::stereo};
            device.latency = 10ms;
            device.play();
            EXPECT_EQ(device.block(20), counted(0, 20, {1, 3}));
            device.pass(20ms);
            EXPECT_EQ(device.block(20), counted(20, 20, {1, 3}));

            device.output = media::mono;
            device.core.changed(std::nullopt, device.now);
            device.core.changed(rei::error{media::error_code::no_device}, device.now);
            EXPECT_EQ(device.serve(), (tasks{speaker_task::stop, speaker_task::close, speaker_task::open,
                                             speaker_task::start}));
            EXPECT_EQ(device.state(), speaker_state::playing);
            EXPECT_EQ(device.position(), 10ms);
            EXPECT_EQ(device.block(100), counted(10, 100, {2}));
            device.pass(20ms);
            EXPECT_EQ(device.position(), 20ms);

            device.core.pause(device.now);
            device.output = media::stereo;
            device.core.changed(std::nullopt, device.now);
            EXPECT_EQ(device.serve(), (tasks{speaker_task::stop, speaker_task::close}));
            EXPECT_EQ(device.state(), speaker_state::paused);
            EXPECT_EQ(device.play(), (tasks{speaker_task::open, speaker_task::start}));
            EXPECT_EQ(device.block(40), counted(20, 40, {1, 3}));

            auto unnamed = bench{{.length = 1'000, .channels = {1, 2, 3}}, {.count = 3, .speakers = 0}};
            unnamed.output = media::stereo;
            EXPECT_EQ(unnamed.play(), (tasks{speaker_task::open, speaker_task::close}));
            EXPECT_EQ(unnamed.core.error(), rei::error{media::error_code::not_supported});
        }

        TEST(speaker_core, a_loop_goes_from_the_length_to_0_when_the_next_round_is_heard) {
            auto device = bench{{.length = 30}};
            device.core.looped(true);
            device.core.seek(20ms, device.now);
            device.play();
            EXPECT_EQ(device.block(75),
                      then(then(counted(20, 10), counted(0, 30)), then(counted(0, 30), counted(0, 5))));
            device.pass(39ms);
            EXPECT_EQ(device.position(), 29ms);
            device.pass(1ms);
            EXPECT_EQ(device.position(), 0ms);
            device.pass(64ms);
            EXPECT_EQ(device.position(), 4ms);
            device.core.seek(30ms, device.now);
            EXPECT_EQ(device.position(), 30ms);
            device.serve();
            EXPECT_EQ(device.block(10), counted(0, 10));

            auto half = bench{{.length = 150}};
            half.core.looped(true);
            half.core.seek(10ms, half.now);
            half.play();
            half.block(200);
            half.now += 170ms;
            EXPECT_EQ(half.position(), 0ms);

            auto late = bench{{.length = 200}};
            late.latency = 10ms;
            late.core.looped(true);
            late.play();
            late.block(200);
            late.now += 1h;
            EXPECT_EQ(late.position(), 200ms);
            late.serve();
            EXPECT_EQ(late.block(20), counted(0, 20));
            late.pass(9ms);
            EXPECT_EQ(late.position(), 200ms);
            late.pass(1ms);
            EXPECT_EQ(late.position(), 0ms);

            auto empty = bench{{}};
            empty.core.looped(true);
            empty.play();
            EXPECT_EQ(empty.state(), speaker_state::ended);
        }

        TEST(speaker_core, a_loop_that_is_turned_off_ends_with_the_round_that_was_begun) {
            auto device = bench{{.length = 30}};
            device.latency = 50ms;
            device.core.looped(true);
            device.play();
            device.block(30);
            device.pass(30ms);
            device.core.looped(false);
            EXPECT_EQ(device.block(10), std::vector<float>(10));
            device.pass(10ms);
            device.core.looped(true);
            EXPECT_EQ(device.block(10), counted(0, 10));
            device.pass(10ms);
            device.core.looped(false);
            EXPECT_EQ(device.block(30), then(counted(10, 20), std::vector<float>(10)));

            device.pass(30ms);
            EXPECT_EQ(device.position(), 30ms);
            device.pass(10ms);
            EXPECT_EQ(device.position(), 0ms);
            EXPECT_EQ(device.pass(29ms), tasks{});
            EXPECT_EQ(device.state(), speaker_state::playing);
            device.now += 1ms;
            device.core.pause(device.now);
            EXPECT_EQ(device.state(), speaker_state::ended);
            EXPECT_EQ(device.position(), 30ms);
            device.core.looped(true);
            EXPECT_EQ(device.block(10), std::vector<float>(10));

            auto once = bench{{.length = 30}};
            once.play();
            once.block(10);
            once.core.looped(true);
            once.serve();
            EXPECT_EQ(once.block(40), then(counted(10, 20), counted(0, 20)));

            auto early = bench{{.length = 100}};
            early.core.looped(true);
            early.core.seek(100ms, early.now);
            EXPECT_EQ(early.play(), (tasks{speaker_task::open, speaker_task::start}));
            early.core.looped(false);
            EXPECT_EQ(early.serve(), tasks{speaker_task::stop});
            EXPECT_EQ(early.state(), speaker_state::ended);
            EXPECT_EQ(early.play(), (tasks{speaker_task::flush, speaker_task::start}));
            EXPECT_EQ(early.block(20), counted(0, 20));
        }

        TEST(speaker_core, a_late_source_is_silence_and_a_failed_one_is_heard_up_to_its_failure) {
            auto device = bench{{.length = 1'000}};
            device.latency = 10ms;
            device.play();
            EXPECT_EQ(device.block(250), then(counted(0, 200), std::vector<float>(50)));
            device.now += 240ms;
            EXPECT_EQ(device.position(), 200ms);
            device.serve();
            EXPECT_EQ(device.state(), speaker_state::playing);
            EXPECT_EQ(device.block(20), counted(200, 20));
            device.pass(9ms);
            EXPECT_EQ(device.position(), 200ms);
            device.pass(6ms);
            EXPECT_EQ(device.position(), 205ms);

            auto damaged = bench{{.length = 1'000, .damaged = 60}};
            damaged.play();
            damaged.core.looped(true);
            EXPECT_EQ(damaged.block(80), then(counted(0, 60), std::vector<float>(20)));
            EXPECT_EQ(damaged.pass(89ms), tasks{});
            EXPECT_EQ(damaged.state(), speaker_state::playing);
            EXPECT_EQ(damaged.pass(1ms), tasks{speaker_task::stop});
            EXPECT_EQ(damaged.state(), speaker_state::failed);
            EXPECT_EQ(damaged.core.error(), rei::error{media::error_code::invalid_data});
            EXPECT_EQ(damaged.position(), 60ms);
            EXPECT_EQ(damaged.play(), tasks{speaker_task::start});
            EXPECT_EQ(damaged.block(20), counted(60, 20));

            damaged.source.seekable = false;
            damaged.core.seek(500ms, damaged.now);
            damaged.serve();
            EXPECT_EQ(damaged.state(), speaker_state::failed);
            EXPECT_EQ(damaged.core.error(), rei::error{media::error_code::truncated});
            EXPECT_EQ(damaged.position(), 500ms);
            damaged.source.seekable = true;
            damaged.play();
            EXPECT_EQ(damaged.block(20), counted(500, 20));

            auto deep = bench{{.length = 10'000}};
            deep.latency = 5s;
            deep.play();
            for (auto i = 0; i < 12; i++) {
                deep.block(250);
                deep.pass(250ms);
            }
            deep.now += 2'100ms;
            EXPECT_EQ(deep.position(), 100ms);
        }

        TEST(speaker_core, a_volume_is_heard_soon_without_a_jump_and_only_from_0_to_1) {
            auto device = bench{{.length = 1'000}};
            EXPECT_TRUE(device.core.volume(0.5f));
            device.play();
            EXPECT_EQ(device.block(20), counted(0, 20, {0.5f}));

            EXPECT_TRUE(device.core.volume(1.0f));
            const auto louder = device.block(20);
            auto before = 0.5f;
            for (auto i = 0uz; i < louder.size(); i++) {
                const auto gain = louder[i] / static_cast<float>(i + 21);
                EXPECT_GE(gain, before);
                EXPECT_LT(gain, before + 0.11f);
                before = gain;
            }
            EXPECT_EQ(louder.back(), 40.0f);
            EXPECT_EQ(device.block(20), counted(40, 20));

            for (const auto refused : {-0.1f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) {
                const auto written = device.core.volume(refused);
                ASSERT_FALSE(written);
                EXPECT_EQ(written.error().code(), media::error_code::invalid_argument);
                EXPECT_EQ(device.core.volume(), 1.0f);
            }
        }

        TEST(speaker_core, what_one_thread_publishes_another_reads_whole) {
            using words = std::array<std::int64_t, 16>;
            auto shared = detail::published<words>{};
            auto begun = std::binary_semaphore{0};
            const auto writer = std::jthread{[&](const std::stop_token& stopped) -> void {
                for (auto i = std::int64_t{1}; !stopped.stop_requested(); i++) {
                    auto value = words{};
                    value.fill(i);
                    shared.store(value);
                    if (i == 1) {
                        begun.release();
                    }
                    if (i % 8 == 0) {
                        std::this_thread::sleep_for(1us);
                    }
                }
            }};

            ASSERT_TRUE(begun.try_acquire_for(20s));
            for (auto i = 0; i < 100'000; i++) {
                const auto value = shared.load();
                ASSERT_EQ(std::ranges::count(value, value.front()), std::ssize(value));
            }
        }
    } // namespace
} // namespace rei::media::tests
