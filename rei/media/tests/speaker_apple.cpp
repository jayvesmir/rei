#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/media/backend/apple/speaker.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/speaker/output.hpp"
#include "rei/media/tests/heard.hpp"
#include "rei/media/tracks.hpp"

namespace rei {
    namespace {
        using media::detail::speaker_time;
        using media::detail::system_output;
        using std::chrono::steady_clock;
        using namespace std::chrono_literals;

        constexpr auto offline_info = media::sound_info{.rate = 48'000, .channels = media::stereo};
        const auto abandoned = std::atomic<bool>{false};

        struct signal_feed {
            struct block {
                media::ticks sample;
                speaker_time due;
            };

            std::mutex mutex;
            std::condition_variable told;
            std::int64_t next{};
            std::vector<float> filled;
            std::vector<signal_feed::block> heard;
            std::vector<std::optional<rei::error>> changes;

            auto feed() -> media::detail::speaker_feed {
                return {
                    .fill = [this](std::span<float> into) -> void {
                        const auto lock = std::scoped_lock{mutex};
                        std::ranges::generate(into, [&] -> float { return media::tests::signal(next++); });
                        filled.append_range(into);
                    },
                    .heard = [this](media::ticks sample, speaker_time due) -> void {
                        const auto lock = std::scoped_lock{mutex};
                        heard.push_back({.sample = sample, .due = due});
                        told.notify_one();
                    },
                    .changed = [this](std::optional<rei::error> lost) -> void {
                        const auto lock = std::scoped_lock{mutex};
                        changes.push_back(std::move(lost));
                        told.notify_one();
                    },
                };
            }

            template <typename ConditionType> auto wait(ConditionType condition) -> bool {
                auto lock = std::unique_lock{mutex};
                return told.wait_for(lock, 10s, condition);
            }
        };

        struct offline_output {
            AudioUnit unit;
            std::expected<system_output, rei::error> output;
        };

        auto open_offline(signal_feed& source, const media::sound_info& info = offline_info)
            -> offline_output {
            AudioUnit unit = nullptr;
            media::apple::hook_units(media::apple::unit_hook{
                .opened = [&](AudioUnit opened) -> void { unit = opened; },
                .offline = true,
            });
            auto output = system_output::open(info, source.feed(), abandoned);
            media::apple::hook_units(std::nullopt);
            return {.unit = unit, .output = std::move(output)};
        }

        auto rendered(AudioUnit unit, std::uint32_t count, speaker_time due) -> std::vector<float> {
            auto samples = std::vector<float>(std::size_t{count} * offline_info.channels.count);
            auto blocks = AudioBufferList{.mNumberBuffers = 1, .mBuffers = {}};
            blocks.mBuffers[0] = {
                .mNumberChannels = offline_info.channels.count,
                .mDataByteSize = static_cast<UInt32>(samples.size() * sizeof(float)),
                .mData = samples.data(),
            };

            const auto now = steady_clock::now();
            const auto host = AudioConvertHostTimeToNanos(AudioGetCurrentHostTime());
            auto time = AudioTimeStamp{};
            time.mSampleTime =
                std::chrono::duration<double>{now.time_since_epoch()}.count() * offline_info.rate;
            time.mHostTime = AudioConvertNanosToHostTime(host + static_cast<UInt64>((due - now).count()));
            time.mFlags = kAudioTimeStampSampleHostTimeValid;
            auto flags = AudioUnitRenderActionFlags{};
            EXPECT_EQ(AudioUnitRender(unit, &flags, &time, 0, count, &blocks), noErr);
            return samples;
        }
    } // namespace

    TEST(speaker_output, without_a_device_open_says_no_device) {
        const auto address = AudioObjectPropertyAddress{
            .mSelector = kAudioHardwarePropertyDefaultOutputDevice,
            .mScope = kAudioObjectPropertyScopeGlobal,
            .mElement = kAudioObjectPropertyElementMain,
        };
        auto device = AudioObjectID{};
        auto size = static_cast<UInt32>(sizeof(device));
        AudioObjectGetPropertyData(kAudioObjectSystemObject, &address, 0, nullptr, &size, &device);
        if (device != kAudioObjectUnknown) {
            GTEST_SKIP() << "this Mac has a sound output";
        }

        auto source = signal_feed{};
        const auto opened = system_output::open(offline_info, source.feed(), abandoned);
        ASSERT_FALSE(opened);
        EXPECT_EQ(opened.error().code(), media::error_code::no_device) << opened.error();
    }

    TEST(speaker_output, an_offline_unit_passes_odd_blocks_on_bit_for_bit_and_stop_counts_the_unheard) {
        auto source = signal_feed{};
        auto [unit, output] = open_offline(source);
        ASSERT_TRUE(output) << output.error();
        EXPECT_EQ(output->channels(), media::stereo);

        auto given = std::vector<float>{};
        auto taken = media::ticks{};
        const auto render = [&](std::uint32_t count, speaker_time due) -> void {
            const auto before = steady_clock::now();
            given.append_range(rendered(unit, count, due));
            const auto slack = steady_clock::now() - before + 1us;
            ASSERT_FALSE(source.heard.empty());
            EXPECT_EQ(source.heard.back().sample, taken);
            EXPECT_LE(std::chrono::abs(source.heard.back().due - due), slack);
            taken += count;
        };

        const auto now = steady_clock::now();
        ASSERT_TRUE(output->start());
        for (const auto count : {1U, 7U, 333U, 512U}) {
            render(count, now + 1h + (taken * 1s / offline_info.rate));
        }
        EXPECT_EQ(output->stop(), std::exchange(taken, 0));

        ASSERT_TRUE(output->start());
        render(64, now - 1s);
        EXPECT_EQ(output->stop(), 0);

        ASSERT_TRUE(output->start());
        render(5, now + 1h);
        EXPECT_EQ(output->stop(), 5);

        output->flush();
        taken = 0;
        ASSERT_TRUE(output->start());
        render(64, now + 1h);
        EXPECT_EQ(output->stop(), 64);

        EXPECT_EQ(given, source.filled);
        EXPECT_TRUE(source.changes.empty());
    }

    TEST(speaker_output, a_refused_call_and_a_start_without_a_block_in_2_s_are_a_failed_device) {
        auto asked = signal_feed{};
        auto stopped = signal_feed{};
        auto ignored = signal_feed{};
        {
            auto first = open_offline(asked);
            auto second = open_offline(stopped);
            auto third = open_offline(ignored);
            ASSERT_TRUE(first.output && second.output && third.output);
            ASSERT_TRUE(first.output->start());
            ASSERT_TRUE(second.output->start());
            EXPECT_EQ(rendered(first.unit, 64, steady_clock::now()), asked.filled);
            EXPECT_EQ(second.output->stop(), 0);

            const auto started = steady_clock::now();
            ASSERT_TRUE(third.output->start());
            ASSERT_TRUE(ignored.wait([&] -> bool { return !ignored.changes.empty(); }));
            EXPECT_GE(steady_clock::now() - started, 2s);
        }

        ASSERT_TRUE(ignored.changes.front());
        EXPECT_EQ(ignored.changes.front()->code(), media::error_code::device_failed);
        EXPECT_TRUE(asked.changes.empty());
        EXPECT_TRUE(stopped.changes.empty());

        const auto refused = open_offline(asked, {.rate = 48'000, .channels = {.count = 0, .speakers = 0}});
        ASSERT_FALSE(refused.output);
        EXPECT_EQ(refused.output.error().code(), media::error_code::device_failed);
        EXPECT_EQ(refused.output.error().detail(),
                  "AudioUnitSetProperty(kAudioUnitProperty_StreamFormat) failed with -10868");
    }

    TEST(speaker_output, the_device_gets_what_was_filled_and_hears_it_when_heard_says) {
        REI_RECORD_OR_SKIP(recorder, offline_info);
        const auto device = recorder->heard().info;
        const auto sample = media::time_base{.numerator = 1, .denominator = device.rate};
        auto source = signal_feed{};
        auto output = system_output::open({.rate = device.rate, .channels = media::surround_7_1},
                                          source.feed(), abandoned);
        ASSERT_TRUE(output) << output.error();
        ASSERT_EQ(output->channels().count, device.channels.count) << "whole blocks are compared";

        const auto channels = media::ticks{device.channels.count};
        const auto play = [&] -> bool {
            const auto enough = source.filled.size() + (device.rate / 5 * device.channels.count);
            return output->start() && source.wait([&] -> bool { return source.filled.size() >= enough; });
        };

        for (const auto jump : std::array<std::int64_t, 2>{0, 1'000'000}) {
            const auto first = source.next;
            ASSERT_TRUE(play());

            const auto before = steady_clock::now();
            const auto unheard = output->stop();
            const auto after = steady_clock::now();
            const auto recording = recorder->heard();
            EXPECT_GE(sample.to_duration(unheard), recording.end - after - 500us);
            EXPECT_LE(sample.to_duration(unheard), recording.end - before + 500us);

            const auto last = source.heard.back();
            const auto found =
                std::ranges::find(recording.samples, media::tests::signal(first + (last.sample * channels)));
            const auto behind = (recording.samples.end() - found) / channels;
            EXPECT_LE(std::chrono::abs(recording.end - sample.to_duration(behind) - last.due), 500us);

            const auto filled = source.filled.size();
            std::this_thread::sleep_for(50ms);
            EXPECT_EQ(source.filled.size(), filled);
            output->flush();
            source.next += jump - (unheard * channels);
        }

        ASSERT_TRUE(play());
        {
            const auto still_playing = *std::move(output);
        }
        EXPECT_TRUE(recorder->heard().samples == source.filled);
        EXPECT_TRUE(source.changes.empty());
    }
} // namespace rei
