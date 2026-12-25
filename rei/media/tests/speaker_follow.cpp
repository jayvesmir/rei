#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <AudioToolbox/AudioToolbox.h>
#include <Block.h>
#include <CoreAudio/CoreAudio.h>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/speaker/output.hpp"
#include "rei/media/tracks.hpp"

namespace rei {
    namespace {
        using media::detail::speaker_time;
        using media::detail::system_output;
        using std::chrono::steady_clock;
        using namespace std::chrono_literals;

        struct fake_device {
            std::uint32_t channels;
            std::optional<std::uint32_t> latency;
        };

        constexpr auto built_in = fake_device{.channels = 2, .latency = 0};
        constexpr auto headset = fake_device{.channels = 1, .latency = std::nullopt};
        constexpr auto receiver = fake_device{.channels = 6, .latency = 24'000};

        auto announce(AudioObjectPropertyListenerBlock listener) -> void {
            constexpr auto changed = AudioObjectPropertyAddress{
                .mSelector = kAudioHardwarePropertyDefaultOutputDevice,
                .mScope = kAudioObjectPropertyScopeGlobal,
                .mElement = kAudioObjectPropertyElementMain,
            };
            listener(1, &changed);
        }

        struct fake_core_audio {
            std::mutex mutex;
            std::condition_variable looked;
            std::atomic<std::uint32_t> looks;
            std::deque<std::optional<fake_device>> defaults{built_in};
            std::optional<fake_device> found;
            AudioObjectPropertyListenerBlock listener{};
            bool listened_at_disposal{};
            AURenderCallbackStruct callback{};

            auto change(std::initializer_list<std::optional<fake_device>> next_looks_find) -> void {
                {
                    const auto lock = std::scoped_lock{mutex};
                    defaults = next_looks_find;
                }
                announce(listener);
            }

            auto wait_for_looks(std::uint32_t more) -> bool {
                auto lock = std::unique_lock{mutex};
                return looked.wait_for(lock, 10s,
                                       [&, enough = looks + more] -> bool { return looks >= enough; });
            }

            auto ask_for_a_block() const -> void {
                auto samples = std::array<float, 2>{};
                auto blocks = AudioBufferList{.mNumberBuffers = 1, .mBuffers = {}};
                blocks.mBuffers[0].mData = samples.data();
                auto time = AudioTimeStamp{};
                time.mHostTime = AudioGetCurrentHostTime();
                auto flags = AudioUnitRenderActionFlags{};
                callback.inputProc(callback.inputProcRefCon, &flags, &time, 0, 1, &blocks);
            }
        };

        auto core_audio = std::optional<fake_core_audio>{};
        const auto abandoned = std::atomic<bool>{false};

        struct silent_feed {
            std::mutex mutex;
            std::condition_variable told;
            std::vector<std::optional<rei::error>> changes;
            speaker_time due;

            auto feed() -> media::detail::speaker_feed {
                return {
                    .fill = [](std::span<float> /*into*/) -> void {},
                    .heard = [this](media::ticks /*sample*/, speaker_time when) -> void { due = when; },
                    .changed = [this](std::optional<rei::error> lost) -> void {
                        {
                            const auto lock = std::scoped_lock{mutex};
                            changes.push_back(std::move(lost));
                        }
                        announce(core_audio->listener);
                        told.notify_one();
                    },
                };
            }

            auto wait() -> bool {
                auto lock = std::unique_lock{mutex};
                return told.wait_for(lock, 10s, [&] -> bool { return !changes.empty(); });
            }
        };
    } // namespace
} // namespace rei

extern "C" auto AudioObjectGetPropertyData(AudioObjectID /*object*/,
                                           const AudioObjectPropertyAddress* address,
                                           UInt32 /*qualifier_size*/, const void* /*qualifier*/, UInt32* size,
                                           void* value) -> OSStatus {
    auto& self = *rei::core_audio;
    const auto lock = std::scoped_lock{self.mutex};
    const auto give = [&](const auto& given) -> OSStatus {
        *size = sizeof(given);
        std::memcpy(value, &given, sizeof(given));
        return noErr;
    };

    if (address->mSelector == kAudioHardwarePropertyDefaultOutputDevice) {
        self.looks++;
        self.looked.notify_one();
        self.found = self.defaults.front();
        if (self.defaults.size() > 1) {
            self.defaults.pop_front();
        }

        return give(self.found ? AudioObjectID{1} : AudioObjectID{kAudioObjectUnknown});
    }
    if (!self.found) {
        return kAudioHardwareBadObjectError;
    }

    auto format = AudioStreamBasicDescription{};
    format.mChannelsPerFrame = self.found->channels;
    switch (address->mSelector) {
    case kAudioDevicePropertyStreams:
        return give(AudioObjectID{1});
    case kAudioStreamPropertyVirtualFormat:
        return give(format);
    case kAudioDevicePropertyNominalSampleRate:
        return give(Float64{48'000});
    case kAudioDevicePropertyLatency:
        return self.found->latency ? give(*self.found->latency) : kAudioHardwareUnknownPropertyError;
    default:
        return kAudioHardwareUnknownPropertyError;
    }
}

extern "C" auto AudioObjectAddPropertyListenerBlock(AudioObjectID /*object*/,
                                                    const AudioObjectPropertyAddress* /*address*/,
                                                    dispatch_queue_t /*queue*/,
                                                    AudioObjectPropertyListenerBlock listener) -> OSStatus {
    rei::core_audio->listener = Block_copy(listener);
    return noErr;
}

extern "C" auto AudioObjectRemovePropertyListenerBlock(AudioObjectID /*object*/,
                                                       const AudioObjectPropertyAddress* /*address*/,
                                                       dispatch_queue_t /*queue*/,
                                                       AudioObjectPropertyListenerBlock /*listener*/)
    -> OSStatus {
    Block_release(std::exchange(rei::core_audio->listener, nullptr));
    return noErr;
}

extern "C" auto AudioComponentFindNext(AudioComponent /*after*/, const AudioComponentDescription* /*wanted*/)
    -> AudioComponent {
    return reinterpret_cast<AudioComponent>(&rei::core_audio);
}

extern "C" auto AudioComponentInstanceNew(AudioComponent /*component*/, AudioComponentInstance* unit)
    -> OSStatus {
    *unit = reinterpret_cast<AudioComponentInstance>(&rei::core_audio);
    return noErr;
}

extern "C" auto AudioComponentInstanceDispose(AudioComponentInstance /*unit*/) -> OSStatus {
    rei::core_audio->listened_at_disposal = rei::core_audio->listener != nullptr;
    return noErr;
}

extern "C" auto AudioUnitInitialize(AudioUnit /*unit*/) -> OSStatus {
    return noErr;
}

extern "C" auto AudioUnitSetProperty(AudioUnit /*unit*/, AudioUnitPropertyID property,
                                     AudioUnitScope /*scope*/, AudioUnitElement /*element*/,
                                     const void* value, UInt32 /*size*/) -> OSStatus {
    if (property == kAudioUnitProperty_SetRenderCallback && value != nullptr) {
        rei::core_audio->callback = *static_cast<const AURenderCallbackStruct*>(value);
    }

    return noErr;
}

namespace rei {
    TEST(speaker_follow, another_channel_count_asks_once_to_open_again_even_while_it_opens) {
        core_audio.emplace();
        core_audio->defaults = {built_in, headset};
        auto source = silent_feed{};
        {
            const auto output = system_output::open({}, source.feed(), abandoned);
            ASSERT_TRUE(output) << output.error();
            ASSERT_GT(core_audio->looks, 0) << "the framework's own calls answer, not this file's";
            EXPECT_EQ(output->channels(), media::stereo);
            ASSERT_TRUE(source.wait());
        }

        ASSERT_EQ(source.changes.size(), 1);
        EXPECT_FALSE(source.changes.front());
    }

    TEST(speaker_follow, a_gap_without_a_default_is_no_loss_and_the_new_latency_counts) {
        for (const auto& layout : {media::mono, media::surround_5_1}) {
            core_audio.emplace();
            auto source = silent_feed{};
            {
                const auto output = system_output::open({.channels = layout}, source.feed(), abandoned);
                ASSERT_TRUE(output) << output.error();
                EXPECT_EQ(output->channels(), media::stereo);

                core_audio->change({std::nullopt, receiver});
                const auto limit = steady_clock::now() + 10s;
                auto before = speaker_time{};
                do {
                    before = steady_clock::now();
                    core_audio->ask_for_a_block();
                } while (source.due - before < 1s && before < limit);
                EXPECT_GE(source.due - before, 1s);
                EXPECT_LE(source.due - steady_clock::now(), 1s);
            }

            EXPECT_TRUE(source.changes.empty());
        }
    }

    TEST(speaker_follow, no_default_for_500_ms_is_no_device_and_said_once) {
        core_audio.emplace();
        auto source = silent_feed{};
        {
            const auto begun = steady_clock::now();
            const auto output = system_output::open({}, source.feed(), abandoned);
            ASSERT_TRUE(output) << output.error();
            core_audio->change({std::nullopt});
            ASSERT_TRUE(source.wait());
            EXPECT_GE(steady_clock::now() - begun, 500ms);
        }

        ASSERT_EQ(source.changes.size(), 1);
        ASSERT_TRUE(source.changes.front());
        EXPECT_EQ(source.changes.front()->code(), media::error_code::no_device);
    }

    TEST(speaker_follow, closing_while_it_looks_is_quick_and_silent_and_a_late_listener_touches_nothing) {
        core_audio.emplace();
        auto source = silent_feed{};
        auto looks = std::uint32_t{};
        AudioObjectPropertyListenerBlock late = nullptr;
        {
            const auto output = system_output::open({}, source.feed(), abandoned);
            ASSERT_TRUE(output) << output.error();
            core_audio->change({std::nullopt});
            ASSERT_TRUE(core_audio->wait_for_looks(2));
            late = Block_copy(core_audio->listener);
            looks = core_audio->looks;
        }

        EXPECT_LE(core_audio->looks - looks, 12);
        EXPECT_FALSE(core_audio->listened_at_disposal);
        announce(late);
        Block_release(late);
        EXPECT_TRUE(source.changes.empty());
    }
} // namespace rei
