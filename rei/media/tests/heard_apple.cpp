#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>

#include "rei/media/backend/apple/speaker.hpp"
#include "rei/media/tests/heard.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    namespace {
        constexpr auto longest_seconds = 20uz;
        constexpr auto most_blocks = 16'384uz;

        struct block_end {
            std::size_t samples;
            std::chrono::steady_clock::time_point heard;
        };
    } // namespace

    struct recorder::state_type {
        media::sound_info info;
        media::time_base sample;
        std::chrono::nanoseconds latency;
        std::vector<float> samples;
        std::vector<block_end> ends;
        std::atomic<std::size_t> blocks;

        static auto handed_over(void* recorder, AudioUnitRenderActionFlags* flags, const AudioTimeStamp* due,
                                [[maybe_unused]] UInt32 bus, UInt32 count, AudioBufferList* handed)
            -> OSStatus {
            auto& self = *static_cast<recorder::state_type*>(recorder);
            auto& phase = *flags;
            if ((phase & kAudioUnitRenderAction_PostRender) == 0) {
                return noErr;
            }

            const auto number = self.blocks.load();
            const auto held = number == 0 ? 0 : self.ends[number - 1].samples;
            const auto block = std::span{
                static_cast<const float*>(handed->mBuffers[0].mData),
                std::size_t{count} * self.info.channels.count,
            };
            if (number < self.ends.size() && held + block.size() <= self.samples.size()) {
                const auto ahead = AudioConvertHostTimeToNanos(due->mHostTime) -
                                   AudioConvertHostTimeToNanos(AudioGetCurrentHostTime());
                std::ranges::copy(block, std::span{self.samples}.subspan(held).begin());
                self.ends[number] = {
                    .samples = held + block.size(),
                    .heard = std::chrono::steady_clock::now() +
                             std::chrono::nanoseconds{static_cast<std::int64_t>(ahead)} + self.latency +
                             self.sample.to_duration(count),
                };
                self.blocks = number + 1;
            }

            return noErr;
        }
    };

    recorder::recorder(std::unique_ptr<state_type> state) noexcept : m_state(std::move(state)) {}

    recorder::recorder(recorder&& other) noexcept = default;

    auto recorder::operator=(recorder&& other) noexcept -> recorder& = default;

    recorder::~recorder() {
        if (m_state) {
            media::apple::hook_units(std::nullopt);
        }
    }

    auto recorder::make([[maybe_unused]] const media::sound_info& info)
        -> std::expected<tests::recorder, std::string> {
        if (!tests::speaker_required()) {
            return std::unexpected("REI_MEDIA_REQUIRE_SPEAKER is not 1, so the sound output stays closed");
        }

        const auto read = [](AudioObjectID object, AudioObjectPropertySelector selector,
                             AudioObjectPropertyScope scope, auto value) -> decltype(value) {
            const auto address = AudioObjectPropertyAddress{
                .mSelector = selector,
                .mScope = scope,
                .mElement = kAudioObjectPropertyElementMain,
            };
            auto size = static_cast<UInt32>(sizeof(value));
            AudioObjectGetPropertyData(object, &address, 0, nullptr, &size, &value);
            return value;
        };
        constexpr auto global = kAudioObjectPropertyScopeGlobal;
        constexpr auto output = kAudioObjectPropertyScopeOutput;
        const auto device = read(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultOutputDevice, global,
                                 AudioObjectID{});
        if (device == kAudioObjectUnknown) {
            return std::unexpected("this Mac has no sound output");
        }

        const auto stream = read(device, kAudioDevicePropertyStreams, output, AudioObjectID{});
        const auto format =
            read(stream, kAudioStreamPropertyVirtualFormat, global, AudioStreamBasicDescription{});
        const auto late = read(device, kAudioDevicePropertyLatency, output, UInt32{}) +
                          read(stream, kAudioStreamPropertyLatency, global, UInt32{});

        auto state = std::make_unique<state_type>();
        state->info = {
            .rate = static_cast<std::uint32_t>(format.mSampleRate),
            .channels = {.count = format.mChannelsPerFrame, .speakers = 0},
        };
        state->sample = {.numerator = 1, .denominator = state->info.rate};
        state->latency = state->sample.to_duration(late);
        state->samples.resize(longest_seconds * state->info.rate * state->info.channels.count);
        state->ends.resize(most_blocks);
        media::apple::hook_units(media::apple::unit_hook{
            .opened = [&self = *state](AudioUnit unit) -> void {
                AudioUnitAddRenderNotify(unit, state_type::handed_over, &self);
            },
            .offline = false,
        });

        return recorder{std::move(state)};
    }

    auto recorder::heard() const -> tests::recording {
        const auto blocks = m_state->blocks.load();
        const auto last = blocks == 0 ? block_end{} : m_state->ends[blocks - 1];
        const auto samples = std::span{m_state->samples}.first(last.samples);
        return {
            .info = m_state->info,
            .samples = {samples.begin(), samples.end()},
            .end = last.heard,
        };
    }
} // namespace rei::media::tests
