#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>

#include <AudioToolbox/AudioToolbox.h>
#include <Block.h>
#include <CoreAudio/CoreAudio.h>
#include <dispatch/dispatch.h>

#include "rei/core/error.hpp"
#include "rei/media/backend/apple/speaker.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/speaker/output.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::apple {
    namespace {
        struct hook_state {
            std::mutex mutex;
            std::optional<apple::unit_hook> hook;
        };

        auto hooked() -> hook_state& {
            static auto& state = *new hook_state{};
            return state;
        }
    } // namespace

    auto hook_units(std::optional<apple::unit_hook> hook) -> void {
        auto& state = hooked();
        const auto lock = std::scoped_lock{state.mutex};
        state.hook = std::move(hook);
    }
} // namespace rei::media::apple

namespace rei::media::detail {
    namespace {
        constexpr auto first_block_limit = std::chrono::seconds{2};
        constexpr auto new_default_limit = std::chrono::milliseconds{500};
        constexpr auto new_default_pause = std::chrono::milliseconds{20};
        constexpr auto most_streams = 32uz;

        constexpr auto default_output = AudioObjectPropertyAddress{
            .mSelector = kAudioHardwarePropertyDefaultOutputDevice,
            .mScope = kAudioObjectPropertyScopeGlobal,
            .mElement = kAudioObjectPropertyElementMain,
        };

        struct disposed {
            auto operator()(AudioUnit unit) const noexcept -> void { AudioComponentInstanceDispose(unit); }
        };

        struct unlistened {
            using pointer = AudioObjectPropertyListenerBlock;

            auto operator()(AudioObjectPropertyListenerBlock block) const noexcept -> void {
                AudioObjectRemovePropertyListenerBlock(kAudioObjectSystemObject, &default_output,
                                                       dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0),
                                                       block);
                Block_release(block);
            }
        };

        using unit_handle = std::unique_ptr<std::remove_pointer_t<AudioUnit>, disposed>;
        using listener = std::unique_ptr<void, unlistened>;

        struct output_device {
            std::uint32_t channels;
            std::chrono::nanoseconds latency;
        };

        struct news {
            std::mutex mutex;
            std::condition_variable_any arrived;
            bool default_changed{};
            std::optional<detail::speaker_time> first_block_due;
        };

        auto checked(OSStatus status, std::string_view call) -> std::expected<void, rei::error> {
            if (status != noErr) {
                return std::unexpected(rei::error{
                    media::error_code::device_failed,
                    std::format("{} failed with {}", call, status),
                });
            }

            return {};
        }

        auto default_device() -> std::expected<output_device, rei::error> {
            auto failure = std::optional<rei::error>{};
            const auto read =
                [&]<typename ValueType>(AudioObjectID object, AudioObjectPropertySelector selector,
                                        AudioObjectPropertyScope scope, ValueType value) -> ValueType {
                const auto address = AudioObjectPropertyAddress{
                    .mSelector = selector,
                    .mScope = scope,
                    .mElement = kAudioObjectPropertyElementMain,
                };
                auto size = static_cast<UInt32>(sizeof(value));
                const auto status = AudioObjectGetPropertyData(object, &address, 0, nullptr, &size, &value);
                if (status != noErr && !failure) {
                    const auto name = std::bit_cast<std::array<char, 4>>(std::byteswap(selector));
                    failure = rei::error{
                        media::error_code::device_failed,
                        std::format("AudioObjectGetPropertyData of '{}' failed with {}",
                                    std::string_view{name}, status),
                    };
                }

                return value;
            };

            constexpr auto global = kAudioObjectPropertyScopeGlobal;
            constexpr auto output = kAudioObjectPropertyScopeOutput;
            const auto device = read(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultOutputDevice,
                                     global, AudioObjectID{});
            if (!failure && device == kAudioObjectUnknown) {
                return std::unexpected(rei::error{
                    media::error_code::no_device,
                    "Core Audio has no default output device",
                });
            }

            const auto streams =
                read(device, kAudioDevicePropertyStreams, output, std::array<AudioObjectID, most_streams>{});
            auto channels = std::uint32_t{};
            for (const auto stream : streams) {
                if (stream != kAudioObjectUnknown) {
                    channels +=
                        read(stream, kAudioStreamPropertyVirtualFormat, global, AudioStreamBasicDescription{})
                            .mChannelsPerFrame;
                }
            }

            const auto rate = read(device, kAudioDevicePropertyNominalSampleRate, global, Float64{});
            if (failure) {
                return std::unexpected(*std::move(failure));
            }

            const auto late = read(device, kAudioDevicePropertyLatency, output, UInt32{}) +
                              read(streams.front(), kAudioStreamPropertyLatency, global, UInt32{});
            return output_device{
                .channels = channels,
                .latency = std::chrono::round<std::chrono::nanoseconds>(
                    std::chrono::duration<double>{static_cast<double>(late) / rate}),
            };
        }

        auto fitted(const media::channel_layout& source, std::uint32_t channels) -> media::channel_layout {
            if (source != media::mono && source.count <= std::min(channels, media::stereo.count)) {
                return source;
            }

            return channels == 1 ? media::mono : media::stereo;
        }

        auto initialized(bool offline, const media::sound_info& sound, const AURenderCallbackStruct& callback)
            -> std::expected<unit_handle, rei::error> {
            const auto description = AudioComponentDescription{
                .componentType = kAudioUnitType_Output,
                .componentSubType = offline ? UInt32{kAudioUnitSubType_GenericOutput}
                                            : UInt32{kAudioUnitSubType_DefaultOutput},
                .componentManufacturer = kAudioUnitManufacturer_Apple,
                .componentFlags = 0,
                .componentFlagsMask = 0,
            };
            const auto bytes = static_cast<UInt32>(sound.channels.count * sizeof(float));
            const auto format = AudioStreamBasicDescription{
                .mSampleRate = static_cast<Float64>(sound.rate),
                .mFormatID = kAudioFormatLinearPCM,
                .mFormatFlags = kAudioFormatFlagsNativeFloatPacked,
                .mBytesPerPacket = bytes,
                .mFramesPerPacket = 1,
                .mBytesPerFrame = bytes,
                .mChannelsPerFrame = sound.channels.count,
                .mBitsPerChannel = 32,
                .mReserved = 0,
            };

            auto unit = unit_handle{};
            const auto give = [&](AudioUnitPropertyID property, AudioUnitScope scope, const auto& value,
                                  std::string_view name) -> std::expected<void, rei::error> {
                return checked(AudioUnitSetProperty(unit.get(), property, scope, 0, &value, sizeof(value)),
                               std::format("AudioUnitSetProperty({})", name));
            };

            auto* const component = AudioComponentFindNext(nullptr, &description);
            if (component == nullptr) {
                return std::unexpected(rei::error{
                    media::error_code::device_failed,
                    "AudioComponentFindNext found no output unit",
                });
            }

            AudioUnit made = nullptr;
            return checked(AudioComponentInstanceNew(component, &made), "AudioComponentInstanceNew")
                .and_then([&] -> std::expected<void, rei::error> {
                    unit.reset(made);
                    return give(kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, format,
                                "kAudioUnitProperty_StreamFormat");
                })
                .and_then([&] -> std::expected<void, rei::error> {
                    return offline ? give(kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, format,
                                          "kAudioUnitProperty_StreamFormat")
                                   : std::expected<void, rei::error>{};
                })
                .and_then([&] -> std::expected<void, rei::error> {
                    return give(kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, callback,
                                "kAudioUnitProperty_SetRenderCallback");
                })
                .and_then([&] -> std::expected<void, rei::error> {
                    return checked(AudioUnitInitialize(unit.get()), "AudioUnitInitialize");
                })
                .transform([&] -> unit_handle { return std::move(unit); });
        }

        auto listen(const std::shared_ptr<news>& told) -> std::expected<listener, rei::error> {
            const auto watched = std::weak_ptr{told};
            auto listening = listener{Block_copy(^void(UInt32, const AudioObjectPropertyAddress*) {
              if (const auto open = watched.lock()) {
                  {
                      const auto lock = std::scoped_lock{open->mutex};
                      open->default_changed = true;
                  }
                  open->arrived.notify_one();
              }
            })};
            return checked(AudioObjectAddPropertyListenerBlock(
                               kAudioObjectSystemObject, &default_output,
                               dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), listening.get()),
                           "AudioObjectAddPropertyListenerBlock")
                .transform([&] -> listener { return std::move(listening); });
        }
    } // namespace

    struct system_output::state_type {
        detail::speaker_feed feed;
        media::channel_layout source;
        media::sound_info sound;
        media::time_base sample;
        media::ticks next{};
        std::atomic<media::ticks> taken;
        std::atomic<detail::speaker_time> origin;
        std::atomic<std::chrono::nanoseconds> latency;
        unit_handle unit;
        std::shared_ptr<news> told{std::make_shared<news>()};
        listener listening;
        std::jthread watcher;

        static auto render(void* output, [[maybe_unused]] AudioUnitRenderActionFlags* flags,
                           const AudioTimeStamp* due, [[maybe_unused]] UInt32 bus, UInt32 count,
                           AudioBufferList* blocks) -> OSStatus {
            auto& self = *static_cast<system_output::state_type*>(output);
            const auto ahead = AudioConvertHostTimeToNanos(due->mHostTime) -
                               AudioConvertHostTimeToNanos(AudioGetCurrentHostTime());
            const auto heard_at = std::chrono::steady_clock::now() + self.latency.load() +
                                  std::chrono::nanoseconds{static_cast<std::int64_t>(ahead)};
            const auto first = self.taken.load();
            self.origin = heard_at - self.sample.to_duration(first);

            self.feed.fill({
                static_cast<float*>(blocks->mBuffers[0].mData),
                std::size_t{count} * self.sound.channels.count,
            });
            self.feed.heard(first, heard_at);
            self.taken = first + count;
            return noErr;
        }

        auto expect_block(std::optional<detail::speaker_time> due) const -> void {
            {
                const auto lock = std::scoped_lock{told->mutex};
                told->first_block_due = due;
            }
            told->arrived.notify_one();
        }

        auto follow(const std::stop_token& stopped) -> std::expected<void, std::optional<rei::error>> {
            const auto until = std::chrono::steady_clock::now() + new_default_limit;
            auto device = default_device();
            while (!device && !stopped.stop_requested() && std::chrono::steady_clock::now() < until) {
                std::this_thread::sleep_for(new_default_pause);
                device = default_device();
            }
            if (!device) {
                return std::unexpected(std::move(device).error());
            }
            if (fitted(source, device->channels) != sound.channels) {
                return std::unexpected(std::nullopt);
            }

            latency = device->latency;
            return {};
        }

        auto watch(const std::stop_token& stopped) -> void {
            auto lock = std::unique_lock{told->mutex};
            while (true) {
                const auto due = told->first_block_due;
                const auto anything = [&] -> bool {
                    return told->default_changed || told->first_block_due != due;
                };
                const auto woken = due ? told->arrived.wait_until(lock, stopped, *due, anything)
                                       : told->arrived.wait(lock, stopped, anything);
                if (stopped.stop_requested()) {
                    return;
                }

                auto kept = std::expected<void, std::optional<rei::error>>{};
                if (std::exchange(told->default_changed, false)) {
                    lock.unlock();
                    kept = follow(stopped);
                    lock.lock();
                } else if (!woken) {
                    told->first_block_due.reset();
                    if (taken == next) {
                        kept = std::unexpected(rei::error{
                            media::error_code::device_failed,
                            std::format("AudioOutputUnitStart succeeded, and no block was asked for in {}",
                                        first_block_limit),
                        });
                    }
                }
                if (!kept) {
                    lock.unlock();
                    if (!stopped.stop_requested()) {
                        feed.changed(std::move(kept).error());
                    }
                    return;
                }
            }
        }
    };

    system_output::system_output(std::unique_ptr<state_type> state) noexcept : m_state(std::move(state)) {}

    system_output::system_output(system_output&& other) noexcept = default;

    auto system_output::operator=(system_output&& other) noexcept -> system_output& = default;

    system_output::~system_output() = default;

    auto system_output::open(const media::sound_info& info, detail::speaker_feed feed,
                             [[maybe_unused]] const std::atomic<bool>& abandoned)
        -> std::expected<detail::system_output, rei::error> {
        const auto hook = [&state = apple::hooked()] -> std::optional<apple::unit_hook> {
            const auto lock = std::scoped_lock{state.mutex};
            return state.hook;
        }();
        const auto offline = hook && hook->offline;
        const auto device =
            offline ? output_device{.channels = info.channels.count, .latency = {}} : default_device();
        if (!device) {
            return std::unexpected(device.error());
        }

        auto state = std::make_unique<state_type>();
        state->feed = std::move(feed);
        state->source = info.channels;
        state->sound = {.rate = info.rate, .channels = fitted(info.channels, device->channels)};
        state->sample = {.numerator = 1, .denominator = info.rate};
        state->latency = device->latency;

        auto unit = initialized(offline, state->sound,
                                {.inputProc = state_type::render, .inputProcRefCon = state.get()});
        if (!unit) {
            return std::unexpected(std::move(unit).error());
        }
        state->unit = *std::move(unit);

        if (!offline) {
            state->told->default_changed = true;
            auto listening = listen(state->told);
            if (!listening) {
                return std::unexpected(std::move(listening).error());
            }
            state->listening = *std::move(listening);
        }

#if defined(__cpp_exceptions)
        try {
#endif
            state->watcher = std::jthread{
                [&self = *state](const std::stop_token& stopped) -> void { self.watch(stopped); },
            };
#if defined(__cpp_exceptions)
        } catch (const std::system_error& error) {
            return std::unexpected(rei::error{
                media::error_code::device_failed,
                std::format("std::jthread failed: {}", error.code().message()),
            });
        }
#endif
        if (hook && hook->opened) {
            hook->opened(state->unit.get());
        }

        return system_output{std::move(state)};
    }

    auto system_output::channels() const noexcept -> const media::channel_layout& {
        return m_state->sound.channels;
    }

    auto system_output::start() -> std::expected<void, rei::error> {
        return checked(AudioOutputUnitStart(m_state->unit.get()), "AudioOutputUnitStart")
            .transform(
                [&] -> void { m_state->expect_block(std::chrono::steady_clock::now() + first_block_limit); });
    }

    auto system_output::stop() -> media::ticks {
        auto& self = *m_state;
        const auto asked = std::chrono::steady_clock::now();
        self.expect_block(std::nullopt);
        AudioOutputUnitStop(self.unit.get());

        const auto filled = self.taken.load();
        self.next = std::clamp(self.sample.to_ticks(asked - self.origin.load()), self.next, filled);
        self.taken = self.next;
        return filled - self.next;
    }

    auto system_output::flush() -> void {
        m_state->next = 0;
        m_state->taken = 0;
    }
} // namespace rei::media::detail
