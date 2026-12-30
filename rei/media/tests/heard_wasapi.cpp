#include "rei/media/tests/heard.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <future>
#include <memory>
#include <mutex>
#include <print>
#include <ratio>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

// Bazel's MSVC toolchain asks for Windows 7, whose declarations leave process loopback out.
#undef _WIN32_WINNT
#define NOMINMAX 1
#define WIN32_LEAN_AND_MEAN 1
#include <windows.h>

#include <audioclient.h>
#include <audioclientactivationparams.h>
#include <ksmedia.h>
#include <mmdeviceapi.h>

#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    namespace {
        constexpr auto activation_limit = DWORD{10'000};
        constexpr auto packet_limit = DWORD{200};
        constexpr auto listening_limit = std::chrono::seconds{5};
        constexpr auto buffer_length = REFERENCE_TIME{10'000'000};

        using counter_time = std::chrono::duration<std::int64_t, std::ratio<1, 10'000'000>>;

        struct released {
            auto operator()(IUnknown* held) const noexcept -> void { held->Release(); }
        };

        struct closed {
            auto operator()(HANDLE held) const noexcept -> void { CloseHandle(held); }
        };

        template <typename InterfaceType> using owned = std::unique_ptr<InterfaceType, released>;
        using event_handle = std::unique_ptr<void, closed>;
        using outcome = std::expected<void, std::string>;

        struct apartment {
            HRESULT code{CoInitializeEx(nullptr, COINIT_MULTITHREADED)};

            ~apartment() {
                if (SUCCEEDED(code)) {
                    CoUninitialize();
                }
            }
        };

        class activation final : public IActivateAudioInterfaceCompletionHandler {
          private:
            std::atomic<ULONG> m_references{1};
            event_handle m_completed{CreateEventW(nullptr, TRUE, FALSE, nullptr)};

          public:
            [[nodiscard]] auto completed() const noexcept -> HANDLE { return m_completed.get(); }

            auto STDMETHODCALLTYPE QueryInterface(REFIID wanted, void** into) -> HRESULT override {
                if (wanted != __uuidof(IUnknown) && wanted != __uuidof(IAgileObject) &&
                    wanted != __uuidof(IActivateAudioInterfaceCompletionHandler)) {
                    *into = nullptr;
                    return E_NOINTERFACE;
                }

                *into = static_cast<IActivateAudioInterfaceCompletionHandler*>(this);
                AddRef();
                return S_OK;
            }

            auto STDMETHODCALLTYPE AddRef() -> ULONG override { return m_references.fetch_add(1) + 1; }

            auto STDMETHODCALLTYPE Release() -> ULONG override {
                const auto left = m_references.fetch_sub(1) - 1;
                if (left == 0) {
                    delete this;
                }

                return left;
            }

            auto STDMETHODCALLTYPE ActivateCompleted(IActivateAudioInterfaceAsyncOperation* /*operation*/)
                -> HRESULT override {
                SetEvent(m_completed.get());
                return S_OK;
            }
        };

        auto checked(std::string_view name, HRESULT code) -> outcome {
            if (FAILED(code)) {
                return std::unexpected(
                    std::format("{} returned 0x{:08x}", name, static_cast<std::uint32_t>(code)));
            }

            return {};
        }

        auto find_output() -> std::expected<owned<IMMDevice>, std::string> {
            auto devices = owned<IMMDeviceEnumerator>{};
            if (auto made = checked("CoCreateInstance",
                                    CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                                     __uuidof(IMMDeviceEnumerator), std::out_ptr(devices)));
                !made) {
                return std::unexpected(std::move(made).error());
            }

            auto device = owned<IMMDevice>{};
            const auto code = devices->GetDefaultAudioEndpoint(eRender, eConsole, std::out_ptr(device));
            if (code == E_NOTFOUND) {
                return std::unexpected("this machine has no sound output");
            }

            return checked("IMMDeviceEnumerator::GetDefaultAudioEndpoint", code)
                .transform([&] -> owned<IMMDevice> { return std::move(device); });
        }

        auto activate() -> std::expected<owned<IAudioClient>, std::string> {
            auto parameters = AUDIOCLIENT_ACTIVATION_PARAMS{};
            parameters.ActivationType = AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK;
            parameters.ProcessLoopbackParams.TargetProcessId = GetCurrentProcessId();
            parameters.ProcessLoopbackParams.ProcessLoopbackMode =
                PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE;
            auto packed = PROPVARIANT{};
            packed.vt = VT_BLOB;
            packed.blob.cbSize = sizeof(parameters);
            packed.blob.pBlobData = reinterpret_cast<BYTE*>(&parameters);

            const auto handler = owned<activation>{new activation{}};
            auto operation = owned<IActivateAudioInterfaceAsyncOperation>{};
            if (auto begun = checked("ActivateAudioInterfaceAsync",
                                     ActivateAudioInterfaceAsync(VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
                                                                 __uuidof(IAudioClient), &packed,
                                                                 handler.get(), std::out_ptr(operation)));
                !begun) {
                return std::unexpected(std::move(begun).error());
            }
            if (WaitForSingleObject(handler->completed(), activation_limit) != WAIT_OBJECT_0) {
                return std::unexpected("process loopback was not activated within 10 s");
            }

            auto code = E_FAIL;
            auto activated = owned<IUnknown>{};
            if (auto got = checked("IActivateAudioInterfaceAsyncOperation::GetActivateResult",
                                   operation->GetActivateResult(&code, std::out_ptr(activated)));
                !got) {
                return std::unexpected(std::move(got).error());
            }
            if (auto done = checked("the activation of process loopback", code); !done) {
                return std::unexpected(std::move(done).error());
            }

            auto client = owned<IAudioClient>{};
            if (auto asked = checked("IUnknown::QueryInterface(IAudioClient)",
                                     activated->QueryInterface(__uuidof(IAudioClient), std::out_ptr(client)));
                !asked) {
                return std::unexpected(std::move(asked).error());
            }

            return client;
        }

        auto wave_format(const media::sound_info& info) -> WAVEFORMATEXTENSIBLE {
            const auto frame = static_cast<WORD>(info.channels.count * sizeof(float));
            return {
                .Format =
                    {
                        .wFormatTag = WAVE_FORMAT_EXTENSIBLE,
                        .nChannels = static_cast<WORD>(info.channels.count),
                        .nSamplesPerSec = info.rate,
                        .nAvgBytesPerSec = info.rate * frame,
                        .nBlockAlign = frame,
                        .wBitsPerSample = 32,
                        .cbSize = sizeof(WAVEFORMATEXTENSIBLE) - sizeof(WAVEFORMATEX),
                    },
                .Samples = {.wValidBitsPerSample = 32},
                .dwChannelMask = info.channels.speakers,
                .SubFormat = KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
            };
        }

        // Windows takes the first 30 ms of a stream at once, and process loopback misses up to all of them in
        // a program that played nothing before. A stream of silence keeps it listening.
        class silence {
          private:
            owned<IAudioClient> m_client;
            owned<IAudioRenderClient> m_render;
            UINT32 m_size{};

          public:
            [[nodiscard]] auto refill() -> outcome {
                auto padding = UINT32{};
                auto asked =
                    checked("IAudioClient::GetCurrentPadding", m_client->GetCurrentPadding(&padding));
                if (!asked || padding == m_size) {
                    return asked;
                }

                BYTE* data = nullptr;
                return checked("IAudioRenderClient::GetBuffer", m_render->GetBuffer(m_size - padding, &data))
                    .and_then([&] -> outcome {
                        return checked("IAudioRenderClient::ReleaseBuffer",
                                       m_render->ReleaseBuffer(m_size - padding, AUDCLNT_BUFFERFLAGS_SILENT));
                    });
            }

            [[nodiscard]] auto start(IMMDevice& device, const WAVEFORMATEXTENSIBLE& format) -> outcome {
                if (auto activated =
                        checked("IMMDevice::Activate", device.Activate(__uuidof(IAudioClient), CLSCTX_ALL,
                                                                       nullptr, std::out_ptr(m_client)));
                    !activated) {
                    return activated;
                }

                return checked("IAudioClient::Initialize",
                               m_client->Initialize(AUDCLNT_SHAREMODE_SHARED,
                                                    AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                                                        AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
                                                    buffer_length, 0, &format.Format, nullptr))
                    .and_then([&] -> outcome {
                        return checked("IAudioClient::GetBufferSize", m_client->GetBufferSize(&m_size));
                    })
                    .and_then([&] -> outcome {
                        return checked(
                            "IAudioClient::GetService(IAudioRenderClient)",
                            m_client->GetService(__uuidof(IAudioRenderClient), std::out_ptr(m_render)));
                    })
                    .and_then([this] -> outcome { return refill(); })
                    .and_then(
                        [this] -> outcome { return checked("IAudioClient::Start", m_client->Start()); });
            }
        };
    } // namespace

    struct recorder::state_type {
        media::sound_info info;
        event_handle ending;
        std::mutex mutex;
        std::vector<float> samples;
        std::chrono::steady_clock::time_point end;
        std::jthread thread;

        explicit state_type(const media::sound_info& recorded)
            : info(recorded), ending(CreateEventW(nullptr, TRUE, FALSE, nullptr)) {}

        ~state_type() { SetEvent(ending.get()); }

        auto keep(IAudioCaptureClient& capture) -> outcome {
            auto length = UINT32{};
            while (true) {
                if (auto sized =
                        checked("IAudioCaptureClient::GetNextPacketSize", capture.GetNextPacketSize(&length));
                    !sized || length == 0) {
                    return sized;
                }

                BYTE* data = nullptr;
                auto flags = DWORD{};
                auto counter = UINT64{};
                if (auto got = checked("IAudioCaptureClient::GetBuffer",
                                       capture.GetBuffer(&data, &length, &flags, nullptr, &counter));
                    !got) {
                    return got;
                }

                {
                    const auto lock = std::scoped_lock{mutex};
                    const auto count = std::size_t{length} * info.channels.count;
                    if ((flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY) != 0 && !samples.empty()) {
                        std::println("process loopback: a gap in the capture at sample {}",
                                     samples.size() / info.channels.count);
                    }
                    if ((flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0) {
                        samples.resize(samples.size() + count);
                    } else {
                        const auto* const first = reinterpret_cast<const float*>(data);
                        samples.insert(samples.end(), first, first + count);
                    }
                    end = std::chrono::steady_clock::time_point{
                        counter_time{static_cast<std::int64_t>(counter)} +
                        std::chrono::nanoseconds{std::chrono::seconds{length}} / info.rate};
                }

                if (auto given = checked("IAudioCaptureClient::ReleaseBuffer", capture.ReleaseBuffer(length));
                    !given) {
                    return given;
                }
            }
        }

        auto listen(IAudioCaptureClient& capture, HANDLE arrived) -> outcome {
            const auto until = std::chrono::steady_clock::now() + listening_limit;
            while (samples.size() < std::size_t{info.rate / 10} * info.channels.count) {
                if (std::chrono::steady_clock::now() > until) {
                    return std::unexpected("process loopback gave no 100 ms of sound within 5 s");
                }

                WaitForSingleObject(arrived, packet_limit);
                if (auto kept = keep(capture); !kept) {
                    return kept;
                }
            }

            return {};
        }

        auto record(std::promise<outcome> ready) -> void {
            const auto joined = apartment{};
            const auto arrived = event_handle{CreateEventW(nullptr, FALSE, FALSE, nullptr)};
            auto output = owned<IMMDevice>{};
            auto quiet = silence{};
            auto client = owned<IAudioClient>{};
            auto capture = owned<IAudioCaptureClient>{};
            const auto format = wave_format(info);
            auto opened =
                checked("CoInitializeEx", joined.code)
                    .and_then([&] -> outcome {
                        return find_output().transform(
                            [&](owned<IMMDevice> found) -> void { output = std::move(found); });
                    })
                    .and_then([&] -> outcome {
                        return activate().transform(
                            [&](owned<IAudioClient> made) -> void { client = std::move(made); });
                    })
                    .and_then([&] -> outcome {
                        return checked("IAudioClient::Initialize",
                                       client->Initialize(AUDCLNT_SHAREMODE_SHARED,
                                                          AUDCLNT_STREAMFLAGS_LOOPBACK |
                                                              AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                                                          buffer_length, 0, &format.Format, nullptr));
                    })
                    .and_then([&] -> outcome {
                        return checked("IAudioClient::SetEventHandle", client->SetEventHandle(arrived.get()));
                    })
                    .and_then([&] -> outcome {
                        return checked(
                            "IAudioClient::GetService(IAudioCaptureClient)",
                            client->GetService(__uuidof(IAudioCaptureClient), std::out_ptr(capture)));
                    })
                    .and_then([&] -> outcome { return checked("IAudioClient::Start", client->Start()); })
                    .and_then([&] -> outcome { return quiet.start(*output, format); })
                    .and_then([&] -> outcome { return listen(*capture, arrived.get()); });
            const auto recording = opened.has_value();
            ready.set_value(std::move(opened));
            if (!recording) {
                return;
            }

            const auto events = std::array{ending.get(), arrived.get()};
            auto kept = outcome{};
            while (kept && WaitForMultipleObjects(static_cast<DWORD>(events.size()), events.data(), FALSE,
                                                  packet_limit) != WAIT_OBJECT_0) {
                kept = quiet.refill().and_then([&] -> outcome { return keep(*capture); });
            }
            if (!kept) {
                std::println("process loopback ended early: {}", kept.error());
            }
            client->Stop();
        }
    };

    recorder::recorder(std::unique_ptr<state_type> state) noexcept : m_state(std::move(state)) {}
    recorder::recorder(recorder&& other) noexcept = default;
    auto recorder::operator=(recorder&& other) noexcept -> recorder& = default;
    recorder::~recorder() = default;

    auto recorder::make(const media::sound_info& info) -> std::expected<tests::recorder, std::string> {
        if (!tests::speaker_required()) {
            return std::unexpected("REI_MEDIA_REQUIRE_SPEAKER=1 is not set, the sound output stays closed");
        }

        auto state = std::make_unique<state_type>(info);
        auto ready = std::promise<outcome>{};
        auto opened = ready.get_future();
        state->thread = std::jthread{
            [&held = *state, ready = std::move(ready)] mutable -> void { held.record(std::move(ready)); }};
        if (auto result = opened.get(); !result) {
            return std::unexpected(std::move(result).error());
        }

        return tests::recorder{std::move(state)};
    }

    auto recorder::heard() const -> tests::recording {
        const auto lock = std::scoped_lock{m_state->mutex};
        return {.info = m_state->info, .samples = m_state->samples, .end = m_state->end};
    }
} // namespace rei::media::tests
