#include "rei/media/speaker/output.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <ratio>
#include <span>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

#define NOMINMAX 1
#define WIN32_LEAN_AND_MEAN 1
#include <windows.h>

#include <audioclient.h>
#include <avrt.h>
#include <ksmedia.h>
#include <mmdeviceapi.h>

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::detail {
    namespace {
        using namespace std::chrono_literals;

        constexpr auto answer_limit = 2s;
        constexpr auto abandoned_interval = 10ms;
        constexpr auto default_limit = 500ms;
        constexpr auto default_interval = DWORD{20};
        constexpr auto refill_limit = DWORD{200};

        // Windows takes three periods of 10 ms at once from a stream that starts.
        constexpr auto buffer_length = REFERENCE_TIME{500'000};

        using counter_time = std::chrono::duration<std::int64_t, std::ratio<1, 10'000'000>>;

        struct released {
            auto operator()(IUnknown* held) const noexcept -> void { held->Release(); }
        };

        struct closed {
            auto operator()(HANDLE held) const noexcept -> void { CloseHandle(held); }
        };

        struct reverted {
            auto operator()(HANDLE task) const noexcept -> void { AvRevertMmThreadCharacteristics(task); }
        };

        template <typename InterfaceType> using owned = std::unique_ptr<InterfaceType, released>;
        using event_handle = std::unique_ptr<void, closed>;
        using task_handle = std::unique_ptr<void, reverted>;

        struct apartment {
            HRESULT code{CoInitializeEx(nullptr, COINIT_MULTITHREADED)};

            ~apartment() {
                if (SUCCEEDED(code)) {
                    CoUninitialize();
                }
            }
        };

        struct failed_call {
            std::string_view name;
            HRESULT code;
        };

        enum class command : std::uint8_t { start, stop, flush };

        auto reported(const failed_call& failed) -> rei::error {
            const auto without_output =
                failed.code == E_NOTFOUND || failed.code == AUDCLNT_E_SERVICE_NOT_RUNNING;
            return rei::error{
                without_output ? media::error_code::no_device : media::error_code::device_failed,
                std::format("{} returned 0x{:08x}", failed.name, static_cast<std::uint32_t>(failed.code)),
            };
        }

        class connection {
          private:
            std::mutex m_mutex;
            std::condition_variable m_told;
            std::optional<detail::speaker_feed> m_feed;
            std::optional<command> m_asked;
            std::optional<std::expected<void, rei::error>> m_answer;
            bool m_finished{};
            std::atomic<bool> m_default_changed{};
            event_handle m_wake;

            auto _let_go() -> void {
                m_feed.reset();
                SetEvent(m_wake.get());
            }

            auto _take_answer() -> std::expected<void, rei::error> {
                auto answer = std::exchange(m_answer, std::nullopt);
                if (!answer) {
                    _let_go();
                    return std::unexpected(
                        rei::error{media::error_code::device_failed, "WASAPI did not answer in time"});
                }

                return *std::move(answer);
            }

          public:
            explicit connection(detail::speaker_feed feed, event_handle wake) noexcept
                : m_feed(std::move(feed)), m_wake(std::move(wake)) {}

            [[nodiscard]] auto opened(const std::atomic<bool>& abandoned) -> std::expected<void, rei::error> {
                auto lock = std::unique_lock{m_mutex};
                const auto until = std::chrono::steady_clock::now() + answer_limit;
                while (!m_answer && !abandoned && std::chrono::steady_clock::now() < until) {
                    m_told.wait_for(lock, abandoned_interval);
                }

                return _take_answer();
            }

            [[nodiscard]] auto ask(command asked) -> std::expected<void, rei::error> {
                auto lock = std::unique_lock{m_mutex};
                if (m_feed) {
                    m_asked = asked;
                    SetEvent(m_wake.get());
                    m_told.wait_for(lock, answer_limit, [this] -> bool { return m_answer.has_value(); });
                }

                return _take_answer();
            }

            [[nodiscard]] auto end() -> bool {
                auto lock = std::unique_lock{m_mutex};
                if (m_feed) {
                    _let_go();
                    m_told.wait_for(lock, answer_limit, [this] -> bool { return m_finished; });
                }

                return m_finished;
            }

            [[nodiscard]] auto wake() const noexcept -> HANDLE { return m_wake.get(); }

            [[nodiscard]] auto wanted() -> bool {
                const auto lock = std::scoped_lock{m_mutex};
                return m_feed.has_value();
            }

            [[nodiscard]] auto asked() -> std::optional<command> {
                const auto lock = std::scoped_lock{m_mutex};
                return std::exchange(m_asked, std::nullopt);
            }

            auto answer(std::expected<void, rei::error> given) -> void {
                const auto lock = std::scoped_lock{m_mutex};
                if (m_feed) {
                    m_answer = std::move(given);
                    m_told.notify_all();
                }
            }

            auto finish() -> void {
                const auto lock = std::scoped_lock{m_mutex};
                m_finished = true;
                m_told.notify_all();
            }

            auto change_default() -> void {
                m_default_changed = true;
                SetEvent(m_wake.get());
            }

            [[nodiscard]] auto default_changed() -> bool { return m_default_changed.exchange(false); }

            auto fill(std::span<float> into) -> void {
                const auto lock = std::scoped_lock{m_mutex};
                if (m_feed) {
                    m_feed->fill(into);
                } else {
                    std::ranges::fill(into, 0.0F);
                }
            }

            auto heard(media::ticks sample, detail::speaker_time due) -> void {
                const auto lock = std::scoped_lock{m_mutex};
                if (m_feed) {
                    m_feed->heard(sample, due);
                }
            }

            auto changed(std::optional<rei::error> lost) -> void {
                const auto lock = std::scoped_lock{m_mutex};
                if (m_feed) {
                    m_feed->changed(std::move(lost));
                }
            }
        };

        class default_listener final : public IMMNotificationClient {
          private:
            connection& m_connection;

          public:
            explicit default_listener(connection& listening) noexcept : m_connection(listening) {}

            auto STDMETHODCALLTYPE QueryInterface(REFIID wanted, void** into) -> HRESULT override {
                if (wanted != __uuidof(IUnknown) && wanted != __uuidof(IMMNotificationClient)) {
                    *into = nullptr;
                    return E_NOINTERFACE;
                }

                *into = static_cast<IMMNotificationClient*>(this);
                return S_OK;
            }

            auto STDMETHODCALLTYPE AddRef() -> ULONG override { return 1; }
            auto STDMETHODCALLTYPE Release() -> ULONG override { return 1; }

            auto STDMETHODCALLTYPE OnDefaultDeviceChanged(EDataFlow flow, ERole role, LPCWSTR /*device*/)
                -> HRESULT override {
                if (flow == eRender && role == eConsole) {
                    m_connection.change_default();
                }

                return S_OK;
            }

            auto STDMETHODCALLTYPE OnDeviceAdded(LPCWSTR /*device*/) -> HRESULT override { return S_OK; }
            auto STDMETHODCALLTYPE OnDeviceRemoved(LPCWSTR /*device*/) -> HRESULT override { return S_OK; }
            auto STDMETHODCALLTYPE OnDeviceStateChanged(LPCWSTR /*device*/, DWORD /*state*/)
                -> HRESULT override {
                return S_OK;
            }
            auto STDMETHODCALLTYPE OnPropertyValueChanged(LPCWSTR /*device*/, const PROPERTYKEY /*key*/)
                -> HRESULT override {
                return S_OK;
            }
        };

        class playback {
          private:
            enum class phase : std::uint8_t { stopped, running, searching, over };

            apartment m_apartment;
            DWORD m_task_index{};
            task_handle m_task{AvSetMmThreadCharacteristicsW(L"Pro Audio", &m_task_index)};
            connection& m_connection;
            media::sound_info m_info;
            default_listener m_listener;
            event_handle m_refill{CreateEventW(nullptr, FALSE, FALSE, nullptr)};
            owned<IMMDeviceEnumerator> m_devices;
            owned<IAudioClient> m_client;
            owned<IAudioRenderClient> m_render;
            owned<IAudioClock> m_clock;
            UINT32 m_size{};
            UINT64 m_frequency{};
            UINT64 m_standing{};
            playback::phase m_phase{phase::stopped};
            std::chrono::steady_clock::time_point m_search_end;

            auto _connect() -> std::expected<void, failed_call> {
                auto device = owned<IMMDevice>{};
                if (const auto code =
                        m_devices->GetDefaultAudioEndpoint(eRender, eConsole, std::out_ptr(device));
                    FAILED(code)) {
                    return std::unexpected(
                        failed_call{.name = "IMMDeviceEnumerator::GetDefaultAudioEndpoint", .code = code});
                }
                if (const auto code =
                        device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, std::out_ptr(m_client));
                    FAILED(code)) {
                    return std::unexpected(failed_call{.name = "IMMDevice::Activate", .code = code});
                }

                const auto frame = static_cast<WORD>(m_info.channels.count * sizeof(float));
                const auto format = WAVEFORMATEXTENSIBLE{
                    .Format =
                        {
                            .wFormatTag = WAVE_FORMAT_EXTENSIBLE,
                            .nChannels = static_cast<WORD>(m_info.channels.count),
                            .nSamplesPerSec = m_info.rate,
                            .nAvgBytesPerSec = m_info.rate * frame,
                            .nBlockAlign = frame,
                            .wBitsPerSample = 32,
                            .cbSize = sizeof(WAVEFORMATEXTENSIBLE) - sizeof(WAVEFORMATEX),
                        },
                    .Samples = {.wValidBitsPerSample = 32},
                    .dwChannelMask = m_info.channels.speakers,
                    .SubFormat = KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
                };
                if (const auto code = m_client->Initialize(AUDCLNT_SHAREMODE_SHARED,
                                                           AUDCLNT_STREAMFLAGS_EVENTCALLBACK |
                                                               AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                                                               AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
                                                           buffer_length, 0, &format.Format, nullptr);
                    FAILED(code)) {
                    return std::unexpected(failed_call{.name = "IAudioClient::Initialize", .code = code});
                }
                if (const auto code = m_client->SetEventHandle(m_refill.get()); FAILED(code)) {
                    return std::unexpected(failed_call{.name = "IAudioClient::SetEventHandle", .code = code});
                }
                if (const auto code = m_client->GetBufferSize(&m_size); FAILED(code)) {
                    return std::unexpected(failed_call{.name = "IAudioClient::GetBufferSize", .code = code});
                }
                if (const auto code =
                        m_client->GetService(__uuidof(IAudioRenderClient), std::out_ptr(m_render));
                    FAILED(code)) {
                    return std::unexpected(
                        failed_call{.name = "IAudioClient::GetService(IAudioRenderClient)", .code = code});
                }
                if (const auto code = m_client->GetService(__uuidof(IAudioClock), std::out_ptr(m_clock));
                    FAILED(code)) {
                    return std::unexpected(
                        failed_call{.name = "IAudioClient::GetService(IAudioClock)", .code = code});
                }
                if (const auto code = m_clock->GetFrequency(&m_frequency); FAILED(code)) {
                    return std::unexpected(failed_call{.name = "IAudioClock::GetFrequency", .code = code});
                }

                return {};
            }

            auto _fill() -> std::expected<void, failed_call> {
                auto padding = UINT32{};
                if (const auto code = m_client->GetCurrentPadding(&padding); FAILED(code)) {
                    return std::unexpected(
                        failed_call{.name = "IAudioClient::GetCurrentPadding", .code = code});
                }

                const auto room = std::min(m_size - padding, m_info.rate / 10);
                if (room == 0) {
                    return {};
                }

                BYTE* data = nullptr;
                if (const auto code = m_render->GetBuffer(room, &data); FAILED(code)) {
                    return std::unexpected(
                        failed_call{.name = "IAudioRenderClient::GetBuffer", .code = code});
                }
                m_connection.fill(
                    {reinterpret_cast<float*>(data), std::size_t{room} * m_info.channels.count});
                if (const auto code = m_render->ReleaseBuffer(room, 0); FAILED(code)) {
                    return std::unexpected(
                        failed_call{.name = "IAudioRenderClient::ReleaseBuffer", .code = code});
                }

                return {};
            }

            auto _tell_heard() -> std::expected<void, failed_call> {
                auto position = UINT64{};
                auto counter = UINT64{};
                if (const auto code = m_clock->GetPosition(&position, &counter); FAILED(code)) {
                    return std::unexpected(failed_call{.name = "IAudioClock::GetPosition", .code = code});
                }

                if (position != m_standing) {
                    const auto whole = position / m_frequency * m_info.rate;
                    const auto rest = position % m_frequency * m_info.rate / m_frequency;
                    m_connection.heard(
                        static_cast<media::ticks>(whole + rest),
                        detail::speaker_time{counter_time{static_cast<std::int64_t>(counter)}});
                }

                return {};
            }

            auto _start() -> std::expected<void, failed_call> {
                if (const auto filled = _fill(); !filled) {
                    return filled;
                }
                if (const auto code = m_clock->GetPosition(&m_standing, nullptr); FAILED(code)) {
                    return std::unexpected(failed_call{.name = "IAudioClock::GetPosition", .code = code});
                }

                ResetEvent(m_refill.get());
                if (const auto code = m_client->Start(); FAILED(code)) {
                    return std::unexpected(failed_call{.name = "IAudioClient::Start", .code = code});
                }

                m_phase = phase::running;
                return {};
            }

            auto _search() -> void {
                m_phase = phase::searching;
                m_search_end = std::chrono::steady_clock::now() + default_limit;
            }

            auto _tell_changed(std::optional<rei::error> lost) -> void {
                m_phase = phase::over;
                m_connection.changed(std::move(lost));
            }

            auto _look_for_default() -> void {
                auto device = owned<IMMDevice>{};
                const auto code = m_devices->GetDefaultAudioEndpoint(eRender, eConsole, std::out_ptr(device));
                if (SUCCEEDED(code)) {
                    _tell_changed(std::nullopt);
                } else if (std::chrono::steady_clock::now() >= m_search_end) {
                    _tell_changed(
                        reported({.name = "IMMDeviceEnumerator::GetDefaultAudioEndpoint", .code = code}));
                }
            }

            auto _recover(const failed_call& failed) -> void {
                if (failed.code == AUDCLNT_E_DEVICE_INVALIDATED) {
                    _search();
                } else {
                    _tell_changed(reported(failed));
                }
            }

            auto _perform(command asked) -> std::expected<void, rei::error> {
                switch (asked) {
                case command::start:
                    if (m_phase == phase::stopped) {
                        if (const auto started = _start(); !started) {
                            if (started.error().code != AUDCLNT_E_DEVICE_INVALIDATED) {
                                return std::unexpected(reported(started.error()));
                            }

                            _search();
                        }
                    }
                    break;
                case command::stop:
                    if (m_phase == phase::running) {
                        m_phase = phase::stopped;
                        if (const auto code = m_client->Stop(); FAILED(code)) {
                            _recover({.name = "IAudioClient::Stop", .code = code});
                        }
                    }
                    break;
                case command::flush:
                    if (m_phase == phase::stopped) {
                        if (const auto code = m_client->Reset(); FAILED(code)) {
                            _recover({.name = "IAudioClient::Reset", .code = code});
                        }
                    }
                    break;
                }

                return {};
            }

            [[nodiscard]] auto _wait() const -> bool {
                const auto events = std::array{m_connection.wake(), m_refill.get()};
                switch (m_phase) {
                case phase::running:
                    return WaitForMultipleObjects(static_cast<DWORD>(events.size()), events.data(), FALSE,
                                                  refill_limit) != WAIT_OBJECT_0;
                case phase::searching:
                    WaitForSingleObject(events.front(), default_interval);
                    return false;
                default:
                    WaitForSingleObject(events.front(), INFINITE);
                    return false;
                }
            }

          public:
            explicit playback(connection& connected, const media::sound_info& info) noexcept
                : m_connection(connected), m_info(info), m_listener(connected) {}

            ~playback() {
                if (m_devices) {
                    m_devices->UnregisterEndpointNotificationCallback(&m_listener);
                }
                if (m_client) {
                    m_client->Stop();
                }
            }

            [[nodiscard]] auto open() -> std::expected<void, failed_call> {
                if (FAILED(m_apartment.code)) {
                    return std::unexpected(failed_call{.name = "CoInitializeEx", .code = m_apartment.code});
                }
                if (const auto code =
                        CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                         __uuidof(IMMDeviceEnumerator), std::out_ptr(m_devices));
                    FAILED(code)) {
                    return std::unexpected(failed_call{.name = "CoCreateInstance", .code = code});
                }

                const auto registered = m_devices->RegisterEndpointNotificationCallback(&m_listener);
                const auto until = std::chrono::steady_clock::now() + default_limit;
                auto connected = _connect();
                while (!connected && std::chrono::steady_clock::now() < until &&
                       (connected.error().code == AUDCLNT_E_DEVICE_INVALIDATED ||
                        connected.error().code == E_NOTFOUND)) {
                    Sleep(default_interval);
                    connected = _connect();
                }

                if (connected && FAILED(registered)) {
                    return std::unexpected(failed_call{
                        .name = "IMMDeviceEnumerator::RegisterEndpointNotificationCallback",
                        .code = registered,
                    });
                }

                return connected;
            }

            auto run() -> void {
                while (m_connection.wanted()) {
                    const auto refilling = _wait();
                    if (const auto asked = m_connection.asked()) {
                        m_connection.answer(_perform(*asked));
                    }
                    if (m_connection.default_changed() && m_phase != phase::over) {
                        _search();
                    }

                    if (m_phase == phase::searching) {
                        _look_for_default();
                    } else if (m_phase == phase::running && refilling) {
                        const auto passed = _fill().and_then(
                            [this] -> std::expected<void, failed_call> { return _tell_heard(); });
                        if (!passed) {
                            _recover(passed.error());
                        }
                    }
                }
            }
        };

        auto play(connection& connected, const media::sound_info& info) -> void {
            {
                auto current = playback{connected, info};
                const auto opened = current.open();
                connected.answer(opened.transform_error(reported));
                if (opened) {
                    current.run();
                }
            }
            connected.finish();
        }
    } // namespace

    struct system_output::state_type {
        std::shared_ptr<connection> connected;
        media::channel_layout channels;
        std::thread thread;

        ~state_type() {
            if (!thread.joinable()) {
                return;
            }

            if (connected->end()) {
                thread.join();
            } else {
                thread.detach();
            }
        }
    };

    system_output::system_output(std::unique_ptr<state_type> state) noexcept : m_state(std::move(state)) {}

    auto system_output::open(const media::sound_info& info, detail::speaker_feed feed,
                             const std::atomic<bool>& abandoned)
        -> std::expected<detail::system_output, rei::error> {
        auto wake = event_handle{CreateEventW(nullptr, FALSE, FALSE, nullptr)};
        if (!wake) {
            return std::unexpected(
                reported({.name = "CreateEventW", .code = HRESULT_FROM_WIN32(GetLastError())}));
        }

        auto state = std::make_unique<state_type>(
            std::make_shared<connection>(std::move(feed), std::move(wake)), info.channels, std::thread{});
        try {
            state->thread =
                std::thread{[connected = state->connected, info] -> void { play(*connected, info); }};
        } catch (const std::system_error& error) {
            return std::unexpected(rei::error{media::error_code::device_failed,
                                              std::format("std::thread failed: {}", error.code().message())});
        }

        if (auto opened = state->connected->opened(abandoned); !opened) {
            return std::unexpected(std::move(opened).error());
        }

        return detail::system_output{std::move(state)};
    }

    system_output::system_output(system_output&& other) noexcept = default;
    auto system_output::operator=(system_output&& other) noexcept -> system_output& = default;
    system_output::~system_output() = default;

    auto system_output::channels() const noexcept -> const media::channel_layout& {
        return m_state->channels;
    }

    auto system_output::start() -> std::expected<void, rei::error> {
        return m_state->connected->ask(command::start);
    }

    auto system_output::stop() -> media::ticks {
        (void)m_state->connected->ask(command::stop);
        return 0;
    }

    auto system_output::flush() -> void {
        (void)m_state->connected->ask(command::flush);
    }
} // namespace rei::media::detail
