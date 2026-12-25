#include "rei/media/speaker/output.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include <dlfcn.h>

#include "rei/core/error.hpp"
#include "rei/media/backend/pulse/api.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::pulse {
    namespace {
        constexpr auto library_name = "libpulse.so.0";
    } // namespace

    auto load() -> const std::expected<pulse::api, std::string>& {
        static const auto loaded = [] -> std::expected<pulse::api, std::string> {
            auto* const library = dlopen(library_name, RTLD_NOW | RTLD_LOCAL);
            if (library == nullptr) {
                return std::unexpected(std::string{dlerror()});
            }

            auto api = pulse::api{};
            auto missing = std::optional<std::string_view>{};
            const auto find = [&]<typename FunctionType>(FunctionType& function, const char* name) -> void {
                function = reinterpret_cast<FunctionType>(dlsym(library, name));
                if (function == nullptr) {
                    missing = name;
                }
            };
            find(api.rtclock_now, "pa_rtclock_now");
            find(api.strerror, "pa_strerror");
            find(api.threaded_mainloop_new, "pa_threaded_mainloop_new");
            find(api.threaded_mainloop_free, "pa_threaded_mainloop_free");
            find(api.threaded_mainloop_start, "pa_threaded_mainloop_start");
            find(api.threaded_mainloop_stop, "pa_threaded_mainloop_stop");
            find(api.threaded_mainloop_lock, "pa_threaded_mainloop_lock");
            find(api.threaded_mainloop_unlock, "pa_threaded_mainloop_unlock");
            find(api.threaded_mainloop_wait, "pa_threaded_mainloop_wait");
            find(api.threaded_mainloop_signal, "pa_threaded_mainloop_signal");
            find(api.threaded_mainloop_get_api, "pa_threaded_mainloop_get_api");
            find(api.context_new, "pa_context_new");
            find(api.context_unref, "pa_context_unref");
            find(api.context_connect, "pa_context_connect");
            find(api.context_disconnect, "pa_context_disconnect");
            find(api.context_errno, "pa_context_errno");
            find(api.context_get_state, "pa_context_get_state");
            find(api.context_set_state_callback, "pa_context_set_state_callback");
            find(api.context_rttime_new, "pa_context_rttime_new");
            find(api.context_rttime_restart, "pa_context_rttime_restart");
            find(api.stream_new, "pa_stream_new");
            find(api.stream_unref, "pa_stream_unref");
            find(api.stream_connect_playback, "pa_stream_connect_playback");
            find(api.stream_connect_record, "pa_stream_connect_record");
            find(api.stream_get_state, "pa_stream_get_state");
            find(api.stream_set_state_callback, "pa_stream_set_state_callback");
            find(api.stream_set_write_callback, "pa_stream_set_write_callback");
            find(api.stream_set_read_callback, "pa_stream_set_read_callback");
            find(api.stream_writable_size, "pa_stream_writable_size");
            find(api.stream_begin_write, "pa_stream_begin_write");
            find(api.stream_write, "pa_stream_write");
            find(api.stream_peek, "pa_stream_peek");
            find(api.stream_drop, "pa_stream_drop");
            find(api.stream_cork, "pa_stream_cork");
            find(api.stream_flush, "pa_stream_flush");
            find(api.stream_update_timing_info, "pa_stream_update_timing_info");
            find(api.stream_get_timing_info, "pa_stream_get_timing_info");
            find(api.operation_unref, "pa_operation_unref");
            if (missing) {
                return std::unexpected(std::format("{} has no {}", library_name, *missing));
            }

            return api;
        }();
        return loaded;
    }
} // namespace rei::media::pulse

namespace rei::media::detail {
    namespace {
        constexpr auto longest_open = std::chrono::seconds{2};
        constexpr auto look_again = std::chrono::microseconds{10'000};
        constexpr auto buffered = std::chrono::milliseconds{100};
        constexpr auto top_up = std::chrono::microseconds{20'000};

        constexpr auto wave_order = std::to_array<pulse::channel_position>({
            pulse::channel_position::front_left,
            pulse::channel_position::front_right,
            pulse::channel_position::front_center,
            pulse::channel_position::low_frequency,
            pulse::channel_position::rear_left,
            pulse::channel_position::rear_right,
            pulse::channel_position::front_left_of_center,
            pulse::channel_position::front_right_of_center,
            pulse::channel_position::rear_center,
            pulse::channel_position::side_left,
            pulse::channel_position::side_right,
            pulse::channel_position::top_center,
            pulse::channel_position::top_front_left,
            pulse::channel_position::top_front_center,
            pulse::channel_position::top_front_right,
            pulse::channel_position::top_rear_left,
            pulse::channel_position::top_rear_center,
            pulse::channel_position::top_rear_right,
        });

        auto positions_of(const media::channel_layout& layout) -> pulse::channel_map {
            auto map = pulse::channel_map{.channels = static_cast<std::uint8_t>(layout.count)};
            if (layout == media::mono) {
                return map;
            }

            auto next = 0uz;
            for (auto i = 0uz; i < wave_order.size() && next < layout.count; i++) {
                if (layout.speakers == 0 || ((layout.speakers >> i) & 1) != 0) {
                    map.positions[next++] = wave_order[i];
                }
            }

            return map;
        }
    } // namespace

    struct system_output::state_type {
      private:
        const pulse::api& m_api;
        detail::speaker_feed m_feed;
        media::sound_info m_info;
        pulse::owned<pulse::threaded_mainloop> m_loop;
        pulse::owned<pulse::context> m_context;
        pulse::owned<pulse::stream> m_stream;
        pulse::time_event* m_alarm{};
        bool m_started{};
        media::ticks m_written{};

        [[nodiscard]] auto _frame() const -> std::size_t { return m_info.channels.count * sizeof(float); }

        [[nodiscard]] auto _buffer() const -> std::size_t {
            return m_info.rate * static_cast<std::size_t>(buffered.count()) / 1000 * _frame();
        }

        [[nodiscard]] auto _failure() const -> rei::error {
            const auto code = m_api.context_errno(m_context.get());
            const auto* const text = m_api.strerror(code);
            switch (static_cast<pulse::error_number>(code)) {
            case pulse::error_number::connection_refused:
            case pulse::error_number::connection_terminated:
                return rei::error{
                    media::error_code::no_device,
                    std::format("no PulseAudio server: {}", text),
                };
            case pulse::error_number::no_entity:
            case pulse::error_number::killed:
                return rei::error{
                    media::error_code::no_device,
                    std::format("the PulseAudio server has no sink: {}", text),
                };
            }

            return rei::error{media::error_code::device_failed, std::format("PulseAudio: {}", text)};
        }

        auto _ring(std::chrono::microseconds after) -> void {
            m_api.context_rttime_restart(m_context.get(), m_alarm,
                                         m_api.rtclock_now() + static_cast<std::uint64_t>(after.count()));
        }

        auto _fill() -> void {
            if (!m_started) {
                return;
            }

            const auto asked = m_api.stream_writable_size(m_stream.get());
            for (auto left = std::min(asked, _buffer()); left >= _frame();) {
                void* into = nullptr;
                auto size = left;
                if (m_api.stream_begin_write(m_stream.get(), &into, &size) < 0) {
                    return;
                }

                m_feed.fill(std::span{static_cast<float*>(into), size / sizeof(float)});
                m_api.stream_write(m_stream.get(), into, size, nullptr, 0, pulse::seek_mode::relative);
                m_written += static_cast<media::ticks>(size / _frame());
                left -= size;
            }
            if (asked > _buffer()) {
                _ring(top_up);
            }

            pulse::owned<pulse::operation>{m_api.stream_update_timing_info(
                m_stream.get(),
                [](pulse::stream*, std::int32_t, void* user) -> void {
                    static_cast<state_type*>(user)->_tell();
                },
                this)};
        }

        auto _tell() -> void {
            const auto* const info = m_api.stream_get_timing_info(m_stream.get());
            if (!m_started || info == nullptr || info->playing == 0 || info->write_index_corrupt != 0 ||
                info->read_index_corrupt != 0) {
                return;
            }

            const auto queued = (info->write_index - info->read_index) / static_cast<std::int64_t>(_frame());
            const auto answered =
                std::chrono::system_clock::time_point{std::chrono::seconds{info->answered.tv_sec} +
                                                      std::chrono::microseconds{info->answered.tv_usec}};
            const auto age = std::chrono::system_clock::now() - answered;
            m_feed.heard(m_written - queued, std::chrono::steady_clock::now() - age +
                                                 std::chrono::microseconds{info->sink_latency});
        }

        template <typename StateType>
        auto _reach(StateType ready, const auto& state, std::chrono::steady_clock::time_point deadline,
                    const std::atomic<bool>& abandoned) -> std::expected<void, rei::error> {
            while (state() < ready) {
                if (abandoned || std::chrono::steady_clock::now() >= deadline) {
                    return std::unexpected(rei::error{
                        media::error_code::no_device,
                        std::format("the PulseAudio server didn't answer within {}", longest_open),
                    });
                }

                _ring(look_again);
                m_api.threaded_mainloop_wait(m_loop.get());
            }
            if (state() != ready) {
                return std::unexpected(_failure());
            }

            return {};
        }

        auto _connect(std::chrono::steady_clock::time_point deadline, const std::atomic<bool>& abandoned)
            -> std::expected<void, rei::error> {
            m_alarm = m_api.context_rttime_new(
                m_context.get(), pulse::never,
                [](pulse::mainloop_api*, pulse::time_event*, const timeval*, void* user) -> void {
                    auto& self = *static_cast<state_type*>(user);
                    self.m_api.threaded_mainloop_signal(self.m_loop.get(), 0);
                    self._fill();
                },
                this);
            m_api.context_set_state_callback(
                m_context.get(),
                [](pulse::context*, void* user) -> void {
                    const auto& self = *static_cast<state_type*>(user);
                    self.m_api.threaded_mainloop_signal(self.m_loop.get(), 0);
                },
                this);
            if (m_api.context_connect(m_context.get(), nullptr, 0, nullptr) < 0) {
                return std::unexpected(_failure());
            }

            return _reach(
                pulse::context_state::ready,
                [&] -> pulse::context_state { return m_api.context_get_state(m_context.get()); }, deadline,
                abandoned);
        }

        auto _create_stream(std::chrono::steady_clock::time_point deadline,
                            const std::atomic<bool>& abandoned) -> std::expected<void, rei::error> {
            const auto spec = pulse::sample_spec{
                .rate = m_info.rate,
                .channels = static_cast<std::uint8_t>(m_info.channels.count),
            };
            const auto map = positions_of(m_info.channels);
            m_stream.reset(m_api.stream_new(m_context.get(), "playback", &spec, &map));
            if (m_stream == nullptr) {
                return std::unexpected(_failure());
            }

            m_api.stream_set_state_callback(
                m_stream.get(),
                [](pulse::stream*, void* user) -> void {
                    const auto& self = *static_cast<state_type*>(user);
                    self.m_api.threaded_mainloop_signal(self.m_loop.get(), 0);
                },
                this);
            const auto buffer = pulse::buffer_attributes{.target = static_cast<std::uint32_t>(_buffer())};
            if (m_api.stream_connect_playback(m_stream.get(), nullptr, &buffer,
                                              pulse::stream_flag::start_corked |
                                                  pulse::stream_flag::adjust_latency,
                                              nullptr, nullptr) < 0) {
                return std::unexpected(_failure());
            }

            return _reach(
                       pulse::stream_state::ready,
                       [&] -> pulse::stream_state { return m_api.stream_get_state(m_stream.get()); },
                       deadline, abandoned)
                .transform([&] -> void { _listen(); });
        }

        auto _listen() -> void {
            m_api.stream_set_state_callback(
                m_stream.get(),
                [](pulse::stream* stream, void* user) -> void {
                    const auto& self = *static_cast<state_type*>(user);
                    if (self.m_api.stream_get_state(stream) == pulse::stream_state::failed) {
                        self.m_feed.changed(self._failure());
                    }
                },
                this);
            m_api.stream_set_write_callback(
                m_stream.get(),
                [](pulse::stream*, std::size_t, void* user) -> void {
                    static_cast<state_type*>(user)->_fill();
                },
                this);
        }

      public:
        explicit state_type(const pulse::api& api, detail::speaker_feed feed, const media::sound_info& info)
            : m_api(api), m_feed(std::move(feed)), m_info(info) {}
        state_type(const state_type& other) = delete;
        auto operator=(const state_type& other) -> state_type& = delete;
        ~state_type() {
            if (m_loop != nullptr) {
                m_api.threaded_mainloop_stop(m_loop.get());
            }
        }

        [[nodiscard]] auto info() const noexcept -> const media::sound_info& { return m_info; }

        [[nodiscard]] auto open(const std::atomic<bool>& abandoned) -> std::expected<void, rei::error> {
            if (m_info.channels.count > pulse::most_channels) {
                return std::unexpected(rei::error{
                    media::error_code::device_failed,
                    std::format("PulseAudio plays up to {} channels, not {}", pulse::most_channels,
                                m_info.channels.count),
                });
            }

            m_loop.reset(m_api.threaded_mainloop_new());
            if (m_loop != nullptr) {
                m_context.reset(m_api.context_new(m_api.threaded_mainloop_get_api(m_loop.get()), nullptr));
            }
            if (m_context == nullptr || m_api.threaded_mainloop_start(m_loop.get()) < 0) {
                return std::unexpected(rei::error{
                    media::error_code::device_failed,
                    "libpulse starts no main loop",
                });
            }

            const auto lock = pulse::locked{*m_loop};
            const auto deadline = std::chrono::steady_clock::now() + longest_open;
            return _connect(deadline, abandoned).and_then([&] -> std::expected<void, rei::error> {
                return _create_stream(deadline, abandoned);
            });
        }

        [[nodiscard]] auto start() -> std::expected<void, rei::error> {
            const auto lock = pulse::locked{*m_loop};
            m_started = true;
            _fill();
            if (pulse::owned<pulse::operation>{m_api.stream_cork(m_stream.get(), 0, nullptr, nullptr)} ==
                nullptr) {
                return std::unexpected(_failure());
            }

            return {};
        }

        auto stop() -> void {
            const auto lock = pulse::locked{*m_loop};
            m_started = false;
            pulse::owned<pulse::operation>{m_api.stream_cork(m_stream.get(), 1, nullptr, nullptr)};
        }

        auto flush() -> void {
            const auto lock = pulse::locked{*m_loop};
            m_written = 0;
            pulse::owned<pulse::operation>{m_api.stream_flush(m_stream.get(), nullptr, nullptr)};
        }
    };

    system_output::system_output(std::unique_ptr<state_type> state) noexcept : m_state(std::move(state)) {}
    system_output::system_output(system_output&& other) noexcept = default;
    auto system_output::operator=(system_output&& other) noexcept -> system_output& = default;
    system_output::~system_output() = default;

    auto system_output::open(const media::sound_info& info, detail::speaker_feed feed,
                             const std::atomic<bool>& abandoned)
        -> std::expected<detail::system_output, rei::error> {
        const auto& api = pulse::load();
        if (!api) {
            return std::unexpected(rei::error{media::error_code::no_device, api.error()});
        }

        auto state = std::make_unique<state_type>(*api, std::move(feed), info);
        return state->open(abandoned).transform(
            [&] -> detail::system_output { return detail::system_output{std::move(state)}; });
    }

    auto system_output::channels() const noexcept -> const media::channel_layout& {
        return m_state->info().channels;
    }

    auto system_output::start() -> std::expected<void, rei::error> {
        return m_state->start();
    }

    auto system_output::stop() -> media::ticks {
        m_state->stop();
        return 0;
    }

    auto system_output::flush() -> void {
        m_state->flush();
    }
} // namespace rei::media::detail
