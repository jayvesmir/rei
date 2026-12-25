#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <string>

#include <sys/time.h>

namespace rei::media::pulse {
    struct threaded_mainloop;
    struct mainloop_api;
    struct time_event;
    struct context;
    struct stream;
    struct operation;

    enum class context_state : std::int32_t {
        unconnected,
        connecting,
        authorizing,
        setting_name,
        ready,
        failed,
        terminated,
    };

    enum class stream_state : std::int32_t {
        unconnected,
        creating,
        ready,
        failed,
        terminated,
    };

    enum class error_number : std::int32_t {
        no_entity = 5,
        connection_refused = 6,
        connection_terminated = 11,
        killed = 12,
    };

    enum class sample_format : std::int32_t { float32_little = 5 };

    enum class channel_position : std::int32_t {
        mono = 0,
        front_left = 1,
        front_right = 2,
        front_center = 3,
        rear_center = 4,
        rear_left = 5,
        rear_right = 6,
        low_frequency = 7,
        front_left_of_center = 8,
        front_right_of_center = 9,
        side_left = 10,
        side_right = 11,
        top_center = 44,
        top_front_left = 45,
        top_front_right = 46,
        top_front_center = 47,
        top_rear_left = 48,
        top_rear_right = 49,
        top_rear_center = 50,
    };

    enum class seek_mode : std::int32_t { relative };

    namespace stream_flag {
        inline constexpr auto start_corked = std::uint32_t{0x1};
        inline constexpr auto no_remap_channels = std::uint32_t{0x10};
        inline constexpr auto dont_move = std::uint32_t{0x200};
        inline constexpr auto adjust_latency = std::uint32_t{0x2000};
    } // namespace stream_flag

    inline constexpr auto most_channels = std::uint32_t{32};
    inline constexpr auto server_decides = std::numeric_limits<std::uint32_t>::max();
    inline constexpr auto never = std::numeric_limits<std::uint64_t>::max();

    struct sample_spec {
        pulse::sample_format format{pulse::sample_format::float32_little};
        std::uint32_t rate{};
        std::uint8_t channels{};
    };

    struct channel_map {
        std::uint8_t channels{};
        std::array<pulse::channel_position, pulse::most_channels> positions{};
    };

    struct buffer_attributes {
        std::uint32_t longest{pulse::server_decides};
        std::uint32_t target{pulse::server_decides};
        std::uint32_t before_start{pulse::server_decides};
        std::uint32_t least_request{pulse::server_decides};
        std::uint32_t fragment{pulse::server_decides};
    };

    struct timing_info {
        timeval answered;
        std::int32_t synchronized_clocks;
        std::uint64_t sink_latency;
        std::uint64_t source_latency;
        std::uint64_t transport;
        std::int32_t playing;
        std::int32_t write_index_corrupt;
        std::int64_t write_index;
        std::int32_t read_index_corrupt;
        std::int64_t read_index;
    };

    using context_callback = auto(pulse::context* context, void* user) -> void;
    using time_callback = auto(pulse::mainloop_api* api, pulse::time_event* event, const timeval* time,
                               void* user) -> void;
    using stream_callback = auto(pulse::stream* stream, void* user) -> void;
    using request_callback = auto(pulse::stream* stream, std::size_t bytes, void* user) -> void;
    using success_callback = auto(pulse::stream* stream, std::int32_t success, void* user) -> void;

    struct api {
        auto (*rtclock_now)() -> std::uint64_t;
        auto (*strerror)(std::int32_t code) -> const char*;

        auto (*threaded_mainloop_new)() -> pulse::threaded_mainloop*;
        auto (*threaded_mainloop_free)(pulse::threaded_mainloop* loop) -> void;
        auto (*threaded_mainloop_start)(pulse::threaded_mainloop* loop) -> std::int32_t;
        auto (*threaded_mainloop_stop)(pulse::threaded_mainloop* loop) -> void;
        auto (*threaded_mainloop_lock)(pulse::threaded_mainloop* loop) -> void;
        auto (*threaded_mainloop_unlock)(pulse::threaded_mainloop* loop) -> void;
        auto (*threaded_mainloop_wait)(pulse::threaded_mainloop* loop) -> void;
        auto (*threaded_mainloop_signal)(pulse::threaded_mainloop* loop, std::int32_t accept) -> void;
        auto (*threaded_mainloop_get_api)(pulse::threaded_mainloop* loop) -> pulse::mainloop_api*;

        auto (*context_new)(pulse::mainloop_api* api, const char* name) -> pulse::context*;
        auto (*context_unref)(pulse::context* context) -> void;
        auto (*context_connect)(pulse::context* context, const char* server, std::uint32_t flags,
                                const void* spawn) -> std::int32_t;
        auto (*context_disconnect)(pulse::context* context) -> void;
        auto (*context_errno)(const pulse::context* context) -> std::int32_t;
        auto (*context_get_state)(const pulse::context* context) -> pulse::context_state;
        auto (*context_set_state_callback)(pulse::context* context, pulse::context_callback* callback,
                                           void* user) -> void;
        auto (*context_rttime_new)(const pulse::context* context, std::uint64_t time,
                                   pulse::time_callback* callback, void* user) -> pulse::time_event*;
        auto (*context_rttime_restart)(const pulse::context* context, pulse::time_event* event,
                                       std::uint64_t time) -> void;

        auto (*stream_new)(pulse::context* context, const char* name, const pulse::sample_spec* spec,
                           const pulse::channel_map* map) -> pulse::stream*;
        auto (*stream_unref)(pulse::stream* stream) -> void;
        auto (*stream_connect_playback)(pulse::stream* stream, const char* sink,
                                        const pulse::buffer_attributes* buffer, std::uint32_t flags,
                                        const void* volume, pulse::stream* together) -> std::int32_t;
        auto (*stream_connect_record)(pulse::stream* stream, const char* source,
                                      const pulse::buffer_attributes* buffer, std::uint32_t flags)
            -> std::int32_t;
        auto (*stream_get_state)(const pulse::stream* stream) -> pulse::stream_state;
        auto (*stream_set_state_callback)(pulse::stream* stream, pulse::stream_callback* callback, void* user)
            -> void;
        auto (*stream_set_write_callback)(pulse::stream* stream, pulse::request_callback* callback,
                                          void* user) -> void;
        auto (*stream_set_read_callback)(pulse::stream* stream, pulse::request_callback* callback, void* user)
            -> void;
        auto (*stream_writable_size)(const pulse::stream* stream) -> std::size_t;
        auto (*stream_begin_write)(pulse::stream* stream, void** into, std::size_t* bytes) -> std::int32_t;
        auto (*stream_write)(pulse::stream* stream, const void* from, std::size_t bytes,
                             auto (*release)(void* from)->void, std::int64_t offset, pulse::seek_mode seek)
            -> std::int32_t;
        auto (*stream_peek)(pulse::stream* stream, const void** from, std::size_t* bytes) -> std::int32_t;
        auto (*stream_drop)(pulse::stream* stream) -> std::int32_t;
        auto (*stream_cork)(pulse::stream* stream, std::int32_t corked, pulse::success_callback* callback,
                            void* user) -> pulse::operation*;
        auto (*stream_flush)(pulse::stream* stream, pulse::success_callback* callback, void* user)
            -> pulse::operation*;
        auto (*stream_update_timing_info)(pulse::stream* stream, pulse::success_callback* callback,
                                          void* user) -> pulse::operation*;
        auto (*stream_get_timing_info)(pulse::stream* stream) -> const pulse::timing_info*;

        auto (*operation_unref)(pulse::operation* operation) -> void;
    };

    [[nodiscard]] auto load() -> const std::expected<pulse::api, std::string>&;

    struct released {
        auto operator()(pulse::threaded_mainloop* loop) const noexcept -> void {
            pulse::load()->threaded_mainloop_free(loop);
        }
        auto operator()(pulse::context* context) const noexcept -> void {
            pulse::load()->context_set_state_callback(context, nullptr, nullptr);
            pulse::load()->context_disconnect(context);
            pulse::load()->context_unref(context);
        }
        auto operator()(pulse::stream* stream) const noexcept -> void {
            pulse::load()->stream_set_state_callback(stream, nullptr, nullptr);
            pulse::load()->stream_unref(stream);
        }
        auto operator()(pulse::operation* operation) const noexcept -> void {
            pulse::load()->operation_unref(operation);
        }
    };

    template <typename HandleType> using owned = std::unique_ptr<HandleType, pulse::released>;

    class locked {
      private:
        pulse::threaded_mainloop& m_loop;

      public:
        explicit locked(pulse::threaded_mainloop& loop) : m_loop(loop) {
            pulse::load()->threaded_mainloop_lock(&m_loop);
        }
        locked(const locked& other) = delete;
        auto operator=(const locked& other) -> locked& = delete;
        ~locked() { pulse::load()->threaded_mainloop_unlock(&m_loop); }
    };
} // namespace rei::media::pulse
