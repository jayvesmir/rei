#include "rei/media/tests/heard.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <csignal>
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
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include "rei/media/backend/pulse/api.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    using namespace std::chrono_literals;

    namespace {
        constexpr auto longest_start = 10s;
        constexpr auto server_buffers_ms = "400";

        constexpr auto wave_order = std::to_array<std::string_view>({
            "front-left",
            "front-right",
            "front-center",
            "lfe",
            "rear-left",
            "rear-right",
            "front-left-of-center",
            "front-right-of-center",
            "rear-center",
            "side-left",
            "side-right",
            "top-center",
            "top-front-left",
            "top-front-center",
            "top-front-right",
            "top-rear-left",
            "top-rear-center",
            "top-rear-right",
        });

        auto names_of(const media::channel_layout& layout) -> std::string {
            if (layout == media::mono) {
                return "front-left";
            }

            auto names = std::string{};
            auto named = std::uint32_t{};
            for (auto i = 0uz; i < wave_order.size() && named < layout.count; i++) {
                if (layout.speakers == 0 || ((layout.speakers >> i) & 1) != 0) {
                    names += std::format("{}{}", names.empty() ? "" : ",", wave_order[i]);
                    named++;
                }
            }

            return names;
        }

        struct placed {
            std::int64_t sample;
            std::chrono::steady_clock::time_point due;
        };

        auto start_server(const media::sound_info& info, const std::string& directory)
            -> std::expected<pid_t, std::string> {
            auto words = std::to_array<std::string>({
                "pulseaudio",
                "-n",
                "--daemonize=no",
                "--use-pid-file=no",
                "--exit-idle-time=10",
                "--log-level=error",
                std::format("--log-target=file:{}/log", directory),
                std::format("--load=module-null-sink sink_name=heard format=float32le rate={} channels={} "
                            "channel_map={} norewinds=1",
                            info.rate, info.channels.count, names_of(info.channels)),
                std::format("--load=module-native-protocol-unix auth-anonymous=1 socket={}/native",
                            directory),
            });
            auto arguments = std::array<char*, words.size() + 1>{};
            std::ranges::transform(words, arguments.begin(),
                                   [](std::string& word) -> char* { return word.data(); });

            auto server = pid_t{};
            const auto failure =
                ::posix_spawnp(&server, arguments.front(), nullptr, nullptr, arguments.data(), environ);
            if (failure != 0) {
                return std::unexpected("pulseaudio: " + std::generic_category().message(failure));
            }

            return server;
        }
    } // namespace

    struct recorder::state_type {
      private:
        const pulse::api& m_api;
        media::sound_info m_info;
        std::string m_directory;
        pid_t m_server;
        pulse::owned<pulse::threaded_mainloop> m_loop;
        pulse::owned<pulse::context> m_context;
        pulse::owned<pulse::stream> m_stream;
        std::vector<float> m_samples;
        std::optional<placed> m_placed;

        auto _close() -> void {
            if (m_loop != nullptr) {
                m_api.threaded_mainloop_stop(m_loop.get());
            }
            m_stream.reset();
            m_context.reset();
            m_loop.reset();
        }

        template <typename ConditionType> [[nodiscard]] auto _reaches(ConditionType condition) const -> bool {
            const auto limit = std::chrono::steady_clock::now() + longest_start;
            while (std::chrono::steady_clock::now() < limit) {
                if (const auto lock = pulse::locked{*m_loop}; condition()) {
                    return true;
                }

                std::this_thread::sleep_for(1ms);
            }

            return false;
        }

        auto _place() -> void {
            const auto* const info = m_api.stream_get_timing_info(m_stream.get());
            if (info == nullptr || info->write_index_corrupt != 0) {
                return;
            }

            const auto answered =
                std::chrono::system_clock::time_point{std::chrono::seconds{info->answered.tv_sec} +
                                                      std::chrono::microseconds{info->answered.tv_usec}};
            m_placed = placed{
                .sample = info->write_index / static_cast<std::int64_t>(sizeof(float)),
                .due = std::chrono::steady_clock::now() - (std::chrono::system_clock::now() - answered) +
                       std::chrono::microseconds{info->sink_latency} -
                       std::chrono::microseconds{info->source_latency},
            };
        }

        auto _take() -> void {
            const void* from = nullptr;
            auto bytes = 0uz;
            while (m_api.stream_peek(m_stream.get(), &from, &bytes) == 0 && bytes > 0) {
                const auto count = bytes / sizeof(float);
                if (from == nullptr) {
                    m_samples.resize(m_samples.size() + count);
                } else {
                    m_samples.append_range(std::span{static_cast<const float*>(from), count});
                }
                m_api.stream_drop(m_stream.get());
            }

            pulse::owned<pulse::operation>{m_api.stream_update_timing_info(
                m_stream.get(),
                [](pulse::stream*, std::int32_t, void* user) -> void {
                    static_cast<state_type*>(user)->_place();
                },
                this)};
        }

      public:
        explicit state_type(const pulse::api& api, const media::sound_info& info, std::string directory,
                            pid_t server)
            : m_api(api), m_info(info), m_directory(std::move(directory)), m_server(server) {}
        state_type(const state_type& other) = delete;
        auto operator=(const state_type& other) -> state_type& = delete;
        ~state_type() {
            _close();
            ::kill(m_server, SIGTERM);
            ::waitpid(m_server, nullptr, 0);
            std::filesystem::remove_all(m_directory);
        }

        [[nodiscard]] auto log() const -> std::string {
            auto file = std::ifstream{m_directory + "/log"};
            return {std::istreambuf_iterator{file}, std::istreambuf_iterator<char>{}};
        }

        [[nodiscard]] auto connect() -> bool {
            _close();
            m_loop.reset(m_api.threaded_mainloop_new());
            m_context.reset(m_api.context_new(m_api.threaded_mainloop_get_api(m_loop.get()), nullptr));
            m_api.threaded_mainloop_start(m_loop.get());

            if (const auto lock = pulse::locked{*m_loop};
                m_api.context_connect(m_context.get(), nullptr, 0, nullptr) < 0) {
                return false;
            }

            auto state = pulse::context_state::unconnected;
            const auto settled = _reaches([&] -> bool {
                state = m_api.context_get_state(m_context.get());
                return state >= pulse::context_state::ready;
            });
            return settled && state == pulse::context_state::ready;
        }

        [[nodiscard]] auto record() -> bool {
            {
                const auto lock = pulse::locked{*m_loop};
                const auto spec = pulse::sample_spec{
                    .rate = m_info.rate,
                    .channels = static_cast<std::uint8_t>(m_info.channels.count),
                };
                const auto by_index = pulse::channel_map{.channels = spec.channels};
                m_stream.reset(m_api.stream_new(m_context.get(), "heard", &spec, &by_index));
                m_api.stream_set_read_callback(
                    m_stream.get(),
                    [](pulse::stream*, std::size_t, void* user) -> void {
                        static_cast<state_type*>(user)->_take();
                    },
                    this);
                m_api.stream_connect_record(m_stream.get(), "heard.monitor", nullptr,
                                            pulse::stream_flag::no_remap_channels |
                                                pulse::stream_flag::dont_move);
            }

            return _reaches([&] -> bool { return m_placed.has_value(); });
        }

        [[nodiscard]] auto heard() const -> tests::recording {
            const auto lock = pulse::locked{*m_loop};
            const auto behind = (std::ssize(m_samples) - m_placed->sample) / m_info.channels.count;
            return {
                .info = m_info,
                .samples = m_samples,
                .end = m_placed->due + media::time_base{.denominator = m_info.rate}.to_duration(behind),
            };
        }
    };

    recorder::recorder(std::unique_ptr<state_type> state) noexcept : m_state(std::move(state)) {}
    recorder::recorder(recorder&& other) noexcept = default;
    auto recorder::operator=(recorder&& other) noexcept -> recorder& = default;
    recorder::~recorder() = default;

    auto recorder::make(const media::sound_info& info) -> std::expected<tests::recorder, std::string> {
        const auto& api = pulse::load();
        if (!api) {
            return std::unexpected(api.error());
        }

        auto directory = std::string{"/tmp/rei-XXXXXX"};
        if (::mkdtemp(directory.data()) == nullptr) {
            return std::unexpected("no folder can be made under /tmp");
        }
        ::setenv("HOME", directory.c_str(), 1);
        ::setenv("PULSE_RUNTIME_PATH", directory.c_str(), 1);
        ::setenv("PULSE_SERVER", std::format("unix:{}/native", directory).c_str(), 1);
        ::setenv("PULSE_LATENCY_MSEC", server_buffers_ms, 1);

        const auto server = start_server(info, directory);
        if (!server) {
            std::filesystem::remove(directory);
            return std::unexpected(server.error());
        }

        auto state = std::make_unique<state_type>(*api, info, directory, *server);
        const auto limit = std::chrono::steady_clock::now() + longest_start;
        while (!state->connect()) {
            if (std::chrono::steady_clock::now() >= limit) {
                return std::unexpected("pulseaudio doesn't answer: " + state->log());
            }

            std::this_thread::sleep_for(5ms);
        }
        if (!state->record()) {
            return std::unexpected("pulseaudio's null sink can't be recorded: " + state->log());
        }

        return tests::recorder{std::move(state)};
    }

    auto recorder::heard() const -> tests::recording {
        return m_state->heard();
    }
} // namespace rei::media::tests
