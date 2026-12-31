#include "rei/media/speaker.hpp"
#include "rei/core/detail/enum_text.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <expected>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/media/audio/core.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/speaker/core.hpp"
#include "rei/media/speaker/output.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    using std::chrono::steady_clock;

    namespace {
        class sound_reader {
          private:
            media::sound m_sound;
            std::size_t m_next{};

          public:
            explicit sound_reader(media::sound sound) noexcept : m_sound(std::move(sound)) {}

            [[nodiscard]] auto info() const noexcept -> const media::sound_info& { return m_sound.info(); }

            auto read(std::span<float> into) -> std::expected<std::size_t, rei::error> {
                const auto rest = std::as_const(m_sound).samples().data.subspan(m_next);
                const auto count = std::min(rest.size(), into.size());
                std::ranges::copy(rest.first(count), into.begin());
                m_next += count;
                return count;
            }

            auto seek(std::chrono::nanoseconds time) -> std::expected<void, rei::error> {
                const auto sample = media::time_base{.denominator = info().rate}.to_ticks(time);
                m_next = static_cast<std::size_t>(std::min(sample, m_sound.length())) * info().channels.count;
                return {};
            }
        };
    } // namespace

    struct speaker::state_type {
        detail::speaker_core core;
        std::atomic<bool> abandoned{false};
        std::mutex mutex;
        std::condition_variable woken;
        bool called{false};
        std::jthread thread;

        explicit state_type(detail::speaker_source source) : core(std::move(source)) {}

        state_type(const state_type& other) = delete;
        state_type(state_type&& other) = delete;
        auto operator=(const state_type& other) -> state_type& = delete;
        auto operator=(state_type&& other) -> state_type& = delete;

        ~state_type() {
            abandoned = true;
            wake();
        }

        auto wake() -> void {
            {
                const auto lock = std::scoped_lock{mutex};
                called = true;
            }

            woken.notify_one();
        }

        auto serve() -> void {
            const auto feed = detail::speaker_feed{
                .fill = [this](std::span<float> into) -> void { core.fill(into); },
                .heard = [this](media::ticks sample, detail::speaker_time due) -> void {
                    core.heard(sample, due);
                },
                .changed = [this](std::optional<rei::error> lost) -> void {
                    core.changed(std::move(lost), steady_clock::now());
                    wake();
                },
            };

            auto output = std::optional<detail::system_output>{};
            while (!abandoned) {
                switch (core.next(steady_clock::now())) {
                case detail::speaker_task::open: {
                    auto opened = detail::system_output::open(core.info(), feed, abandoned);
                    core.opened(
                        opened.transform([](const detail::system_output& made) -> media::channel_layout {
                            return made.channels();
                        }));
                    if (opened) {
                        output.emplace(*std::move(opened));
                    }
                    break;
                }
                case detail::speaker_task::close:
                    output.reset();
                    core.closed();
                    break;
                case detail::speaker_task::start:
                    core.started(output->start());
                    break;
                case detail::speaker_task::stop: {
                    const auto now = steady_clock::now();
                    core.stopped(output->stop(), now);
                    break;
                }
                case detail::speaker_task::flush:
                    output->flush();
                    core.flushed();
                    break;
                case detail::speaker_task::read:
                    core.read();
                    break;
                case detail::speaker_task::wait: {
                    auto lock = std::unique_lock{mutex};
                    woken.wait_for(lock, detail::speaker_core::block_time, [this] -> bool { return called; });
                    called = false;
                    break;
                }
                case detail::speaker_task::sleep: {
                    auto lock = std::unique_lock{mutex};
                    woken.wait(lock, [this] -> bool { return called; });
                    called = false;
                    break;
                }
                }
            }
        }
    };

    speaker::speaker(std::unique_ptr<state_type> state) noexcept : m_state(std::move(state)) {}

    speaker::speaker(speaker&& other) noexcept = default;
    auto speaker::operator=(speaker&& other) noexcept -> speaker& = default;
    speaker::~speaker() = default;

    auto speaker::make(media::sound sound) -> std::expected<media::speaker, rei::error> {
        return make(sound_reader{std::move(sound)});
    }

    auto speaker::_make(detail::speaker_source source) -> std::expected<media::speaker, rei::error> {
        if (source.info.rate == 0 || source.info.channels.count == 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("{} channels at {} Hz aren't a sound", source.info.channels.count,
                            source.info.rate),
            });
        }

        if (source.info.channels.speakers == 0) {
            source.info.channels = detail::named_layout(source.info.channels.count);
        }

        auto state = std::make_unique<state_type>(std::move(source));
#if defined(__cpp_exceptions)
        try {
#endif
            state->thread = std::jthread{[&self = *state] -> void { self.serve(); }};
#if defined(__cpp_exceptions)
        } catch (const std::system_error& error) {
            return std::unexpected(rei::error{
                media::error_code::device_failed,
                std::format("std::jthread failed: {}", error.code().message()),
            });
        }
#endif

        return speaker{std::move(state)};
    }

    auto speaker::play() -> void {
        m_state->core.play(steady_clock::now());
        m_state->wake();
    }

    auto speaker::pause() -> void {
        m_state->core.pause(steady_clock::now());
        m_state->wake();
    }

    auto speaker::seek(std::chrono::nanoseconds time) -> void {
        m_state->core.seek(time, steady_clock::now());
        m_state->wake();
    }

    auto speaker::volume() const noexcept -> float {
        return m_state->core.volume();
    }

    auto speaker::volume(float volume) -> std::expected<void, rei::error> {
        return m_state->core.volume(volume);
    }

    auto speaker::looped() const noexcept -> bool {
        return m_state->core.looped();
    }

    auto speaker::looped(bool looped) -> void {
        m_state->core.looped(looped);
        m_state->wake();
    }

    auto speaker::info() const noexcept -> const media::sound_info& {
        return m_state->core.info();
    }

    auto speaker::state() const noexcept -> media::speaker_state {
        return m_state->core.state(steady_clock::now());
    }

    auto speaker::position() const noexcept -> std::chrono::nanoseconds {
        return m_state->core.position(steady_clock::now());
    }

    auto speaker::error() const -> std::optional<rei::error> {
        return m_state->core.error();
    }
} // namespace rei::media

template auto rei::core::detail::enum_text(rei::media::speaker_state value) -> std::string;
