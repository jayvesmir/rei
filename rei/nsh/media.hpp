#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/core.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/speaker.hpp"
#include "rei/media/tracks.hpp"
#include "rei/nsh/audio.hpp"
#include "rei/nsh/signal.hpp"
#include "rei/nsh/task.hpp"

namespace rei::nsh {
    namespace detail {
        struct followed_speaker {
            media::speaker speaker;
            nsh::player_signals signals;
            std::optional<nsh::spawned> timer;
        };

        class speaker_engine {
          private:
            static constexpr auto position_interval = std::chrono::milliseconds{100};

            std::shared_ptr<detail::followed_speaker> m_followed;

            explicit speaker_engine(std::shared_ptr<detail::followed_speaker> followed)
                : m_followed(std::move(followed)) {}

            static auto _state_of(media::speaker_state now, nsh::player_state before) -> nsh::player_state {
                switch (now) {
                case media::speaker_state::paused:
                    return before == nsh::player_state::idle ? before : nsh::player_state::paused;
                case media::speaker_state::starting:
                    return nsh::player_state::loading;
                case media::speaker_state::playing:
                    return nsh::player_state::playing;
                case media::speaker_state::ended:
                    return nsh::player_state::ended;
                case media::speaker_state::failed:
                    return nsh::player_state::failed;
                }

                std::unreachable();
            }

            [[nodiscard]] static auto _show(const detail::followed_speaker& followed)
                -> std::expected<void, rei::error> {
                const auto& signals = followed.signals;
                const auto now = followed.speaker.state();
                return signals.state.get_untracked()
                    .and_then([&](nsh::player_state before) -> std::expected<void, rei::error> {
                        return signals.state.set(_state_of(now, before));
                    })
                    .and_then([&] -> std::expected<void, rei::error> {
                        return signals.position.set(followed.speaker.position());
                    })
                    .and_then([&] -> std::expected<void, rei::error> {
                        return signals.error.set(followed.speaker.error());
                    });
            }

            [[nodiscard]] static auto _follow(const std::shared_ptr<detail::followed_speaker>& followed)
                -> std::expected<void, rei::error> {
                const auto watched = std::weak_ptr{followed};
                const auto tick = [watched] -> std::expected<void, rei::error> {
                    const auto held = watched.lock();
                    if (!held) {
                        return {};
                    }

                    return nsh::batch([&] -> std::expected<void, rei::error> { return _show(*held); });
                };

                return nsh::effect(
                    [watched, tick, state = followed->signals.state] -> std::expected<void, rei::error> {
                        const auto now = state.get();
                        if (!now) {
                            return std::unexpected(now.error());
                        }

                        const auto held = watched.lock();
                        if (!held) {
                            return {};
                        }

                        held->timer.reset();
                        if (*now != nsh::player_state::loading && *now != nsh::player_state::playing) {
                            return {};
                        }

                        return nsh::set_interval(position_interval, tick)
                            .transform(
                                [&](nsh::spawned timer) -> void { held->timer.emplace(std::move(timer)); });
                    });
            }

          public:
            [[nodiscard]] static auto open(media::speaker speaker, const nsh::player_signals& signals,
                                           const nsh::player_settings& settings)
                -> std::expected<detail::speaker_engine, rei::error> {
                auto engine =
                    speaker_engine{std::make_shared<detail::followed_speaker>(detail::followed_speaker{
                        .speaker = std::move(speaker),
                        .signals = signals,
                        .timer = std::nullopt,
                    })};
                return rate(settings.rate)
                    .and_then(
                        [&] -> std::expected<void, rei::error> { return engine.volume(settings.volume); })
                    .and_then(
                        [&] -> std::expected<void, rei::error> { return engine.looped(settings.looped); })
                    .and_then([&] -> std::expected<void, rei::error> { return _show(*engine.m_followed); })
                    .and_then([&] -> std::expected<void, rei::error> { return _follow(engine.m_followed); })
                    .transform([&] -> detail::speaker_engine { return std::move(engine); });
            }

            [[nodiscard]] auto play() -> std::expected<void, rei::error> {
                m_followed->speaker.play();
                return _show(*m_followed);
            }

            [[nodiscard]] static auto preload() -> std::expected<void, rei::error> { return {}; }

            [[nodiscard]] auto pause() -> std::expected<void, rei::error> {
                m_followed->speaker.pause();
                return _show(*m_followed);
            }

            [[nodiscard]] auto seek(std::chrono::nanoseconds position) -> std::expected<void, rei::error> {
                m_followed->speaker.seek(position);
                return _show(*m_followed);
            }

            [[nodiscard]] auto volume(float volume) -> std::expected<void, rei::error> {
                return m_followed->speaker.volume(volume);
            }

            [[nodiscard]] static auto rate(float rate) -> std::expected<void, rei::error> {
                if (rate == 1.0F) {
                    return {};
                }

                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    "rei's own output plays at the rate of its source",
                });
            }

            [[nodiscard]] auto looped(bool looped) -> std::expected<void, rei::error> {
                m_followed->speaker.looped(looped);
                return {};
            }
        };
    } // namespace detail

    template <> struct played_through<media::speaker> {
        [[nodiscard]] static auto open(media::speaker source, const nsh::player_signals& signals,
                                       const nsh::player_settings& settings)
            -> std::expected<detail::speaker_engine, rei::error> {
            return detail::speaker_engine::open(std::move(source), signals, settings);
        }
    };

    template <media::file_demuxer DemuxerType, media::sound_decoder DecoderType>
    struct played_through<media::basic_audio<DemuxerType, DecoderType>> {
        [[nodiscard]] static auto open(media::basic_audio<DemuxerType, DecoderType> source,
                                       const nsh::player_signals& signals,
                                       const nsh::player_settings& settings)
            -> std::expected<detail::speaker_engine, rei::error> {
            const auto& stream = source.stream();
            const auto duration =
                stream.duration.transform([&](media::ticks length) -> std::chrono::nanoseconds {
                    return stream.time_base.to_duration(length);
                });

            return media::speaker::make(std::move(source))
                .and_then([&](media::speaker made) -> std::expected<detail::speaker_engine, rei::error> {
                    return detail::speaker_engine::open(std::move(made), signals, settings);
                })
                .and_then(
                    [&](detail::speaker_engine opened) -> std::expected<detail::speaker_engine, rei::error> {
                        return signals.duration.set(duration).transform(
                            [&] -> detail::speaker_engine { return std::move(opened); });
                    });
        }
    };

    template <> struct encoded_from<media::sound> {
        [[nodiscard]] static auto encode(const media::sound& source)
            -> std::expected<std::vector<std::byte>, rei::error> {
            constexpr auto float_tag = std::uint64_t{3};
            constexpr auto extensible_tag = std::uint64_t{0xFFFE};
            constexpr auto guid_tail =
                std::string_view{"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xAA\x00\x38\x9B\x71", 14};

            const auto [info, samples] = source.samples();
            const auto channels = std::uint64_t{info.channels.count};
            const auto block = channels * sizeof(float);
            const auto data = std::as_bytes(samples);
            const auto extensible = channels > 2;
            const auto format_size = extensible ? 40uz : 18uz;
            const auto size = 12 + (8 + format_size) + 12 + 8 + data.size();

            auto made = std::vector<std::byte>{};
            made.reserve(size);
            const auto text = [&](std::string_view name) -> void {
                made.append_range(std::as_bytes(std::span{name}));
            };
            const auto number = [&](std::uint64_t value, std::size_t bytes) -> void {
                for (auto i = 0uz; i < bytes; i++) {
                    made.push_back(static_cast<std::byte>((value >> (8 * i)) & 0xFF));
                }
            };

            text("RIFF");
            number(size - 8, 4);
            text("WAVEfmt ");
            number(format_size, 4);
            number(extensible ? extensible_tag : float_tag, 2);
            number(channels, 2);
            number(info.rate, 4);
            number(info.rate * block, 4);
            number(block, 2);
            number(32, 2);
            number(format_size - 18, 2);
            if (extensible) {
                number(32, 2);
                number(info.channels.speakers, 4);
                number(float_tag, 2);
                text(guid_tail);
            }

            text("fact");
            number(4, 4);
            number(static_cast<std::uint64_t>(source.length()), 4);
            text("data");
            number(data.size(), 4);
            made.append_range(data);
            return made;
        }
    };
} // namespace rei::nsh
