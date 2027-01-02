#pragma once

#include <algorithm>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "rei/core/detail/formatters.hpp"
#include "rei/core/error.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/error_code.hpp"
#include "rei/nsh/signal.hpp"
#include "rei/nsh/task.hpp"

namespace rei::nsh {
    enum class player_state : std::uint8_t {
        idle,
        loading,
        playing,
        paused,
        ended,
        failed,
    };

    struct player_settings {
        float volume = 1.0F;
        float rate = 1.0F;
        bool looped = false;
    };

    struct player_signals {
        nsh::signal<nsh::player_state> state;
        nsh::signal<std::chrono::nanoseconds> position;
        nsh::signal<std::optional<std::chrono::nanoseconds>> duration;
        nsh::signal<std::optional<rei::error>> error;
    };

    struct voice {
        float volume = 1.0F;
        float rate = 1.0F;
    };

    template <typename Engine>
    concept player_engine =
        std::movable<Engine> &&
        requires(Engine& engine, std::chrono::nanoseconds position, float amount, bool looped) {
            { engine.play() } -> std::same_as<std::expected<void, rei::error>>;
            { engine.preload() } -> std::same_as<std::expected<void, rei::error>>;
            { engine.pause() } -> std::same_as<std::expected<void, rei::error>>;
            { engine.seek(position) } -> std::same_as<std::expected<void, rei::error>>;
            { engine.volume(amount) } -> std::same_as<std::expected<void, rei::error>>;
            { engine.rate(amount) } -> std::same_as<std::expected<void, rei::error>>;
            { engine.looped(looped) } -> std::same_as<std::expected<void, rei::error>>;
        };

    template <typename Source> struct played_through {};

    template <typename Source> struct encoded_from {};

    namespace detail {
        template <typename Opened> struct opened_engine;

        template <nsh::player_engine Engine> struct opened_engine<std::expected<Engine, rei::error>> {
            using type = Engine;
        };
    } // namespace detail

    template <typename Source>
    concept played_through_an_engine =
        requires(Source source, const nsh::player_signals& signals, const nsh::player_settings& settings) {
            typename detail::opened_engine<decltype(nsh::played_through<Source>::open(
                std::move(source), signals, settings))>::type;
        };

    template <typename Source>
    concept encoded_as_a_sound = requires(const Source& source) {
        {
            nsh::encoded_from<Source>::encode(source)
        } -> std::same_as<std::expected<std::vector<std::byte>, rei::error>>;
    };

    namespace detail {
        [[nodiscard]] inline auto file_location(const std::filesystem::path& file)
            -> std::expected<std::string, rei::error> {
#if defined(__wasm__)
            const auto text = file.generic_u8string();
#else
            auto failed = std::error_code{};
            const auto found = std::filesystem::absolute(file, failed);
            const auto exists = !failed && std::filesystem::exists(found, failed);
            if (!exists && !failed) {
                failed = std::make_error_code(std::errc::no_such_file_or_directory);
            }

            const auto text = found.generic_u8string();
            if (failed) {
                return std::unexpected(
                    rei::error{failed, "failed to open " + std::string{text.begin(), text.end()}});
            }
#endif

            return std::string{text.begin(), text.end()};
        }

        [[nodiscard]] inline auto location(std::string_view source)
            -> std::expected<std::string, rei::error> {
#if !defined(__wasm__)
            const auto is_url = source.starts_with("http://") || source.starts_with("https://") ||
                                source.starts_with("file://") || source.starts_with("data:");
            if (!is_url) {
                return detail::file_location(
                    std::filesystem::path{std::u8string{source.begin(), source.end()}});
            }
#endif

            return std::string{source};
        }

        [[nodiscard]] inline auto checked_volume(float volume) -> std::expected<void, rei::error> {
            if (volume >= 0.0F && volume <= 1.0F) {
                return {};
            }

            return std::unexpected(
                rei::error{std::make_error_code(std::errc::invalid_argument), "a volume is from 0 to 1"});
        }

        [[nodiscard]] inline auto checked_rate(float rate) -> std::expected<void, rei::error> {
            if (rate >= 0.5F && rate <= 2.0F) {
                return {};
            }

            return std::unexpected(
                rei::error{std::make_error_code(std::errc::invalid_argument), "a rate is from 0.5 to 2"});
        }

        using sound_length = std::expected<std::chrono::nanoseconds, rei::error>;

        class sound_state {
          private:
            nsh::signal<std::optional<detail::sound_length>> m_length{std::nullopt};
            std::expected<rei_nsh_node, rei::error> m_node;
            std::vector<nsh::answering<detail::sound_length>> m_waiting;

            auto _answer(const detail::sound_length& length) -> void {
                for (const auto& done : std::exchange(m_waiting, {})) {
                    static_cast<void>(done(length));
                }
            }

          public:
            template <typename Begin> auto load(Begin begin) -> void {
                m_node = m_length.get_untracked().and_then(
                    [&](const auto&) -> std::expected<rei_nsh_node, rei::error> {
                        return detail::attempt(begin);
                    });
            }

            [[nodiscard]] auto end_load(const detail::sound_length& length)
                -> std::expected<void, rei::error> {
                if (!length) {
                    m_node = std::unexpected(length.error());
                }

                _answer(length);
                return m_length.set(length);
            }

            [[nodiscard]] auto close() -> std::expected<void, rei::error> {
                const auto closed = rei::error{nsh::error_code::closed};
                const auto held = std::exchange(m_node, std::unexpected(closed));
                _answer(std::unexpected(closed));
                if (!held) {
                    return {};
                }

                return detail::call(rei_nsh_sound_close, *held);
            }

            [[nodiscard]] auto node() const -> std::expected<rei_nsh_node, rei::error> {
                return detail::call(rei_nsh_on_engine_thread)
                    .and_then([&] -> std::expected<rei_nsh_node, rei::error> { return m_node; });
            }

            [[nodiscard]] auto duration() const
                -> std::expected<std::optional<std::chrono::nanoseconds>, rei::error> {
                return node()
                    .and_then(
                        [&](rei_nsh_node) -> std::expected<std::optional<detail::sound_length>, rei::error> {
                            return m_length.get();
                        })
                    .and_then([](const std::optional<detail::sound_length>& length)
                                  -> std::expected<std::optional<std::chrono::nanoseconds>, rei::error> {
                        if (!length) {
                            return std::nullopt;
                        }

                        return length->transform(
                            [](std::chrono::nanoseconds time) -> std::optional<std::chrono::nanoseconds> {
                                return time;
                            });
                    });
            }

            [[nodiscard]] auto when_loaded(nsh::answering<detail::sound_length> done)
                -> std::expected<void, rei::error> {
                const auto held = node();
                if (!held) {
                    return done(std::unexpected(held.error()));
                }

                return m_length.get_untracked().and_then(
                    [&](const std::optional<detail::sound_length>& length)
                        -> std::expected<void, rei::error> {
                        if (length) {
                            return done(*length);
                        }

                        m_waiting.push_back(std::move(done));
                        return {};
                    });
            }
        };

        using sound_waiter =
            std::function<std::expected<void, rei::error>(nsh::answering<detail::sound_length>)>;

        class loaded_sound : public detail::answered<detail::sound_length, detail::sound_waiter> {
          private:
          public:
            explicit loaded_sound(std::shared_ptr<detail::sound_state> state)
                : answered([state = std::move(state)](
                               nsh::answering<detail::sound_length> done) -> std::expected<void, rei::error> {
                      return state->when_loaded(std::move(done));
                  }) {}

            [[nodiscard]] auto await_resume() -> detail::sound_length { return answered::await_resume(); }
        };

        [[nodiscard]] inline auto load_sound(const std::string& source, rei_nsh_fn loaded)
            -> std::expected<rei_nsh_node, rei::error> {
            auto made = rei_nsh_node{};
            return detail::call(rei_nsh_sound_load, &made,
                                rei_nsh_str{.data = source.data(), .size = source.size()}, loaded)
                .transform([&] -> rei_nsh_node { return made; });
        }

        [[nodiscard]] inline auto load_sound(std::span<const std::byte> encoded, rei_nsh_fn loaded)
            -> std::expected<rei_nsh_node, rei::error> {
            auto made = rei_nsh_node{};
            return detail::call(rei_nsh_sound_decode, &made,
                                rei_nsh_bytes{.data = encoded.data(), .size = encoded.size()}, loaded)
                .transform([&] -> rei_nsh_node { return made; });
        }
    } // namespace detail

    class sound {
      private:
        std::shared_ptr<detail::sound_state> m_state = std::make_shared<detail::sound_state>();

        template <typename Find> auto _load(Find find) const -> void {
            auto ended = [state = m_state](void* given) -> std::expected<void, rei::error> {
                const auto& answer = *static_cast<const rei_nsh_sound_answer*>(given);
                if (answer.status != 0) {
                    return state->end_load(std::unexpected(rei::error{
                        static_cast<nsh::error_code>(answer.status),
                        std::string{answer.text.data, answer.text.size},
                    }));
                }

                return state->end_load(std::chrono::nanoseconds{answer.nanoseconds});
            };
            m_state->load([&] -> std::expected<rei_nsh_node, rei::error> {
                return find().and_then([&](const auto& source) -> std::expected<rei_nsh_node, rei::error> {
                    return detail::load_sound(source, detail::closure(std::move(ended)));
                });
            });
            static_cast<void>(nsh::cleanup(
                [state = m_state] -> std::expected<void, rei::error> { return state->close(); }));
        }

      public:
        template <std::convertible_to<std::string_view> Text> explicit sound(const Text& source) {
            _load([&] -> std::expected<std::string, rei::error> { return detail::location(source); });
        }

        explicit sound(const std::filesystem::path& file) {
            _load([&] -> std::expected<std::string, rei::error> { return detail::file_location(file); });
        }

        explicit sound(std::span<const std::byte> encoded) {
            _load([&] -> std::expected<std::span<const std::byte>, rei::error> { return encoded; });
        }

        template <nsh::encoded_as_a_sound Source> explicit sound(const Source& source) {
            _load([&] -> std::expected<std::vector<std::byte>, rei::error> {
                return nsh::encoded_from<Source>::encode(source);
            });
        }

        sound(const sound& other) = default;
        auto operator=(const sound& other) -> sound& = default;
        ~sound() = default;

        [[nodiscard]] auto play(nsh::voice voice = {}) const -> std::expected<void, rei::error> {
            return m_state->node().and_then([&](rei_nsh_node kept) -> std::expected<void, rei::error> {
                return detail::checked_volume(voice.volume)
                    .and_then(
                        [&] -> std::expected<void, rei::error> { return detail::checked_rate(voice.rate); })
                    .and_then([&] -> std::expected<void, rei::error> {
                        return detail::call(rei_nsh_sound_play, kept, voice.volume, voice.rate);
                    });
            });
        }

        [[nodiscard]] auto stop() const -> std::expected<void, rei::error> {
            return m_state->node().and_then([](rei_nsh_node kept) -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_sound_stop, kept);
            });
        }

        [[nodiscard]] auto duration() const
            -> std::expected<std::optional<std::chrono::nanoseconds>, rei::error> {
            return m_state->duration();
        }

        [[nodiscard]] auto loaded() const -> detail::loaded_sound { return detail::loaded_sound{m_state}; }
    };

    namespace detail {
        class erased_engine {
          private:
          public:
            erased_engine() = default;
            erased_engine(const erased_engine&) = delete;
            erased_engine(erased_engine&&) = delete;
            auto operator=(const erased_engine&) -> erased_engine& = delete;
            auto operator=(erased_engine&&) -> erased_engine& = delete;
            virtual ~erased_engine() = default;

            [[nodiscard]] virtual auto play() -> std::expected<void, rei::error> = 0;
            [[nodiscard]] virtual auto preload() -> std::expected<void, rei::error> = 0;
            [[nodiscard]] virtual auto pause() -> std::expected<void, rei::error> = 0;
            [[nodiscard]] virtual auto seek(std::chrono::nanoseconds position)
                -> std::expected<void, rei::error> = 0;
            [[nodiscard]] virtual auto volume(float volume) -> std::expected<void, rei::error> = 0;
            [[nodiscard]] virtual auto rate(float rate) -> std::expected<void, rei::error> = 0;
            [[nodiscard]] virtual auto looped(bool looped) -> std::expected<void, rei::error> = 0;
        };

        using opened_player = std::expected<std::unique_ptr<detail::erased_engine>, rei::error>;

        template <nsh::player_engine Engine> class held_engine final : public detail::erased_engine {
          private:
            Engine m_engine;

          public:
            explicit held_engine(Engine engine) : m_engine(std::move(engine)) {}

            [[nodiscard]] auto play() -> std::expected<void, rei::error> override { return m_engine.play(); }

            [[nodiscard]] auto preload() -> std::expected<void, rei::error> override {
                return m_engine.preload();
            }

            [[nodiscard]] auto pause() -> std::expected<void, rei::error> override {
                return m_engine.pause();
            }

            [[nodiscard]] auto seek(std::chrono::nanoseconds position)
                -> std::expected<void, rei::error> override {
                return m_engine.seek(position);
            }

            [[nodiscard]] auto volume(float volume) -> std::expected<void, rei::error> override {
                return m_engine.volume(volume);
            }

            [[nodiscard]] auto rate(float rate) -> std::expected<void, rei::error> override {
                return m_engine.rate(rate);
            }

            [[nodiscard]] auto looped(bool looped) -> std::expected<void, rei::error> override {
                return m_engine.looped(looped);
            }
        };

        [[nodiscard]] inline auto change_state(const nsh::signal<nsh::player_state>& state,
                                               std::initializer_list<nsh::player_state> from,
                                               nsh::player_state into) -> std::expected<void, rei::error> {
            return state.get_untracked().and_then(
                [&](nsh::player_state now) -> std::expected<void, rei::error> {
                    if (std::ranges::find(from, now) == from.end()) {
                        return {};
                    }

                    return state.set(into);
                });
        }

        class system_listener {
          private:
            nsh::player_signals m_signals;
            bool m_playing = false;

            [[nodiscard]] auto _hear(const rei_nsh_player_event& event) -> std::expected<void, rei::error> {
                auto duration = std::optional<std::chrono::nanoseconds>{};
                if (event.duration.kind == rei_nsh_option_kind::given) {
                    duration = std::chrono::nanoseconds{event.duration.nanoseconds};
                }

                switch (event.kind) {
                case rei_nsh_player_event_kind::load:
                    return m_signals.duration.set(duration);
                case rei_nsh_player_event_kind::playing:
                    m_playing = true;
                    return m_signals.state.set(nsh::player_state::playing);
                case rei_nsh_player_event_kind::paused:
                    m_playing = false;
                    return m_signals.state.set(nsh::player_state::paused);
                case rei_nsh_player_event_kind::progress:
                    return m_signals.position.set(std::chrono::nanoseconds{event.position})
                        .and_then([&] -> std::expected<void, rei::error> {
                            if (!duration) {
                                return {};
                            }

                            return m_signals.duration.set(duration);
                        });
                case rei_nsh_player_event_kind::buffer:
                    if (event.buffering) {
                        return detail::change_state(m_signals.state, {nsh::player_state::playing},
                                                    nsh::player_state::loading);
                    }
                    if (!m_playing) {
                        return {};
                    }

                    return detail::change_state(m_signals.state, {nsh::player_state::loading},
                                                nsh::player_state::playing);
                case rei_nsh_player_event_kind::ended:
                    m_playing = false;
                    return m_signals.duration.get_untracked()
                        .and_then([&](std::optional<std::chrono::nanoseconds> length)
                                      -> std::expected<void, rei::error> {
                            if (!length) {
                                return {};
                            }

                            return m_signals.position.set(*length);
                        })
                        .and_then([&] -> std::expected<void, rei::error> {
                            return m_signals.state.set(nsh::player_state::ended);
                        });
                case rei_nsh_player_event_kind::failed:
                    m_playing = false;
                    return m_signals.error
                        .set(rei::error{
                            static_cast<nsh::error_code>(event.status),
                            std::string{event.text.data, event.text.size},
                        })
                        .and_then([&] -> std::expected<void, rei::error> {
                            return m_signals.state.set(nsh::player_state::failed);
                        });
                }

                std::unreachable();
            }

          public:
            explicit system_listener(nsh::player_signals signals) : m_signals(std::move(signals)) {}

            [[nodiscard]] auto operator()(void* event) -> std::expected<void, rei::error> {
                return nsh::batch([&] -> std::expected<void, rei::error> {
                    return _hear(*static_cast<const rei_nsh_player_event*>(event));
                });
            }
        };

        class system_engine final : public detail::erased_engine {
          private:
            rei_nsh_node m_node;
            nsh::player_signals m_signals;

          public:
            system_engine(rei_nsh_node node, nsh::player_signals signals)
                : m_node(node), m_signals(std::move(signals)) {}

            system_engine(const system_engine&) = delete;
            system_engine(system_engine&&) = delete;
            auto operator=(const system_engine&) -> system_engine& = delete;
            auto operator=(system_engine&&) -> system_engine& = delete;

            ~system_engine() override { static_cast<void>(detail::call(rei_nsh_player_close, m_node)); }

            static auto open(const std::string& source, const nsh::player_signals& signals,
                             const nsh::player_settings& settings) -> detail::opened_player {
                auto made = rei_nsh_node{};
                return detail::call(rei_nsh_player_open, &made,
                                    rei_nsh_str{.data = source.data(), .size = source.size()},
                                    rei_nsh_player_settings{
                                        .volume = settings.volume,
                                        .rate = settings.rate,
                                        .looped = settings.looped,
                                    },
                                    detail::closure(detail::system_listener{signals}))
                    .transform([&] -> std::unique_ptr<detail::erased_engine> {
                        return std::make_unique<detail::system_engine>(made, signals);
                    });
            }

            [[nodiscard]] auto play() -> std::expected<void, rei::error> override {
                return detail::call(rei_nsh_player_play, m_node)
                    .and_then(
                        [&] -> std::expected<void, rei::error> { return m_signals.error.set(std::nullopt); })
                    .and_then([&] -> std::expected<nsh::player_state, rei::error> {
                        return m_signals.state.get_untracked();
                    })
                    .and_then([&](nsh::player_state before) -> std::expected<void, rei::error> {
                        if (before != nsh::player_state::ended) {
                            return {};
                        }

                        return m_signals.position.set(std::chrono::nanoseconds::zero());
                    })
                    .and_then([&] -> std::expected<void, rei::error> {
                        return detail::change_state(m_signals.state,
                                                    {
                                                        nsh::player_state::idle,
                                                        nsh::player_state::paused,
                                                        nsh::player_state::ended,
                                                        nsh::player_state::failed,
                                                    },
                                                    nsh::player_state::loading);
                    });
            }

            [[nodiscard]] auto preload() -> std::expected<void, rei::error> override {
                return detail::call(rei_nsh_player_preload, m_node);
            }

            [[nodiscard]] auto pause() -> std::expected<void, rei::error> override {
                return detail::call(rei_nsh_player_pause, m_node)
                    .and_then([&] -> std::expected<void, rei::error> {
                        return detail::change_state(m_signals.state,
                                                    {nsh::player_state::loading, nsh::player_state::playing},
                                                    nsh::player_state::paused);
                    });
            }

            [[nodiscard]] auto seek(std::chrono::nanoseconds position)
                -> std::expected<void, rei::error> override {
                return detail::call(rei_nsh_player_seek, m_node, static_cast<std::uint64_t>(position.count()))
                    .and_then(
                        [&] -> std::expected<void, rei::error> { return m_signals.position.set(position); })
                    .and_then([&] -> std::expected<void, rei::error> {
                        return detail::change_state(m_signals.state, {nsh::player_state::ended},
                                                    nsh::player_state::paused);
                    });
            }

            [[nodiscard]] auto volume(float volume) -> std::expected<void, rei::error> override {
                return detail::call(rei_nsh_player_volume, m_node, volume);
            }

            [[nodiscard]] auto rate(float rate) -> std::expected<void, rei::error> override {
                return detail::call(rei_nsh_player_rate, m_node, rate);
            }

            [[nodiscard]] auto looped(bool looped) -> std::expected<void, rei::error> override {
                return detail::call(rei_nsh_player_looped, m_node, looped);
            }
        };

        struct player_parts {
            nsh::player_signals signals;
            nsh::player_settings settings;
            std::optional<detail::opened_player> engine;
        };
    } // namespace detail

    class audio_player {
      private:
        std::shared_ptr<detail::player_parts> m_parts;

        template <typename Open>
        static auto _made(const nsh::player_settings& settings, Open open)
            -> std::shared_ptr<detail::player_parts> {
            auto made = std::make_shared<detail::player_parts>(detail::player_parts{
                .signals =
                    {
                        .state = nsh::signal{nsh::player_state::idle},
                        .position = nsh::signal{std::chrono::nanoseconds::zero()},
                        .duration = nsh::signal<std::optional<std::chrono::nanoseconds>>{std::nullopt},
                        .error = nsh::signal<std::optional<rei::error>>{std::nullopt},
                    },
                .settings = settings,
                .engine = std::nullopt,
            });

            const auto& signals = made->signals;
            auto opened =
                signals.state.get_untracked()
                    .and_then([&](nsh::player_state) -> std::expected<void, rei::error> {
                        return detail::checked_volume(settings.volume);
                    })
                    .and_then([&] -> std::expected<void, rei::error> {
                        return detail::checked_rate(settings.rate);
                    })
                    .and_then([&] -> detail::opened_player { return detail::attempt(open, signals); });
            if (!opened) {
                made->settings = {};
                static_cast<void>(signals.error.set(opened.error()));
                static_cast<void>(signals.state.set(nsh::player_state::failed));
            }

            made->engine = std::move(opened);
            static_cast<void>(nsh::cleanup([made] -> void { made->engine.reset(); }));
            return made;
        }

        template <typename Command>
        [[nodiscard]] auto _ask(Command command) const -> std::expected<void, rei::error> {
            return nsh::batch([&] -> std::expected<void, rei::error> {
                if (!m_parts->engine) {
                    return std::unexpected(rei::error{nsh::error_code::closed});
                }

                auto& engine = *m_parts->engine;
                if (!engine) {
                    return std::unexpected(engine.error());
                }

                return command(**engine);
            });
        }

        template <typename Value>
        [[nodiscard]] auto _read(const nsh::signal<Value>& signal) const -> std::expected<Value, rei::error> {
            return detail::call(rei_nsh_on_engine_thread).and_then([&] -> std::expected<Value, rei::error> {
                if (!m_parts->engine) {
                    return std::unexpected(rei::error{nsh::error_code::closed});
                }

                return signal.get();
            });
        }

      public:
        template <std::convertible_to<std::string_view> Text>
        explicit audio_player(const Text& source, const nsh::player_settings& settings = {})
            : m_parts(_made(settings, [&](const nsh::player_signals& signals) -> detail::opened_player {
                  return detail::location(source).and_then(
                      [&](const std::string& found) -> detail::opened_player {
                          return detail::system_engine::open(found, signals, settings);
                      });
              })) {}

        explicit audio_player(const std::filesystem::path& file, const nsh::player_settings& settings = {})
            : m_parts(_made(settings, [&](const nsh::player_signals& signals) -> detail::opened_player {
                  return detail::file_location(file).and_then(
                      [&](const std::string& found) -> detail::opened_player {
                          return detail::system_engine::open(found, signals, settings);
                      });
              })) {}

        template <nsh::played_through_an_engine Source>
        explicit audio_player(Source source, const nsh::player_settings& settings = {})
            : m_parts(_made(settings, [&](const nsh::player_signals& signals) -> detail::opened_player {
                  return nsh::played_through<Source>::open(std::move(source), signals, settings)
                      .transform([](auto engine) -> std::unique_ptr<detail::erased_engine> {
                          return std::make_unique<detail::held_engine<decltype(engine)>>(std::move(engine));
                      });
              })) {}

        audio_player(const audio_player& other) = default;
        auto operator=(const audio_player& other) -> audio_player& = default;
        ~audio_player() = default;

        [[nodiscard]] auto play() const -> std::expected<void, rei::error> {
            return _ask([](detail::erased_engine& engine) -> std::expected<void, rei::error> {
                return engine.play();
            });
        }

        [[nodiscard]] auto preload() const -> std::expected<void, rei::error> {
            return _ask([](detail::erased_engine& engine) -> std::expected<void, rei::error> {
                return engine.preload();
            });
        }

        [[nodiscard]] auto pause() const -> std::expected<void, rei::error> {
            return _ask([](detail::erased_engine& engine) -> std::expected<void, rei::error> {
                return engine.pause();
            });
        }

        [[nodiscard]] auto seek(std::chrono::nanoseconds position) const -> std::expected<void, rei::error> {
            return _ask([&](detail::erased_engine& engine) -> std::expected<void, rei::error> {
                if (position < std::chrono::nanoseconds::zero()) {
                    return std::unexpected(rei::error{std::make_error_code(std::errc::invalid_argument),
                                                      "a position is not negative"});
                }

                return m_parts->signals.duration.get_untracked().and_then(
                    [&](std::optional<std::chrono::nanoseconds> length) -> std::expected<void, rei::error> {
                        return engine.seek(std::min(position, length.value_or(position)));
                    });
            });
        }

        [[nodiscard]] auto close() const -> std::expected<void, rei::error> {
            return _ask([&](detail::erased_engine&) -> std::expected<void, rei::error> {
                m_parts->engine.reset();
                return {};
            });
        }

        [[nodiscard]] auto state() const -> std::expected<nsh::player_state, rei::error> {
            return _read(m_parts->signals.state);
        }

        [[nodiscard]] auto position() const -> std::expected<std::chrono::nanoseconds, rei::error> {
            return _read(m_parts->signals.position);
        }

        [[nodiscard]] auto duration() const
            -> std::expected<std::optional<std::chrono::nanoseconds>, rei::error> {
            return _read(m_parts->signals.duration);
        }

        [[nodiscard]] auto error() const -> std::expected<std::optional<rei::error>, rei::error> {
            return _read(m_parts->signals.error);
        }

        [[nodiscard]] auto volume() const -> float { return m_parts->settings.volume; }

        [[nodiscard]] auto volume(float volume) const -> std::expected<void, rei::error> {
            return _ask([&](detail::erased_engine& engine) -> std::expected<void, rei::error> {
                return detail::checked_volume(volume)
                    .and_then([&] -> std::expected<void, rei::error> { return engine.volume(volume); })
                    .transform([&] -> void { m_parts->settings.volume = volume; });
            });
        }

        [[nodiscard]] auto rate() const -> float { return m_parts->settings.rate; }

        [[nodiscard]] auto rate(float rate) const -> std::expected<void, rei::error> {
            return _ask([&](detail::erased_engine& engine) -> std::expected<void, rei::error> {
                return detail::checked_rate(rate)
                    .and_then([&] -> std::expected<void, rei::error> { return engine.rate(rate); })
                    .transform([&] -> void { m_parts->settings.rate = rate; });
            });
        }

        [[nodiscard]] auto looped() const -> bool { return m_parts->settings.looped; }

        [[nodiscard]] auto looped(bool looped) const -> std::expected<void, rei::error> {
            return _ask([&](detail::erased_engine& engine) -> std::expected<void, rei::error> {
                return engine.looped(looped).transform([&] -> void { m_parts->settings.looped = looped; });
            });
        }
    };
} // namespace rei::nsh

template <> struct std::formatter<rei::nsh::player_state> : rei::core::detail::enum_formatter {};
