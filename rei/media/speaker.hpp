#pragma once

#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>

#include "rei/core/detail/formatters.hpp"
#include "rei/core/error.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    class sound;

    template <typename SourceType>
    concept sound_source = std::movable<SourceType> && requires(SourceType& source, std::span<float> into,
                                                                std::chrono::nanoseconds time) {
        { std::as_const(source).info() } noexcept -> std::same_as<const media::sound_info&>;
        { source.read(into) } -> std::same_as<std::expected<std::size_t, rei::error>>;
        { source.seek(time) } -> std::same_as<std::expected<void, rei::error>>;
    };

    enum class speaker_state : std::uint8_t {
        paused,
        starting,
        playing,
        ended,
        failed,
    };

    namespace detail {
        struct speaker_source {
            media::sound_info info;
            std::chrono::nanoseconds position;
            std::function<auto(std::span<float> into)->std::expected<std::size_t, rei::error>> read;
            std::function<auto(std::chrono::nanoseconds time)->std::expected<void, rei::error>> seek;
        };

        template <typename SourceType>
        concept positioned_source = requires(const SourceType& source) {
            { source.position() } -> std::convertible_to<std::chrono::nanoseconds>;
        };
    } // namespace detail

    class speaker {
      private:
        struct state_type;

        std::unique_ptr<state_type> m_state;

        explicit speaker(std::unique_ptr<state_type> state) noexcept;

        [[nodiscard]] static auto _make(detail::speaker_source source)
            -> std::expected<media::speaker, rei::error>;

      public:
        template <media::sound_source SourceType>
        [[nodiscard]] static auto make(SourceType source) -> std::expected<media::speaker, rei::error> {
            auto held = std::make_shared<SourceType>(std::move(source));
            auto position = std::chrono::nanoseconds{};
            if constexpr (detail::positioned_source<SourceType>) {
                position = std::as_const(*held).position();
            }

            return _make(detail::speaker_source{
                .info = std::as_const(*held).info(),
                .position = position,
                .read = [held](std::span<float> into) -> std::expected<std::size_t, rei::error> {
                    return held->read(into);
                },
                .seek = [held](std::chrono::nanoseconds time) -> std::expected<void, rei::error> {
                    return held->seek(time);
                },
            });
        }

        [[nodiscard]] static auto make(media::sound sound) -> std::expected<media::speaker, rei::error>;

        speaker(const speaker& other) = delete;
        speaker(speaker&& other) noexcept;
        auto operator=(const speaker& other) -> speaker& = delete;
        auto operator=(speaker&& other) noexcept -> speaker&;
        ~speaker();

        auto play() -> void;
        auto pause() -> void;
        auto seek(std::chrono::nanoseconds time) -> void;

        [[nodiscard]] auto volume() const noexcept -> float;
        [[nodiscard]] auto volume(float volume) -> std::expected<void, rei::error>;
        [[nodiscard]] auto looped() const noexcept -> bool;
        auto looped(bool looped) -> void;

        [[nodiscard]] auto info() const noexcept -> const media::sound_info&;
        [[nodiscard]] auto state() const noexcept -> media::speaker_state;
        [[nodiscard]] auto position() const noexcept -> std::chrono::nanoseconds;
        [[nodiscard]] auto error() const -> std::optional<rei::error>;
    };
} // namespace rei::media

template <> struct std::formatter<rei::media::speaker_state> : rei::core::detail::enum_formatter {};
