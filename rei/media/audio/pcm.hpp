#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <span>
#include <string_view>
#include <vector>

#include "rei/core/detail/formatters.hpp"
#include "rei/core/error.hpp"
#include "rei/media/audio/core.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    enum class pcm_format : std::uint8_t {
        u8,
        s8,
        s16le,
        s16be,
        s24le,
        s24be,
        s32le,
        s32be,
        f32le,
        f32be,
        f64le,
        f64be,
    };

    struct pcm {
        media::pcm_format format{media::pcm_format::s24le};

        class decoder {
          private:
            media::pcm_format m_format;
            std::size_t m_channels;

            decoder(media::pcm_format format, std::size_t channels) noexcept;

          public:
            [[nodiscard]] static auto make(const media::audio_stream& stream)
                -> std::expected<decoder, rei::error>;

            [[nodiscard]] auto decode(std::span<const std::byte> data, std::vector<float>& into)
                -> std::expected<void, rei::error>;
            auto reset() noexcept -> void;
        };

        class encoder {
          private:
            media::audio_stream m_stream;
            media::pcm_format m_format;

            encoder(media::audio_stream stream, media::pcm_format format) noexcept;

          public:
            static constexpr auto whole_blocks = false;

            [[nodiscard]] static auto make(const media::sound_info& info, const pcm& settings)
                -> std::expected<encoder, rei::error>;

            [[nodiscard]] auto stream() const noexcept -> const media::audio_stream&;
            [[nodiscard]] static auto block() noexcept -> media::ticks;

            [[nodiscard]] auto encode(std::span<const float> block, std::vector<std::byte>& into)
                -> std::expected<void, rei::error>;
        };

        [[nodiscard]] static auto name() noexcept -> std::string_view;
        [[nodiscard]] static auto matches(const media::audio_stream& stream) noexcept -> bool;
    };
} // namespace rei::media

template <> struct std::formatter<rei::media::pcm_format> : rei::core::detail::enum_formatter {};
