#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    struct mp3 {
        std::uint32_t bitrate{192'000};

        class decoder {
          private:
            struct state;

            std::unique_ptr<decoder::state> m_state;

            explicit decoder(std::unique_ptr<decoder::state> state) noexcept;

          public:
            static auto make(const media::audio_stream& stream) -> std::expected<decoder, rei::error>;

            decoder(decoder&& other) noexcept;
            auto operator=(decoder&& other) noexcept -> decoder&;
            ~decoder();

            auto decode(std::span<const std::byte> data, std::vector<float>& into)
                -> std::expected<void, rei::error>;
            auto reset() noexcept -> void;
        };

        [[nodiscard]] static auto name() noexcept -> std::string_view { return "mp3"; }
        [[nodiscard]] static auto matches(const media::audio_stream& stream) noexcept -> bool {
            return stream.codec == "mp3";
        }
    };
} // namespace rei::media
