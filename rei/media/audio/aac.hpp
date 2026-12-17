#pragma once

#include <cstddef>
#include <expected>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    struct aac {
        class decoder {
          private:
            struct state;

            std::unique_ptr<decoder::state> m_state;

            explicit decoder(std::unique_ptr<decoder::state> state) noexcept;

          public:
            decoder(decoder&& other) noexcept;
            auto operator=(decoder&& other) noexcept -> decoder&;
            ~decoder();

            static auto make(const media::audio_stream& stream) -> std::expected<decoder, rei::error>;

            auto decode(std::span<const std::byte> data, std::vector<float>& into)
                -> std::expected<void, rei::error>;
            auto reset() noexcept -> void;
        };

        [[nodiscard]] static auto name() noexcept -> std::string_view { return "aac"; }
        [[nodiscard]] static auto matches(const media::audio_stream& stream) noexcept -> bool {
            return stream.codec == "aac";
        }
    };
} // namespace rei::media
