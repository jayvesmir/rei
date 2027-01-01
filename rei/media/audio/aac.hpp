#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    struct aac {
        std::optional<std::uint32_t> bitrate;

        class decoder {
          private:
            struct state;

            std::unique_ptr<decoder::state> m_state;

            explicit decoder(std::unique_ptr<decoder::state> state) noexcept;

          public:
            decoder(decoder&& other) noexcept;
            auto operator=(decoder&& other) noexcept -> decoder&;
            ~decoder();

            [[nodiscard]] static auto make(const media::audio_stream& stream)
                -> std::expected<decoder, rei::error>;

            [[nodiscard]] auto decode(std::span<const std::byte> data, std::vector<float>& into)
                -> std::expected<void, rei::error>;
            auto reset() noexcept -> void;
        };

        class encoder {
          private:
            struct state;

            std::unique_ptr<encoder::state> m_state;

            explicit encoder(std::unique_ptr<encoder::state> state) noexcept;

          public:
            static constexpr auto whole_blocks = true;

            encoder(encoder&& other) noexcept;
            auto operator=(encoder&& other) noexcept -> encoder&;
            ~encoder();

            [[nodiscard]] static auto make(const media::sound_info& info, const aac& settings)
                -> std::expected<encoder, rei::error>;

            [[nodiscard]] auto stream() const noexcept -> const media::audio_stream&;
            [[nodiscard]] static auto block() noexcept -> media::ticks;
            [[nodiscard]] auto encode(std::span<const float> block, std::vector<std::byte>& into)
                -> std::expected<void, rei::error>;
        };

        [[nodiscard]] static auto name() noexcept -> std::string_view { return "aac"; }
        [[nodiscard]] static auto matches(const media::audio_stream& stream) noexcept -> bool {
            return stream.codec == "aac";
        }
    };
} // namespace rei::media
