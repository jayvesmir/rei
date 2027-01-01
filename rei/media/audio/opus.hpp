#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/tracks.hpp"

struct OpusMSDecoder;
struct OpusMSEncoder;
struct OpusProjectionDecoder;

namespace rei::media {
    struct opus {
        std::optional<std::uint32_t> bitrate{};
        bool voice{};

        class decoder {
          private:
            using multistream = std::unique_ptr<OpusMSDecoder, void (*)(OpusMSDecoder*)>;
            using projection = std::unique_ptr<OpusProjectionDecoder, void (*)(OpusProjectionDecoder*)>;

            std::variant<multistream, projection> m_decoder;
            std::uint32_t m_channels;

            decoder(std::variant<multistream, projection> decoder, std::uint32_t channels) noexcept;

          public:
            [[nodiscard]] static auto make(const media::audio_stream& stream)
                -> std::expected<decoder, rei::error>;

            [[nodiscard]] auto decode(std::span<const std::byte> data, std::vector<float>& into)
                -> std::expected<void, rei::error>;
            auto reset() noexcept -> void;
        };

        class encoder {
          private:
            using multistream = std::unique_ptr<OpusMSEncoder, void (*)(OpusMSEncoder*)>;

            multistream m_encoder;
            media::audio_stream m_stream;
            std::uint32_t m_streams;
            bool m_reordered;
            std::vector<float> m_block{};

            encoder(multistream encoder, media::audio_stream stream, std::uint32_t streams, bool reordered);

          public:
            static constexpr auto whole_blocks = true;

            [[nodiscard]] static auto make(const media::sound_info& info, const opus& settings)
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
