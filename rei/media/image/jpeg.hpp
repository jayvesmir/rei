#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/image/core.hpp"

namespace rei::media {
    struct jpeg {
        class decoder {
          private:
            friend struct jpeg;

            struct state;

            std::unique_ptr<decoder::state> m_state;

            explicit decoder(std::unique_ptr<decoder::state> state) noexcept;

          public:
            decoder(decoder&& other) noexcept;
            auto operator=(decoder&& other) noexcept -> decoder&;
            ~decoder();

            [[nodiscard]] auto info() const noexcept -> const media::image_info&;
            [[nodiscard]] auto metadata() const noexcept -> media::image_metadata;
            [[nodiscard]] auto accepts(media::pixel_format format, media::alpha_mode alpha) const noexcept
                -> bool;
            [[nodiscard]] auto read(media::pixels destination) -> std::expected<void, rei::error>;
        };

        std::uint8_t quality{90};
        media::chroma chroma{media::chroma::yuv420};
        bool progressive{false};

        [[nodiscard]] static auto name() noexcept -> std::string_view;
        [[nodiscard]] static auto extensions() noexcept -> std::span<const std::string_view>;
        [[nodiscard]] static auto matches(std::span<const std::byte> data) noexcept -> bool;
        [[nodiscard]] static auto open(std::span<const std::byte> data, const media::decode_options& options)
            -> std::expected<jpeg::decoder, rei::error>;

        [[nodiscard]] auto encode(media::const_pixels source) const
            -> std::expected<std::vector<std::byte>, rei::error>;
    };
} // namespace rei::media
