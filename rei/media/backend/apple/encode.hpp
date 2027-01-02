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
#include "rei/media/backend/apple/pixel_buffer.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::apple {
    struct encode_settings {
        std::string_view codec;
        std::uint32_t width{};
        std::uint32_t height{};
        media::frame_format format{media::frame_format::nv12};
        media::color_space color{.primaries = media::primaries::bt709, .transfer = media::transfer::bt709};
        media::matrix matrix{media::matrix::bt709};
        media::chroma_siting siting{media::chroma_siting::left};
        media::time_base tick{};
        std::optional<std::uint32_t> qp;
        std::optional<std::uint32_t> bitrate;
        bool reordering{};
        std::optional<media::mastering_display> mastering;
        std::optional<media::content_light_level> light_level;
        std::uint32_t in_flight{4};
    };

    class encode_session {
      private:
        struct state;

        std::unique_ptr<encode_session::state> m_state;

        explicit encode_session(std::unique_ptr<encode_session::state> state) noexcept;

      public:
        [[nodiscard]] static auto check(std::string_view codec, std::uint32_t width, std::uint32_t height)
            -> std::expected<void, rei::error>;
        [[nodiscard]] static auto parameter_sets(const apple::encode_settings& settings)
            -> std::expected<std::vector<std::byte>, rei::error>;
        [[nodiscard]] static auto make(const apple::encode_settings& settings,
                                       std::span<const std::byte> parameter_sets)
            -> std::expected<encode_session, rei::error>;

        encode_session(encode_session&& other) noexcept;
        auto operator=(encode_session&& other) noexcept -> encode_session&;
        ~encode_session();

        [[nodiscard]] auto held() const noexcept -> std::uint32_t;
        [[nodiscard]] auto busy() const -> bool;

        [[nodiscard]] auto picture() const -> std::expected<apple::pixel_buffer, rei::error>;
        [[nodiscard]] auto encode(const apple::pixel_buffer& picture, bool key)
            -> std::expected<std::vector<media::packet>, rei::error>;
        [[nodiscard]] auto flush() -> std::expected<std::vector<media::packet>, rei::error>;
    };
} // namespace rei::media::apple
