#pragma once

#include <expected>
#include <memory>
#include <optional>

#include "rei/core/error.hpp"
#include "rei/media/backend/apple/pixel_buffer.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::apple {
    class decode_session {
      private:
        struct state;

        std::unique_ptr<decode_session::state> m_state;

        explicit decode_session(std::unique_ptr<decode_session::state> state) noexcept;

      public:
        [[nodiscard]] static auto make(const media::video_stream& stream)
            -> std::expected<decode_session, rei::error>;
        [[nodiscard]] static auto make(const media::video_stream& stream, const media::packet& key)
            -> std::expected<decode_session, rei::error>;

        decode_session(decode_session&& other) noexcept;
        auto operator=(decode_session&& other) noexcept -> decode_session&;
        ~decode_session();

        [[nodiscard]] auto decode(const media::packet& packet)
            -> std::expected<std::optional<apple::pixel_buffer>, rei::error>;
    };
} // namespace rei::media::apple
