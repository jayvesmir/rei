#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string_view>

#include "rei/core/error.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    struct wav {
        class reader;

        class file {
          private:
            friend struct wav;
            friend class wav::reader;

            struct state;

            std::shared_ptr<const file::state> m_state;

            explicit file(std::shared_ptr<const file::state> state) noexcept;

          public:
            [[nodiscard]] auto tracks() const noexcept -> std::span<const media::track_info>;
            [[nodiscard]] auto track(std::size_t track) const -> std::expected<wav::reader, rei::error>;
        };

        class reader {
          private:
            friend class wav::file;

            std::shared_ptr<const file::state> m_file;
            media::ticks m_next{};

            explicit reader(std::shared_ptr<const file::state> file) noexcept;

          public:
            [[nodiscard]] static auto rounding() noexcept -> media::ticks;
            [[nodiscard]] auto read() -> std::expected<std::optional<media::packet>, rei::error>;
            [[nodiscard]] auto seek(media::ticks time) -> std::expected<void, rei::error>;
        };

        class writer {
          private:
            friend struct wav;

            media::file_sink m_sink;
            std::uint64_t m_block;
            std::uint64_t m_data;
            std::optional<std::uint64_t> m_fact;
            std::uint64_t m_end;
            media::ticks m_length{};
            bool m_closed{};

            writer(media::file_sink sink, std::uint64_t block, std::uint64_t data,
                   std::optional<std::uint64_t> fact) noexcept;

          public:
            [[nodiscard]] auto write(const media::packet& packet, std::size_t track)
                -> std::expected<void, rei::error>;
            [[nodiscard]] auto close() -> std::expected<void, rei::error>;
        };

        [[nodiscard]] static auto name() noexcept -> std::string_view;
        [[nodiscard]] static auto matches(std::span<const std::byte> head) noexcept -> bool;
        [[nodiscard]] static auto open(media::file_source source) -> std::expected<wav::file, rei::error>;
        [[nodiscard]] static auto create(media::file_sink sink, std::span<const media::track_info> tracks)
            -> std::expected<wav::writer, rei::error>;
    };
} // namespace rei::media
