#pragma once

#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string_view>

#include "rei/core/error.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    struct matroska {
        class file;

        class reader {
          private:
            friend class matroska::file;

            struct state;

            std::unique_ptr<reader::state> m_state;

            explicit reader(std::unique_ptr<reader::state> state) noexcept;

          public:
            reader(reader&& other) noexcept;
            auto operator=(reader&& other) noexcept -> reader&;
            ~reader();

            [[nodiscard]] auto rounding() const noexcept -> media::ticks;
            [[nodiscard]] auto read() -> std::expected<std::optional<media::packet>, rei::error>;
            [[nodiscard]] auto seek(media::ticks time) -> std::expected<void, rei::error>;
        };

        class file {
          private:
            friend struct matroska;

            struct state;

            std::shared_ptr<const file::state> m_state;

            explicit file(std::shared_ptr<const file::state> state) noexcept;

          public:
            [[nodiscard]] auto tracks() const noexcept -> std::span<const media::track_info>;
            [[nodiscard]] auto track(std::size_t track) const -> std::expected<matroska::reader, rei::error>;
        };

        class writer {
          private:
            friend struct matroska;

            struct state;

            std::unique_ptr<writer::state> m_state;

            explicit writer(std::unique_ptr<writer::state> state) noexcept;

          public:
            writer(writer&& other) noexcept;
            auto operator=(writer&& other) noexcept -> writer&;
            ~writer();

            [[nodiscard]] auto write(const media::packet& packet, std::size_t track)
                -> std::expected<void, rei::error>;
            auto describe(std::size_t track, const media::stream& stream) -> void;
            [[nodiscard]] auto close() -> std::expected<void, rei::error>;
        };

        [[nodiscard]] static auto name() noexcept -> std::string_view;
        [[nodiscard]] static auto matches(std::span<const std::byte> head) noexcept -> bool;
        [[nodiscard]] static auto open(media::file_source source)
            -> std::expected<matroska::file, rei::error>;
        [[nodiscard]] static auto create(media::file_sink sink, std::span<const media::track_info> tracks)
            -> std::expected<matroska::writer, rei::error>;
    };
} // namespace rei::media
