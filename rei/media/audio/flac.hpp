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
    struct flac {
        std::uint8_t level{5};
        std::uint8_t depth{24};

        class decoder {
          private:
            std::uint32_t m_rate;
            std::uint32_t m_channels;
            std::uint8_t m_depth;
            std::vector<std::int64_t> m_samples{};

            decoder(std::uint32_t rate, std::uint32_t channels, std::uint8_t depth) noexcept;

          public:
            [[nodiscard]] static auto make(const media::audio_stream& stream)
                -> std::expected<decoder, rei::error>;

            [[nodiscard]] auto decode(std::span<const std::byte> data, std::vector<float>& into)
                -> std::expected<void, rei::error>;
            auto reset() noexcept -> void {}
        };

        class encoder {
          private:
            struct state;

            std::unique_ptr<encoder::state> m_state;

            explicit encoder(std::unique_ptr<encoder::state> state) noexcept;

          public:
            static constexpr auto whole_blocks = false;

            [[nodiscard]] static auto make(const media::sound_info& info, const flac& settings)
                -> std::expected<encoder, rei::error>;

            encoder(encoder&& other) noexcept;
            auto operator=(encoder&& other) noexcept -> encoder&;
            ~encoder();

            [[nodiscard]] auto stream() const noexcept -> const media::audio_stream&;
            [[nodiscard]] auto block() const noexcept -> media::ticks;
            [[nodiscard]] auto encode(std::span<const float> block, std::vector<std::byte>& into)
                -> std::expected<void, rei::error>;
            auto finish() -> void;
        };

        class file;

        class reader {
          private:
            friend class flac::file;

            struct state;

            std::unique_ptr<reader::state> m_state;

            explicit reader(std::unique_ptr<reader::state> state) noexcept;

          public:
            reader(reader&& other) noexcept;
            auto operator=(reader&& other) noexcept -> reader&;
            ~reader();

            [[nodiscard]] static auto rounding() noexcept -> media::ticks { return 0; }
            [[nodiscard]] auto read() -> std::expected<std::optional<media::packet>, rei::error>;
            [[nodiscard]] auto seek(media::ticks time) -> std::expected<void, rei::error>;
        };

        class file {
          private:
            friend struct flac;

            struct state;

            std::shared_ptr<const file::state> m_state;

            explicit file(std::shared_ptr<const file::state> state) noexcept;

          public:
            [[nodiscard]] auto tracks() const noexcept -> std::span<const media::track_info>;
            [[nodiscard]] auto track(std::size_t track) const -> std::expected<flac::reader, rei::error>;
        };

        class writer {
          private:
            friend struct flac;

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

        [[nodiscard]] static auto name() noexcept -> std::string_view { return "flac"; }
        [[nodiscard]] static auto matches(const media::audio_stream& stream) noexcept -> bool;
        [[nodiscard]] static auto matches(std::span<const std::byte> head) noexcept -> bool;
        [[nodiscard]] static auto open(media::file_source source) -> std::expected<flac::file, rei::error>;
        [[nodiscard]] static auto create(media::file_sink sink, std::span<const media::track_info> tracks)
            -> std::expected<flac::writer, rei::error>;
    };
} // namespace rei::media
