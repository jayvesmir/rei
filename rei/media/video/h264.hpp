#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <vk_video/vulkan_video_codec_h264std_decode.h>
#include <vk_video/vulkan_video_codec_h264std_encode.h>

#include "rei/core/error.hpp"
#include "rei/media/video/core.hpp"

namespace rei::media {
    struct h264 {
        static constexpr auto most_b_frames = std::uint32_t{3};

        std::uint8_t quality{75};
        std::optional<std::uint32_t> bitrate{};
        std::optional<std::uint32_t> key_interval{};
        std::uint32_t b_frames{};

        struct picture_set {
            StdVideoH264PictureParameterSet header{};
            StdVideoH264ScalingLists scaling{};
        };

        struct sequence {
            StdVideoH264SequenceParameterSet header{};
            StdVideoH264SequenceParameterSetVui vui{};
            StdVideoH264HrdParameters hrd{};
            StdVideoH264ScalingLists scaling{};
            std::array<std::int32_t, 255> offsets_for_ref_frame{};
            std::vector<h264::picture_set> picture_sets;
            std::uint32_t buffered_frames{};
            std::uint32_t reordered_frames{};
            media::frame_info frames;
        };

        struct reference {
            std::uint8_t slot{};
            StdVideoDecodeH264ReferenceInfo info{};
        };

        struct slice {
            std::uint32_t offset{};
            std::uint32_t size{};
        };

        struct decode {
            StdVideoDecodeH264PictureInfo info{};
            StdVideoH264PictureType type{};
            StdVideoDecodeH264ReferenceInfo setup{};
            std::vector<h264::reference> references;
            std::vector<h264::slice> slices;
        };

        struct picture {
            std::uint8_t slot{};
            bool shown{};
            bool new_sequence{};
            media::frame_info frame;
            std::optional<h264::decode> decode{};
        };

        class decoder {
          private:
            struct state;

            std::unique_ptr<decoder::state> m_state;

            explicit decoder(std::unique_ptr<decoder::state> state) noexcept;

          public:
            decoder(decoder&& other) noexcept;
            auto operator=(decoder&& other) noexcept -> decoder&;
            ~decoder();

            [[nodiscard]] static auto make(const media::video_stream& stream)
                -> std::expected<decoder, rei::error>;

            [[nodiscard]] auto sequence() const noexcept -> const std::optional<h264::sequence>&;
            [[nodiscard]] auto decode(const media::packet& packet)
                -> std::expected<std::vector<h264::picture>, rei::error>;
            auto flush() -> std::vector<h264::picture>;
            auto reset() noexcept -> void;
        };

        struct plan {
            media::ticks time{};
            media::ticks decode_time{};
            bool key{};
            std::uint8_t slot{};
            std::optional<std::uint8_t> reference{};
            StdVideoEncodeH264PictureInfo info{};
            StdVideoEncodeH264ReferenceListsInfo lists{};
            StdVideoEncodeH264SliceHeader slice{};
            StdVideoEncodeH264ReferenceInfo setup{};
        };

        class encoder {
          private:
            struct state;

            std::unique_ptr<encoder::state> m_state;

            explicit encoder(std::unique_ptr<encoder::state> state) noexcept;

          public:
            encoder(encoder&& other) noexcept;
            auto operator=(encoder&& other) noexcept -> encoder&;
            ~encoder();

            [[nodiscard]] static auto make(const h264& settings, std::span<const std::byte> parameter_sets,
                                           media::time_base tick) -> std::expected<encoder, rei::error>;

            [[nodiscard]] auto stream() const noexcept -> const media::video_stream&;
            [[nodiscard]] auto interval() const noexcept -> std::uint32_t;
            [[nodiscard]] auto qp(std::uint32_t lowest, std::uint32_t highest) const noexcept
                -> std::optional<std::uint32_t>;
            auto plan(bool key) -> std::vector<h264::plan>;
            auto flush() -> std::vector<h264::plan>;
            [[nodiscard]] auto packet(std::span<const std::byte> coded, const h264::plan& planned) const
                -> std::expected<media::packet, rei::error>;
            auto reset() noexcept -> void;
        };

        [[nodiscard]] static auto name() noexcept -> std::string_view;
        [[nodiscard]] static auto matches(const media::video_stream& stream) noexcept -> bool;
    };
} // namespace rei::media
