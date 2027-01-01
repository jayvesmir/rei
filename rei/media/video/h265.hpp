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

#include <vk_video/vulkan_video_codec_h265std_decode.h>
#include <vk_video/vulkan_video_codec_h265std_encode.h>

#include "rei/core/error.hpp"
#include "rei/media/video/core.hpp"

namespace rei::media {
    struct h265 {
        std::uint8_t quality{75};
        std::optional<std::uint32_t> bitrate{};
        std::optional<std::uint32_t> key_interval{};

        struct video_set {
            StdVideoH265VideoParameterSet header{};
            StdVideoH265ProfileTierLevel profile{};
            StdVideoH265DecPicBufMgr buffering{};
        };

        struct picture_set {
            StdVideoH265PictureParameterSet header{};
            StdVideoH265ScalingLists scaling{};
        };

        struct sequence {
            h265::video_set video;
            StdVideoH265SequenceParameterSet header{};
            StdVideoH265ProfileTierLevel profile{};
            StdVideoH265DecPicBufMgr buffering{};
            StdVideoH265ScalingLists scaling{};
            std::array<StdVideoH265ShortTermRefPicSet, STD_VIDEO_H265_MAX_SHORT_TERM_REF_PIC_SETS>
                short_term_sets{};
            StdVideoH265LongTermRefPicsSps long_term{};
            StdVideoH265SequenceParameterSetVui vui{};
            std::vector<h265::picture_set> picture_sets;
            std::uint32_t buffered_pictures{};
            std::uint32_t reordered_pictures{};
            std::optional<std::uint32_t> latency_pictures{};
            media::frame_info frames;
        };

        struct reference {
            std::uint8_t slot{};
            StdVideoDecodeH265ReferenceInfo info{};
        };

        struct slice {
            std::uint32_t offset{};
            std::uint32_t size{};
        };

        struct decode {
            StdVideoDecodeH265PictureInfo info{};
            StdVideoH265PictureType type{};
            StdVideoDecodeH265ReferenceInfo setup{};
            std::vector<h265::reference> references;
            std::vector<h265::slice> slices;
        };

        struct picture {
            std::uint8_t slot{};
            bool shown{};
            bool new_sequence{};
            media::frame_info frame;
            std::optional<h265::decode> decode{};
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

            [[nodiscard]] auto sequence() const noexcept -> const std::optional<h265::sequence>&;
            [[nodiscard]] auto decode(const media::packet& packet)
                -> std::expected<std::vector<h265::picture>, rei::error>;
            auto flush() -> std::vector<h265::picture>;
            auto reset() noexcept -> void;
        };

        struct plan {
            media::ticks time{};
            bool key{};
            std::uint8_t slot{};
            std::optional<std::uint8_t> reference{};
            StdVideoEncodeH265PictureInfo info{};
            StdVideoEncodeH265ReferenceListsInfo lists{};
            StdVideoH265ShortTermRefPicSet short_term{};
            StdVideoEncodeH265SliceSegmentHeader slice{};
            StdVideoEncodeH265ReferenceInfo setup{};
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

            [[nodiscard]] static auto
            make(const h265& settings, std::span<const std::byte> parameter_sets, media::time_base tick,
                 const std::optional<media::mastering_display>& mastering = std::nullopt,
                 std::optional<media::content_light_level> light_level = std::nullopt)
                -> std::expected<encoder, rei::error>;

            [[nodiscard]] auto stream() const noexcept -> const media::video_stream&;
            [[nodiscard]] auto interval() const noexcept -> std::uint32_t;
            [[nodiscard]] auto qp(std::uint32_t lowest, std::uint32_t highest) const noexcept
                -> std::optional<std::uint32_t>;
            auto plan(bool key) -> h265::plan;
            [[nodiscard]] auto packet(std::span<const std::byte> coded, const h265::plan& planned) const
                -> std::expected<media::packet, rei::error>;
            auto reset() noexcept -> void;
        };

        [[nodiscard]] static auto name() noexcept -> std::string_view;
        [[nodiscard]] static auto matches(const media::video_stream& stream) noexcept -> bool;
    };
} // namespace rei::media
