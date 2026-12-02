#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include <vk_video/vulkan_video_codec_av1std_decode.h>

#include "rei/core/error.hpp"
#include "rei/media/video/core.hpp"

namespace rei::media {
    struct av1 {
        struct sequence {
            StdVideoAV1SequenceHeader header{};
            StdVideoAV1ColorConfig color{};
            std::optional<StdVideoAV1TimingInfo> timing{};
            std::optional<StdVideoAV1Level> level{};
            std::uint8_t tier{};
            media::frame_info frames;
        };

        struct tile {
            std::uint32_t offset{};
            std::uint32_t size{};
        };

        struct reference {
            std::uint8_t slot{};
            StdVideoDecodeAV1ReferenceInfo info{};
        };

        struct decode {
            StdVideoDecodeAV1PictureInfo info{};
            StdVideoAV1TileInfo tile_info{};
            std::array<std::uint16_t, STD_VIDEO_AV1_MAX_TILE_COLS> mi_col_starts{};
            std::array<std::uint16_t, STD_VIDEO_AV1_MAX_TILE_ROWS> mi_row_starts{};
            std::array<std::uint16_t, STD_VIDEO_AV1_MAX_TILE_COLS> width_in_sbs_minus_1{};
            std::array<std::uint16_t, STD_VIDEO_AV1_MAX_TILE_ROWS> height_in_sbs_minus_1{};
            StdVideoAV1Quantization quantization{};
            StdVideoAV1Segmentation segmentation{};
            StdVideoAV1LoopFilter loop_filter{};
            StdVideoAV1CDEF cdef{};
            StdVideoAV1LoopRestoration loop_restoration{};
            StdVideoAV1GlobalMotion global_motion{};
            StdVideoAV1FilmGrain film_grain{};
            StdVideoDecodeAV1ReferenceInfo setup{};
            std::array<std::optional<std::uint8_t>, STD_VIDEO_AV1_REFS_PER_FRAME> reference_slots{};
            std::vector<av1::reference> references;
            std::uint32_t header_offset{};
            std::vector<av1::tile> tiles;
        };

        struct picture {
            std::uint8_t slot{};
            bool shown{};
            bool new_sequence{};
            media::frame_info frame;
            std::optional<av1::decode> decode{};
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

            static auto make(const media::video_stream& stream) -> std::expected<decoder, rei::error>;

            [[nodiscard]] auto sequence() const noexcept -> const std::optional<av1::sequence>&;
            auto decode(const media::packet& packet) -> std::expected<std::vector<av1::picture>, rei::error>;
            auto reset() noexcept -> void;
        };

        [[nodiscard]] static auto name() noexcept -> std::string_view;
        [[nodiscard]] static auto matches(const media::video_stream& stream) noexcept -> bool;
    };
} // namespace rei::media
