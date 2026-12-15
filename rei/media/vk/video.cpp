#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <format>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/descriptor.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/gpu/vk/pipeline.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/yuv.hpp"
#include "rei/media/video/av1.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/detail.hpp"
#include "rei/media/video/h264.hpp"
#include "rei/media/video/h265.hpp"
#include "rei/media/vk/frame_shaders.hpp"
#include "rei/media/vk/session.hpp"
#include "rei/media/vk/texture.hpp"
#include "rei/media/vk/video.hpp"

namespace rei::media::vk {
    namespace {
        constexpr auto most_running = 4uz;
        constexpr auto most_in_flight = 16U;
        constexpr auto buffer_milliseconds = 1000U;
        enum class wait_for : std::uint8_t { nothing, an_output, everything };
        constexpr auto h264_frames = 16U;
        constexpr auto h265_pictures = 16U;

        auto matrix_of(const vk::video_encoder_options& options) noexcept -> media::matrix {
            return options.matrix.value_or(options.color.primaries == media::primaries::bt2020
                                               ? media::matrix::bt2020
                                               : media::matrix::bt709);
        }

        template <typename CodecType>
        concept reordering =
            media::video_codec<CodecType> && requires(typename CodecType::encoder& encoder, bool key) {
                { encoder.plan(key) } -> std::same_as<std::vector<typename CodecType::plan>>;
                { encoder.flush() } -> std::same_as<std::vector<typename CodecType::plan>>;
            };

        template <typename CodecType> struct chains;

        template <> struct chains<media::av1> {
            static constexpr auto reordered = false;

            struct parameter_chain {
                StdVideoAV1SequenceHeader header;
                VkVideoDecodeAV1SessionParametersCreateInfoKHR info;

                explicit parameter_chain(const media::av1::sequence& sequence) noexcept
                    : header(sequence.header),
                      info{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR,
                          .pStdSequenceHeader = &header,
                      } {
                    header.pColorConfig = &sequence.color;
                    header.pTimingInfo = sequence.timing ? &*sequence.timing : nullptr;
                }

                parameter_chain(const parameter_chain& other) = delete;
                auto operator=(const parameter_chain& other) -> parameter_chain& = delete;
            };

            struct picture_chain {
                VkExtent2D extent;
                StdVideoAV1TileInfo tile_info;
                StdVideoDecodeAV1PictureInfo info;
                std::vector<std::uint32_t> offsets;
                std::vector<std::uint32_t> sizes;
                VkVideoDecodeAV1PictureInfoKHR picture;
                VkVideoDecodeAV1DpbSlotInfoKHR setup;
                std::vector<VkVideoDecodeAV1DpbSlotInfoKHR> slots;
                std::vector<detail::reference<media::av1>> references;

                picture_chain(const media::av1::decode& decode, const media::frame_info& frame)
                    : extent{.width = frame.width, .height = frame.height}, tile_info(decode.tile_info),
                      info(decode.info),
                      picture{.sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_PICTURE_INFO_KHR},
                      setup{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_DPB_SLOT_INFO_KHR,
                          .pStdReferenceInfo = &decode.setup,
                      } {
                    tile_info.pMiColStarts = decode.mi_col_starts.data();
                    tile_info.pMiRowStarts = decode.mi_row_starts.data();
                    tile_info.pWidthInSbsMinus1 = decode.width_in_sbs_minus_1.data();
                    tile_info.pHeightInSbsMinus1 = decode.height_in_sbs_minus_1.data();

                    info.pTileInfo = &tile_info;
                    info.pQuantization = &decode.quantization;
                    info.pSegmentation = &decode.segmentation;
                    info.pLoopFilter = &decode.loop_filter;
                    info.pCDEF = &decode.cdef;
                    info.pLoopRestoration = &decode.loop_restoration;
                    info.pGlobalMotion = &decode.global_motion;
                    info.pFilmGrain = &decode.film_grain;

                    for (const auto& tile : decode.tiles) {
                        offsets.push_back(tile.offset);
                        sizes.push_back(tile.size);
                    }

                    picture.pStdPictureInfo = &info;
                    for (auto i = 0uz; i < decode.reference_slots.size(); i++) {
                        picture.referenceNameSlotIndices[i] =
                            decode.reference_slots[i] ? std::int32_t{*decode.reference_slots[i]} : -1;
                    }
                    picture.frameHeaderOffset = decode.header_offset;
                    picture.tileCount = static_cast<std::uint32_t>(offsets.size());
                    picture.pTileOffsets = offsets.data();
                    picture.pTileSizes = sizes.data();

                    slots.reserve(decode.references.size());
                    for (const auto& reference : decode.references) {
                        const auto& slot = slots.emplace_back(VkVideoDecodeAV1DpbSlotInfoKHR{
                            .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_DPB_SLOT_INFO_KHR,
                            .pStdReferenceInfo = &reference.info,
                        });
                        references.push_back({.slot = reference.slot, .codec = slot});
                    }
                }

                picture_chain(const picture_chain& other) = delete;
                auto operator=(const picture_chain& other) -> picture_chain& = delete;
            };

            static auto shape(const media::av1::decoder& front, const media::frame_info& fallback)
                -> detail::session_shape<media::av1> {
                const auto& sequence = front.sequence();
                const auto& frames = sequence ? sequence->frames : fallback;
                const auto grain = sequence && sequence->header.flags.film_grain_params_present != 0;

                return {
                    .codec =
                        {
                            .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_PROFILE_INFO_KHR,
                            .stdProfile = STD_VIDEO_AV1_PROFILE_MAIN,
                            .filmGrainSupport = grain ? VK_TRUE : VK_FALSE,
                        },
                    .format = frames.format,
                    .extent = {.width = frames.width, .height = frames.height},
                    .level = sequence ? sequence->level : std::nullopt,
                    .slots = STD_VIDEO_AV1_NUM_REF_FRAMES + 1,
                    .references = STD_VIDEO_AV1_REFS_PER_FRAME,
                };
            }

            static auto describe(const media::av1::picture& picture,
                                 [[maybe_unused]] const media::av1::decoder& front,
                                 const media::packet& packet)
                -> std::expected<std::unique_ptr<picture_chain>, rei::error> {
                const auto& decode = *picture.decode;
                const auto& tiles = decode.tile_info;
                const auto size = packet.data.size();

                const auto most_tiles = std::size_t{tiles.TileCols} * tiles.TileRows;
                if (decode.tiles.empty() || decode.tiles.size() > most_tiles) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("a frame has {} tiles in a grid of {}x{}", decode.tiles.size(),
                                    tiles.TileCols, tiles.TileRows),
                    });
                }
                for (const auto& tile : decode.tiles) {
                    if (tile.size == 0 || tile.offset > size || tile.size > size - tile.offset) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("a tile of {} bytes at offset {} lies outside the packet's {} bytes",
                                        tile.size, tile.offset, size),
                        });
                    }
                }
                if (decode.header_offset >= size) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("a frame header at offset {} lies outside the packet's {} bytes",
                                    decode.header_offset, size),
                    });
                }
                for (const auto& slot : decode.reference_slots) {
                    if (slot &&
                        !std::ranges::contains(decode.references, *slot, &media::av1::reference::slot)) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("a frame names reference slot {} without referring to it", *slot),
                        });
                    }
                }
                if (decode.references.size() > STD_VIDEO_AV1_REFS_PER_FRAME) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("a frame refers to {} pictures, more than av1's {}",
                                    decode.references.size(), STD_VIDEO_AV1_REFS_PER_FRAME),
                    });
                }

                return std::make_unique<picture_chain>(decode, picture.frame);
            }

            static auto bitstream(const media::packet& packet,
                                  [[maybe_unused]] std::span<const std::unique_ptr<picture_chain>> pictures)
                -> std::span<const std::byte> {
                return packet.data;
            }
        };

        template <> struct chains<media::h264> {
            static constexpr auto reordered = true;

            struct parameter_chain {
                StdVideoH264SequenceParameterSet sequence;
                StdVideoH264SequenceParameterSetVui vui;
                std::vector<StdVideoH264PictureParameterSet> sets;
                VkVideoDecodeH264SessionParametersAddInfoKHR added;
                VkVideoDecodeH264SessionParametersCreateInfoKHR info;

                explicit parameter_chain(const media::h264::sequence& described)
                    : sequence(described.header), vui(described.vui),
                      sets(described.picture_sets |
                           std::views::transform(
                               [](const media::h264::picture_set& set) -> StdVideoH264PictureParameterSet {
                                   auto header = set.header;
                                   header.pScalingLists = &set.scaling;
                                   return header;
                               }) |
                           std::ranges::to<std::vector>()),
                      added{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_ADD_INFO_KHR,
                          .stdSPSCount = 1,
                          .pStdSPSs = &sequence,
                          .stdPPSCount = static_cast<std::uint32_t>(sets.size()),
                          .pStdPPSs = sets.data(),
                      },
                      info{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR,
                          .maxStdSPSCount = 1,
                          .maxStdPPSCount = static_cast<std::uint32_t>(sets.size()),
                          .pParametersAddInfo = &added,
                      } {
                    const auto hrd = vui.flags.nal_hrd_parameters_present_flag != 0 ||
                                     vui.flags.vcl_hrd_parameters_present_flag != 0;
                    vui.pHrdParameters = hrd ? &described.hrd : nullptr;
                    sequence.pOffsetForRefFrame = described.offsets_for_ref_frame.data();
                    sequence.pScalingLists = &described.scaling;
                    sequence.pSequenceParameterSetVui =
                        sequence.flags.vui_parameters_present_flag != 0 ? &vui : nullptr;
                }

                parameter_chain(const parameter_chain& other) = delete;
                auto operator=(const parameter_chain& other) -> parameter_chain& = delete;
            };

            struct picture_chain {
                VkExtent2D extent;
                std::vector<std::byte> bitstream;
                std::vector<std::uint32_t> offsets;
                VkVideoDecodeH264PictureInfoKHR picture;
                VkVideoDecodeH264DpbSlotInfoKHR setup;
                std::vector<VkVideoDecodeH264DpbSlotInfoKHR> slots;
                std::vector<detail::reference<media::h264>> references;

                picture_chain(const media::h264::decode& decode, const media::h264::sequence& sequence,
                              std::span<const std::byte> packet)
                    : extent{
                          .width = (sequence.header.pic_width_in_mbs_minus1 + 1) * 16,
                          .height = (sequence.header.pic_height_in_map_units_minus1 + 1) * 16,
                      },
                      picture{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PICTURE_INFO_KHR,
                          .pStdPictureInfo = &decode.info,
                      },
                      setup{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR,
                          .pStdReferenceInfo = &decode.setup,
                      } {
                    constexpr auto start = std::to_array({std::byte{0}, std::byte{0}, std::byte{1}});
                    for (const auto& slice : decode.slices) {
                        offsets.push_back(static_cast<std::uint32_t>(bitstream.size()));
                        bitstream.append_range(start);
                        bitstream.append_range(packet.subspan(slice.offset, slice.size));
                    }
                    picture.sliceCount = static_cast<std::uint32_t>(offsets.size());
                    picture.pSliceOffsets = offsets.data();

                    slots.reserve(decode.references.size());
                    for (const auto& reference : decode.references) {
                        const auto& slot = slots.emplace_back(VkVideoDecodeH264DpbSlotInfoKHR{
                            .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR,
                            .pStdReferenceInfo = &reference.info,
                        });
                        references.push_back({.slot = reference.slot, .codec = slot});
                    }
                }

                picture_chain(const picture_chain& other) = delete;
                auto operator=(const picture_chain& other) -> picture_chain& = delete;
            };

            static auto shape(const media::h264::decoder& front, const media::frame_info& fallback)
                -> detail::session_shape<media::h264> {
                const auto& sequence = front.sequence();
                if (!sequence) {
                    return {
                        .codec =
                            {
                                .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PROFILE_INFO_KHR,
                                .stdProfileIdc = STD_VIDEO_H264_PROFILE_IDC_HIGH,
                                .pictureLayout = VK_VIDEO_DECODE_H264_PICTURE_LAYOUT_PROGRESSIVE_KHR,
                            },
                        .format = fallback.format,
                        .extent = {.width = fallback.width, .height = fallback.height},
                        .level = std::nullopt,
                        .slots = h264_frames + 1,
                        .references = h264_frames,
                    };
                }

                const auto& header = sequence->header;
                return {
                    .codec =
                        {
                            .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PROFILE_INFO_KHR,
                            .stdProfileIdc = header.profile_idc,
                            .pictureLayout = VK_VIDEO_DECODE_H264_PICTURE_LAYOUT_PROGRESSIVE_KHR,
                        },
                    .format = sequence->frames.format,
                    .extent =
                        {
                            .width = (header.pic_width_in_mbs_minus1 + 1) * 16,
                            .height = (header.pic_height_in_map_units_minus1 + 1) * 16,
                        },
                    .level = header.level_idc,
                    .slots = sequence->buffered_frames + 1,
                    .references = std::max<std::uint32_t>(header.max_num_ref_frames, 1),
                };
            }

            static auto describe(const media::h264::picture& picture, const media::h264::decoder& front,
                                 const media::packet& packet)
                -> std::expected<std::unique_ptr<picture_chain>, rei::error> {
                const auto& decode = *picture.decode;
                const auto& sequence = front.sequence();
                const auto size = packet.data.size();
                if (!sequence || decode.info.seq_parameter_set_id != sequence->header.seq_parameter_set_id ||
                    !std::ranges::contains(sequence->picture_sets, decode.info.pic_parameter_set_id,
                                           [](const media::h264::picture_set& set) -> std::uint8_t {
                                               return set.header.pic_parameter_set_id;
                                           })) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format(
                            "a picture uses SPS {} and PPS {}, which aren't the parameter sets in force",
                            decode.info.seq_parameter_set_id, decode.info.pic_parameter_set_id),
                    });
                }
                if (decode.slices.empty()) {
                    return std::unexpected(
                        rei::error{media::error_code::invalid_data, "a picture has no slices"});
                }
                for (const auto& slice : decode.slices) {
                    if (slice.size == 0 || slice.offset > size || slice.size > size - slice.offset) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("a slice of {} bytes at offset {} lies outside the packet's {} bytes",
                                        slice.size, slice.offset, size),
                        });
                    }
                }
                if (decode.references.size() > h264_frames) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("a picture refers to {} frames, more than h264's 16",
                                    decode.references.size()),
                    });
                }

                return std::make_unique<picture_chain>(decode, *sequence, packet.data);
            }

            static auto bitstream([[maybe_unused]] const media::packet& packet,
                                  std::span<const std::unique_ptr<picture_chain>> pictures)
                -> std::span<const std::byte> {
                return pictures.front()->bitstream;
            }
        };

        template <> struct chains<media::h265> {
            static constexpr auto reordered = true;

            struct parameter_chain {
                StdVideoH265VideoParameterSet video;
                StdVideoH265SequenceParameterSet sequence;
                StdVideoH265SequenceParameterSetVui vui;
                std::vector<StdVideoH265PictureParameterSet> sets;
                VkVideoDecodeH265SessionParametersAddInfoKHR added;
                VkVideoDecodeH265SessionParametersCreateInfoKHR info;

                explicit parameter_chain(const media::h265::sequence& described)
                    : video(described.video.header), sequence(described.header), vui(described.vui),
                      sets(described.picture_sets |
                           std::views::transform(
                               [](const media::h265::picture_set& set) -> StdVideoH265PictureParameterSet {
                                   auto header = set.header;
                                   header.pScalingLists = &set.scaling;
                                   return header;
                               }) |
                           std::ranges::to<std::vector>()),
                      added{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_SESSION_PARAMETERS_ADD_INFO_KHR,
                          .stdVPSCount = 1,
                          .pStdVPSs = &video,
                          .stdSPSCount = 1,
                          .pStdSPSs = &sequence,
                          .stdPPSCount = static_cast<std::uint32_t>(sets.size()),
                          .pStdPPSs = sets.data(),
                      },
                      info{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_SESSION_PARAMETERS_CREATE_INFO_KHR,
                          .maxStdVPSCount = 1,
                          .maxStdSPSCount = 1,
                          .maxStdPPSCount = static_cast<std::uint32_t>(sets.size()),
                          .pParametersAddInfo = &added,
                      } {
                    video.pDecPicBufMgr = &described.video.buffering;
                    video.pProfileTierLevel = &described.video.profile;
                    sequence.pProfileTierLevel = &described.profile;
                    sequence.pDecPicBufMgr = &described.buffering;
                    sequence.pScalingLists = &described.scaling;
                    sequence.pShortTermRefPicSet = described.short_term_sets.data();
                    sequence.pLongTermRefPicsSps = &described.long_term;
                    sequence.pSequenceParameterSetVui =
                        sequence.flags.vui_parameters_present_flag != 0 ? &vui : nullptr;
                }

                parameter_chain(const parameter_chain& other) = delete;
                auto operator=(const parameter_chain& other) -> parameter_chain& = delete;
            };

            struct picture_chain {
                VkExtent2D extent;
                std::vector<std::byte> bitstream;
                std::vector<std::uint32_t> offsets;
                VkVideoDecodeH265PictureInfoKHR picture;
                VkVideoDecodeH265DpbSlotInfoKHR setup;
                std::vector<VkVideoDecodeH265DpbSlotInfoKHR> slots;
                std::vector<detail::reference<media::h265>> references;

                picture_chain(const media::h265::decode& decode, const media::h265::sequence& sequence,
                              std::span<const std::byte> packet)
                    : extent{
                          .width = sequence.header.pic_width_in_luma_samples,
                          .height = sequence.header.pic_height_in_luma_samples,
                      },
                      picture{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_PICTURE_INFO_KHR,
                          .pStdPictureInfo = &decode.info,
                      },
                      setup{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_DPB_SLOT_INFO_KHR,
                          .pStdReferenceInfo = &decode.setup,
                      } {
                    constexpr auto start = std::to_array({std::byte{0}, std::byte{0}, std::byte{1}});
                    for (const auto& slice : decode.slices) {
                        offsets.push_back(static_cast<std::uint32_t>(bitstream.size()));
                        bitstream.append_range(start);
                        bitstream.append_range(packet.subspan(slice.offset, slice.size));
                    }
                    picture.sliceSegmentCount = static_cast<std::uint32_t>(offsets.size());
                    picture.pSliceSegmentOffsets = offsets.data();

                    slots.reserve(decode.references.size());
                    for (const auto& reference : decode.references) {
                        const auto& slot = slots.emplace_back(VkVideoDecodeH265DpbSlotInfoKHR{
                            .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_DPB_SLOT_INFO_KHR,
                            .pStdReferenceInfo = &reference.info,
                        });
                        references.push_back({.slot = reference.slot, .codec = slot});
                    }
                }

                picture_chain(const picture_chain& other) = delete;
                auto operator=(const picture_chain& other) -> picture_chain& = delete;
            };

            static auto shape(const media::h265::decoder& front, const media::frame_info& fallback)
                -> detail::session_shape<media::h265> {
                const auto& sequence = front.sequence();
                const auto& frames = sequence ? sequence->frames : fallback;
                const auto profile = frames.format == media::frame_format::nv12
                                         ? STD_VIDEO_H265_PROFILE_IDC_MAIN
                                         : STD_VIDEO_H265_PROFILE_IDC_MAIN_10;
                if (!sequence) {
                    return {
                        .codec =
                            {
                                .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_PROFILE_INFO_KHR,
                                .stdProfileIdc = profile,
                            },
                        .format = frames.format,
                        .extent = {.width = frames.width, .height = frames.height},
                        .level = std::nullopt,
                        .slots = h265_pictures,
                        .references = h265_pictures - 1,
                    };
                }

                const auto& header = sequence->header;
                return {
                    .codec =
                        {
                            .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_PROFILE_INFO_KHR,
                            .stdProfileIdc = profile,
                        },
                    .format = frames.format,
                    .extent =
                        {
                            .width = header.pic_width_in_luma_samples,
                            .height = header.pic_height_in_luma_samples,
                        },
                    .level = sequence->profile.general_level_idc,
                    .slots = sequence->buffered_pictures,
                    .references = std::max(sequence->buffered_pictures - 1, 1U),
                };
            }

            static auto describe(const media::h265::picture& picture, const media::h265::decoder& front,
                                 const media::packet& packet)
                -> std::expected<std::unique_ptr<picture_chain>, rei::error> {
                const auto& decode = *picture.decode;
                const auto& info = decode.info;
                const auto& sequence = front.sequence();
                const auto size = packet.data.size();
                if (!sequence || info.pps_seq_parameter_set_id != sequence->header.sps_seq_parameter_set_id ||
                    info.sps_video_parameter_set_id != sequence->video.header.vps_video_parameter_set_id ||
                    !std::ranges::contains(sequence->picture_sets, info.pps_pic_parameter_set_id,
                                           [](const media::h265::picture_set& set) -> std::uint8_t {
                                               return set.header.pps_pic_parameter_set_id;
                                           })) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("a picture uses VPS {}, SPS {} and PPS {}, which aren't the parameter "
                                    "sets in force",
                                    info.sps_video_parameter_set_id, info.pps_seq_parameter_set_id,
                                    info.pps_pic_parameter_set_id),
                    });
                }
                if (decode.slices.empty()) {
                    return std::unexpected(
                        rei::error{media::error_code::invalid_data, "a picture has no slice segments"});
                }
                for (const auto& slice : decode.slices) {
                    if (slice.size == 0 || slice.offset > size || slice.size > size - slice.offset) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format(
                                "a slice segment of {} bytes at offset {} lies outside the packet's {} bytes",
                                slice.size, slice.offset, size),
                        });
                    }
                }
                if (decode.references.size() >= h265_pictures) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("a picture refers to {} pictures, more than h265's 15",
                                    decode.references.size()),
                    });
                }
                for (const auto& list : {
                         std::span{info.RefPicSetStCurrBefore},
                         std::span{info.RefPicSetStCurrAfter},
                         std::span{info.RefPicSetLtCurr},
                     }) {
                    for (const auto slot : list) {
                        if (slot != STD_VIDEO_H265_NO_REFERENCE_PICTURE &&
                            !std::ranges::contains(decode.references, slot, &media::h265::reference::slot)) {
                            return std::unexpected(rei::error{
                                media::error_code::invalid_data,
                                std::format("a picture lists slot {} in its reference picture set without "
                                            "referring to it",
                                            slot),
                            });
                        }
                    }
                }

                return std::make_unique<picture_chain>(decode, *sequence, packet.data);
            }

            static auto bitstream([[maybe_unused]] const media::packet& packet,
                                  std::span<const std::unique_ptr<picture_chain>> pictures)
                -> std::span<const std::byte> {
                return pictures.front()->bitstream;
            }
        };

        struct av1_level {
            StdVideoAV1Level level;
            std::uint64_t picture;
            std::uint32_t width;
            std::uint32_t height;
            std::uint64_t samples;
            std::uint64_t bitrate;
        };

        constexpr auto av1_levels = std::to_array<av1_level>({
            {
                .level = STD_VIDEO_AV1_LEVEL_2_0,
                .picture = 147456,
                .width = 2048,
                .height = 1152,
                .samples = 4423680,
                .bitrate = 1'500'000,
            },
            {
                .level = STD_VIDEO_AV1_LEVEL_2_1,
                .picture = 278784,
                .width = 2816,
                .height = 1584,
                .samples = 8363520,
                .bitrate = 3'000'000,
            },
            {
                .level = STD_VIDEO_AV1_LEVEL_3_0,
                .picture = 665856,
                .width = 4352,
                .height = 2448,
                .samples = 19975680,
                .bitrate = 6'000'000,
            },
            {
                .level = STD_VIDEO_AV1_LEVEL_3_1,
                .picture = 1065024,
                .width = 5504,
                .height = 3096,
                .samples = 31950720,
                .bitrate = 10'000'000,
            },
            {
                .level = STD_VIDEO_AV1_LEVEL_4_0,
                .picture = 2359296,
                .width = 6144,
                .height = 3456,
                .samples = 70778880,
                .bitrate = 12'000'000,
            },
            {
                .level = STD_VIDEO_AV1_LEVEL_4_1,
                .picture = 2359296,
                .width = 6144,
                .height = 3456,
                .samples = 141557760,
                .bitrate = 20'000'000,
            },
            {
                .level = STD_VIDEO_AV1_LEVEL_5_0,
                .picture = 8912896,
                .width = 8192,
                .height = 4352,
                .samples = 267386880,
                .bitrate = 30'000'000,
            },
            {
                .level = STD_VIDEO_AV1_LEVEL_5_1,
                .picture = 8912896,
                .width = 8192,
                .height = 4352,
                .samples = 534773760,
                .bitrate = 40'000'000,
            },
            {
                .level = STD_VIDEO_AV1_LEVEL_5_2,
                .picture = 8912896,
                .width = 8192,
                .height = 4352,
                .samples = 1069547520,
                .bitrate = 60'000'000,
            },
            {
                .level = STD_VIDEO_AV1_LEVEL_5_3,
                .picture = 8912896,
                .width = 8192,
                .height = 4352,
                .samples = 1069547520,
                .bitrate = 60'000'000,
            },
            {
                .level = STD_VIDEO_AV1_LEVEL_6_0,
                .picture = 35651584,
                .width = 16384,
                .height = 8704,
                .samples = 1069547520,
                .bitrate = 60'000'000,
            },
            {
                .level = STD_VIDEO_AV1_LEVEL_6_1,
                .picture = 35651584,
                .width = 16384,
                .height = 8704,
                .samples = 2139095040,
                .bitrate = 100'000'000,
            },
            {
                .level = STD_VIDEO_AV1_LEVEL_6_2,
                .picture = 35651584,
                .width = 16384,
                .height = 8704,
                .samples = 4278190080,
                .bitrate = 160'000'000,
            },
            {
                .level = STD_VIDEO_AV1_LEVEL_6_3,
                .picture = 35651584,
                .width = 16384,
                .height = 8704,
                .samples = 4278190080,
                .bitrate = 160'000'000,
            },
        });

        template <typename CodecType> struct encode_chains;

        template <> struct encode_chains<media::av1> {
            static constexpr auto formats =
                std::to_array({media::frame_format::nv12, media::frame_format::p010});
            static constexpr auto sitings =
                std::to_array({media::chroma_siting::left, media::chroma_siting::top_left});

            static auto profile([[maybe_unused]] media::frame_format format) noexcept
                -> VkVideoEncodeAV1ProfileInfoKHR {
                return {
                    .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PROFILE_INFO_KHR,
                    .stdProfile = STD_VIDEO_AV1_PROFILE_MAIN,
                };
            }

            static auto level(VkExtent2D extent, const vk::frame_rate& rate,
                              std::optional<std::uint32_t> bitrate) noexcept
                -> std::optional<StdVideoAV1Level> {
                const auto picture = std::uint64_t{extent.width} * extent.height;
                const auto fits = std::ranges::find_if(av1_levels, [&](const av1_level& limits) -> bool {
                    return picture <= limits.picture && extent.width <= limits.width &&
                           extent.height <= limits.height &&
                           picture * rate.numerator <= limits.samples * rate.denominator &&
                           bitrate.value_or(0) <= limits.bitrate;
                });

                return fits == av1_levels.end() ? std::nullopt : std::optional{fits->level};
            }

            static auto quantizer(const media::av1::encoder& front,
                                  const VkVideoEncodeAV1CapabilitiesKHR& offered) noexcept
                -> std::optional<std::uint32_t> {
                return front.q_index(offered.minQIndex, offered.maxQIndex);
            }

            struct parameter_chain {
                StdVideoAV1ColorConfig color;
                StdVideoAV1SequenceHeader header;
                StdVideoEncodeAV1OperatingPointInfo point;
                VkVideoEncodeAV1SessionParametersCreateInfoKHR info;

                parameter_chain(VkExtent2D extent, [[maybe_unused]] VkExtent2D coded, StdVideoAV1Level level,
                                const vk::video_encoder_options& options,
                                [[maybe_unused]] std::uint32_t b_frames) noexcept
                    : color{
                          .flags = {.color_description_present_flag = 1},
                          .BitDepth =
                              static_cast<std::uint8_t>(options.format == media::frame_format::p010 ? 10 : 8),
                          .subsampling_x = 1,
                          .subsampling_y = 1,
                          .color_primaries = static_cast<StdVideoAV1ColorPrimaries>(
                              std::to_underlying(options.color.primaries)),
                          .transfer_characteristics = static_cast<StdVideoAV1TransferCharacteristics>(
                              std::to_underlying(options.color.transfer)),
                          .matrix_coefficients = static_cast<StdVideoAV1MatrixCoefficients>(
                              std::to_underlying(matrix_of(options))),
                          .chroma_sample_position = options.siting == media::chroma_siting::top_left
                                                        ? STD_VIDEO_AV1_CHROMA_SAMPLE_POSITION_COLOCATED
                                                        : STD_VIDEO_AV1_CHROMA_SAMPLE_POSITION_VERTICAL,
                      },
                      header{
                          .flags = {.enable_order_hint = 1},
                          .seq_profile = STD_VIDEO_AV1_PROFILE_MAIN,
                          .frame_width_bits_minus_1 =
                              static_cast<std::uint8_t>(std::max(std::bit_width(extent.width - 1), 1) - 1),
                          .frame_height_bits_minus_1 =
                              static_cast<std::uint8_t>(std::max(std::bit_width(extent.height - 1), 1) - 1),
                          .max_frame_width_minus_1 = static_cast<std::uint16_t>(extent.width - 1),
                          .max_frame_height_minus_1 = static_cast<std::uint16_t>(extent.height - 1),
                          .order_hint_bits_minus_1 = 7,
                          .seq_force_integer_mv = STD_VIDEO_AV1_SELECT_INTEGER_MV,
                          .seq_force_screen_content_tools = 0,
                      },
                      point{
                          .operating_point_idc = 0,
                          .seq_level_idx = static_cast<std::uint8_t>(level),
                          .seq_tier = 0,
                      },
                      info{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR,
                          .pStdSequenceHeader = &header,
                          .stdOperatingPointCount = 1,
                          .pStdOperatingPoints = &point,
                      } {
                    header.pColorConfig = &color;
                }

                parameter_chain(const parameter_chain& other) = delete;
                auto operator=(const parameter_chain& other) -> parameter_chain& = delete;
            };

            struct picture_chain {
                StdVideoAV1Quantization quantization;
                StdVideoAV1LoopFilter loop_filter;
                StdVideoAV1CDEF cdef;
                StdVideoAV1LoopRestoration restoration;
                StdVideoAV1GlobalMotion motion;
                StdVideoEncodeAV1PictureInfo info;
                StdVideoEncodeAV1ReferenceInfo setup_info;
                StdVideoEncodeAV1ReferenceInfo reference_info;
                VkVideoEncodeAV1PictureInfoKHR picture;
                VkVideoEncodeAV1DpbSlotInfoKHR setup;
                VkVideoEncodeAV1DpbSlotInfoKHR reference;
                std::vector<detail::encode_reference<media::av1>> references;

                picture_chain(const media::av1::plan& plan, std::optional<std::uint32_t> q_index,
                              std::span<const StdVideoEncodeAV1ReferenceInfo> slots)
                    : quantization{.base_q_idx = static_cast<std::uint8_t>(q_index.value_or(0))},
                      loop_filter{.loop_filter_ref_deltas = {1, 0, 0, 0, -1, 0, -1, -1}}, cdef{},
                      restoration{}, motion{}, info(plan.info), setup_info(plan.setup),
                      reference_info(plan.reference ? slots[*plan.reference]
                                                    : StdVideoEncodeAV1ReferenceInfo{}),
                      picture{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PICTURE_INFO_KHR,
                          .predictionMode = plan.key
                                                ? VK_VIDEO_ENCODE_AV1_PREDICTION_MODE_INTRA_ONLY_KHR
                                                : VK_VIDEO_ENCODE_AV1_PREDICTION_MODE_SINGLE_REFERENCE_KHR,
                          .rateControlGroup = plan.key
                                                  ? VK_VIDEO_ENCODE_AV1_RATE_CONTROL_GROUP_INTRA_KHR
                                                  : VK_VIDEO_ENCODE_AV1_RATE_CONTROL_GROUP_PREDICTIVE_KHR,
                          .constantQIndex = q_index.value_or(0),
                          .pStdPictureInfo = &info,
                      },
                      setup{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_DPB_SLOT_INFO_KHR,
                          .pStdReferenceInfo = &setup_info,
                      },
                      reference{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_DPB_SLOT_INFO_KHR,
                          .pStdReferenceInfo = &reference_info,
                      } {
                    info.pQuantization = &quantization;
                    info.pLoopFilter = &loop_filter;
                    info.pCDEF = &cdef;
                    info.pLoopRestoration = &restoration;
                    info.pGlobalMotion = &motion;
                    std::ranges::fill(picture.referenceNameSlotIndices, -1);
                    if (plan.reference) {
                        picture.referenceNameSlotIndices[0] = *plan.reference;
                        references.push_back({.slot = *plan.reference, .codec = reference});
                    }
                }

                picture_chain(const picture_chain& other) = delete;
                auto operator=(const picture_chain& other) -> picture_chain& = delete;
            };

            struct rate_chain {
                VkVideoEncodeAV1RateControlLayerInfoKHR codec_layer;
                VkVideoEncodeRateControlLayerInfoKHR layer;
                VkVideoEncodeAV1RateControlInfoKHR codec;
                VkVideoEncodeRateControlInfoKHR info;

                rate_chain(std::optional<std::uint32_t> bitrate, std::uint64_t most,
                           const vk::frame_rate& rate, std::uint32_t interval,
                           [[maybe_unused]] std::uint32_t b_frames) noexcept
                    : codec_layer{.sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_RATE_CONTROL_LAYER_INFO_KHR},
                      layer{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_LAYER_INFO_KHR,
                          .pNext = &codec_layer,
                          .averageBitrate = bitrate.value_or(0),
                          .maxBitrate = std::min(std::uint64_t{bitrate.value_or(0)} * 2, most),
                          .frameRateNumerator = rate.numerator,
                          .frameRateDenominator = rate.denominator,
                      },
                      codec{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_RATE_CONTROL_INFO_KHR,
                          .flags = VK_VIDEO_ENCODE_AV1_RATE_CONTROL_REGULAR_GOP_BIT_KHR,
                          .gopFrameCount = interval,
                          .keyFramePeriod = interval,
                          .consecutiveBipredictiveFrameCount = 0,
                          .temporalLayerCount = 1,
                      },
                      info{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_INFO_KHR,
                          .rateControlMode = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR,
                      } {
                    if (bitrate) {
                        info.pNext = &codec;
                        info.rateControlMode = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR;
                        info.layerCount = 1;
                        info.pLayers = &layer;
                        info.virtualBufferSizeInMs = buffer_milliseconds;
                        info.initialVirtualBufferSizeInMs = 750;
                    }
                }

                rate_chain(const rate_chain& other) = delete;
                auto operator=(const rate_chain& other) -> rate_chain& = delete;
            };
        };

        struct h264_level {
            StdVideoH264LevelIdc level;
            std::uint64_t macroblock_rate;
            std::uint64_t frame_size;
            std::uint64_t bitrate;
        };

        constexpr auto high_bitrate_factor = std::uint64_t{1500};

        constexpr auto h264_levels = std::to_array<h264_level>({
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_1_0,
                .macroblock_rate = 1485,
                .frame_size = 99,
                .bitrate = 64,
            },
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_1_1,
                .macroblock_rate = 3000,
                .frame_size = 396,
                .bitrate = 192,
            },
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_1_2,
                .macroblock_rate = 6000,
                .frame_size = 396,
                .bitrate = 384,
            },
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_1_3,
                .macroblock_rate = 11880,
                .frame_size = 396,
                .bitrate = 768,
            },
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_2_0,
                .macroblock_rate = 11880,
                .frame_size = 396,
                .bitrate = 2000,
            },
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_2_1,
                .macroblock_rate = 19800,
                .frame_size = 792,
                .bitrate = 4000,
            },
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_2_2,
                .macroblock_rate = 20250,
                .frame_size = 1620,
                .bitrate = 4000,
            },
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_3_0,
                .macroblock_rate = 40500,
                .frame_size = 1620,
                .bitrate = 10000,
            },
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_3_1,
                .macroblock_rate = 108000,
                .frame_size = 3600,
                .bitrate = 14000,
            },
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_3_2,
                .macroblock_rate = 216000,
                .frame_size = 5120,
                .bitrate = 20000,
            },
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_4_0,
                .macroblock_rate = 245760,
                .frame_size = 8192,
                .bitrate = 20000,
            },
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_4_1,
                .macroblock_rate = 245760,
                .frame_size = 8192,
                .bitrate = 50000,
            },
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_4_2,
                .macroblock_rate = 522240,
                .frame_size = 8704,
                .bitrate = 50000,
            },
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_5_0,
                .macroblock_rate = 589824,
                .frame_size = 22080,
                .bitrate = 135000,
            },
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_5_1,
                .macroblock_rate = 983040,
                .frame_size = 36864,
                .bitrate = 240000,
            },
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_5_2,
                .macroblock_rate = 2073600,
                .frame_size = 36864,
                .bitrate = 240000,
            },
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_6_0,
                .macroblock_rate = 4177920,
                .frame_size = 139264,
                .bitrate = 240000,
            },
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_6_1,
                .macroblock_rate = 8355840,
                .frame_size = 139264,
                .bitrate = 480000,
            },
            {
                .level = STD_VIDEO_H264_LEVEL_IDC_6_2,
                .macroblock_rate = 16711680,
                .frame_size = 139264,
                .bitrate = 800000,
            },
        });

        template <> struct encode_chains<media::h264> {
            static constexpr auto formats = std::to_array({media::frame_format::nv12});
            static constexpr auto sitings = std::to_array({
                media::chroma_siting::left,
                media::chroma_siting::center,
                media::chroma_siting::top_left,
            });

            static auto profile([[maybe_unused]] media::frame_format format) noexcept
                -> VkVideoEncodeH264ProfileInfoKHR {
                return {
                    .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PROFILE_INFO_KHR,
                    .stdProfileIdc = STD_VIDEO_H264_PROFILE_IDC_HIGH,
                };
            }

            static auto level(VkExtent2D extent, const vk::frame_rate& rate,
                              std::optional<std::uint32_t> bitrate) noexcept
                -> std::optional<StdVideoH264LevelIdc> {
                const auto columns = (std::uint64_t{extent.width} + 15) / 16;
                const auto rows = (std::uint64_t{extent.height} + 15) / 16;
                const auto fits = std::ranges::find_if(h264_levels, [&](const h264_level& limits) -> bool {
                    return columns * rows <= limits.frame_size &&
                           columns * columns <= 8 * limits.frame_size &&
                           rows * rows <= 8 * limits.frame_size &&
                           columns * rows * rate.numerator <= limits.macroblock_rate * rate.denominator &&
                           bitrate.value_or(0) <= limits.bitrate * high_bitrate_factor;
                });

                return fits == h264_levels.end() ? std::nullopt : std::optional{fits->level};
            }

            static auto quantizer(const media::h264::encoder& front,
                                  const VkVideoEncodeH264CapabilitiesKHR& offered) noexcept
                -> std::optional<std::uint32_t> {
                return front.qp(static_cast<std::uint32_t>(std::max(offered.minQp, 0)),
                                static_cast<std::uint32_t>(std::max(offered.maxQp, 0)));
            }

            struct parameter_chain {
                StdVideoH264SequenceParameterSetVui vui;
                StdVideoH264SequenceParameterSet sequence;
                StdVideoH264PictureParameterSet picture;
                VkVideoEncodeH264SessionParametersAddInfoKHR sets;
                VkVideoEncodeH264SessionParametersCreateInfoKHR info;

                parameter_chain(VkExtent2D extent, VkExtent2D coded, StdVideoH264LevelIdc level,
                                const vk::video_encoder_options& options, std::uint32_t b_frames) noexcept
                    : vui{
                          .flags =
                              {
                                  .video_signal_type_present_flag = 1,
                                  .color_description_present_flag = 1,
                                  .chroma_loc_info_present_flag = 1,
                              },
                          .video_format = 5,
                          .colour_primaries = std::to_underlying(options.color.primaries),
                          .transfer_characteristics = std::to_underlying(options.color.transfer),
                          .matrix_coefficients = std::to_underlying(matrix_of(options)),
                          .chroma_sample_loc_type_top_field = std::to_underlying(options.siting),
                          .chroma_sample_loc_type_bottom_field = std::to_underlying(options.siting),
                      },
                      sequence{
                          .flags =
                              {
                                  .direct_8x8_inference_flag = 1,
                                  .frame_mbs_only_flag = 1,
                                  .vui_parameters_present_flag = 1,
                              },
                          .profile_idc = STD_VIDEO_H264_PROFILE_IDC_HIGH,
                          .level_idc = level,
                          .chroma_format_idc = STD_VIDEO_H264_CHROMA_FORMAT_IDC_420,
                          .log2_max_frame_num_minus4 = 4,
                          .pic_order_cnt_type = STD_VIDEO_H264_POC_TYPE_2,
                          .max_num_ref_frames = 1,
                          .pic_width_in_mbs_minus1 = (coded.width / 16) - 1,
                          .pic_height_in_map_units_minus1 = (coded.height / 16) - 1,
                          .frame_crop_right_offset = (coded.width - extent.width) / 2,
                          .frame_crop_bottom_offset = (coded.height - extent.height) / 2,
                          .pSequenceParameterSetVui = &vui,
                      },
                      picture{
                          .flags = {.transform_8x8_mode_flag = 1, .entropy_coding_mode_flag = 1},
                          .weighted_bipred_idc = STD_VIDEO_H264_WEIGHTED_BIPRED_IDC_DEFAULT,
                      },
                      sets{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_ADD_INFO_KHR,
                          .stdSPSCount = 1,
                          .pStdSPSs = &sequence,
                          .stdPPSCount = 1,
                          .pStdPPSs = &picture,
                      },
                      info{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR,
                          .maxStdSPSCount = 1,
                          .maxStdPPSCount = 1,
                          .pParametersAddInfo = &sets,
                      } {
                    const auto& rate = options.rate;
                    const auto divisor = std::gcd(rate.numerator, rate.denominator);
                    const auto scale = 2 * std::uint64_t{rate.numerator / divisor};
                    if (scale <= std::numeric_limits<std::uint32_t>::max()) {
                        vui.flags.timing_info_present_flag = 1;
                        vui.flags.fixed_frame_rate_flag = 1;
                        vui.num_units_in_tick = rate.denominator / divisor;
                        vui.time_scale = static_cast<std::uint32_t>(scale);
                    }
                    if (sequence.frame_crop_right_offset != 0 || sequence.frame_crop_bottom_offset != 0) {
                        sequence.flags.frame_cropping_flag = 1;
                    }
                    if (b_frames > 0) {
                        sequence.pic_order_cnt_type = STD_VIDEO_H264_POC_TYPE_0;
                        sequence.log2_max_pic_order_cnt_lsb_minus4 = 4;
                        sequence.max_num_ref_frames = 2;
                    }
                }

                parameter_chain(const parameter_chain& other) = delete;
                auto operator=(const parameter_chain& other) -> parameter_chain& = delete;
            };

            struct picture_chain {
                StdVideoEncodeH264ReferenceListsInfo lists;
                StdVideoEncodeH264SliceHeader header;
                StdVideoEncodeH264PictureInfo info;
                StdVideoEncodeH264ReferenceInfo setup_info;
                StdVideoEncodeH264ReferenceInfo reference_info;
                StdVideoEncodeH264ReferenceInfo following_info;
                VkVideoEncodeH264NaluSliceInfoKHR slice;
                VkVideoEncodeH264PictureInfoKHR picture;
                VkVideoEncodeH264DpbSlotInfoKHR setup;
                VkVideoEncodeH264DpbSlotInfoKHR reference;
                VkVideoEncodeH264DpbSlotInfoKHR following;
                std::vector<detail::encode_reference<media::h264>> references;

                picture_chain(const media::h264::plan& plan, std::optional<std::uint32_t> quantizer,
                              std::span<const StdVideoEncodeH264ReferenceInfo> slots)
                    : lists(plan.lists), header(plan.slice), info(plan.info), setup_info(plan.setup),
                      reference_info(lists.RefPicList0[0] == STD_VIDEO_H264_NO_REFERENCE_PICTURE
                                         ? StdVideoEncodeH264ReferenceInfo{}
                                         : slots[lists.RefPicList0[0]]),
                      following_info(lists.RefPicList1[0] == STD_VIDEO_H264_NO_REFERENCE_PICTURE
                                         ? StdVideoEncodeH264ReferenceInfo{}
                                         : slots[lists.RefPicList1[0]]),
                      slice{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_NALU_SLICE_INFO_KHR,
                          .constantQp = static_cast<std::int32_t>(quantizer.value_or(0)),
                          .pStdSliceHeader = &header,
                      },
                      picture{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PICTURE_INFO_KHR,
                          .naluSliceEntryCount = 1,
                          .pNaluSliceEntries = &slice,
                          .pStdPictureInfo = &info,
                          .generatePrefixNalu = VK_FALSE,
                      },
                      setup{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_DPB_SLOT_INFO_KHR,
                          .pStdReferenceInfo = &setup_info,
                      },
                      reference{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_DPB_SLOT_INFO_KHR,
                          .pStdReferenceInfo = &reference_info,
                      },
                      following{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_DPB_SLOT_INFO_KHR,
                          .pStdReferenceInfo = &following_info,
                      } {
                    info.pRefLists = &lists;
                    if (lists.RefPicList0[0] != STD_VIDEO_H264_NO_REFERENCE_PICTURE) {
                        references.push_back({.slot = lists.RefPicList0[0], .codec = reference});
                    }
                    if (lists.RefPicList1[0] != STD_VIDEO_H264_NO_REFERENCE_PICTURE) {
                        references.push_back({.slot = lists.RefPicList1[0], .codec = following});
                    }
                }

                picture_chain(const picture_chain& other) = delete;
                auto operator=(const picture_chain& other) -> picture_chain& = delete;
            };

            struct rate_chain {
                VkVideoEncodeH264RateControlLayerInfoKHR codec_layer;
                VkVideoEncodeRateControlLayerInfoKHR layer;
                VkVideoEncodeH264RateControlInfoKHR codec;
                VkVideoEncodeRateControlInfoKHR info;

                rate_chain(std::optional<std::uint32_t> bitrate, std::uint64_t most,
                           const vk::frame_rate& rate, std::uint32_t interval,
                           std::uint32_t b_frames) noexcept
                    : codec_layer{.sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_RATE_CONTROL_LAYER_INFO_KHR},
                      layer{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_LAYER_INFO_KHR,
                          .pNext = &codec_layer,
                          .averageBitrate = bitrate.value_or(0),
                          .maxBitrate = std::min(std::uint64_t{bitrate.value_or(0)} * 2, most),
                          .frameRateNumerator = rate.numerator,
                          .frameRateDenominator = rate.denominator,
                      },
                      codec{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_RATE_CONTROL_INFO_KHR,
                          .flags = VK_VIDEO_ENCODE_H264_RATE_CONTROL_REGULAR_GOP_BIT_KHR,
                          .gopFrameCount = interval,
                          .idrPeriod = interval,
                          .consecutiveBFrameCount = std::min(b_frames, std::max(interval, 2U) - 2),
                          .temporalLayerCount = 1,
                      },
                      info{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_INFO_KHR,
                          .rateControlMode = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR,
                      } {
                    if (bitrate) {
                        info.pNext = &codec;
                        info.rateControlMode = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR;
                        info.layerCount = 1;
                        info.pLayers = &layer;
                        info.virtualBufferSizeInMs = buffer_milliseconds;
                        info.initialVirtualBufferSizeInMs = 750;
                    }
                }

                rate_chain(const rate_chain& other) = delete;
                auto operator=(const rate_chain& other) -> rate_chain& = delete;
            };
        };

        struct h265_level {
            StdVideoH265LevelIdc level;
            std::uint64_t picture;
            std::uint64_t samples;
            std::uint64_t bitrate;
        };

        constexpr auto h265_levels = std::to_array<h265_level>({
            {
                .level = STD_VIDEO_H265_LEVEL_IDC_1_0,
                .picture = 36864,
                .samples = 552960,
                .bitrate = 128'000,
            },
            {
                .level = STD_VIDEO_H265_LEVEL_IDC_2_0,
                .picture = 122880,
                .samples = 3686400,
                .bitrate = 1'500'000,
            },
            {
                .level = STD_VIDEO_H265_LEVEL_IDC_2_1,
                .picture = 245760,
                .samples = 7372800,
                .bitrate = 3'000'000,
            },
            {
                .level = STD_VIDEO_H265_LEVEL_IDC_3_0,
                .picture = 552960,
                .samples = 16588800,
                .bitrate = 6'000'000,
            },
            {
                .level = STD_VIDEO_H265_LEVEL_IDC_3_1,
                .picture = 983040,
                .samples = 33177600,
                .bitrate = 10'000'000,
            },
            {
                .level = STD_VIDEO_H265_LEVEL_IDC_4_0,
                .picture = 2228224,
                .samples = 66846720,
                .bitrate = 12'000'000,
            },
            {
                .level = STD_VIDEO_H265_LEVEL_IDC_4_1,
                .picture = 2228224,
                .samples = 133693440,
                .bitrate = 20'000'000,
            },
            {
                .level = STD_VIDEO_H265_LEVEL_IDC_5_0,
                .picture = 8912896,
                .samples = 267386880,
                .bitrate = 25'000'000,
            },
            {
                .level = STD_VIDEO_H265_LEVEL_IDC_5_1,
                .picture = 8912896,
                .samples = 534773760,
                .bitrate = 40'000'000,
            },
            {
                .level = STD_VIDEO_H265_LEVEL_IDC_5_2,
                .picture = 8912896,
                .samples = 1069547520,
                .bitrate = 60'000'000,
            },
            {
                .level = STD_VIDEO_H265_LEVEL_IDC_6_0,
                .picture = 35651584,
                .samples = 1069547520,
                .bitrate = 60'000'000,
            },
            {
                .level = STD_VIDEO_H265_LEVEL_IDC_6_1,
                .picture = 35651584,
                .samples = 2139095040,
                .bitrate = 120'000'000,
            },
            {
                .level = STD_VIDEO_H265_LEVEL_IDC_6_2,
                .picture = 35651584,
                .samples = 4278190080,
                .bitrate = 240'000'000,
            },
        });

        template <> struct encode_chains<media::h265> {
            static constexpr auto formats =
                std::to_array({media::frame_format::nv12, media::frame_format::p010});
            static constexpr auto sitings = std::to_array({
                media::chroma_siting::left,
                media::chroma_siting::center,
                media::chroma_siting::top_left,
            });

            static auto profile(media::frame_format format) noexcept -> VkVideoEncodeH265ProfileInfoKHR {
                return {
                    .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PROFILE_INFO_KHR,
                    .stdProfileIdc = format == media::frame_format::p010 ? STD_VIDEO_H265_PROFILE_IDC_MAIN_10
                                                                         : STD_VIDEO_H265_PROFILE_IDC_MAIN,
                };
            }

            static auto level(VkExtent2D extent, const vk::frame_rate& rate,
                              std::optional<std::uint32_t> bitrate) noexcept
                -> std::optional<StdVideoH265LevelIdc> {
                const auto picture = std::uint64_t{extent.width} * extent.height;
                const auto fits = std::ranges::find_if(h265_levels, [&](const h265_level& limits) -> bool {
                    return picture <= limits.picture &&
                           std::uint64_t{extent.width} * extent.width <= 8 * limits.picture &&
                           std::uint64_t{extent.height} * extent.height <= 8 * limits.picture &&
                           picture * rate.numerator <= limits.samples * rate.denominator &&
                           (!bitrate || *bitrate <= limits.bitrate);
                });

                return fits == h265_levels.end() ? std::nullopt : std::optional{fits->level};
            }

            static auto quantizer(const media::h265::encoder& front,
                                  const VkVideoEncodeH265CapabilitiesKHR& offered) noexcept
                -> std::optional<std::uint32_t> {
                return front.qp(static_cast<std::uint32_t>(std::max(offered.minQp, 0)),
                                static_cast<std::uint32_t>(std::max(offered.maxQp, 0)));
            }

            struct parameter_chain {
                StdVideoH265ProfileTierLevel profile_tier_level;
                StdVideoH265DecPicBufMgr buffering;
                StdVideoH265VideoParameterSet video;
                StdVideoH265SequenceParameterSetVui vui;
                StdVideoH265SequenceParameterSet sequence;
                StdVideoH265PictureParameterSet picture;
                VkVideoEncodeH265SessionParametersAddInfoKHR sets;
                VkVideoEncodeH265SessionParametersCreateInfoKHR info;

                parameter_chain(VkExtent2D extent, VkExtent2D coded, StdVideoH265LevelIdc level,
                                const vk::video_encoder_options& options,
                                [[maybe_unused]] std::uint32_t b_frames) noexcept
                    : profile_tier_level{
                          .flags =
                              {
                                  .general_progressive_source_flag = 1,
                                  .general_frame_only_constraint_flag = 1,
                              },
                          .general_profile_idc = profile(options.format).stdProfileIdc,
                          .general_level_idc = level,
                      },
                      buffering{.max_dec_pic_buffering_minus1 = {1}},
                      video{
                          .flags =
                              {
                                  .vps_temporal_id_nesting_flag = 1,
                                  .vps_sub_layer_ordering_info_present_flag = 1,
                              },
                          .pDecPicBufMgr = &buffering,
                          .pProfileTierLevel = &profile_tier_level,
                      },
                      vui{
                          .flags =
                              {
                                  .video_signal_type_present_flag = 1,
                                  .colour_description_present_flag = 1,
                                  .chroma_loc_info_present_flag = 1,
                                  .vui_timing_info_present_flag = 1,
                                  .vui_poc_proportional_to_timing_flag = 1,
                              },
                          .video_format = 5,
                          .colour_primaries = std::to_underlying(options.color.primaries),
                          .transfer_characteristics = std::to_underlying(options.color.transfer),
                          .matrix_coeffs = std::to_underlying(matrix_of(options)),
                          .chroma_sample_loc_type_top_field = std::to_underlying(options.siting),
                          .chroma_sample_loc_type_bottom_field = std::to_underlying(options.siting),
                          .vui_num_units_in_tick = options.rate.denominator,
                          .vui_time_scale = options.rate.numerator,
                      },
                      sequence{
                          .flags =
                              {
                                  .sps_temporal_id_nesting_flag = 1,
                                  .sps_sub_layer_ordering_info_present_flag = 1,
                                  .amp_enabled_flag = 1,
                                  .sample_adaptive_offset_enabled_flag = 1,
                                  .vui_parameters_present_flag = 1,
                              },
                          .chroma_format_idc = STD_VIDEO_H265_CHROMA_FORMAT_IDC_420,
                          .pic_width_in_luma_samples = coded.width,
                          .pic_height_in_luma_samples = coded.height,
                          .bit_depth_luma_minus8 =
                              static_cast<std::uint8_t>(options.format == media::frame_format::p010 ? 2 : 0),
                          .bit_depth_chroma_minus8 =
                              static_cast<std::uint8_t>(options.format == media::frame_format::p010 ? 2 : 0),
                          .log2_max_pic_order_cnt_lsb_minus4 = 4,
                          .log2_diff_max_min_luma_coding_block_size = 3,
                          .log2_diff_max_min_luma_transform_block_size = 3,
                          .max_transform_hierarchy_depth_inter = 4,
                          .max_transform_hierarchy_depth_intra = 4,
                          .conf_win_right_offset = (coded.width - extent.width) / 2,
                          .conf_win_bottom_offset = (coded.height - extent.height) / 2,
                          .pProfileTierLevel = &profile_tier_level,
                          .pDecPicBufMgr = &buffering,
                          .pSequenceParameterSetVui = &vui,
                      },
                      picture{},
                      sets{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_PARAMETERS_ADD_INFO_KHR,
                          .stdVPSCount = 1,
                          .pStdVPSs = &video,
                          .stdSPSCount = 1,
                          .pStdSPSs = &sequence,
                          .stdPPSCount = 1,
                          .pStdPPSs = &picture,
                      },
                      info{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_PARAMETERS_CREATE_INFO_KHR,
                          .maxStdVPSCount = 1,
                          .maxStdSPSCount = 1,
                          .maxStdPPSCount = 1,
                          .pParametersAddInfo = &sets,
                      } {
                    if (sequence.conf_win_right_offset != 0 || sequence.conf_win_bottom_offset != 0) {
                        sequence.flags.conformance_window_flag = 1;
                    }
                }

                parameter_chain(const parameter_chain& other) = delete;
                auto operator=(const parameter_chain& other) -> parameter_chain& = delete;
            };

            struct picture_chain {
                StdVideoEncodeH265SliceSegmentHeader slice;
                StdVideoEncodeH265ReferenceListsInfo lists;
                StdVideoH265ShortTermRefPicSet short_term;
                StdVideoEncodeH265LongTermRefPics long_term;
                StdVideoEncodeH265PictureInfo info;
                StdVideoEncodeH265ReferenceInfo setup_info;
                StdVideoEncodeH265ReferenceInfo reference_info;
                VkVideoEncodeH265NaluSliceSegmentInfoKHR segment;
                VkVideoEncodeH265PictureInfoKHR picture;
                VkVideoEncodeH265DpbSlotInfoKHR setup;
                VkVideoEncodeH265DpbSlotInfoKHR reference;
                std::vector<detail::encode_reference<media::h265>> references;

                picture_chain(const media::h265::plan& plan, std::optional<std::uint32_t> constant_qp,
                              std::span<const StdVideoEncodeH265ReferenceInfo> slots)
                    : slice(plan.slice), lists(plan.lists), short_term(plan.short_term), long_term{},
                      info(plan.info), setup_info(plan.setup),
                      reference_info(plan.reference ? slots[*plan.reference]
                                                    : StdVideoEncodeH265ReferenceInfo{}),
                      segment{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_NALU_SLICE_SEGMENT_INFO_KHR,
                          .constantQp = static_cast<std::int32_t>(constant_qp.value_or(0)),
                          .pStdSliceSegmentHeader = &slice,
                      },
                      picture{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PICTURE_INFO_KHR,
                          .naluSliceSegmentEntryCount = 1,
                          .pNaluSliceSegmentEntries = &segment,
                          .pStdPictureInfo = &info,
                      },
                      setup{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_DPB_SLOT_INFO_KHR,
                          .pStdReferenceInfo = &setup_info,
                      },
                      reference{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_DPB_SLOT_INFO_KHR,
                          .pStdReferenceInfo = &reference_info,
                      } {
                    info.pRefLists = &lists;
                    info.pShortTermRefPicSet = &short_term;
                    info.pLongTermRefPics = &long_term;
                    if (plan.reference) {
                        references.push_back({.slot = *plan.reference, .codec = reference});
                    }
                }

                picture_chain(const picture_chain& other) = delete;
                auto operator=(const picture_chain& other) -> picture_chain& = delete;
            };

            struct rate_chain {
                VkVideoEncodeH265RateControlLayerInfoKHR codec_layer;
                VkVideoEncodeRateControlLayerInfoKHR layer;
                VkVideoEncodeH265RateControlInfoKHR codec;
                VkVideoEncodeRateControlInfoKHR info;

                rate_chain(std::optional<std::uint32_t> bitrate, std::uint64_t most,
                           const vk::frame_rate& rate, std::uint32_t interval,
                           [[maybe_unused]] std::uint32_t b_frames) noexcept
                    : codec_layer{.sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_RATE_CONTROL_LAYER_INFO_KHR},
                      layer{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_LAYER_INFO_KHR,
                          .pNext = &codec_layer,
                          .averageBitrate = bitrate.value_or(0),
                          .maxBitrate = std::min(std::uint64_t{bitrate.value_or(0)} * 2, most),
                          .frameRateNumerator = rate.numerator,
                          .frameRateDenominator = rate.denominator,
                      },
                      codec{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_RATE_CONTROL_INFO_KHR,
                          .flags = VK_VIDEO_ENCODE_H265_RATE_CONTROL_REGULAR_GOP_BIT_KHR,
                          .gopFrameCount = interval,
                          .idrPeriod = interval,
                          .consecutiveBFrameCount = 0,
                          .subLayerCount = 1,
                      },
                      info{
                          .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_INFO_KHR,
                          .rateControlMode = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR,
                      } {
                    if (bitrate) {
                        info.pNext = &codec;
                        info.rateControlMode = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR;
                        info.layerCount = 1;
                        info.pLayers = &layer;
                        info.virtualBufferSizeInMs = buffer_milliseconds;
                        info.initialVirtualBufferSizeInMs = 750;
                    }
                }

                rate_chain(const rate_chain& other) = delete;
                auto operator=(const rate_chain& other) -> rate_chain& = delete;
            };
        };

        struct frame_kind {
            media::frame_format format;
            std::uint32_t bits;
            std::string_view name;
        };

        constexpr auto frame_kinds = std::to_array<frame_kind>({
            {.format = media::frame_format::nv12, .bits = 8, .name = "nv12"},
            {.format = media::frame_format::p010, .bits = 10, .name = "p010"},
            {.format = media::frame_format::p012, .bits = 12, .name = "p012"},
        });

        auto kind_of(media::frame_format format) noexcept -> const frame_kind& {
            return *std::ranges::find(frame_kinds, format, &frame_kind::format);
        }

        struct siting_name {
            media::chroma_siting siting;
            std::string_view name;
        };

        constexpr auto siting_names = std::to_array<siting_name>({
            {.siting = media::chroma_siting::left, .name = "left"},
            {.siting = media::chroma_siting::center, .name = "center"},
            {.siting = media::chroma_siting::top_left, .name = "top_left"},
            {.siting = media::chroma_siting::top, .name = "top"},
            {.siting = media::chroma_siting::bottom_left, .name = "bottom_left"},
            {.siting = media::chroma_siting::bottom, .name = "bottom"},
            {.siting = media::chroma_siting::unspecified, .name = "unspecified"},
        });

        auto name_of(media::chroma_siting siting) noexcept -> std::string_view {
            return std::ranges::find(siting_names, siting, &siting_name::siting)->name;
        }

        struct taken_format {
            media::pixel_format pixels;
            media::frame_format frames;
            gpu::vk::format format;
            std::string_view name;
        };

        constexpr auto taken_formats = std::to_array<taken_format>({
            {
                .pixels = media::pixel_format::rgba8,
                .frames = media::frame_format::nv12,
                .format = gpu::vk::format::r8g8b8a8_unorm,
                .name = "rgba8",
            },
            {
                .pixels = media::pixel_format::bgra8,
                .frames = media::frame_format::nv12,
                .format = gpu::vk::format::b8g8r8a8_unorm,
                .name = "bgra8",
            },
            {
                .pixels = media::pixel_format::rgba16,
                .frames = media::frame_format::p010,
                .format = gpu::vk::format::r16g16b16a16_unorm,
                .name = "rgba16",
            },
        });

        auto fits_picture(const vk::frame& frame) -> std::expected<void, rei::error> {
            const auto& info = frame.info();
            const auto extent = frame.image().extent();
            if (info.width > extent.width || info.height > extent.height) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the frame is {}x{}, larger than its {}x{} picture", info.width, info.height,
                                extent.width, extent.height),
                });
            }

            return {};
        }

        template <typename CodecType>
        concept takes_records = requires(const CodecType& settings, std::span<const std::byte> headers,
                                         media::time_base tick, const vk::video_encoder_options& options) {
            CodecType::encoder::make(settings, headers, tick, options.mastering, options.light_level);
        };

        template <typename CodecType>
        auto encode_shape_of(const vk::video_encoder_options& options, const CodecType& settings)
            -> std::expected<detail::encode_shape<CodecType>, rei::error> {
            if (options.rate.numerator == 0 || options.rate.denominator == 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("an encoder's rate is the frames a second it codes, such as 30/1 or "
                                "30000/1001, and {}/{} was given: give the rate of the frames it is given",
                                options.rate.numerator, options.rate.denominator),
                });
            }

            constexpr auto& formats = encode_chains<CodecType>::formats;
            if (!std::ranges::contains(formats, options.format)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "rei encodes {} from {} frames, and {} frames were asked", CodecType::name(),
                        formats | std::views::transform([](media::frame_format format) -> std::string_view {
                            return kind_of(format).name;
                        }) | std::views::join_with(std::string_view{" or "}) |
                            std::ranges::to<std::string>(),
                        kind_of(options.format).name),
                });
            }

            const auto primaries = options.color.primaries;
            const auto transfer = options.color.transfer;
            const auto matrix = matrix_of(options);
            if (primaries != media::primaries::bt709 && primaries != media::primaries::bt2020) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "rei writes the primaries BT.709 (1) or BT.2020 (9), and {} in H.273's numbers "
                        "was asked",
                        std::to_underlying(primaries)),
                });
            }
            if (transfer != media::transfer::bt709 && transfer != media::transfer::pq &&
                transfer != media::transfer::hlg) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("rei writes the transfer BT.709 (1), PQ (16) or HLG (18), and {} in H.273's "
                                "numbers was asked",
                                std::to_underlying(transfer)),
                });
            }
            if (matrix != media::matrix::bt709 && matrix != media::matrix::bt2020) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("rei writes the matrix BT.709 (1) or BT.2020 non-constant (9), and {} in "
                                "H.273's numbers was asked",
                                std::to_underlying(matrix)),
                });
            }
            if (options.format == media::frame_format::nv12 &&
                (primaries != media::primaries::bt709 || transfer != media::transfer::bt709 ||
                 matrix != media::matrix::bt709)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "rei writes 8-bit nv12 frames as BT.709 (1) in primaries, transfer and matrix, "
                        "and the options give primaries {}, transfer {} and matrix {}: BT.2020, PQ and HLG "
                        "take 10-bit p010 frames",
                        std::to_underlying(primaries), std::to_underlying(transfer),
                        std::to_underlying(matrix)),
                });
            }

            constexpr auto& sitings = encode_chains<CodecType>::sitings;
            if (!std::ranges::contains(sitings, options.siting)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("rei writes {} with its chroma sited {}, and {} was asked", CodecType::name(),
                                sitings | std::views::transform(name_of) |
                                    std::views::join_with(std::string_view{" or "}) |
                                    std::ranges::to<std::string>(),
                                name_of(options.siting)),
                });
            }

            if constexpr (!takes_records<CodecType>) {
                if (options.mastering || options.light_level) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format("rei writes no mastering display or content light level into {}",
                                    CodecType::name()),
                    });
                }
            }
            if (auto checked = media::detail::check_records(options.color.transfer, options.mastering,
                                                            options.light_level);
                !checked) {
                return std::unexpected(checked.error());
            }

            if (options.in_flight == 0 || options.in_flight > most_in_flight) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("an encoder's in_flight goes from 1 to {} pictures, and {} was asked",
                                most_in_flight, options.in_flight),
                });
            }

            auto b_frames = 0U;
            if constexpr (requires { settings.b_frames; }) {
                b_frames = settings.b_frames;
                if (b_frames > CodecType::most_b_frames) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        std::format("{}'s b_frames goes from 0 to {}, and {} was asked", CodecType::name(),
                                    CodecType::most_b_frames, b_frames),
                    });
                }
            }
            if (b_frames >= options.in_flight) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format(
                        "{}'s b_frames goes from 0 to {}, one fewer than the encoder's in_flight of {}, "
                        "and {} was asked",
                        CodecType::name(), options.in_flight - 1, options.in_flight, b_frames),
                });
            }

            const auto extent = VkExtent2D{.width = options.width, .height = options.height};
            return detail::encode_shape<CodecType>{
                .codec = encode_chains<CodecType>::profile(options.format),
                .format = options.format,
                .extent = extent,
                .level = [rate = options.rate, bitrate = settings.bitrate](VkExtent2D coded)
                    -> std::optional<typename detail::encode_codec<CodecType>::level> {
                    return encode_chains<CodecType>::level(coded, rate, bitrate);
                },
                .bitrate = settings.bitrate,
                .b_frames = b_frames,
                .in_flight = options.in_flight,
            };
        }

    } // namespace

    struct detail::texture_pipelines {
        gpu::vk::device device;
        std::mutex mutex;
        std::optional<gpu::vk::set_layout> layout;
        std::vector<std::pair<gpu::vk::format, gpu::vk::graphics_pipeline>> made;
    };

    frame::frame(std::shared_ptr<const gpu::vk::image> picture,
                 std::shared_ptr<detail::texture_pipelines> pipelines, const media::frame_info& info,
                 media::orientation orientation, media::ticks time, std::optional<media::ticks> duration,
                 gpu::vk::ticket ticket) noexcept
        : m_picture(std::move(picture)), m_pipelines(std::move(pipelines)), m_info(info),
          m_orientation(orientation), m_time(time), m_duration(duration), m_ticket(ticket) {}

    auto frame::info() const noexcept -> const media::frame_info& {
        return m_info;
    }

    auto frame::orientation() const noexcept -> media::orientation {
        return m_orientation;
    }

    auto frame::time() const noexcept -> media::ticks {
        return m_time;
    }

    auto frame::duration() const noexcept -> std::optional<media::ticks> {
        return m_duration;
    }

    auto frame::image() const noexcept -> const gpu::vk::image& {
        return *m_picture;
    }

    auto frame::ticket() const noexcept -> gpu::vk::ticket {
        return m_ticket;
    }

    template <typename CodecType> struct detail::codec_decoder<CodecType>::state {
        struct held {
            std::shared_ptr<gpu::vk::image> picture;
            std::optional<gpu::vk::ticket> ticket;
            media::ticks time;
            std::optional<media::ticks> duration;
        };

        struct shown {
            std::shared_ptr<gpu::vk::image> picture;
            media::frame_info info;
            std::optional<gpu::vk::ticket> ticket;
            media::ticks time;
            std::optional<media::ticks> duration;
        };

        gpu::vk::device device;
        std::string name;
        media::frame_info frames;
        media::orientation orientation;
        std::shared_ptr<detail::texture_pipelines> pipelines;
        typename CodecType::decoder front;
        std::optional<detail::video_session<CodecType>> session;
        std::vector<detail::video_session<CodecType>> retired;
        std::deque<gpu::vk::ticket> running;
        std::vector<std::optional<held>> slots;

        auto forget() noexcept -> void {
            std::ranges::fill(slots, std::nullopt);
            if (session) {
                session->restart();
            }
        }

        auto ready() -> std::expected<void, rei::error> {
            const auto shape = chains<CodecType>::shape(front, frames);
            if (!session || !session->fits(shape)) {
                auto made = detail::video_session<CodecType>::make(device, shape, name);
                if (!made) {
                    return std::unexpected(std::move(made).error());
                }

                if (session) {
                    retired.push_back(*std::move(session));
                }
                session = *std::move(made);
                slots.resize(std::max<std::size_t>(slots.size(), shape.slots));
            }

            const auto chain = typename chains<CodecType>::parameter_chain{*front.sequence()};
            return session->parameters(chain.info);
        }

        auto bound() -> std::expected<void, rei::error> {
            while (!running.empty() && device.done(running.front())) {
                running.pop_front();
            }
            if (running.size() < most_running) {
                return {};
            }

            return device.wait(running.front()).transform([&] -> void { running.pop_front(); });
        }

        auto frames_of(std::span<const shown> outputs, std::optional<gpu::vk::ticket> submitted)
            -> std::vector<vk::frame> {
            return outputs | std::views::transform([&](const shown& out) -> vk::frame {
                       const auto decoded = out.ticket ? *out.ticket : submitted.value_or(gpu::vk::ticket{});
                       return vk::frame{
                           out.picture, pipelines, out.info, orientation, out.time, out.duration, decoded,
                       };
                   }) |
                   std::ranges::to<std::vector>();
        }
    };

    template <typename CodecType>
    detail::codec_decoder<CodecType>::codec_decoder(std::unique_ptr<codec_decoder::state> state) noexcept
        : m_state(std::move(state)) {}

    template <typename CodecType>
    detail::codec_decoder<CodecType>::codec_decoder(codec_decoder&& other) noexcept = default;

    template <typename CodecType>
    auto detail::codec_decoder<CodecType>::operator=(codec_decoder&& other) noexcept
        -> codec_decoder& = default;

    template <typename CodecType> detail::codec_decoder<CodecType>::~codec_decoder() = default;

    template <typename CodecType>
    auto detail::codec_decoder<CodecType>::supports(const gpu::vk::device& device,
                                                    const media::video_stream& stream)
        -> std::expected<void, rei::error> {
        static_assert(detail::session_codec<CodecType>);

        return CodecType::decoder::make(stream).and_then(
            [&](const typename CodecType::decoder& front) -> std::expected<void, rei::error> {
                return detail::video_session<CodecType>::check(
                    device, chains<CodecType>::shape(front, stream.frames));
            });
    }

    template <typename CodecType>
    auto detail::codec_decoder<CodecType>::make(const gpu::vk::device& device,
                                                const media::video_stream& stream,
                                                const vk::video_decoder_options& options)
        -> std::expected<codec_decoder, rei::error> {
        auto front = CodecType::decoder::make(stream);
        if (!front) {
            return std::unexpected(std::move(front).error());
        }

        auto made = std::make_unique<codec_decoder::state>(codec_decoder::state{
            .device = device,
            .name = options.name.empty() ? std::string{CodecType::name()} : options.name,
            .frames = stream.frames,
            .orientation = stream.orientation,
            .pipelines = std::make_shared<detail::texture_pipelines>(device),
            .front = *std::move(front),
            .session = std::nullopt,
            .retired = {},
            .running = {},
            .slots = {},
        });

        auto& self = *made;
        const auto readied = self.front.sequence()
                                 ? self.ready()
                                 : detail::video_session<CodecType>::check(
                                       device, chains<CodecType>::shape(self.front, self.frames));
        if (!readied) {
            return std::unexpected(readied.error());
        }

        return codec_decoder{std::move(made)};
    }

    template <typename CodecType>
    auto detail::codec_decoder<CodecType>::decode(const media::packet& packet)
        -> std::expected<std::vector<vk::frame>, rei::error> {
        using chain_type = typename chains<CodecType>::picture_chain;
        using held = typename state::held;
        using shown = typename state::shown;

        auto& self = *m_state;
        std::erase_if(self.retired,
                      [](const detail::video_session<CodecType>& old) -> bool { return old.idle(); });

        auto pictures = self.front.decode(packet);
        if (!pictures) {
            self.forget();
            return std::unexpected(std::move(pictures).error());
        }
        if (pictures->empty()) {
            return std::vector<vk::frame>{};
        }

        const auto failed = [&](rei::error error) -> std::unexpected<rei::error> {
            self.front.reset();
            self.forget();
            return std::unexpected(std::move(error));
        };

        if (!self.session || pictures->front().new_sequence) {
            if (auto readied = self.ready(); !readied) {
                if (self.session) {
                    self.retired.push_back(*std::move(self.session));
                    self.session.reset();
                }

                return failed(std::move(readied).error());
            }
        }

        auto slots = self.slots;
        auto steps = std::vector<detail::decode_step<CodecType>>{};
        auto described = std::vector<std::unique_ptr<chain_type>>{};
        auto outputs = std::vector<shown>{};
        for (const auto& picture : *pictures) {
            if (picture.slot >= slots.size()) {
                return failed(rei::error{
                    media::error_code::invalid_data,
                    std::format("a picture goes into slot {}, and the decoder has {}", picture.slot,
                                slots.size()),
                });
            }

            if (picture.decode) {
                auto output = self.session->output();
                if (!output) {
                    return failed(std::move(output).error());
                }
                auto chain = chains<CodecType>::describe(picture, self.front, packet);
                if (!chain) {
                    return failed(std::move(chain).error());
                }

                steps.push_back({
                    .output = *output,
                    .slot = picture.slot,
                    .extent = (*chain)->extent,
                    .setup = (*chain)->setup,
                    .references = (*chain)->references,
                    .codec = (*chain)->picture,
                });
                described.push_back(*std::move(chain));
                slots[picture.slot] = held{
                    .picture = *std::move(output),
                    .ticket = std::nullopt,
                    .time = packet.time,
                    .duration = packet.duration,
                };
            } else if (!slots[picture.slot]) {
                return failed(rei::error{
                    media::error_code::invalid_data,
                    std::format("a picture in slot {} is shown, and that slot holds none", picture.slot),
                });
            }

            if (picture.shown) {
                const auto& kept = *slots[picture.slot];
                const auto reordered = chains<CodecType>::reordered;
                outputs.push_back({
                    .picture = kept.picture,
                    .info = picture.frame,
                    .ticket = kept.ticket,
                    .time = reordered ? kept.time : packet.time,
                    .duration = reordered ? kept.duration : packet.duration,
                });
            }
        }

        auto ticket = std::optional<gpu::vk::ticket>{};
        if (!steps.empty()) {
            if (auto bounded = self.bound(); !bounded) {
                return failed(std::move(bounded).error());
            }

            auto submitted = self.session->decode(chains<CodecType>::bitstream(packet, described), steps);
            if (!submitted) {
                return failed(std::move(submitted).error());
            }

            ticket = *submitted;
            self.running.push_back(*submitted);
            for (auto& kept : slots) {
                if (kept && !kept->ticket) {
                    kept->ticket = ticket;
                }
            }
        }
        self.slots = std::move(slots);

        return self.frames_of(outputs, ticket);
    }

    template <typename CodecType>
    auto detail::codec_decoder<CodecType>::flush() -> std::expected<std::vector<vk::frame>, rei::error> {
        using shown = typename state::shown;

        auto& self = *m_state;
        if constexpr (requires { self.front.flush(); }) {
            auto outputs = std::vector<shown>{};
            for (const auto& picture : self.front.flush()) {
                if (picture.slot >= self.slots.size() || !self.slots[picture.slot]) {
                    self.forget();
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("a picture in slot {} is shown, and that slot holds none", picture.slot),
                    });
                }

                const auto& kept = *self.slots[picture.slot];
                outputs.push_back({
                    .picture = kept.picture,
                    .info = picture.frame,
                    .ticket = kept.ticket,
                    .time = kept.time,
                    .duration = kept.duration,
                });
            }

            auto frames = self.frames_of(outputs, std::nullopt);
            self.forget();
            return frames;
        } else {
            return std::vector<vk::frame>{};
        }
    }

    template <typename CodecType> auto detail::codec_decoder<CodecType>::reset() noexcept -> void {
        m_state->front.reset();
        m_state->forget();
    }

    template class detail::codec_decoder<media::av1>;
    template class detail::codec_decoder<media::h264>;
    template class detail::codec_decoder<media::h265>;

    auto texture(const gpu::vk::device& device, const vk::frame& frame,
                 const vk::frame_texture_options& options) -> std::expected<gpu::vk::image, rei::error> {
        namespace shaders = detail::frame_shaders;

        const auto& info = frame.info();
        const auto& picture = frame.image();
        if (frame.m_pipelines->device.handle() != device.handle()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "the frame was decoded on another device than the one asked to make its texture",
            });
        }
        if (auto fits = fits_picture(frame); !fits) {
            return std::unexpected(std::move(fits).error());
        }

        const auto orientation = options.orient ? frame.orientation() : media::orientation::upright;
        const auto turned =
            orientation == media::orientation::transposed || orientation == media::orientation::rotated_90 ||
            orientation == media::orientation::transversed || orientation == media::orientation::rotated_270;
        const auto planes = media::detail::yuv_planes(info);
        const auto shown = media::image_info{
            .width = turned ? info.height : info.width,
            .height = turned ? info.width : info.height,
            .format = planes.depth > 8 ? media::pixel_format::rgba16 : media::pixel_format::rgba8,
            .color = info.color,
        };
        const auto chosen = detail::format_for(shown, options.format);
        if (!chosen) {
            return std::unexpected(chosen.error());
        }

        auto made =
            gpu::vk::image::make(device, {
                                             .format = chosen->format,
                                             .extent = {.width = shown.width, .height = shown.height},
                                             .usage = options.usage | gpu::vk::image_usage::color_attachment |
                                                      gpu::vk::image_usage::transfer_src,
                                             .name = options.name,
                                         });
        if (!made) {
            return made;
        }

        const auto pipeline = [&] -> std::expected<gpu::vk::graphics_pipeline, rei::error> {
            auto& cache = *frame.m_pipelines;
            const auto lock = std::scoped_lock{cache.mutex};

            const auto found = std::ranges::find(
                cache.made, chosen->format, &std::pair<gpu::vk::format, gpu::vk::graphics_pipeline>::first);
            if (found != cache.made.end()) {
                return found->second;
            }

            if (!cache.layout) {
                auto layout = gpu::vk::set_layout::make(device, {
                                                                    .bindings = shaders::set_0::bindings(),
                                                                    .pushed = true,
                                                                    .name = "frame planes",
                                                                });
                if (!layout) {
                    return std::unexpected(std::move(layout).error());
                }

                cache.layout = *std::move(layout);
            }

            const auto vertex = shaders::vertex();
            const auto fragment = shaders::fragment();
            if (!vertex || !fragment) {
                return std::unexpected(vertex ? fragment.error() : vertex.error());
            }

            return gpu::vk::graphics_pipeline::make(device,
                                                    {
                                                        .vertex = *vertex,
                                                        .fragment = *fragment,
                                                        .color = {{.format = chosen->format}},
                                                        .sets = {*cache.layout},
                                                        .push_constant_size = sizeof(shaders::constants),
                                                        .name = "frame to texture",
                                                    })
                .transform([&](gpu::vk::graphics_pipeline made) -> gpu::vk::graphics_pipeline {
                    return cache.made.emplace_back(chosen->format, std::move(made)).second;
                });
        }();
        if (!pipeline) {
            return std::unexpected(pipeline.error());
        }

        const auto wide = planes.high_bits;
        const auto luma = gpu::vk::image_view::make(
            picture, {.plane = 0, .format = wide ? std::optional{gpu::vk::format::r16_unorm} : std::nullopt});
        if (!luma) {
            return std::unexpected(luma.error());
        }
        const auto chroma = gpu::vk::image_view::make(
            picture,
            {.plane = 1, .format = wide ? std::optional{gpu::vk::format::r16g16_unorm} : std::nullopt});
        if (!chroma) {
            return std::unexpected(chroma.error());
        }

        const auto weights = yuv::coefficients_of(planes);
        const auto output = media::detail::layout_of(chosen->storage);
        const auto constants = shaders::constants{
            .luma_scale = weights.luma_scale,
            .luma_offset = weights.luma_offset,
            .red_luma = weights.red_luma,
            .red_chroma = weights.red_chroma,
            .red_offset = weights.red_offset,
            .green_blue = weights.green_blue,
            .green_red = weights.green_red,
            .green_offset = weights.green_offset,
            .blue_luma = weights.blue_luma,
            .blue_chroma = weights.blue_chroma,
            .blue_offset = weights.blue_offset,
            .sample_top = wide ? 65535.0f : 255.0f,
            .top = output.sample_bytes == 2 ? 65535.0f : 255.0f,
            .width = info.width,
            .height = info.height,
            .orientation = std::to_underlying(orientation),
            .gray = output.color ? 0U : 1U,
            .encodes = chosen->format == gpu::vk::format::r8g8b8a8_srgb ||
                               chosen->format == gpu::vk::format::b8g8r8a8_srgb
                           ? 1U
                           : 0U,
            .across = std::to_underlying(planes.across),
            .down = std::to_underlying(planes.down),
        };

        const auto queue = device.queue();
        auto commands = queue.record("frame texture");
        commands.take(picture);
        {
            auto pass = commands.render({.color = {{.target = *made, .load = gpu::vk::load_op::dont_care}}});
            pass.bind(*pipeline);
            pass.push_descriptors(shaders::set_0{.luma = *luma, .chroma = *chroma});
            pass.push_constants(constants);
            pass.draw({.vertices = 3});
        }

        return queue.submit(std::move(commands), {frame.ticket()})
            .transform([&](gpu::vk::ticket) -> gpu::vk::image { return *std::move(made); });
    }

    auto read(const gpu::vk::device& device, const vk::frame& frame)
        -> std::expected<media::frame, rei::error> {
        const auto& info = frame.info();
        const auto& image = frame.image();
        const auto extent = image.extent();
        const auto sample = info.format == media::frame_format::nv12 ? 1uz : 2uz;
        if (auto fits = fits_picture(frame); !fits) {
            return std::unexpected(std::move(fits).error());
        }

        const auto luma_row = std::size_t{extent.width} * sample;
        const auto luma_size = luma_row * extent.height;
        const auto chroma_size = luma_row * (extent.height / 2);
        auto buffer = gpu::vk::buffer::make(device, {
                                                        .size = luma_size + chroma_size,
                                                        .usage = gpu::vk::buffer_usage::transfer_dst,
                                                        .host = gpu::vk::host_access::read_write,
                                                        .name = "frame readback",
                                                    });
        if (!buffer) {
            return std::unexpected(std::move(buffer).error());
        }

        const auto queue = device.queue();
        auto commands = queue.record("read frame");
        commands.take(image);
        commands.copy(image, *buffer, {.plane = 0});
        commands.copy(image, *buffer, {.plane = 1, .buffer_offset = luma_size});

        const auto ticket = queue.submit(std::move(commands), {frame.ticket()});
        if (!ticket) {
            return std::unexpected(ticket.error());
        }
        if (auto waited = device.wait(*ticket); !waited) {
            return std::unexpected(std::move(waited).error());
        }

        auto made = media::frame::make(info, frame.time(), frame.orientation());
        if (!made) {
            return made;
        }

        const auto copy_plane = [&](std::uint64_t offset, std::span<std::byte> target,
                                    std::size_t stride) -> std::expected<void, rei::error> {
            if (stride == luma_row) {
                return buffer->read(target, offset);
            }

            for (auto row = 0uz; row < target.size() / stride; row++) {
                if (auto fetched =
                        buffer->read(target.subspan(row * stride, stride), offset + (row * luma_row));
                    !fetched) {
                    return fetched;
                }
            }

            return {};
        };

        const auto bytes = made->bytes();
        const auto luma = made->luma();
        const auto chroma = made->chroma();
        if (auto copied = copy_plane(0, bytes.first(luma.data.size()), luma.stride); !copied) {
            return std::unexpected(std::move(copied).error());
        }
        if (auto copied = copy_plane(luma_size, bytes.subspan(luma.data.size()), chroma.stride); !copied) {
            return std::unexpected(std::move(copied).error());
        }

        return made;
    }

    auto detail::stated_rate(vk::frame_rate asked, std::uint64_t repeated, bool key) noexcept
        -> vk::frame_rate {
        static_assert(buffer_milliseconds <= 1000);

        if (key) {
            return asked;
        }

        const auto buffered = (std::uint64_t{asked.numerator} * buffer_milliseconds) /
                              (std::uint64_t{asked.denominator} * 1000);
        const auto ticks = std::min(repeated + 1, std::max(buffered, std::uint64_t{1}));
        return vk::frame_rate{
            .numerator = asked.numerator,
            .denominator = static_cast<std::uint32_t>(asked.denominator * ticks),
        };
    }

    template <media::video_codec CodecType> struct basic_video_encoder<CodecType>::state {
        using plan_type = typename CodecType::plan;
        using setup_type = decltype(plan_type::setup);
        using chains = encode_chains<CodecType>;

        struct job {
            plan_type plan;
            std::size_t output;
            gpu::vk::ticket ticket;
            bool dropped;
            std::vector<media::packet> repeats;
        };

        gpu::vk::device device;
        VkExtent2D extent;
        typename CodecType::encoder front;
        detail::encode_session<CodecType> session;
        detail::picture_pass pass;
        std::unique_ptr<typename chains::rate_chain> rate;
        vk::frame_rate tick_rate;
        std::optional<std::uint32_t> quantizer;
        std::string name;
        std::array<setup_type, 3> slots{};
        std::deque<job> running{};
        std::vector<std::size_t> held{};
        std::vector<media::packet> ready{};
        std::vector<gpu::vk::image> pixels{};
        std::optional<gpu::vk::image> planes{};
        std::uint64_t repeated{};

        [[nodiscard]] auto free() const -> std::optional<std::size_t> {
            return detail::free_output(
                session.outputs(),
                running | std::views::transform(&job::output) | std::ranges::to<std::vector>(), held);
        }

        [[nodiscard]] auto fits(const media::frame_info& info, media::orientation orientation) const
            -> std::expected<void, rei::error> {
            const auto& frames = front.stream().frames;
            if (info.format != frames.format) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the frame has {} bits a sample, and the encoder takes {}-bit {} frames",
                                kind_of(info.format).bits, kind_of(frames.format).bits,
                                kind_of(frames.format).name),
                });
            }
            if (info.width != extent.width || info.height != extent.height) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the frame is {}x{}, and the encoder's frames are {}x{}", info.width,
                                info.height, extent.width, extent.height),
                });
            }

            const auto primaries = info.color.primaries;
            const auto transfer = info.color.transfer;
            if ((info.matrix != frames.matrix && info.matrix != media::matrix::unspecified) ||
                (primaries != frames.color.primaries && primaries != media::primaries::unspecified) ||
                (transfer != frames.color.transfer && transfer != media::transfer::unspecified) ||
                info.range != frames.range) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format(
                        "the frame is tagged matrix {}, primaries {} and transfer {} in H.273's numbers "
                        "and {} range, and the encoder's stream is matrix {}, primaries {} and transfer {} "
                        "and limited range: it takes a frame tagged so or untagged (2), unconverted, so "
                        "convert the frame first",
                        std::to_underlying(info.matrix), std::to_underlying(primaries),
                        std::to_underlying(transfer), info.range == media::range::full ? "full" : "limited",
                        std::to_underlying(frames.matrix), std::to_underlying(frames.color.primaries),
                        std::to_underlying(frames.color.transfer)),
                });
            }
            const auto left = frames.siting == media::chroma_siting::left;
            if (info.siting == media::chroma_siting::unspecified && !left) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format(
                        "the frame doesn't say where its chroma sits, which rei takes as left, and the "
                        "encoder's stream sites it {}: say the siting the frame has, or resample the "
                        "frame's chroma first",
                        name_of(frames.siting)),
                });
            }
            if (info.siting != frames.siting && info.siting != media::chroma_siting::unspecified) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the frame's chroma is sited {}, and the encoder's stream sites it {}: it "
                                "takes a frame sited so{}, unconverted, so resample the frame's chroma first",
                                name_of(info.siting), name_of(frames.siting), left ? " or unspecified" : ""),
                });
            }
            if (orientation != media::orientation::upright) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the frame is shown turned, orientation {}, and the encoder's stream is "
                                "upright: turn the frame first",
                                std::to_underlying(orientation)),
                });
            }

            return {};
        }

        auto finish() -> std::expected<void, rei::error> {
            auto done = std::move(running.front());
            running.pop_front();

            auto made =
                session.read(done.output)
                    .and_then(
                        [&](const std::vector<std::byte>& coded) -> std::expected<media::packet, rei::error> {
                            return front.packet(coded, done.plan);
                        });
            if (!made) {
                auto lost = done.repeats.size() + held.size();
                for (auto& later : running) {
                    later.dropped = true;
                    lost += 1 + later.repeats.size();
                }
                held.clear();
                front.reset();
                return std::unexpected(rei::error{
                    made.error().code(),
                    std::format(
                        "the frame at time {} wasn't encoded, and the {} after it are lost with it: {}",
                        done.plan.time, lost, made.error().detail()),
                    made.error().location(),
                });
            }

            ready.push_back(*std::move(made));
            ready.append_range(std::move(done.repeats));
            return {};
        }

        auto code(const std::vector<plan_type>& plans) -> std::expected<void, rei::error> {
            auto times = plans | std::views::transform(&plan_type::time) | std::ranges::to<std::vector>();
            std::ranges::sort(times);
            for (auto i = 0uz; i < plans.size(); i++) {
                const auto& plan = plans[i];
                const auto shown = std::ranges::lower_bound(times, plan.time) - times.begin();
                const auto output = held[static_cast<std::size_t>(shown)];
                const auto chain = typename chains::picture_chain{plan, quantizer, slots};
                const auto step = detail::encode_step<CodecType>{
                    .output = output,
                    .slot = plan.slot,
                    .setup = chain.setup,
                    .references = chain.references,
                    .codec = chain.picture,
                };
                auto layer = rate->layer;
                auto restated = rate->info;
                auto changed = false;
                if constexpr (media::repeating_codec<CodecType>) {
                    if (rate->info.layerCount > 0) {
                        const auto wanted = detail::stated_rate(tick_rate, repeated, plan.key);
                        changed = wanted.numerator != layer.frameRateNumerator ||
                                  wanted.denominator != layer.frameRateDenominator;
                        layer.frameRateNumerator = wanted.numerator;
                        layer.frameRateDenominator = wanted.denominator;
                        restated.pLayers = &layer;
                    }
                }
                const auto ticket = session.encode(
                    step, rate->info, changed ? std::optional{std::cref(restated)} : std::nullopt);
                if (!ticket) {
                    const auto lost = plans.size() - i - 1;
                    held.clear();
                    front.reset();
                    if (lost == 0) {
                        return std::unexpected(ticket.error());
                    }
                    return std::unexpected(rei::error{
                        ticket.error().code(),
                        std::format(
                            "the picture at time {} wasn't encoded, and the {} planned after it are lost "
                            "with it: {}",
                            plan.time, lost, ticket.error().detail()),
                        ticket.error().location(),
                    });
                }

                rate->layer = layer;
                repeated = 0;
                slots[plan.slot] = plan.setup;
                running.push_back(job{
                    .plan = plan,
                    .output = output,
                    .ticket = *ticket,
                    .dropped = false,
                    .repeats = {},
                });
            }

            if (!plans.empty()) {
                held.clear();
            }
            return {};
        }

        auto encode(std::size_t output, bool key) -> std::expected<std::vector<media::packet>, rei::error> {
            held.push_back(output);
            auto plans = std::vector<plan_type>{};
            if constexpr (reordering<CodecType>) {
                plans = front.plan(key);
            } else {
                plans = {front.plan(key)};
            }
            if (auto coded = code(plans); !coded) {
                return std::unexpected(std::move(coded).error());
            }

            return std::exchange(ready, {});
        }

        auto collect(wait_for until) -> std::expected<void, rei::error> {
            while (!running.empty()) {
                const auto& oldest = running.front();
                if (!device.done(oldest.ticket)) {
                    if (until == wait_for::nothing || (until == wait_for::an_output && free())) {
                        break;
                    }
                    if (auto waited = device.wait(oldest.ticket); !waited) {
                        return waited;
                    }
                }
                if (oldest.dropped) {
                    running.pop_front();
                    continue;
                }
                if (auto finished = finish(); !finished) {
                    return finished;
                }
            }

            return {};
        }

        auto copy(const gpu::vk::image& image, gpu::vk::ticket after, bool key)
            -> std::expected<std::vector<media::packet>, rei::error> {
            if (auto collected = collect(wait_for::an_output); !collected) {
                return std::unexpected(std::move(collected).error());
            }

            const auto output = *free();
            const auto& input = session.input(output);
            const auto graphics = device.queue();
            auto commands = graphics.record(std::format("frame {}", name));
            commands.take(image);
            if (auto copied = pass.copy(commands, image, extent, input); !copied) {
                return std::unexpected(std::move(copied).error());
            }
            commands.release(input.image, *device.video_encode_queue());
            if (auto copied = graphics.submit(std::move(commands), {after}); !copied) {
                return std::unexpected(std::move(copied).error());
            }

            return encode(output, key);
        }
    };

    template <media::video_codec CodecType>
    basic_video_encoder<CodecType>::basic_video_encoder(
        std::unique_ptr<basic_video_encoder::state> state) noexcept
        : m_state(std::move(state)) {}

    template <media::video_codec CodecType>
    basic_video_encoder<CodecType>::basic_video_encoder(basic_video_encoder&& other) noexcept = default;

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::operator=(basic_video_encoder&& other) noexcept
        -> basic_video_encoder& = default;

    template <media::video_codec CodecType> basic_video_encoder<CodecType>::~basic_video_encoder() = default;

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::supports(const gpu::vk::device& device,
                                                  const vk::video_encoder_options& options,
                                                  const CodecType& settings)
        -> std::expected<void, rei::error> {
        return encode_shape_of(options, settings)
            .and_then([&](const detail::encode_shape<CodecType>& shape) -> std::expected<void, rei::error> {
                return detail::encode_session<CodecType>::check(device, shape);
            });
    }

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::make(const gpu::vk::device& device,
                                              const vk::video_encoder_options& options,
                                              const CodecType& settings)
        -> std::expected<basic_video_encoder, rei::error> {
        using chains = encode_chains<CodecType>;

        const auto shape = encode_shape_of(options, settings);
        if (!shape) {
            return std::unexpected(shape.error());
        }

        const auto extent = shape->extent;
        const auto name = options.name.empty() ? std::string{CodecType::name()} : options.name;
        auto session = detail::encode_session<CodecType>::make(device, *shape, name);
        if (!session) {
            return std::unexpected(std::move(session).error());
        }

        const auto requested = typename chains::parameter_chain{extent, session->coded(), session->level(),
                                                                options, shape->b_frames};
        const auto header = session->parameters(requested.info);
        if (!header) {
            return std::unexpected(header.error());
        }

        const auto divisor = std::gcd(options.rate.numerator, options.rate.denominator);
        const auto tick = media::time_base{
            .numerator = options.rate.denominator / divisor,
            .denominator = options.rate.numerator / divisor,
        };
        auto front = [&] -> std::expected<typename CodecType::encoder, rei::error> {
            if constexpr (takes_records<CodecType>) {
                return CodecType::encoder::make(settings, *header, tick, options.mastering,
                                                options.light_level);
            } else {
                return CodecType::encoder::make(settings, *header, tick);
            }
        }();
        if (!front) {
            return std::unexpected(std::move(front).error());
        }

        const auto& frames = front->stream().frames;
        const auto matrix = matrix_of(options);
        if (frames.width != options.width || frames.height != options.height) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("'{}' codes {} frames of {}x{} where {}x{} was asked", device.physical().name,
                            CodecType::name(), frames.width, frames.height, options.width, options.height),
            });
        }
        if (frames.format != options.format || frames.color != options.color || frames.matrix != matrix ||
            frames.range != media::range::limited) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format(
                    "'{}' codes {} frames as {} with primaries {}, transfer {} and matrix {} in H.273's "
                    "numbers and {} range, where {} with primaries {}, transfer {} and matrix {} and "
                    "limited range was asked",
                    device.physical().name, CodecType::name(), kind_of(frames.format).name,
                    std::to_underlying(frames.color.primaries), std::to_underlying(frames.color.transfer),
                    std::to_underlying(frames.matrix),
                    frames.range == media::range::full ? "full" : "limited", kind_of(options.format).name,
                    std::to_underlying(options.color.primaries), std::to_underlying(options.color.transfer),
                    std::to_underlying(matrix)),
            });
        }
        if (frames.siting != options.siting) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("'{}' codes {} frames with their chroma sited {}, where {} was asked",
                            device.physical().name, CodecType::name(), name_of(frames.siting),
                            name_of(options.siting)),
            });
        }

        auto pass = detail::picture_pass::make(device, options.format, matrix, options.siting);
        if (!pass) {
            return std::unexpected(std::move(pass).error());
        }

        const auto quantizer = chains::quantizer(*front, session->capabilities());
        auto rate = std::make_unique<typename chains::rate_chain>(
            settings.bitrate, session->most_bitrate(), options.rate, front->interval(), shape->b_frames);

        return basic_video_encoder{
            std::make_unique<basic_video_encoder::state>(basic_video_encoder::state{
                .device = device,
                .extent = extent,
                .front = *std::move(front),
                .session = *std::move(session),
                .pass = *std::move(pass),
                .rate = std::move(rate),
                .tick_rate = options.rate,
                .quantizer = quantizer,
                .name = name,
            }),
        };
    }

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::stream() const noexcept -> const media::video_stream& {
        return m_state->front.stream();
    }

    template <media::video_codec CodecType> auto basic_video_encoder<CodecType>::busy() const -> bool {
        const auto& self = *m_state;
        return !self.free() && !self.device.done(self.running.front().ticket);
    }

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::encode(const gpu::vk::image& picture,
                                                const vk::encode_options& options)
        -> std::expected<std::vector<media::packet>, rei::error> {
        auto& self = *m_state;
        const auto size = picture.extent();
        if (size.width != self.extent.width || size.height != self.extent.height) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the picture is {}x{}, and the encoder's frames are {}x{}", size.width,
                            size.height, self.extent.width, self.extent.height),
            });
        }
        if (auto collected = self.collect(wait_for::an_output); !collected) {
            return std::unexpected(std::move(collected).error());
        }

        const auto output = *self.free();
        const auto& input = self.session.input(output);
        const auto graphics = self.device.queue();
        auto commands = graphics.record(std::format("picture {}", self.name));
        if (auto recorded = self.pass.record(commands, picture, input); !recorded) {
            return std::unexpected(std::move(recorded).error());
        }
        commands.release(input.image, *self.device.video_encode_queue());
        if (auto converted = graphics.submit(std::move(commands)); !converted) {
            return std::unexpected(std::move(converted).error());
        }

        return self.encode(output, options.key);
    }

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::encode(const vk::frame& picture, const vk::encode_options& options)
        -> std::expected<std::vector<media::packet>, rei::error> {
        auto& self = *m_state;
        if (picture.m_pipelines->device.handle() != self.device.handle()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "the frame was decoded on another device than the encoder's",
            });
        }
        if (auto fits = self.fits(picture.info(), picture.orientation()); !fits) {
            return std::unexpected(std::move(fits).error());
        }
        if (auto fits = fits_picture(picture); !fits) {
            return std::unexpected(std::move(fits).error());
        }

        return self.copy(picture.image(), picture.ticket(), options.key);
    }

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::encode(const media::image& picture,
                                                const vk::encode_options& options)
        -> std::expected<std::vector<media::packet>, rei::error> {
        auto& self = *m_state;
        const auto& frames = self.front.stream().frames;
        const auto taken = std::ranges::find_if(taken_formats, [&](const taken_format& format) -> bool {
            return format.pixels == picture.format() && format.frames == frames.format;
        });
        if (taken == taken_formats.end()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "the image is in pixel format {}, and the encoder takes {} images: convert it first",
                    std::to_underlying(picture.format()),
                    taken_formats | std::views::filter([&](const taken_format& format) -> bool {
                        return format.frames == frames.format;
                    }) | std::views::transform(&taken_format::name) |
                        std::views::join_with(std::string_view{" or "}) | std::ranges::to<std::string>()),
            });
        }

        const auto wanted = frames.format == media::frame_format::nv12 ? media::srgb : frames.color;
        if (picture.color() != wanted) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the image's colour is primaries {} and transfer {} in H.273's numbers, and the "
                            "encoder takes images of primaries {} and transfer {}: convert it first",
                            std::to_underlying(picture.color().primaries),
                            std::to_underlying(picture.color().transfer),
                            std::to_underlying(wanted.primaries), std::to_underlying(wanted.transfer)),
            });
        }
        if (picture.width() != self.extent.width || picture.height() != self.extent.height) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the image is {}x{}, and the encoder's frames are {}x{}", picture.width(),
                            picture.height(), self.extent.width, self.extent.height),
            });
        }

        auto pixels = std::ranges::find(self.pixels, taken->format, &gpu::vk::image::format);
        if (pixels == self.pixels.end()) {
            auto made = gpu::vk::image::make(
                self.device, {
                                 .format = taken->format,
                                 .extent = {.width = self.extent.width, .height = self.extent.height},
                                 .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                                 .name = std::format("{} {} pixels", self.name, taken->name),
                             });
            if (!made) {
                return std::unexpected(std::move(made).error());
            }
            self.pixels.push_back(*std::move(made));
            pixels = std::prev(self.pixels.end());
        }

        const auto graphics = self.device.queue();
        auto commands = graphics.record(std::format("pixels {}", self.name));
        commands.upload(*pixels, picture.bytes());
        if (auto uploaded = graphics.submit(std::move(commands)); !uploaded) {
            return std::unexpected(std::move(uploaded).error());
        }

        return encode(*pixels, options);
    }

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::encode(const media::frame& picture,
                                                const vk::encode_options& options)
        -> std::expected<std::vector<media::packet>, rei::error> {
        auto& self = *m_state;
        if (auto fits = self.fits(picture.info(), picture.orientation()); !fits) {
            return std::unexpected(std::move(fits).error());
        }

        if (!self.planes) {
            const auto deep = self.front.stream().frames.format == media::frame_format::p010;
            auto made = gpu::vk::image::make(
                self.device, {
                                 .format = deep ? gpu::vk::format::g10x6_b10x6r10x6_2plane_420_unorm_3pack16
                                                : gpu::vk::format::g8_b8r8_2plane_420_unorm,
                                 .extent = {.width = self.extent.width, .height = self.extent.height},
                                 .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                                 .name = std::format("{} planes", self.name),
                             });
            if (!made) {
                return std::unexpected(std::move(made).error());
            }
            self.planes = *std::move(made);
        }

        const auto graphics = self.device.queue();
        auto commands = graphics.record(std::format("planes {}", self.name));
        commands.upload(*self.planes, picture.luma().data, {.plane = 0});
        commands.upload(*self.planes, picture.chroma().data, {.plane = 1});
        const auto uploaded = graphics.submit(std::move(commands));
        if (!uploaded) {
            return std::unexpected(uploaded.error());
        }

        return self.copy(*self.planes, *uploaded, options.key);
    }

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::repeat() -> std::expected<std::vector<media::packet>, rei::error>
        requires media::repeating_codec<CodecType>
    {
        auto& self = *m_state;
        if (auto collected = self.collect(wait_for::nothing); !collected) {
            return std::unexpected(std::move(collected).error());
        }

        auto again = self.front.repeat();
        if (!again) {
            return std::unexpected(std::move(again).error());
        }
        self.repeated++;
        if (self.running.empty()) {
            self.ready.push_back(*std::move(again));
        } else {
            self.running.back().repeats.push_back(*std::move(again));
        }

        return std::exchange(self.ready, {});
    }

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::flush() -> std::expected<std::vector<media::packet>, rei::error> {
        auto& self = *m_state;
        if constexpr (reordering<CodecType>) {
            if (auto coded = self.code(self.front.flush()); !coded) {
                return std::unexpected(std::move(coded).error());
            }
        }
        if (auto collected = self.collect(wait_for::everything); !collected) {
            return std::unexpected(std::move(collected).error());
        }

        return std::exchange(self.ready, {});
    }

    template class basic_video_encoder<media::av1>;
    template class basic_video_encoder<media::h264>;
    template class basic_video_encoder<media::h265>;
} // namespace rei::media::vk
