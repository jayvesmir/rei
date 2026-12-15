#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/descriptor.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/gpu/vk/pipeline.hpp"
#include "rei/media/video/av1.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/h264.hpp"
#include "rei/media/video/h265.hpp"

namespace rei::media::vk::detail {
    template <typename CodecType>
    concept front_end =
        media::video_codec<CodecType> &&
        requires(typename CodecType::decoder& decoder, const typename CodecType::decoder& described,
                 const media::video_stream& stream, const media::packet& packet,
                 const typename CodecType::sequence& sequence, const typename CodecType::picture& picture) {
            {
                CodecType::decoder::make(stream)
            } -> std::same_as<std::expected<typename CodecType::decoder, rei::error>>;
            {
                described.sequence()
            } noexcept -> std::same_as<const std::optional<typename CodecType::sequence>&>;
            {
                decoder.decode(packet)
            } -> std::same_as<std::expected<std::vector<typename CodecType::picture>, rei::error>>;
            { decoder.reset() } noexcept -> std::same_as<void>;
            { sequence.frames } -> std::convertible_to<media::frame_info>;
            { picture.slot } -> std::convertible_to<std::uint8_t>;
            { picture.shown } -> std::convertible_to<bool>;
            { picture.new_sequence } -> std::convertible_to<bool>;
            { picture.frame } -> std::convertible_to<media::frame_info>;
            { picture.decode.has_value() } -> std::same_as<bool>;
        };

    template <typename CodecType> struct vulkan_codec;

    template <> struct vulkan_codec<media::av1> {
        using profile = VkVideoDecodeAV1ProfileInfoKHR;
        using capabilities = VkVideoDecodeAV1CapabilitiesKHR;
        using parameters = VkVideoDecodeAV1SessionParametersCreateInfoKHR;
        using picture = VkVideoDecodeAV1PictureInfoKHR;
        using slot = VkVideoDecodeAV1DpbSlotInfoKHR;
        using level = StdVideoAV1Level;

        static constexpr auto operation = VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR;
        static constexpr auto every_slot = false;
        static constexpr auto capabilities_type = VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_CAPABILITIES_KHR;
        static constexpr auto extension = std::string_view{VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME};
        static constexpr auto header = VkExtensionProperties{
            .extensionName = VK_STD_VULKAN_VIDEO_CODEC_AV1_DECODE_EXTENSION_NAME,
            .specVersion = VK_STD_VULKAN_VIDEO_CODEC_AV1_DECODE_SPEC_VERSION,
        };

        static auto max_level(const capabilities& offered) noexcept -> level { return offered.maxLevel; }

        static auto level_name(level value) -> std::string {
            const auto index = static_cast<std::uint32_t>(std::to_underlying(value));
            return std::format("{}.{}", 2 + (index / 4), index % 4);
        }

        static auto variant(const profile& wanted) noexcept -> std::string_view {
            return wanted.filmGrainSupport == VK_TRUE ? " with film grain" : "";
        }

        static auto compatible(const profile& had, const profile& wanted) noexcept -> bool {
            return had.stdProfile == wanted.stdProfile &&
                   (had.filmGrainSupport == VK_TRUE || wanted.filmGrainSupport != VK_TRUE);
        }

        static auto activates(const picture& decoded) noexcept -> bool {
            return decoded.pStdPictureInfo->refresh_frame_flags != 0;
        }
    };

    template <> struct vulkan_codec<media::h264> {
        using profile = VkVideoDecodeH264ProfileInfoKHR;
        using capabilities = VkVideoDecodeH264CapabilitiesKHR;
        using parameters = VkVideoDecodeH264SessionParametersCreateInfoKHR;
        using picture = VkVideoDecodeH264PictureInfoKHR;
        using slot = VkVideoDecodeH264DpbSlotInfoKHR;
        using level = StdVideoH264LevelIdc;

        static constexpr auto operation = VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR;
        static constexpr auto every_slot = false;
        static constexpr auto capabilities_type = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_CAPABILITIES_KHR;
        static constexpr auto extension = std::string_view{VK_KHR_VIDEO_DECODE_H264_EXTENSION_NAME};
        static constexpr auto header = VkExtensionProperties{
            .extensionName = VK_STD_VULKAN_VIDEO_CODEC_H264_DECODE_EXTENSION_NAME,
            .specVersion = VK_STD_VULKAN_VIDEO_CODEC_H264_DECODE_SPEC_VERSION,
        };

        static auto max_level(const capabilities& offered) noexcept -> level { return offered.maxLevelIdc; }

        static auto level_name(level value) -> std::string {
            constexpr auto names = std::to_array<std::string_view>({
                "1.0", "1.1", "1.2", "1.3", "2.0", "2.1", "2.2", "3.0", "3.1", "3.2",
                "4.0", "4.1", "4.2", "5.0", "5.1", "5.2", "6.0", "6.1", "6.2",
            });
            const auto index = static_cast<std::size_t>(std::to_underlying(value));
            return index < names.size() ? std::string{names[index]} : std::format("index {}", index);
        }

        static auto variant(const profile& wanted) noexcept -> std::string_view {
            switch (wanted.stdProfileIdc) {
            case STD_VIDEO_H264_PROFILE_IDC_BASELINE:
                return " in the Constrained Baseline profile";
            case STD_VIDEO_H264_PROFILE_IDC_MAIN:
                return " in the Main profile";
            default:
                return " in the High profile";
            }
        }

        static auto compatible(const profile& had, const profile& wanted) noexcept -> bool {
            return had.stdProfileIdc == wanted.stdProfileIdc && had.pictureLayout == wanted.pictureLayout;
        }

        static auto activates(const picture& decoded) noexcept -> bool {
            return decoded.pStdPictureInfo->flags.is_reference != 0;
        }
    };

    template <> struct vulkan_codec<media::h265> {
        using profile = VkVideoDecodeH265ProfileInfoKHR;
        using capabilities = VkVideoDecodeH265CapabilitiesKHR;
        using parameters = VkVideoDecodeH265SessionParametersCreateInfoKHR;
        using picture = VkVideoDecodeH265PictureInfoKHR;
        using slot = VkVideoDecodeH265DpbSlotInfoKHR;
        using level = StdVideoH265LevelIdc;

        static constexpr auto operation = VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR;
        static constexpr auto every_slot = true;
        static constexpr auto capabilities_type = VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_CAPABILITIES_KHR;
        static constexpr auto extension = std::string_view{VK_KHR_VIDEO_DECODE_H265_EXTENSION_NAME};
        static constexpr auto header = VkExtensionProperties{
            .extensionName = VK_STD_VULKAN_VIDEO_CODEC_H265_DECODE_EXTENSION_NAME,
            .specVersion = VK_STD_VULKAN_VIDEO_CODEC_H265_DECODE_SPEC_VERSION,
        };

        static auto max_level(const capabilities& offered) noexcept -> level { return offered.maxLevelIdc; }

        static auto level_name(level value) -> std::string {
            constexpr auto names = std::to_array<std::string_view>({
                "1.0",
                "2.0",
                "2.1",
                "3.0",
                "3.1",
                "4.0",
                "4.1",
                "5.0",
                "5.1",
                "5.2",
                "6.0",
                "6.1",
                "6.2",
            });
            const auto index = static_cast<std::size_t>(std::to_underlying(value));
            return index < names.size() ? std::string{names[index]} : std::format("index {}", index);
        }

        static auto variant(const profile& wanted) noexcept -> std::string_view {
            return wanted.stdProfileIdc == STD_VIDEO_H265_PROFILE_IDC_MAIN_10 ? " in the Main 10 profile"
                                                                              : " in the Main profile";
        }

        static auto compatible(const profile& had, const profile& wanted) noexcept -> bool {
            return had.stdProfileIdc == wanted.stdProfileIdc;
        }

        static auto activates(const picture& decoded) noexcept -> bool {
            return decoded.pStdPictureInfo->flags.IsReference != 0;
        }
    };

    template <typename CodecType>
    concept session_codec =
        front_end<CodecType> && requires(const typename vulkan_codec<CodecType>::profile& profile,
                                         const typename vulkan_codec<CodecType>::capabilities& offered,
                                         const typename vulkan_codec<CodecType>::picture& decoded,
                                         typename vulkan_codec<CodecType>::level level) {
            typename vulkan_codec<CodecType>::parameters;
            typename vulkan_codec<CodecType>::picture;
            typename vulkan_codec<CodecType>::slot;
            { vulkan_codec<CodecType>::operation } -> std::convertible_to<VkVideoCodecOperationFlagBitsKHR>;
            { vulkan_codec<CodecType>::every_slot } -> std::convertible_to<bool>;
            { vulkan_codec<CodecType>::capabilities_type } -> std::convertible_to<VkStructureType>;
            { vulkan_codec<CodecType>::extension } -> std::convertible_to<std::string_view>;
            { vulkan_codec<CodecType>::header } -> std::convertible_to<VkExtensionProperties>;
            { vulkan_codec<CodecType>::max_level(offered) } noexcept -> std::same_as<decltype(level)>;
            { vulkan_codec<CodecType>::level_name(level) } -> std::same_as<std::string>;
            { vulkan_codec<CodecType>::variant(profile) } noexcept -> std::same_as<std::string_view>;
            { vulkan_codec<CodecType>::compatible(profile, profile) } noexcept -> std::same_as<bool>;
            { vulkan_codec<CodecType>::activates(decoded) } noexcept -> std::same_as<bool>;
        };

    template <session_codec CodecType> struct session_shape {
        typename vulkan_codec<CodecType>::profile codec;
        media::frame_format format;
        VkExtent2D extent;
        std::optional<typename vulkan_codec<CodecType>::level> level;
        std::uint32_t slots;
        std::uint32_t references;
    };

    template <session_codec CodecType> struct reference {
        std::uint8_t slot;
        const typename vulkan_codec<CodecType>::slot& codec;
    };

    template <session_codec CodecType> struct decode_step {
        std::shared_ptr<gpu::vk::image> output;
        std::uint8_t slot;
        VkExtent2D extent;
        const typename vulkan_codec<CodecType>::slot& setup;
        std::vector<detail::reference<CodecType>> references;
        const typename vulkan_codec<CodecType>::picture& codec;
    };

    template <session_codec CodecType>
    auto slots_after(std::span<const std::optional<VkExtent2D>> active,
                     std::span<const detail::decode_step<CodecType>> steps, VkExtent2D minimum,
                     VkExtent2D limit) -> std::expected<std::vector<std::optional<VkExtent2D>>, rei::error>;

    template <session_codec CodecType> class video_session {
      private:
        struct state;

        std::unique_ptr<video_session::state> m_state;

        explicit video_session(std::unique_ptr<video_session::state> state) noexcept;

      public:
        static auto check(const gpu::vk::device& device, const detail::session_shape<CodecType>& shape)
            -> std::expected<void, rei::error>;
        static auto make(const gpu::vk::device& device, const detail::session_shape<CodecType>& shape,
                         std::string_view name) -> std::expected<video_session, rei::error>;

        video_session(video_session&& other) noexcept;
        auto operator=(video_session&& other) noexcept -> video_session&;
        ~video_session();

        [[nodiscard]] auto fits(const detail::session_shape<CodecType>& shape) const noexcept -> bool;
        [[nodiscard]] auto idle() const -> bool;

        auto parameters(const typename vulkan_codec<CodecType>::parameters& codec)
            -> std::expected<void, rei::error>;
        auto output() -> std::expected<std::shared_ptr<gpu::vk::image>, rei::error>;
        auto decode(std::span<const std::byte> data, std::span<const detail::decode_step<CodecType>> steps)
            -> std::expected<gpu::vk::ticket, rei::error>;
        auto restart() noexcept -> void;
    };

    extern template auto slots_after<media::av1>(std::span<const std::optional<VkExtent2D>> active,
                                                 std::span<const detail::decode_step<media::av1>> steps,
                                                 VkExtent2D minimum, VkExtent2D limit)
        -> std::expected<std::vector<std::optional<VkExtent2D>>, rei::error>;
    extern template auto slots_after<media::h264>(std::span<const std::optional<VkExtent2D>> active,
                                                  std::span<const detail::decode_step<media::h264>> steps,
                                                  VkExtent2D minimum, VkExtent2D limit)
        -> std::expected<std::vector<std::optional<VkExtent2D>>, rei::error>;
    extern template auto slots_after<media::h265>(std::span<const std::optional<VkExtent2D>> active,
                                                  std::span<const detail::decode_step<media::h265>> steps,
                                                  VkExtent2D minimum, VkExtent2D limit)
        -> std::expected<std::vector<std::optional<VkExtent2D>>, rei::error>;

    extern template class video_session<media::av1>;
    extern template class video_session<media::h264>;
    extern template class video_session<media::h265>;

    [[nodiscard]] auto free_output(std::size_t outputs, std::span<const std::size_t> running,
                                   std::span<const std::size_t> held) noexcept -> std::optional<std::size_t>;
    [[nodiscard]] auto check_feedback(const std::array<std::uint64_t, 3>& results, std::uint64_t capacity)
        -> std::expected<void, rei::error>;

    struct input_picture {
        gpu::vk::image image;
        gpu::vk::image_view luma;
        gpu::vk::image_view chroma;

        static auto make(const gpu::vk::device& device, const VkVideoProfileListInfoKHR& profiles,
                         media::frame_format format, VkExtent2D extent, std::string_view name)
            -> std::expected<input_picture, rei::error>;
    };

    class picture_pass {
      private:
        gpu::vk::set_layout m_layout;
        gpu::vk::compute_pipeline m_pipeline;
        gpu::vk::set_layout m_copy_layout;
        gpu::vk::compute_pipeline m_copy;
        media::frame_format m_format;
        media::matrix m_matrix;
        media::chroma_siting m_siting;

        picture_pass(gpu::vk::set_layout layout, gpu::vk::compute_pipeline pipeline,
                     gpu::vk::set_layout copy_layout, gpu::vk::compute_pipeline copy,
                     media::frame_format format, media::matrix matrix, media::chroma_siting siting) noexcept;

      public:
        static auto make(const gpu::vk::device& device, media::frame_format format, media::matrix matrix,
                         media::chroma_siting siting) -> std::expected<picture_pass, rei::error>;

        auto record(gpu::vk::commands& commands, const gpu::vk::image& source,
                    const detail::input_picture& picture) const -> std::expected<void, rei::error>;
        auto copy(gpu::vk::commands& commands, const gpu::vk::image& frame, VkExtent2D extent,
                  const detail::input_picture& picture) const -> std::expected<void, rei::error>;
    };

    template <typename CodecType> struct encode_codec;

    template <> struct encode_codec<media::av1> {
        using profile = VkVideoEncodeAV1ProfileInfoKHR;
        using capabilities = VkVideoEncodeAV1CapabilitiesKHR;
        using parameters = VkVideoEncodeAV1SessionParametersCreateInfoKHR;
        using picture = VkVideoEncodeAV1PictureInfoKHR;
        using slot = VkVideoEncodeAV1DpbSlotInfoKHR;
        using level = StdVideoAV1Level;

        static constexpr auto operation = VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR;
        static constexpr auto crops = false;
        static constexpr auto capabilities_type = VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_CAPABILITIES_KHR;
        static constexpr auto extension = std::string_view{VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME};
        static constexpr auto header = VkExtensionProperties{
            .extensionName = VK_STD_VULKAN_VIDEO_CODEC_AV1_ENCODE_EXTENSION_NAME,
            .specVersion = VK_STD_VULKAN_VIDEO_CODEC_AV1_ENCODE_SPEC_VERSION,
        };

        static auto max_level(const capabilities& offered) noexcept -> level { return offered.maxLevel; }

        static auto level_name(level value) -> std::string {
            return vulkan_codec<media::av1>::level_name(value);
        }

        static auto alignment(const capabilities& offered) noexcept -> VkExtent2D {
            return offered.codedPictureAlignment;
        }

        static auto predicts(const capabilities& offered) noexcept -> bool {
            return offered.maxSingleReferenceCount > 0 && (offered.singleReferenceNameMask & 1U) != 0;
        }
    };

    template <> struct encode_codec<media::h264> {
        using profile = VkVideoEncodeH264ProfileInfoKHR;
        using capabilities = VkVideoEncodeH264CapabilitiesKHR;
        using parameters = VkVideoEncodeH264SessionParametersCreateInfoKHR;
        using picture = VkVideoEncodeH264PictureInfoKHR;
        using slot = VkVideoEncodeH264DpbSlotInfoKHR;
        using level = StdVideoH264LevelIdc;

        static constexpr auto operation = VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR;
        static constexpr auto crops = true;
        static constexpr auto capabilities_type = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_CAPABILITIES_KHR;
        static constexpr auto extension = std::string_view{VK_KHR_VIDEO_ENCODE_H264_EXTENSION_NAME};
        static constexpr auto header = VkExtensionProperties{
            .extensionName = VK_STD_VULKAN_VIDEO_CODEC_H264_ENCODE_EXTENSION_NAME,
            .specVersion = VK_STD_VULKAN_VIDEO_CODEC_H264_ENCODE_SPEC_VERSION,
        };
        static constexpr auto parameter_sets = VkVideoEncodeH264SessionParametersGetInfoKHR{
            .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_GET_INFO_KHR,
            .writeStdSPS = VK_TRUE,
            .writeStdPPS = VK_TRUE,
            .stdSPSId = 0,
            .stdPPSId = 0,
        };
        // On VCN 5 hardware, RADV's H.264 encoder (Mesa 26.3.1) writes streams that don't decode to its own
        // reference pictures when a picture is 64 rows high, though it reports 96x32 as its smallest size.
        // FFmpeg's h264_vulkan shows the same, so no client can avoid it. Pictures of 80 rows and more were
        // clean, and 128 is the smallest height shown clean with several sessions in one process.
        static constexpr auto least_rows = 128U;

        static auto max_level(const capabilities& offered) noexcept -> level { return offered.maxLevelIdc; }

        static auto level_name(level value) -> std::string {
            return vulkan_codec<media::h264>::level_name(value);
        }

        static auto alignment([[maybe_unused]] const capabilities& offered) noexcept -> VkExtent2D {
            return {.width = 16, .height = 16};
        }

        static auto predicts(const capabilities& offered) noexcept -> bool {
            return offered.maxPPictureL0ReferenceCount > 0;
        }

        static auto bidirectional(const capabilities& offered) noexcept -> bool {
            return offered.maxBPictureL0ReferenceCount > 0 && offered.maxL1ReferenceCount > 0;
        }
    };

    template <> struct encode_codec<media::h265> {
        using profile = VkVideoEncodeH265ProfileInfoKHR;
        using capabilities = VkVideoEncodeH265CapabilitiesKHR;
        using parameters = VkVideoEncodeH265SessionParametersCreateInfoKHR;
        using picture = VkVideoEncodeH265PictureInfoKHR;
        using slot = VkVideoEncodeH265DpbSlotInfoKHR;
        using level = StdVideoH265LevelIdc;

        static constexpr auto operation = VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR;
        static constexpr auto crops = true;
        static constexpr auto capabilities_type = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_CAPABILITIES_KHR;
        static constexpr auto extension = std::string_view{VK_KHR_VIDEO_ENCODE_H265_EXTENSION_NAME};
        static constexpr auto header = VkExtensionProperties{
            .extensionName = VK_STD_VULKAN_VIDEO_CODEC_H265_ENCODE_EXTENSION_NAME,
            .specVersion = VK_STD_VULKAN_VIDEO_CODEC_H265_ENCODE_SPEC_VERSION,
        };
        static constexpr auto parameter_sets = VkVideoEncodeH265SessionParametersGetInfoKHR{
            .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_PARAMETERS_GET_INFO_KHR,
            .writeStdVPS = VK_TRUE,
            .writeStdSPS = VK_TRUE,
            .writeStdPPS = VK_TRUE,
        };

        static auto max_level(const capabilities& offered) noexcept -> level { return offered.maxLevelIdc; }

        static auto level_name(level value) -> std::string {
            return vulkan_codec<media::h265>::level_name(value);
        }

        static auto alignment([[maybe_unused]] const capabilities& offered) noexcept -> VkExtent2D {
            return {.width = 8, .height = 8};
        }

        static auto predicts(const capabilities& offered) noexcept -> bool {
            return offered.maxPPictureL0ReferenceCount > 0;
        }
    };

    template <typename CodecType> struct encode_shape {
        typename encode_codec<CodecType>::profile codec;
        media::frame_format format;
        VkExtent2D extent;
        std::function<auto(VkExtent2D coded)->std::optional<typename encode_codec<CodecType>::level>> level;
        std::optional<std::uint32_t> bitrate;
        std::uint32_t b_frames;
        std::uint32_t in_flight;
    };

    template <typename CodecType> struct encode_reference {
        std::uint8_t slot;
        const typename encode_codec<CodecType>::slot& codec;
    };

    template <typename CodecType> struct encode_step {
        std::size_t output;
        std::uint8_t slot;
        const typename encode_codec<CodecType>::slot& setup;
        std::span<const detail::encode_reference<CodecType>> references;
        const typename encode_codec<CodecType>::picture& codec;
    };

    template <typename CodecType> class encode_session {
      private:
        struct state;

        std::unique_ptr<encode_session::state> m_state;

        explicit encode_session(std::unique_ptr<encode_session::state> state) noexcept;

      public:
        static auto check(const gpu::vk::device& device, const detail::encode_shape<CodecType>& shape)
            -> std::expected<void, rei::error>;
        static auto make(const gpu::vk::device& device, const detail::encode_shape<CodecType>& shape,
                         std::string_view name) -> std::expected<encode_session, rei::error>;

        encode_session(encode_session&& other) noexcept;
        auto operator=(encode_session&& other) noexcept -> encode_session&;
        ~encode_session();

        [[nodiscard]] auto capabilities() const noexcept -> const
            typename encode_codec<CodecType>::capabilities&;
        [[nodiscard]] auto most_bitrate() const noexcept -> std::uint64_t;
        [[nodiscard]] auto coded() const noexcept -> VkExtent2D;
        [[nodiscard]] auto level() const noexcept -> typename encode_codec<CodecType>::level;
        [[nodiscard]] auto outputs() const noexcept -> std::size_t;
        [[nodiscard]] auto input(std::size_t output) const noexcept -> const detail::input_picture&;

        auto parameters(const typename encode_codec<CodecType>::parameters& codec)
            -> std::expected<std::vector<std::byte>, rei::error>;
        auto encode(const detail::encode_step<CodecType>& step, const VkVideoEncodeRateControlInfoKHR& rate,
                    std::optional<std::reference_wrapper<const VkVideoEncodeRateControlInfoKHR>> restated)
            -> std::expected<gpu::vk::ticket, rei::error>;
        auto read(std::size_t output) const -> std::expected<std::vector<std::byte>, rei::error>;
    };

    extern template class encode_session<media::av1>;
    extern template class encode_session<media::h264>;
    extern template class encode_session<media::h265>;
} // namespace rei::media::vk::detail
