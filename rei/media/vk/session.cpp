#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/error_code.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/gpu/vk/raw.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/vk/copy_shaders.hpp"
#include "rei/media/vk/picture_shaders.hpp"
#include "rei/media/vk/session.hpp"
#include "rei/media/vk/wide_copy_shaders.hpp"
#include "rei/media/vk/wide_picture_shaders.hpp"

namespace rei::media::vk::detail {
    namespace {
        constexpr auto output_usage = gpu::vk::image_usage::video_decode_dst |
                                      gpu::vk::image_usage::transfer_src | gpu::vk::image_usage::sampled;
        constexpr auto smallest_bitstream = std::uint64_t{1} << 18;
        constexpr auto encode_slots = 2U;
        constexpr auto bidirectional_slots = 3U;
        constexpr auto input_usage = gpu::vk::image_usage::video_encode_src | gpu::vk::image_usage::storage |
                                     gpu::vk::image_usage::transfer_src;
        constexpr auto wide_sources = std::to_array({
            gpu::vk::format::a2b10g10r10_unorm_pack32,
            gpu::vk::format::a2r10g10b10_unorm_pack32,
            gpu::vk::format::r16g16b16a16_unorm,
            gpu::vk::format::r16g16b16a16_sfloat,
            gpu::vk::format::r32g32b32a32_sfloat,
            gpu::vk::format::b10g11r11_ufloat_pack32,
            gpu::vk::format::e5b9g9r9_ufloat_pack32,
        });

        struct bitstream {
            gpu::vk::buffer buffer;
            std::optional<gpu::vk::ticket> ticket;
        };

        template <typename TraitsType> struct profile {
            typename TraitsType::profile codec;
            VkVideoProfileInfoKHR info;
            VkVideoProfileListInfoKHR list;

            profile(const typename TraitsType::profile& wanted, media::frame_format format) noexcept
                : codec(wanted),
                  info{
                      .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
                      .pNext = &codec,
                      .videoCodecOperation = TraitsType::operation,
                      .chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
                      .lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
                      .chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
                  },
                  list{
                      .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR,
                      .profileCount = 1,
                      .pProfiles = &info,
                  } {
                codec.pNext = nullptr;
                if (format == media::frame_format::p010) {
                    info.lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR;
                    info.chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR;
                } else if (format == media::frame_format::p012) {
                    info.lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_12_BIT_KHR;
                    info.chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_12_BIT_KHR;
                }
            }

            profile(const profile& other) = delete;
            auto operator=(const profile& other) -> profile& = delete;
        };

        struct plan {
            VkFormat output{};
            VkFormat reference{};
            std::uint32_t slots{};
            VkExtent2D minimum{};
            VkExtent2D image{};
            VkDeviceSize size_alignment{1};
            VkExtensionProperties header{};
        };

        auto vulkan_failure(VkResult result, std::string_view call) -> rei::error {
            auto code = gpu::vk::error_code::driver_error;
            if (result == VK_ERROR_OUT_OF_HOST_MEMORY || result == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
                code = gpu::vk::error_code::out_of_memory;
            } else if (result == VK_ERROR_DEVICE_LOST) {
                code = gpu::vk::error_code::device_lost;
            }

            return rei::error{code,
                              std::format("{} failed with VkResult {}", call, std::to_underlying(result))};
        }

        auto depth_of(media::frame_format format) noexcept -> std::uint32_t {
            switch (format) {
            case media::frame_format::nv12:
                return 8;
            case media::frame_format::p010:
                return 10;
            case media::frame_format::p012:
                return 12;
            }

            return 8;
        }

        auto format_of(media::frame_format format) noexcept -> VkFormat {
            switch (format) {
            case media::frame_format::nv12:
                return VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
            case media::frame_format::p010:
                return VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
            case media::frame_format::p012:
                return VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16;
            }

            return VK_FORMAT_UNDEFINED;
        }

        auto aligned(std::uint32_t value, std::uint32_t alignment) noexcept -> std::uint32_t {
            const auto step = std::max(alignment, 1U);
            return ((value + step - 1) / step) * step;
        }

        auto resource(VkImageView view, std::uint32_t layer, VkExtent2D extent) noexcept
            -> VkVideoPictureResourceInfoKHR {
            return {
                .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                .codedOffset = {.x = 0, .y = 0},
                .codedExtent = extent,
                .baseArrayLayer = layer,
                .imageViewBinding = view,
            };
        }

        auto video_formats(const gpu::vk::device& device, const VkVideoProfileListInfoKHR& profiles,
                           VkImageUsageFlags usage)
            -> std::expected<std::vector<VkVideoFormatPropertiesKHR>, VkResult> {
            const auto& raw = device.instance().raw();
            const auto asked = VkPhysicalDeviceVideoFormatInfoKHR{
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_FORMAT_INFO_KHR,
                .pNext = &profiles,
                .imageUsage = usage,
            };

            auto count = std::uint32_t{};
            if (const auto result = raw.vkGetPhysicalDeviceVideoFormatPropertiesKHR(device.physical().handle,
                                                                                    &asked, &count, nullptr);
                result != VK_SUCCESS) {
                return std::unexpected(result);
            }

            auto offered = std::vector<VkVideoFormatPropertiesKHR>(
                count, {.sType = VK_STRUCTURE_TYPE_VIDEO_FORMAT_PROPERTIES_KHR});
            if (const auto result = raw.vkGetPhysicalDeviceVideoFormatPropertiesKHR(
                    device.physical().handle, &asked, &count, offered.data());
                result != VK_SUCCESS) {
                return std::unexpected(result);
            }
            offered.resize(count);

            return offered;
        }

        auto refuses(VkResult result) noexcept -> bool {
            return result == VK_ERROR_FORMAT_NOT_SUPPORTED ||
                   result == VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR ||
                   result == VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR ||
                   result == VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR ||
                   result == VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR ||
                   result == VK_ERROR_VIDEO_STD_VERSION_NOT_SUPPORTED_KHR;
        }

        template <session_codec CodecType>
        auto plan_for(const gpu::vk::device& device, const profile<vulkan_codec<CodecType>>& wanted,
                      const detail::session_shape<CodecType>& shape) -> std::expected<plan, rei::error> {
            using codec_type = vulkan_codec<CodecType>;
            const auto& name = device.physical().name;
            const auto codec = CodecType::name();
            const auto depth = depth_of(shape.format);

            if (!device.video_decode_queue()) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "'{}' was made without a video decode queue: make the device with video_decode on "
                        "a GPU whose driver decodes through Vulkan Video",
                        name),
                });
            }
            if (!device.has_extension(codec_type::extension)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("'{}' has no decoder for {}: its video decode queue lacks {}", name, codec,
                                codec_type::extension),
                });
            }

            auto offered = typename codec_type::capabilities{.sType = codec_type::capabilities_type};
            auto decode = VkVideoDecodeCapabilitiesKHR{
                .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_CAPABILITIES_KHR,
                .pNext = &offered,
            };
            auto capabilities = VkVideoCapabilitiesKHR{
                .sType = VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR,
                .pNext = &decode,
            };
            const auto asked = device.instance().raw().vkGetPhysicalDeviceVideoCapabilitiesKHR(
                device.physical().handle, &wanted.info, &capabilities);
            if (refuses(asked)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("'{}' has no decoder for {} at {} bits{}", name, codec, depth,
                                codec_type::variant(shape.codec)),
                });
            }
            if (asked != VK_SUCCESS) {
                return std::unexpected(vulkan_failure(asked, "vkGetPhysicalDeviceVideoCapabilitiesKHR"));
            }

            const auto header = codec_type::header;
            if (std::string_view{capabilities.stdHeaderVersion.extensionName} !=
                    std::string_view{header.extensionName} ||
                capabilities.stdHeaderVersion.specVersion < header.specVersion) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("'{}' takes {}'s Std header at version {:#x}, older than the {:#x} rei was "
                                "built with",
                                name, codec, capabilities.stdHeaderVersion.specVersion, header.specVersion),
                });
            }
            if ((decode.flags & VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_DISTINCT_BIT_KHR) == 0) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("'{}' decodes {} only into an output that is also the reference picture, and "
                                "rei decodes into an output distinct from it",
                                name, codec),
                });
            }
            if (capabilities.maxDpbSlots < shape.slots ||
                capabilities.maxActiveReferencePictures < shape.references) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "'{}' keeps {} reference pictures with {} active for {}, which needs {} and {}", name,
                        capabilities.maxDpbSlots, capabilities.maxActiveReferencePictures, codec, shape.slots,
                        shape.references),
                });
            }

            const auto& smallest = capabilities.minCodedExtent;
            const auto& largest = capabilities.maxCodedExtent;
            if (shape.extent.width > largest.width || shape.extent.height > largest.height ||
                shape.extent.width < smallest.width || shape.extent.height < smallest.height) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "'{}' decodes {} from {}x{} up to {}x{}, and the stream's frames are up to {}x{}",
                        name, codec, smallest.width, smallest.height, largest.width, largest.height,
                        shape.extent.width, shape.extent.height),
                });
            }
            const auto most = codec_type::max_level(offered);
            if (shape.level && std::to_underlying(*shape.level) > std::to_underlying(most)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("'{}' decodes {} up to level {}, and the stream is level {}", name, codec,
                                codec_type::level_name(most), codec_type::level_name(*shape.level)),
                });
            }

            const auto usage = static_cast<VkImageUsageFlags>(output_usage);
            const auto outputs = video_formats(device, wanted.list, usage);
            if (!outputs && !refuses(outputs.error())) {
                return std::unexpected(
                    vulkan_failure(outputs.error(), "vkGetPhysicalDeviceVideoFormatPropertiesKHR"));
            }

            const auto wanted_format = format_of(shape.format);
            const auto offered_outputs = outputs.value_or(std::vector<VkVideoFormatPropertiesKHR>{});
            const auto output =
                std::ranges::find_if(offered_outputs, [&](const VkVideoFormatPropertiesKHR& offered) -> bool {
                    return offered.format == wanted_format && offered.imageType == VK_IMAGE_TYPE_2D &&
                           offered.imageTiling == VK_IMAGE_TILING_OPTIMAL &&
                           (offered.imageUsageFlags & usage) == usage &&
                           (offered.imageCreateFlags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) != 0;
                });
            if (output == offered_outputs.end()) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "'{}' offers no {}-bit {} output picture that is optimal, mutable in format and "
                        "usable as video_decode_dst, transfer_src and sampled at once",
                        name, depth, codec),
                });
            }

            const auto references =
                video_formats(device, wanted.list, VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR);
            if (!references && !refuses(references.error())) {
                return std::unexpected(
                    vulkan_failure(references.error(), "vkGetPhysicalDeviceVideoFormatPropertiesKHR"));
            }

            auto reference = std::optional<VkFormat>{};
            for (const auto& offered : references.value_or(std::vector<VkVideoFormatPropertiesKHR>{})) {
                if (offered.imageType == VK_IMAGE_TYPE_2D && offered.imageTiling == VK_IMAGE_TILING_OPTIMAL &&
                    (!reference || offered.format == output->format)) {
                    reference = offered.format;
                }
            }
            if (!reference) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("'{}' offers no optimal {}-bit {} reference picture", name, depth, codec),
                });
            }

            const auto granularity = capabilities.pictureAccessGranularity;
            return plan{
                .output = output->format,
                .reference = *reference,
                .slots = codec_type::every_slot ? capabilities.maxDpbSlots : shape.slots,
                .minimum = smallest,
                .image =
                    {
                        .width = aligned(shape.extent.width, std::max(granularity.width, 2U)),
                        .height = aligned(shape.extent.height, std::max(granularity.height, 2U)),
                    },
                .size_alignment = std::max<VkDeviceSize>(capabilities.minBitstreamBufferSizeAlignment, 1),
                .header = header,
            };
        }

        auto bind_memory(const gpu::vk::device& device, VkVideoSessionKHR session,
                         std::vector<VkDeviceMemory>& memory) -> std::expected<void, rei::error> {
            const auto& raw = device.raw();

            auto count = std::uint32_t{};
            if (const auto result =
                    raw.vkGetVideoSessionMemoryRequirementsKHR(device.handle(), session, &count, nullptr);
                result != VK_SUCCESS) {
                return std::unexpected(vulkan_failure(result, "vkGetVideoSessionMemoryRequirementsKHR"));
            }
            auto needs = std::vector<VkVideoSessionMemoryRequirementsKHR>(
                count, {.sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_MEMORY_REQUIREMENTS_KHR});
            if (const auto result = raw.vkGetVideoSessionMemoryRequirementsKHR(device.handle(), session,
                                                                               &count, needs.data());
                result != VK_SUCCESS) {
                return std::unexpected(vulkan_failure(result, "vkGetVideoSessionMemoryRequirementsKHR"));
            }
            needs.resize(count);

            auto properties = VkPhysicalDeviceMemoryProperties{};
            device.instance().raw().vkGetPhysicalDeviceMemoryProperties(device.physical().handle,
                                                                        &properties);

            auto bindings = std::vector<VkBindVideoSessionMemoryInfoKHR>{};
            for (const auto& need : needs) {
                const auto allowed = need.memoryRequirements.memoryTypeBits;
                if (allowed == 0) {
                    return std::unexpected(rei::error{
                        gpu::vk::error_code::driver_error,
                        std::format("the video session's memory binding {} allows no memory type",
                                    need.memoryBindIndex),
                    });
                }

                auto type = static_cast<std::uint32_t>(std::countr_zero(allowed));
                for (auto i = std::uint32_t{}; i < properties.memoryTypeCount; i++) {
                    if (((allowed >> i) & 1U) != 0 && (properties.memoryTypes[i].propertyFlags &
                                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
                        type = i;
                        break;
                    }
                }

                const auto allocation = VkMemoryAllocateInfo{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    .allocationSize = need.memoryRequirements.size,
                    .memoryTypeIndex = type,
                };
                VkDeviceMemory block{};
                if (const auto result = raw.vkAllocateMemory(device.handle(), &allocation, nullptr, &block);
                    result != VK_SUCCESS) {
                    return std::unexpected(vulkan_failure(result, "vkAllocateMemory"));
                }
                memory.push_back(block);

                bindings.push_back({
                    .sType = VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR,
                    .memoryBindIndex = need.memoryBindIndex,
                    .memory = block,
                    .memoryOffset = 0,
                    .memorySize = need.memoryRequirements.size,
                });
            }

            if (const auto result = raw.vkBindVideoSessionMemoryKHR(
                    device.handle(), session, static_cast<std::uint32_t>(bindings.size()), bindings.data());
                result != VK_SUCCESS) {
                return std::unexpected(vulkan_failure(result, "vkBindVideoSessionMemoryKHR"));
            }

            return {};
        }
    } // namespace

    template <session_codec CodecType>
    auto slots_after(std::span<const std::optional<VkExtent2D>> active,
                     std::span<const detail::decode_step<CodecType>> steps, VkExtent2D minimum,
                     VkExtent2D limit) -> std::expected<std::vector<std::optional<VkExtent2D>>, rei::error> {
        auto after = std::vector(active.begin(), active.end());
        for (const auto& step : steps) {
            if (step.slot >= after.size()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("a picture goes into reference slot {}, and the session has {}", step.slot,
                                after.size()),
                });
            }
            if (step.extent.width > limit.width || step.extent.height > limit.height ||
                step.extent.width < minimum.width || step.extent.height < minimum.height) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("a frame is {}x{}, and the session decodes from {}x{} up to {}x{}",
                                step.extent.width, step.extent.height, minimum.width, minimum.height,
                                limit.width, limit.height),
                });
            }
            for (const auto& reference : step.references) {
                if (reference.slot >= after.size() || reference.slot == step.slot || !after[reference.slot]) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("a picture refers to reference slot {}, which holds no reference picture",
                                    reference.slot),
                    });
                }
            }

            after[step.slot] =
                vulkan_codec<CodecType>::activates(step.codec) ? std::optional{step.extent} : std::nullopt;
        }

        return after;
    }

    template <session_codec CodecType> struct video_session<CodecType>::state {
        gpu::vk::device device;
        gpu::vk::queue queue;
        detail::session_shape<CodecType> shape;
        profile<vulkan_codec<CodecType>> wanted;
        plan chosen;
        std::string name;
        VkVideoSessionKHR session{};
        std::vector<VkDeviceMemory> memory;
        VkVideoSessionParametersKHR parameters{};
        std::vector<std::pair<VkVideoSessionParametersKHR, gpu::vk::ticket>> retired;
        std::optional<gpu::vk::image> references;
        std::vector<std::optional<VkExtent2D>> extents;
        std::vector<std::shared_ptr<gpu::vk::image>> pool;
        std::vector<bitstream> bitstreams;
        std::optional<gpu::vk::ticket> last;
        bool restarting{true};

        state(gpu::vk::device device, gpu::vk::queue queue, const detail::session_shape<CodecType>& shape,
              const plan& chosen, std::string_view name)
            : device(std::move(device)), queue(std::move(queue)), shape(shape),
              wanted(shape.codec, shape.format), chosen(chosen), name(name), extents(shape.slots) {}

        state(const state& other) = delete;
        auto operator=(const state& other) -> state& = delete;

        ~state() {
            if (last && !device.done(*last)) {
                std::ignore = device.wait(*last);
            }

            const auto& raw = device.raw();
            for (const auto& [handle, ticket] : retired) {
                raw.vkDestroyVideoSessionParametersKHR(device.handle(), handle, nullptr);
            }
            if (parameters != VK_NULL_HANDLE) {
                raw.vkDestroyVideoSessionParametersKHR(device.handle(), parameters, nullptr);
            }
            if (session != VK_NULL_HANDLE) {
                raw.vkDestroyVideoSessionKHR(device.handle(), session, nullptr);
            }
            for (const VkDeviceMemory block : memory) {
                raw.vkFreeMemory(device.handle(), block, nullptr);
            }
        }

        auto bitstream_for(std::uint64_t range)
            -> std::expected<std::reference_wrapper<bitstream>, rei::error> {
            const auto free = [&](const bitstream& each) -> bool {
                return !each.ticket || device.done(*each.ticket);
            };

            const auto fitting = std::ranges::find_if(bitstreams, [&](const bitstream& each) -> bool {
                return free(each) && each.buffer.size() >= range;
            });
            if (fitting != bitstreams.end()) {
                return std::ref(*fitting);
            }

            auto made =
                gpu::vk::buffer::make(device, {
                                                  .size = std::bit_ceil(std::max(range, smallest_bitstream)),
                                                  .usage = gpu::vk::buffer_usage::video_decode_src,
                                                  .host = gpu::vk::host_access::write,
                                                  .video_profiles = wanted.list,
                                                  .name = std::format("{} bitstream", name),
                                              });
            if (!made) {
                return std::unexpected(std::move(made).error());
            }

            const auto replaced = std::ranges::find_if(bitstreams, free);
            if (replaced != bitstreams.end()) {
                *replaced = bitstream{.buffer = std::move(*made), .ticket = std::nullopt};
                return std::ref(*replaced);
            }

            return std::ref(
                bitstreams.emplace_back(bitstream{.buffer = std::move(*made), .ticket = std::nullopt}));
        }
    };

    template <session_codec CodecType>
    video_session<CodecType>::video_session(std::unique_ptr<video_session::state> state) noexcept
        : m_state(std::move(state)) {}

    template <session_codec CodecType>
    video_session<CodecType>::video_session(video_session&& other) noexcept = default;

    template <session_codec CodecType>
    auto video_session<CodecType>::operator=(video_session&& other) noexcept -> video_session& = default;

    template <session_codec CodecType> video_session<CodecType>::~video_session() = default;

    template <session_codec CodecType>
    auto video_session<CodecType>::check(const gpu::vk::device& device,
                                         const detail::session_shape<CodecType>& shape)
        -> std::expected<void, rei::error> {
        const auto wanted = profile<vulkan_codec<CodecType>>{shape.codec, shape.format};
        return plan_for(device, wanted, shape).transform([](const plan&) -> void {});
    }

    template <session_codec CodecType>
    auto video_session<CodecType>::make(const gpu::vk::device& device,
                                        const detail::session_shape<CodecType>& shape, std::string_view name)
        -> std::expected<video_session, rei::error> {
        const auto planned = [&] -> std::expected<plan, rei::error> {
            const auto wanted = profile<vulkan_codec<CodecType>>{shape.codec, shape.format};
            return plan_for(device, wanted, shape);
        }();
        if (!planned) {
            return std::unexpected(planned.error());
        }

        auto made = std::make_unique<video_session::state>(device, *device.video_decode_queue(), shape,
                                                           *planned, name);
        auto& self = *made;
        const auto& raw = device.raw();

        const auto info = VkVideoSessionCreateInfoKHR{
            .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR,
            .queueFamilyIndex = self.queue.family(),
            .pVideoProfile = &self.wanted.info,
            .pictureFormat = planned->output,
            .maxCodedExtent = shape.extent,
            .referencePictureFormat = planned->reference,
            .maxDpbSlots = planned->slots,
            .maxActiveReferencePictures = shape.references,
            .pStdHeaderVersion = &self.chosen.header,
        };
        if (const auto result = raw.vkCreateVideoSessionKHR(device.handle(), &info, nullptr, &self.session);
            result != VK_SUCCESS) {
            return std::unexpected(vulkan_failure(result, "vkCreateVideoSessionKHR"));
        }
        if (auto bound = bind_memory(device, self.session, self.memory); !bound) {
            return std::unexpected(std::move(bound).error());
        }

        auto references =
            gpu::vk::image::make(device, {
                                             .format = static_cast<gpu::vk::format>(planned->reference),
                                             .extent =
                                                 {
                                                     .width = planned->image.width,
                                                     .height = planned->image.height,
                                                 },
                                             .usage = gpu::vk::image_usage::video_decode_dpb,
                                             .array_layers = shape.slots,
                                             .video_profiles = self.wanted.list,
                                             .name = std::format("{} references", name),
                                         });
        if (!references) {
            return std::unexpected(std::move(references).error());
        }
        self.references = std::move(*references);

        return video_session{std::move(made)};
    }

    template <session_codec CodecType>
    auto video_session<CodecType>::fits(const detail::session_shape<CodecType>& shape) const noexcept
        -> bool {
        const auto& self = *m_state;
        const auto& had = self.shape;

        return vulkan_codec<CodecType>::compatible(had.codec, shape.codec) && had.format == shape.format &&
               shape.extent.width <= had.extent.width && shape.extent.height <= had.extent.height &&
               shape.slots <= had.slots && shape.references <= had.references;
    }

    template <session_codec CodecType> auto video_session<CodecType>::idle() const -> bool {
        const auto& self = *m_state;
        return !self.last || self.device.done(*self.last);
    }

    template <session_codec CodecType>
    auto video_session<CodecType>::parameters(const typename vulkan_codec<CodecType>::parameters& codec)
        -> std::expected<void, rei::error> {
        auto& self = *m_state;

        const auto info = VkVideoSessionParametersCreateInfoKHR{
            .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR,
            .pNext = &codec,
            .videoSession = self.session,
        };
        VkVideoSessionParametersKHR made{};
        if (const auto result = self.device.raw().vkCreateVideoSessionParametersKHR(self.device.handle(),
                                                                                    &info, nullptr, &made);
            result != VK_SUCCESS) {
            return std::unexpected(vulkan_failure(result, "vkCreateVideoSessionParametersKHR"));
        }

        if (self.parameters != VK_NULL_HANDLE && self.last) {
            self.retired.emplace_back(self.parameters, *self.last);
        } else if (self.parameters != VK_NULL_HANDLE) {
            self.device.raw().vkDestroyVideoSessionParametersKHR(self.device.handle(), self.parameters,
                                                                 nullptr);
        }
        self.parameters = made;

        return {};
    }

    template <session_codec CodecType>
    auto video_session<CodecType>::output() -> std::expected<std::shared_ptr<gpu::vk::image>, rei::error> {
        auto& self = *m_state;

        const auto unused =
            std::ranges::find_if(self.pool, [](const std::shared_ptr<gpu::vk::image>& held) -> bool {
                return held.use_count() == 1;
            });
        if (unused != self.pool.end()) {
            return *unused;
        }

        auto made = gpu::vk::image::make(
            self.device, {
                             .format = static_cast<gpu::vk::format>(self.chosen.output),
                             .extent =
                                 {
                                     .width = self.chosen.image.width,
                                     .height = self.chosen.image.height,
                                 },
                             .usage = output_usage,
                             .video_profiles = self.wanted.list,
                             .name = std::format("{} picture {}", self.name, self.pool.size()),
                         });
        if (!made) {
            return std::unexpected(std::move(made).error());
        }

        return self.pool.emplace_back(std::make_shared<gpu::vk::image>(*std::move(made)));
    }

    template <session_codec CodecType>
    auto video_session<CodecType>::decode(std::span<const std::byte> data,
                                          std::span<const detail::decode_step<CodecType>> steps)
        -> std::expected<gpu::vk::ticket, rei::error> {
        auto& self = *m_state;
        const auto& raw = self.device.raw();

        const auto before =
            self.restarting ? std::vector<std::optional<VkExtent2D>>(self.extents.size()) : self.extents;
        auto settled = detail::slots_after(std::span{before}, steps, self.chosen.minimum, self.shape.extent);
        if (!settled) {
            return std::unexpected(std::move(settled).error());
        }

        std::erase_if(self.retired,
                      [&](const std::pair<VkVideoSessionParametersKHR, gpu::vk::ticket>& old) -> bool {
                          if (!self.device.done(old.second)) {
                              return false;
                          }

                          raw.vkDestroyVideoSessionParametersKHR(self.device.handle(), old.first, nullptr);
                          return true;
                      });

        if (self.parameters == VK_NULL_HANDLE) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "a decode before the session has parameters for its sequence",
            });
        }

        const auto alignment = self.chosen.size_alignment;
        if (data.size() > std::numeric_limits<std::uint64_t>::max() - alignment) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format("the packet is {} bytes, more than a bitstream buffer takes", data.size()),
            });
        }
        const auto range = ((data.size() + alignment - 1) / alignment) * alignment;

        auto chosen = self.bitstream_for(range);
        if (!chosen) {
            return std::unexpected(std::move(chosen).error());
        }
        auto& stream = chosen->get();
        const auto bytes = stream.buffer.bytes();
        std::ranges::copy(data, bytes.begin());
        std::ranges::fill(bytes.subspan(data.size(), range - data.size()), std::byte{});
        if (auto flushed = stream.buffer.flush(); !flushed) {
            return std::unexpected(std::move(flushed).error());
        }

        auto commands = self.queue.record(std::format("decode {}", self.name));
        for (const auto& step : steps) {
            commands.claim(*step.output);
        }

        auto active = before;
        const VkImageView dpb = self.references->view().handle();
        for (const auto& step : steps) {
            commands.barrier({
                {
                    .target = *self.references,
                    .from = gpu::vk::access::video_decode_dpb,
                    .to = gpu::vk::access::video_decode_dpb,
                },
                {
                    .target = *step.output,
                    .from = gpu::vk::access::video_decode_dst,
                    .to = gpu::vk::access::video_decode_dst,
                },
            });
            const VkCommandBuffer recording = commands.handle();

            auto resources = std::vector<VkVideoPictureResourceInfoKHR>{};
            resources.reserve(step.references.size() + 1);
            for (const auto& reference : step.references) {
                resources.push_back(resource(dpb, reference.slot, *active[reference.slot]));
            }
            resources.push_back(resource(dpb, step.slot, step.extent));

            auto slots = std::vector<VkVideoReferenceSlotInfoKHR>{};
            slots.reserve(step.references.size() + 1);
            for (auto i = 0uz; i < step.references.size(); i++) {
                slots.push_back({
                    .sType = VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                    .pNext = &step.references[i].codec,
                    .slotIndex = step.references[i].slot,
                    .pPictureResource = &resources[i],
                });
            }
            slots.push_back({
                .sType = VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                .pNext = &step.setup,
                .slotIndex = -1,
                .pPictureResource = &resources.back(),
            });

            const auto begin = VkVideoBeginCodingInfoKHR{
                .sType = VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
                .videoSession = self.session,
                .videoSessionParameters = self.parameters,
                .referenceSlotCount = static_cast<std::uint32_t>(slots.size()),
                .pReferenceSlots = slots.data(),
            };
            raw.vkCmdBeginVideoCodingKHR(recording, &begin);

            if (self.restarting && &step == steps.data()) {
                const auto control = VkVideoCodingControlInfoKHR{
                    .sType = VK_STRUCTURE_TYPE_VIDEO_CODING_CONTROL_INFO_KHR,
                    .flags = VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR,
                };
                raw.vkCmdControlVideoCodingKHR(recording, &control);
            }

            auto setup = slots.back();
            setup.slotIndex = step.slot;
            const auto decode = VkVideoDecodeInfoKHR{
                .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_INFO_KHR,
                .pNext = &step.codec,
                .srcBuffer = stream.buffer.handle(),
                .srcBufferOffset = 0,
                .srcBufferRange = range,
                .dstPictureResource = resource(step.output->view().handle(), 0, step.extent),
                .pSetupReferenceSlot = &setup,
                .referenceSlotCount = static_cast<std::uint32_t>(step.references.size()),
                .pReferenceSlots = slots.data(),
            };
            raw.vkCmdDecodeVideoKHR(recording, &decode);

            const auto end = VkVideoEndCodingInfoKHR{.sType = VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR};
            raw.vkCmdEndVideoCodingKHR(recording, &end);

            active[step.slot] =
                vulkan_codec<CodecType>::activates(step.codec) ? std::optional{step.extent} : std::nullopt;
        }

        const auto graphics = self.device.queue();
        for (const auto& step : steps) {
            commands.release(*step.output, graphics);
        }

        const auto ticket = self.queue.submit(std::move(commands));
        if (!ticket) {
            self.restarting = true;
            return std::unexpected(ticket.error());
        }

        self.extents = *std::move(settled);
        self.restarting = false;
        self.last = *ticket;
        stream.ticket = *ticket;

        return *ticket;
    }

    template <session_codec CodecType> auto video_session<CodecType>::restart() noexcept -> void {
        m_state->restarting = true;
    }

    template auto slots_after<media::av1>(std::span<const std::optional<VkExtent2D>> active,
                                          std::span<const detail::decode_step<media::av1>> steps,
                                          VkExtent2D minimum, VkExtent2D limit)
        -> std::expected<std::vector<std::optional<VkExtent2D>>, rei::error>;
    template auto slots_after<media::h264>(std::span<const std::optional<VkExtent2D>> active,
                                           std::span<const detail::decode_step<media::h264>> steps,
                                           VkExtent2D minimum, VkExtent2D limit)
        -> std::expected<std::vector<std::optional<VkExtent2D>>, rei::error>;
    template auto slots_after<media::h265>(std::span<const std::optional<VkExtent2D>> active,
                                           std::span<const detail::decode_step<media::h265>> steps,
                                           VkExtent2D minimum, VkExtent2D limit)
        -> std::expected<std::vector<std::optional<VkExtent2D>>, rei::error>;

    template class video_session<media::av1>;
    template class video_session<media::h264>;
    template class video_session<media::h265>;

    auto free_output(std::size_t outputs, std::span<const std::size_t> running,
                     std::span<const std::size_t> held) noexcept -> std::optional<std::size_t> {
        for (auto output = 0uz; output < outputs; output++) {
            if (!std::ranges::contains(running, output) && !std::ranges::contains(held, output)) {
                return output;
            }
        }

        return std::nullopt;
    }

    auto check_feedback(const std::array<std::uint64_t, 3>& results, std::uint64_t capacity)
        -> std::expected<void, rei::error> {
        const auto [offset, size, status] = results;
        if (static_cast<std::int64_t>(status) ==
            VK_QUERY_RESULT_STATUS_INSUFFICIENT_BITSTREAM_BUFFER_RANGE_KHR) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format("the encoded picture didn't fit its bitstream buffer of {} bytes", capacity),
            });
        }
        if (static_cast<std::int64_t>(status) != VK_QUERY_RESULT_STATUS_COMPLETE_KHR) {
            return std::unexpected(rei::error{
                gpu::vk::error_code::driver_error,
                std::format("the encode ended with query status {}", static_cast<std::int64_t>(status)),
            });
        }
        if (offset > capacity || size > capacity - offset) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format("the encoder reports {} bytes at offset {} in a bitstream buffer of {} bytes",
                            size, offset, capacity),
            });
        }

        return {};
    }

    auto input_picture::make(const gpu::vk::device& device, const VkVideoProfileListInfoKHR& profiles,
                             media::frame_format format, VkExtent2D extent, std::string_view name)
        -> std::expected<input_picture, rei::error> {
        auto image =
            gpu::vk::image::make(device, {
                                             .format = static_cast<gpu::vk::format>(format_of(format)),
                                             .extent = {.width = extent.width, .height = extent.height},
                                             .usage = input_usage,
                                             .video_profiles = profiles,
                                             .name = std::string{name},
                                         });
        if (!image) {
            return std::unexpected(std::move(image).error());
        }

        const auto wide = format != media::frame_format::nv12;
        auto luma = gpu::vk::image_view::make(
            *image, {
                        .plane = 0,
                        .format = wide ? std::optional{gpu::vk::format::r16_uint} : std::nullopt,
                        .name = std::format("{} luma", name),
                    });
        if (!luma) {
            return std::unexpected(std::move(luma).error());
        }
        auto chroma = gpu::vk::image_view::make(
            *image, {
                        .plane = 1,
                        .format = wide ? std::optional{gpu::vk::format::r16g16_uint} : std::nullopt,
                        .name = std::format("{} chroma", name),
                    });
        if (!chroma) {
            return std::unexpected(std::move(chroma).error());
        }

        return input_picture{
            .image = *std::move(image),
            .luma = *std::move(luma),
            .chroma = *std::move(chroma),
        };
    }

    picture_pass::picture_pass(gpu::vk::set_layout layout, gpu::vk::compute_pipeline pipeline,
                               gpu::vk::set_layout copy_layout, gpu::vk::compute_pipeline copy,
                               media::frame_format format, media::matrix matrix,
                               media::chroma_siting siting) noexcept
        : m_layout(std::move(layout)), m_pipeline(std::move(pipeline)), m_copy_layout(std::move(copy_layout)),
          m_copy(std::move(copy)), m_format(format), m_matrix(matrix), m_siting(siting) {}

    auto picture_pass::make(const gpu::vk::device& device, media::frame_format format, media::matrix matrix,
                            media::chroma_siting siting) -> std::expected<picture_pass, rei::error> {
        namespace shaders = detail::picture_shaders;
        namespace copying = detail::copy_shaders;
        namespace wide = detail::wide_picture_shaders;
        namespace wide_copying = detail::wide_copy_shaders;

        if (format != media::frame_format::nv12) {
            auto layout = gpu::vk::set_layout::make(device, {
                                                                .bindings = wide::set_0::bindings(),
                                                                .pushed = true,
                                                                .name = "wide input picture planes",
                                                            });
            if (!layout) {
                return std::unexpected(std::move(layout).error());
            }

            const auto shader = wide::compute();
            if (!shader) {
                return std::unexpected(shader.error());
            }

            auto pipeline =
                gpu::vk::compute_pipeline::make(device, {
                                                            .shader = *shader,
                                                            .sets = {*layout},
                                                            .push_constant_size = sizeof(wide::constants),
                                                            .name = "picture to wide input picture",
                                                        });
            if (!pipeline) {
                return std::unexpected(std::move(pipeline).error());
            }

            auto copy_layout =
                gpu::vk::set_layout::make(device, {
                                                      .bindings = wide_copying::set_0::bindings(),
                                                      .pushed = true,
                                                      .name = "wide frame and input picture planes",
                                                  });
            if (!copy_layout) {
                return std::unexpected(std::move(copy_layout).error());
            }

            const auto copier = wide_copying::compute();
            if (!copier) {
                return std::unexpected(copier.error());
            }

            return gpu::vk::compute_pipeline::make(device,
                                                   {
                                                       .shader = *copier,
                                                       .sets = {*copy_layout},
                                                       .push_constant_size = sizeof(wide_copying::constants),
                                                       .name = "frame to wide input picture",
                                                   })
                .transform([&](gpu::vk::compute_pipeline copy) -> picture_pass {
                    return picture_pass{*std::move(layout),
                                        *std::move(pipeline),
                                        *std::move(copy_layout),
                                        std::move(copy),
                                        format,
                                        matrix,
                                        siting};
                });
        }

        auto layout = gpu::vk::set_layout::make(device, {
                                                            .bindings = shaders::set_0::bindings(),
                                                            .pushed = true,
                                                            .name = "input picture planes",
                                                        });
        if (!layout) {
            return std::unexpected(std::move(layout).error());
        }

        const auto shader = shaders::compute();
        if (!shader) {
            return std::unexpected(shader.error());
        }

        auto pipeline =
            gpu::vk::compute_pipeline::make(device, {
                                                        .shader = *shader,
                                                        .sets = {*layout},
                                                        .push_constant_size = sizeof(shaders::constants),
                                                        .name = "picture to input picture",
                                                    });
        if (!pipeline) {
            return std::unexpected(std::move(pipeline).error());
        }

        auto copy_layout = gpu::vk::set_layout::make(device, {
                                                                 .bindings = copying::set_0::bindings(),
                                                                 .pushed = true,
                                                                 .name = "frame and input picture planes",
                                                             });
        if (!copy_layout) {
            return std::unexpected(std::move(copy_layout).error());
        }

        const auto copier = copying::compute();
        if (!copier) {
            return std::unexpected(copier.error());
        }

        return gpu::vk::compute_pipeline::make(device,
                                               {
                                                   .shader = *copier,
                                                   .sets = {*copy_layout},
                                                   .push_constant_size = sizeof(copying::constants),
                                                   .name = "frame to input picture",
                                               })
            .transform([&](gpu::vk::compute_pipeline copy) -> picture_pass {
                return picture_pass{*std::move(layout),
                                    *std::move(pipeline),
                                    *std::move(copy_layout),
                                    std::move(copy),
                                    format,
                                    matrix,
                                    siting};
            });
    }

    auto picture_pass::record(gpu::vk::commands& commands, const gpu::vk::image& source,
                              const detail::input_picture& picture) const -> std::expected<void, rei::error> {
        namespace shaders = detail::picture_shaders;
        namespace wide = detail::wide_picture_shaders;

        const auto format = source.format();
        const auto on_column =
            m_siting == media::chroma_siting::left || m_siting == media::chroma_siting::top_left ? 1U : 0U;
        const auto on_row = m_siting == media::chroma_siting::top_left ? 1U : 0U;
        if (m_format != media::frame_format::nv12) {
            if (!std::ranges::contains(wide_sources, format)) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format(
                        "the picture is in VkFormat {}, and an encoder of 10-bit frames takes "
                        "a2b10g10r10 or a2r10g10b10 unorm, r16g16b16a16 unorm or sfloat, r32g32b32a32 "
                        "sfloat, or b10g11r11 or e5b9g9r9 ufloat pictures",
                        std::to_underlying(format)),
                });
            }

            const auto bt2020 = m_matrix == media::matrix::bt2020;
            const auto extent = picture.image.extent();
            commands.claim(picture.image);
            auto pass = commands.compute({.name = "wide input picture"});
            pass.bind(m_pipeline);
            pass.push_descriptors(
                wide::set_0{.source = source, .luma = picture.luma, .chroma = picture.chroma});
            pass.push_constants(wide::constants{
                .red = bt2020 ? 0.2627f : 0.2126f,
                .blue = bt2020 ? 0.0593f : 0.0722f,
                .on_column = on_column,
                .on_row = on_row,
            });
            pass.dispatch((extent.width + 15) / 16, (extent.height + 15) / 16);
            return {};
        }

        const auto encoded =
            format == gpu::vk::format::r8g8b8a8_unorm || format == gpu::vk::format::b8g8r8a8_unorm;
        const auto decoded =
            format == gpu::vk::format::r8g8b8a8_srgb || format == gpu::vk::format::b8g8r8a8_srgb;
        if (!encoded && !decoded) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "the picture is in VkFormat {}, and an encoder takes r8g8b8a8 or b8g8r8a8 pictures, "
                    "unorm or srgb",
                    std::to_underlying(format)),
            });
        }

        const auto extent = picture.image.extent();
        commands.claim(picture.image);
        {
            auto pass = commands.compute({.name = "input picture"});
            pass.bind(m_pipeline);
            pass.push_descriptors(
                shaders::set_0{.source = source, .luma = picture.luma, .chroma = picture.chroma});
            pass.push_constants(shaders::constants{
                .decodes = decoded ? 1U : 0U,
                .on_column = on_column,
                .on_row = on_row,
            });
            pass.dispatch((extent.width + 15) / 16, (extent.height + 15) / 16);
        }

        return {};
    }

    auto picture_pass::copy(gpu::vk::commands& commands, const gpu::vk::image& frame, VkExtent2D extent,
                            const detail::input_picture& picture) const -> std::expected<void, rei::error> {
        const auto wide = m_format != media::frame_format::nv12;
        const auto luma = gpu::vk::image_view::make(
            frame, {.plane = 0, .format = wide ? std::optional{gpu::vk::format::r16_uint} : std::nullopt});
        if (!luma) {
            return std::unexpected(luma.error());
        }
        const auto chroma = gpu::vk::image_view::make(
            frame, {.plane = 1, .format = wide ? std::optional{gpu::vk::format::r16g16_uint} : std::nullopt});
        if (!chroma) {
            return std::unexpected(chroma.error());
        }

        const auto coded = picture.image.extent();
        commands.claim(picture.image);
        auto pass = commands.compute({.name = "frame into input picture"});
        pass.bind(m_copy);
        if (wide) {
            pass.push_descriptors(detail::wide_copy_shaders::set_0{
                .frame_luma = *luma,
                .frame_chroma = *chroma,
                .luma = picture.luma,
                .chroma = picture.chroma,
            });
            pass.push_constants(
                detail::wide_copy_shaders::constants{.width = extent.width, .height = extent.height});
        } else {
            pass.push_descriptors(detail::copy_shaders::set_0{
                .frame_luma = *luma,
                .frame_chroma = *chroma,
                .luma = picture.luma,
                .chroma = picture.chroma,
            });
            pass.push_constants(
                detail::copy_shaders::constants{.width = extent.width, .height = extent.height});
        }
        pass.dispatch((coded.width + 15) / 16, (coded.height + 15) / 16);
        return {};
    }

    namespace {
        template <typename CodecType> struct encode_plan {
            typename encode_codec<CodecType>::capabilities codec;
            VkExtensionProperties header;
            VkExtent2D coded;
            typename encode_codec<CodecType>::level level;
            VkFormat input;
            VkFormat reference;
            VkDeviceSize size_alignment;
            std::uint64_t most_bitrate;
            std::uint32_t slots;
            std::uint32_t references;
        };

        template <typename CodecType>
        auto encode_plan_for(const gpu::vk::device& device, const profile<encode_codec<CodecType>>& wanted,
                             const detail::encode_shape<CodecType>& shape)
            -> std::expected<encode_plan<CodecType>, rei::error> {
            using codec_type = encode_codec<CodecType>;
            const auto& name = device.physical().name;
            const auto codec = CodecType::name();
            const auto [width, height] = shape.extent;
            const auto depth = depth_of(shape.format);

            if (!device.video_encode_queue()) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "'{}' was made without a video encode queue: make the device with video_encode on "
                        "a GPU whose driver encodes through Vulkan Video",
                        name),
                });
            }
            if (!device.has_extension(codec_type::extension)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("'{}' has no encoder for {}: its video encode queue lacks {}", name, codec,
                                codec_type::extension),
                });
            }

            auto offered = typename codec_type::capabilities{.sType = codec_type::capabilities_type};
            auto encode = VkVideoEncodeCapabilitiesKHR{
                .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_CAPABILITIES_KHR,
                .pNext = &offered,
            };
            auto capabilities = VkVideoCapabilitiesKHR{
                .sType = VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR,
                .pNext = &encode,
            };
            const auto asked = device.instance().raw().vkGetPhysicalDeviceVideoCapabilitiesKHR(
                device.physical().handle, &wanted.info, &capabilities);
            if (refuses(asked)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("'{}' has no encoder for {} at {} bits", name, codec, depth),
                });
            }
            if (asked != VK_SUCCESS) {
                return std::unexpected(vulkan_failure(asked, "vkGetPhysicalDeviceVideoCapabilitiesKHR"));
            }

            const auto header = codec_type::header;
            if (std::string_view{capabilities.stdHeaderVersion.extensionName} !=
                    std::string_view{header.extensionName} ||
                capabilities.stdHeaderVersion.specVersion < header.specVersion) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "'{}' takes {}'s encode Std header at version {:#x}, older than the {:#x} rei "
                        "was built with",
                        name, codec, capabilities.stdHeaderVersion.specVersion, header.specVersion),
                });
            }

            const auto alignment = codec_type::alignment(offered);
            const auto step = VkExtent2D{
                .width = std::max({alignment.width, encode.encodeInputPictureGranularity.width, 1U}),
                .height = std::max({alignment.height, encode.encodeInputPictureGranularity.height, 1U}),
            };
            if (codec_type::crops && (width % 2 != 0 || height % 2 != 0)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("rei codes {} pictures of even width and height, and {}x{} was asked", codec,
                                width, height),
                });
            }
            if (!codec_type::crops && (width % step.width != 0 || height % step.height != 0)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("'{}' codes {} pictures in steps of {}x{}, and {}x{} is no multiple of them",
                                name, codec, step.width, step.height, width, height),
                });
            }

            const auto coded = VkExtent2D{
                .width = aligned(width, step.width),
                .height = aligned(height, step.height),
            };
            const auto& smallest = capabilities.minCodedExtent;
            const auto& largest = capabilities.maxCodedExtent;
            if (coded.width > largest.width || coded.height > largest.height ||
                coded.width < smallest.width || coded.height < smallest.height) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("'{}' encodes {} from {}x{} up to {}x{}, and {}x{} was asked", name, codec,
                                smallest.width, smallest.height, largest.width, largest.height, width,
                                height),
                });
            }
            if constexpr (requires { codec_type::least_rows; }) {
                if (coded.height < codec_type::least_rows) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format("rei encodes {} pictures of {} rows and more, and {}x{} was asked", codec,
                                    codec_type::least_rows, width, height),
                    });
                }
            }

            if (capabilities.maxDpbSlots < encode_slots || capabilities.maxActiveReferencePictures < 1 ||
                !codec_type::predicts(offered)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "'{}' keeps {} reference pictures with {} active for {}, and rei's P pictures "
                        "need {} and a single reference to the last picture",
                        name, capabilities.maxDpbSlots, capabilities.maxActiveReferencePictures, codec,
                        encode_slots),
                });
            }
            if (shape.b_frames > 0) {
                auto both_ways = false;
                if constexpr (requires { codec_type::bidirectional(offered); }) {
                    both_ways = codec_type::bidirectional(offered);
                }
                if (!both_ways || capabilities.maxDpbSlots < bidirectional_slots ||
                    capabilities.maxActiveReferencePictures < 2) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format("'{}' has no B pictures for {} as rei plans them: they need a reference "
                                    "each way, {} reference pictures and 2 active, and it keeps {} with {} "
                                    "active",
                                    name, codec, bidirectional_slots, capabilities.maxDpbSlots,
                                    capabilities.maxActiveReferencePictures),
                    });
                }
            }

            const auto mode = shape.bitrate ? VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR
                                            : VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR;
            if ((encode.rateControlModes & mode) == 0) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("'{}' offers no {} rate control for {}", name,
                                shape.bitrate ? "variable" : "disabled", codec),
                });
            }
            if (shape.bitrate > encode.maxBitrate) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("'{}' encodes {} at up to {} bits a second, and {} was asked", name, codec,
                                encode.maxBitrate, *shape.bitrate),
                });
            }

            const auto feedback = VkVideoEncodeFeedbackFlagsKHR{
                VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR |
                    VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR,
            };
            if ((encode.supportedEncodeFeedbackFlags & feedback) != feedback) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("'{}' reports no bitstream offset or no bytes written for {}", name, codec),
                });
            }

            const auto level = shape.level(coded);
            const auto most = codec_type::max_level(offered);
            if (!level) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("no level of {} holds {}x{} at the rate and bitrate asked", codec, width,
                                height),
                });
            }
            if (std::to_underlying(*level) > std::to_underlying(most)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("'{}' encodes {} up to level {}, and {}x{} needs level {}", name, codec,
                                codec_type::level_name(most), width, height, codec_type::level_name(*level)),
                });
            }

            const auto usage = static_cast<VkImageUsageFlags>(input_usage);
            const auto inputs = video_formats(device, wanted.list, usage);
            if (!inputs && !refuses(inputs.error())) {
                return std::unexpected(
                    vulkan_failure(inputs.error(), "vkGetPhysicalDeviceVideoFormatPropertiesKHR"));
            }

            const auto mutable_extended =
                VkImageCreateFlags{VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT};
            const auto wanted_format = format_of(shape.format);
            const auto offered_inputs = inputs.value_or(std::vector<VkVideoFormatPropertiesKHR>{});
            const auto input =
                std::ranges::find_if(offered_inputs, [&](const VkVideoFormatPropertiesKHR& format) -> bool {
                    return format.format == wanted_format && format.imageType == VK_IMAGE_TYPE_2D &&
                           format.imageTiling == VK_IMAGE_TILING_OPTIMAL &&
                           (format.imageUsageFlags & usage) == usage &&
                           (format.imageCreateFlags & mutable_extended) == mutable_extended;
                });
            if (input == offered_inputs.end()) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "'{}' offers no optimal {}-bit input picture for {} that is mutable in format, "
                        "has extended usage and serves video_encode_src, storage and transfer_src",
                        name, depth, codec),
                });
            }

            const auto references =
                video_formats(device, wanted.list, VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR);
            if (!references && !refuses(references.error())) {
                return std::unexpected(
                    vulkan_failure(references.error(), "vkGetPhysicalDeviceVideoFormatPropertiesKHR"));
            }

            const auto offered_references = references.value_or(std::vector<VkVideoFormatPropertiesKHR>{});
            const auto reference = std::ranges::find_if(
                offered_references, [&](const VkVideoFormatPropertiesKHR& format) -> bool {
                    return format.format == wanted_format && format.imageType == VK_IMAGE_TYPE_2D &&
                           format.imageTiling == VK_IMAGE_TILING_OPTIMAL;
                });
            if (reference == offered_references.end()) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("'{}' offers no optimal {}-bit reference picture for {}", name, depth, codec),
                });
            }

            offered.pNext = nullptr;
            return encode_plan<CodecType>{
                .codec = offered,
                .header = header,
                .coded = coded,
                .level = *level,
                .input = input->format,
                .reference = reference->format,
                .size_alignment = std::max<VkDeviceSize>(capabilities.minBitstreamBufferSizeAlignment, 1),
                .most_bitrate = encode.maxBitrate,
                .slots = shape.b_frames > 0 ? bidirectional_slots : encode_slots,
                .references = shape.b_frames > 0 ? 2U : 1U,
            };
        }
    } // namespace

    template <typename CodecType> struct encode_session<CodecType>::state {
        gpu::vk::device device;
        gpu::vk::queue queue;
        profile<encode_codec<CodecType>> wanted;
        encode_plan<CodecType> chosen;
        std::string name;
        VkVideoSessionKHR session{};
        std::vector<VkDeviceMemory> memory;
        VkVideoSessionParametersKHR parameters{};
        VkQueryPool queries{};
        std::optional<gpu::vk::image> references;
        std::vector<detail::input_picture> inputs;
        std::vector<gpu::vk::buffer> bitstreams;
        std::optional<gpu::vk::ticket> last;
        bool started{false};

        state(gpu::vk::device device, gpu::vk::queue queue, const detail::encode_shape<CodecType>& shape,
              const encode_plan<CodecType>& chosen, std::string_view name)
            : device(std::move(device)), queue(std::move(queue)), wanted(shape.codec, shape.format),
              chosen(chosen), name(name) {}

        state(const state& other) = delete;
        auto operator=(const state& other) -> state& = delete;

        ~state() {
            if (last && !device.done(*last)) {
                std::ignore = device.wait(*last);
            }

            const auto& raw = device.raw();
            if (queries != VK_NULL_HANDLE) {
                raw.vkDestroyQueryPool(device.handle(), queries, nullptr);
            }
            if (parameters != VK_NULL_HANDLE) {
                raw.vkDestroyVideoSessionParametersKHR(device.handle(), parameters, nullptr);
            }
            if (session != VK_NULL_HANDLE) {
                raw.vkDestroyVideoSessionKHR(device.handle(), session, nullptr);
            }
            for (const VkDeviceMemory block : memory) {
                raw.vkFreeMemory(device.handle(), block, nullptr);
            }
        }
    };

    template <typename CodecType>
    encode_session<CodecType>::encode_session(std::unique_ptr<encode_session::state> state) noexcept
        : m_state(std::move(state)) {}

    template <typename CodecType>
    encode_session<CodecType>::encode_session(encode_session&& other) noexcept = default;

    template <typename CodecType>
    auto encode_session<CodecType>::operator=(encode_session&& other) noexcept -> encode_session& = default;

    template <typename CodecType> encode_session<CodecType>::~encode_session() = default;

    template <typename CodecType>
    auto encode_session<CodecType>::check(const gpu::vk::device& device,
                                          const detail::encode_shape<CodecType>& shape)
        -> std::expected<void, rei::error> {
        const auto wanted = profile<encode_codec<CodecType>>{shape.codec, shape.format};
        return encode_plan_for(device, wanted, shape).transform([](const encode_plan<CodecType>&) -> void {});
    }

    template <typename CodecType>
    auto encode_session<CodecType>::make(const gpu::vk::device& device,
                                         const detail::encode_shape<CodecType>& shape, std::string_view name)
        -> std::expected<encode_session, rei::error> {
        const auto planned = [&] -> std::expected<encode_plan<CodecType>, rei::error> {
            const auto wanted = profile<encode_codec<CodecType>>{shape.codec, shape.format};
            return encode_plan_for(device, wanted, shape);
        }();
        if (!planned) {
            return std::unexpected(planned.error());
        }

        auto made = std::make_unique<encode_session::state>(device, *device.video_encode_queue(), shape,
                                                            *planned, name);
        auto& self = *made;
        const auto& raw = device.raw();

        const auto info = VkVideoSessionCreateInfoKHR{
            .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR,
            .queueFamilyIndex = self.queue.family(),
            .pVideoProfile = &self.wanted.info,
            .pictureFormat = planned->input,
            .maxCodedExtent = planned->coded,
            .referencePictureFormat = planned->reference,
            .maxDpbSlots = planned->slots,
            .maxActiveReferencePictures = planned->references,
            .pStdHeaderVersion = &self.chosen.header,
        };
        if (const auto result = raw.vkCreateVideoSessionKHR(device.handle(), &info, nullptr, &self.session);
            result != VK_SUCCESS) {
            return std::unexpected(vulkan_failure(result, "vkCreateVideoSessionKHR"));
        }
        if (auto bound = bind_memory(device, self.session, self.memory); !bound) {
            return std::unexpected(std::move(bound).error());
        }

        const auto feedback = VkQueryPoolVideoEncodeFeedbackCreateInfoKHR{
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_VIDEO_ENCODE_FEEDBACK_CREATE_INFO_KHR,
            .pNext = &self.wanted.info,
            .encodeFeedbackFlags = VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR |
                                   VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR,
        };
        const auto pool = VkQueryPoolCreateInfo{
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .pNext = &feedback,
            .queryType = VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR,
            .queryCount = shape.in_flight,
        };
        if (const auto result = raw.vkCreateQueryPool(device.handle(), &pool, nullptr, &self.queries);
            result != VK_SUCCESS) {
            return std::unexpected(vulkan_failure(result, "vkCreateQueryPool"));
        }

        auto references =
            gpu::vk::image::make(device, {
                                             .format = static_cast<gpu::vk::format>(planned->reference),
                                             .extent =
                                                 {
                                                     .width = planned->coded.width,
                                                     .height = planned->coded.height,
                                                 },
                                             .usage = gpu::vk::image_usage::video_encode_dpb,
                                             .array_layers = planned->slots,
                                             .video_profiles = self.wanted.list,
                                             .name = std::format("{} references", name),
                                         });
        if (!references) {
            return std::unexpected(std::move(references).error());
        }
        self.references = std::move(*references);

        const auto sample_bytes = shape.format == media::frame_format::nv12 ? 1U : 2U;
        const auto raw_size =
            std::uint64_t{planned->coded.width} * planned->coded.height * 3 / 2 * sample_bytes;
        const auto alignment = planned->size_alignment;
        for (auto i = 0U; i < shape.in_flight; i++) {
            auto input = detail::input_picture::make(device, self.wanted.list, shape.format, planned->coded,
                                                     std::format("{} input {}", name, i));
            if (!input) {
                return std::unexpected(std::move(input).error());
            }
            self.inputs.push_back(*std::move(input));

            auto bitstream = gpu::vk::buffer::make(
                device, {
                            .size = ((raw_size + alignment - 1) / alignment) * alignment,
                            .usage = gpu::vk::buffer_usage::video_encode_dst,
                            .host = gpu::vk::host_access::read_write,
                            .video_profiles = self.wanted.list,
                            .name = std::format("{} bitstream {}", name, i),
                        });
            if (!bitstream) {
                return std::unexpected(std::move(bitstream).error());
            }
            self.bitstreams.push_back(*std::move(bitstream));
        }

        return encode_session{std::move(made)};
    }

    template <typename CodecType>
    auto encode_session<CodecType>::capabilities() const noexcept -> const
        typename encode_codec<CodecType>::capabilities& {
        return m_state->chosen.codec;
    }

    template <typename CodecType>
    auto encode_session<CodecType>::most_bitrate() const noexcept -> std::uint64_t {
        return m_state->chosen.most_bitrate;
    }

    template <typename CodecType> auto encode_session<CodecType>::coded() const noexcept -> VkExtent2D {
        return m_state->chosen.coded;
    }

    template <typename CodecType>
    auto encode_session<CodecType>::level() const noexcept -> typename encode_codec<CodecType>::level {
        return m_state->chosen.level;
    }

    template <typename CodecType> auto encode_session<CodecType>::outputs() const noexcept -> std::size_t {
        return m_state->inputs.size();
    }

    template <typename CodecType>
    auto encode_session<CodecType>::input(std::size_t output) const noexcept -> const detail::input_picture& {
        return m_state->inputs[output];
    }

    template <typename CodecType>
    auto encode_session<CodecType>::parameters(const typename encode_codec<CodecType>::parameters& codec)
        -> std::expected<std::vector<std::byte>, rei::error> {
        auto& self = *m_state;
        const auto& raw = self.device.raw();

        const auto info = VkVideoSessionParametersCreateInfoKHR{
            .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR,
            .pNext = &codec,
            .videoSession = self.session,
        };
        VkVideoSessionParametersKHR made{};
        if (const auto result =
                raw.vkCreateVideoSessionParametersKHR(self.device.handle(), &info, nullptr, &made);
            result != VK_SUCCESS) {
            return std::unexpected(vulkan_failure(result, "vkCreateVideoSessionParametersKHR"));
        }
        if (self.parameters != VK_NULL_HANDLE) {
            if (self.last) {
                if (auto waited = self.device.wait(*self.last); !waited) {
                    raw.vkDestroyVideoSessionParametersKHR(self.device.handle(), made, nullptr);
                    return std::unexpected(std::move(waited).error());
                }
            }
            raw.vkDestroyVideoSessionParametersKHR(self.device.handle(), self.parameters, nullptr);
        }
        self.parameters = made;

        auto asked = VkVideoEncodeSessionParametersGetInfoKHR{
            .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_PARAMETERS_GET_INFO_KHR,
            .videoSessionParameters = self.parameters,
        };
        if constexpr (requires { encode_codec<CodecType>::parameter_sets; }) {
            asked.pNext = &encode_codec<CodecType>::parameter_sets;
        }
        auto overrides = VkVideoEncodeSessionParametersFeedbackInfoKHR{
            .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_PARAMETERS_FEEDBACK_INFO_KHR,
        };
        auto size = std::size_t{};
        if (const auto result = raw.vkGetEncodedVideoSessionParametersKHR(self.device.handle(), &asked,
                                                                          &overrides, &size, nullptr);
            result != VK_SUCCESS) {
            return std::unexpected(vulkan_failure(result, "vkGetEncodedVideoSessionParametersKHR"));
        }

        auto bytes = std::vector<std::byte>(size);
        if (const auto result = raw.vkGetEncodedVideoSessionParametersKHR(self.device.handle(), &asked,
                                                                          &overrides, &size, bytes.data());
            result != VK_SUCCESS) {
            return std::unexpected(vulkan_failure(result, "vkGetEncodedVideoSessionParametersKHR"));
        }
        bytes.resize(size);

        return bytes;
    }

    template <typename CodecType>
    auto encode_session<CodecType>::encode(
        const detail::encode_step<CodecType>& step, const VkVideoEncodeRateControlInfoKHR& rate,
        std::optional<std::reference_wrapper<const VkVideoEncodeRateControlInfoKHR>> restated)
        -> std::expected<gpu::vk::ticket, rei::error> {
        auto& self = *m_state;
        const auto& raw = self.device.raw();
        const auto& input = self.inputs[step.output];
        const auto& bitstream = self.bitstreams[step.output];
        const auto query = static_cast<std::uint32_t>(step.output);

        if (self.parameters == VK_NULL_HANDLE) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "an encode before the session has parameters",
            });
        }

        auto commands = self.queue.record(std::format("encode {}", self.name));
        commands.acquire(input.image);
        commands.barrier({
            {
                .target = input.image,
                .from = gpu::vk::access::video_encode_src,
                .to = gpu::vk::access::video_encode_src,
            },
            {
                .target = *self.references,
                .from = gpu::vk::access::video_encode_dpb,
                .to = gpu::vk::access::video_encode_dpb,
            },
        });
        const VkCommandBuffer recording = commands.handle();

        const auto written = VkBufferMemoryBarrier2{
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR,
            .srcAccessMask = VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR,
            .dstStageMask = VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR,
            .dstAccessMask = VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = bitstream.handle(),
            .offset = 0,
            .size = VK_WHOLE_SIZE,
        };
        const auto before = VkDependencyInfo{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .bufferMemoryBarrierCount = 1,
            .pBufferMemoryBarriers = &written,
        };
        raw.vkCmdPipelineBarrier2(recording, &before);
        raw.vkCmdResetQueryPool(recording, self.queries, query, 1);

        const VkImageView dpb = self.references->view().handle();
        auto resources = std::vector<VkVideoPictureResourceInfoKHR>{};
        for (const auto& reference : step.references) {
            resources.push_back(resource(dpb, reference.slot, self.chosen.coded));
        }
        resources.push_back(resource(dpb, step.slot, self.chosen.coded));

        auto slots = std::vector<VkVideoReferenceSlotInfoKHR>{};
        for (auto i = 0uz; i < step.references.size(); i++) {
            slots.push_back({
                .sType = VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                .pNext = &step.references[i].codec,
                .slotIndex = step.references[i].slot,
                .pPictureResource = &resources[i],
            });
        }
        slots.push_back({
            .sType = VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
            .pNext = &step.setup,
            .slotIndex = -1,
            .pPictureResource = &resources.back(),
        });

        const auto begin = VkVideoBeginCodingInfoKHR{
            .sType = VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
            .pNext = self.started ? &rate : nullptr,
            .videoSession = self.session,
            .videoSessionParameters = self.parameters,
            .referenceSlotCount = static_cast<std::uint32_t>(slots.size()),
            .pReferenceSlots = slots.data(),
        };
        raw.vkCmdBeginVideoCodingKHR(recording, &begin);

        if (!self.started || restated) {
            auto flags = VkVideoCodingControlFlagsKHR{VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR};
            if (!self.started) {
                flags |= VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR;
            }
            const auto control = VkVideoCodingControlInfoKHR{
                .sType = VK_STRUCTURE_TYPE_VIDEO_CODING_CONTROL_INFO_KHR,
                .pNext = restated ? &restated->get() : &rate,
                .flags = flags,
            };
            raw.vkCmdControlVideoCodingKHR(recording, &control);
        }

        raw.vkCmdBeginQuery(recording, self.queries, query, 0);
        auto setup = slots.back();
        setup.slotIndex = step.slot;
        const auto encode = VkVideoEncodeInfoKHR{
            .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_INFO_KHR,
            .pNext = &step.codec,
            .dstBuffer = bitstream.handle(),
            .dstBufferOffset = 0,
            .dstBufferRange = bitstream.size(),
            .srcPictureResource = resource(input.image.view().handle(), 0, self.chosen.coded),
            .pSetupReferenceSlot = &setup,
            .referenceSlotCount = static_cast<std::uint32_t>(step.references.size()),
            .pReferenceSlots = step.references.empty() ? nullptr : slots.data(),
        };
        raw.vkCmdEncodeVideoKHR(recording, &encode);
        raw.vkCmdEndQuery(recording, self.queries, query);

        const auto end = VkVideoEndCodingInfoKHR{.sType = VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR};
        raw.vkCmdEndVideoCodingKHR(recording, &end);

        const auto readable = VkBufferMemoryBarrier2{
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR,
            .srcAccessMask = VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR,
            .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
            .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = bitstream.handle(),
            .offset = 0,
            .size = VK_WHOLE_SIZE,
        };
        const auto after = VkDependencyInfo{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .bufferMemoryBarrierCount = 1,
            .pBufferMemoryBarriers = &readable,
        };
        raw.vkCmdPipelineBarrier2(recording, &after);
        commands.release(input.image, self.device.queue());

        const auto ticket = self.queue.submit(std::move(commands));
        if (!ticket) {
            return std::unexpected(ticket.error());
        }

        self.started = true;
        self.last = *ticket;
        return *ticket;
    }

    template <typename CodecType>
    auto encode_session<CodecType>::read(std::size_t output) const
        -> std::expected<std::vector<std::byte>, rei::error> {
        const auto& self = *m_state;
        const auto& bitstream = self.bitstreams[output];

        auto results = std::array<std::uint64_t, 3>{};
        const auto result = self.device.raw().vkGetQueryPoolResults(
            self.device.handle(), self.queries, static_cast<std::uint32_t>(output), 1, sizeof(results),
            results.data(), sizeof(results), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_STATUS_BIT_KHR);
        if (result != VK_SUCCESS) {
            return std::unexpected(vulkan_failure(result, "vkGetQueryPoolResults"));
        }

        if (auto usable = detail::check_feedback(results, bitstream.size()); !usable) {
            return std::unexpected(std::move(usable).error());
        }

        const auto [offset, size, status] = results;
        auto bytes = std::vector<std::byte>(size);
        if (auto copied = bitstream.read(bytes, offset); !copied) {
            return std::unexpected(std::move(copied).error());
        }

        return bytes;
    }

    template class encode_session<media::av1>;
    template class encode_session<media::h264>;
    template class encode_session<media::h265>;
} // namespace rei::media::vk::detail
