#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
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
#include "rei/media/vk/session.hpp"

namespace rei::media::vk::detail {
    namespace {
        constexpr auto output_usage = gpu::vk::image_usage::video_decode_dst |
                                      gpu::vk::image_usage::transfer_src | gpu::vk::image_usage::sampled;
        constexpr auto smallest_bitstream = std::uint64_t{1} << 18;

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
} // namespace rei::media::vk::detail
