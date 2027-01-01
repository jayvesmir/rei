#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/detail/access.hpp"
#include "rei/gpu/vk/detail/formats.hpp"
#include "rei/gpu/vk/detail/state.hpp"
#include "rei/gpu/vk/error_code.hpp"
#include "rei/gpu/vk/image.hpp"

namespace rei::gpu::vk {
    namespace {
        constexpr auto usage_names = std::to_array<std::pair<vk::image_usage, std::string_view>>({
            {vk::image_usage::transfer_src, "transfer_src"},
            {vk::image_usage::transfer_dst, "transfer_dst"},
            {vk::image_usage::sampled, "sampled"},
            {vk::image_usage::storage, "storage"},
            {vk::image_usage::color_attachment, "color_attachment"},
            {vk::image_usage::depth_stencil_attachment, "depth_stencil_attachment"},
            {vk::image_usage::video_decode_dst, "video_decode_dst"},
            {vk::image_usage::video_decode_dpb, "video_decode_dpb"},
            {vk::image_usage::video_encode_src, "video_encode_src"},
            {vk::image_usage::video_encode_dpb, "video_encode_dpb"},
        });

        constexpr auto flag_names = std::to_array<std::pair<VkImageCreateFlags, std::string_view>>({
            {VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, "cube_compatible"},
            {VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, "mutable_format"},
            {VK_IMAGE_CREATE_EXTENDED_USAGE_BIT, "extended_usage"},
        });

        auto extended_usage(const vk::image_options& options) noexcept -> bool {
            return !detail::info_of(options.format).planes.empty() &&
                   vk::has(options.usage, vk::image_usage::video_encode_src) &&
                   (vk::has(options.usage, vk::image_usage::sampled) ||
                    vk::has(options.usage, vk::image_usage::storage) ||
                    vk::has(options.usage, vk::image_usage::color_attachment));
        }

        auto mutable_format(const vk::image_options& options) noexcept -> bool {
            return extended_usage(options) || (!detail::info_of(options.format).planes.empty() &&
                                               (vk::has(options.usage, vk::image_usage::sampled) ||
                                                vk::has(options.usage, vk::image_usage::storage)));
        }

        auto check(const vk::device& device, const vk::image_options& options)
            -> std::expected<vk::access, rei::error> {
            const auto what = detail::quoted(options.name, "image");
            const auto& extent = options.extent;
            const auto usage = options.usage;
            const auto decodes = vk::has(usage, vk::image_usage::video_decode_dst) ||
                                 vk::has(usage, vk::image_usage::video_decode_dpb);
            const auto encodes = vk::has(usage, vk::image_usage::video_encode_src) ||
                                 vk::has(usage, vk::image_usage::video_encode_dpb);

            if (options.format == vk::format::undefined) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("{}: format is undefined", what),
                });
            }
            if (std::to_underlying(usage) == 0) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("{}: usage is empty", what),
                });
            }
            if (extent.width == 0 || extent.height == 0 || extent.depth == 0) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("{}: extent {}x{}x{} has a side of 0", what, extent.width, extent.height,
                                extent.depth),
                });
            }
            if (options.array_layers == 0) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("{}: array_layers is 0", what),
                });
            }
            if (extent.depth > 1 && (options.array_layers > 1 || options.cube)) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("{}: a 3D image can't have array layers or be a cube", what),
                });
            }
            if (options.cube && (extent.width != extent.height || options.array_layers % 6 != 0)) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("{}: a cube needs square sides and a multiple of 6 array layers", what),
                });
            }
            if (options.mip_levels == 0 || options.mip_levels > vk::mip_count(extent)) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("{}: {} mip levels, and {}x{}x{} has room for 1 to {}", what,
                                options.mip_levels, extent.width, extent.height, extent.depth,
                                vk::mip_count(extent)),
                });
            }
            if (!std::has_single_bit(options.samples) || options.samples > 64) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("{}: {} samples, and that isn't a power of two up to 64", what,
                                options.samples),
                });
            }
            if (options.samples > 1 && (options.mip_levels > 1 || extent.depth > 1 || options.cube)) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("{}: a multisampled image has one mip level, two dimensions and no cube",
                                what),
                });
            }

            const auto format = detail::info_of(options.format);
            for (auto i = 0uz; i < format.planes.size(); i++) {
                const auto& plane = format.planes[i];
                if (extent.width % plane.width_divisor != 0 || extent.height % plane.height_divisor != 0) {
                    return std::unexpected(rei::error{
                        vk::error_code::invalid_argument,
                        std::format(
                            "{}: plane {} of {} needs a width that is a multiple of {} and a height that "
                            "is a multiple of {}, and the extent is {}x{}",
                            what, i, format.name, plane.width_divisor, plane.height_divisor, extent.width,
                            extent.height),
                    });
                }
            }

            const auto undecodable = decodes && !device.video_decode_queue();
            if (undecodable || (encodes && !device.video_encode_queue())) {
                return std::unexpected(rei::error{
                    vk::error_code::missing_extension,
                    std::format("{}: a video usage needs a device with a video {} queue, and '{}' was made "
                                "without one",
                                what, undecodable ? "decode" : "encode", device.physical().name),
                });
            }

            auto home = options.home;
            if (!home) {
                if (vk::has(usage, vk::image_usage::storage)) {
                    home = vk::access::shader_write;
                } else if (vk::has(usage, vk::image_usage::sampled)) {
                    home = vk::access::shader_read;
                } else if (vk::has(usage, vk::image_usage::color_attachment)) {
                    home = vk::access::color_attachment;
                } else if (vk::has(usage, vk::image_usage::depth_stencil_attachment)) {
                    home = vk::access::depth_attachment;
                } else if (vk::has(usage, vk::image_usage::transfer_src)) {
                    home = vk::access::transfer_src;
                } else if (vk::has(usage, vk::image_usage::transfer_dst)) {
                    home = vk::access::transfer_dst;
                } else if (vk::has(usage, vk::image_usage::video_decode_dpb)) {
                    home = vk::access::video_decode_dpb;
                } else if (vk::has(usage, vk::image_usage::video_decode_dst)) {
                    home = vk::access::video_decode_dst;
                } else if (vk::has(usage, vk::image_usage::video_encode_dpb)) {
                    home = vk::access::video_encode_dpb;
                } else if (vk::has(usage, vk::image_usage::video_encode_src)) {
                    home = vk::access::video_encode_src;
                } else {
                    return std::unexpected(rei::error{
                        vk::error_code::invalid_argument,
                        std::format("{}: usage has no bit rei knows", what),
                    });
                }
            }

            auto problem = std::string_view{"is unknown"};
            switch (*home) {
            case vk::access::shader_read:
                problem = vk::has(usage, vk::image_usage::sampled) ? "" : "needs the sampled usage";
                break;
            case vk::access::shader_write:
                problem = vk::has(usage, vk::image_usage::sampled) || vk::has(usage, vk::image_usage::storage)
                              ? ""
                              : "needs the sampled or storage usage";
                break;
            case vk::access::color_attachment:
                problem = vk::has(usage, vk::image_usage::color_attachment)
                              ? ""
                              : "needs the color_attachment usage";
                break;
            case vk::access::depth_attachment:
            case vk::access::depth_read:
                problem = vk::has(usage, vk::image_usage::depth_stencil_attachment)
                              ? ""
                              : "needs the depth_stencil_attachment usage";
                break;
            case vk::access::transfer_src:
                problem = vk::has(usage, vk::image_usage::transfer_src) ? "" : "needs the transfer_src usage";
                break;
            case vk::access::transfer_dst:
                problem = vk::has(usage, vk::image_usage::transfer_dst) ? "" : "needs the transfer_dst usage";
                break;
            case vk::access::video_decode_dst:
                problem = vk::has(usage, vk::image_usage::video_decode_dst)
                              ? ""
                              : "needs the video_decode_dst usage";
                break;
            case vk::access::video_decode_dpb:
                problem = vk::has(usage, vk::image_usage::video_decode_dpb)
                              ? ""
                              : "needs the video_decode_dpb usage";
                break;
            case vk::access::video_encode_src:
                problem = vk::has(usage, vk::image_usage::video_encode_src)
                              ? ""
                              : "needs the video_encode_src usage";
                break;
            case vk::access::video_encode_dpb:
                problem = vk::has(usage, vk::image_usage::video_encode_dpb)
                              ? ""
                              : "needs the video_encode_dpb usage";
                break;
            case vk::access::manual:
                problem = "";
                break;
            case vk::access::undefined:
                problem = "isn't a place an image can stay";
                break;
            case vk::access::present:
                problem = "is for swapchain images";
                break;
            }
            if (!problem.empty()) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("{}: home {} {}", what, detail::use_of(*home).name, problem),
                });
            }

            return *home;
        }
    } // namespace

    auto image::state::resting(std::uint32_t queue) const -> std::optional<vk::access> {
        if (queue == device->home_queue(home)) {
            return home;
        }

        const auto stages = detail::stages_of(device->queues[queue]->flags);
        const auto decodes = (stages & VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR) != 0;
        const auto encodes = (stages & VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR) != 0;
        if (decodes && vk::has(usage, vk::image_usage::video_decode_dpb)) {
            return vk::access::video_decode_dpb;
        }
        if (decodes && vk::has(usage, vk::image_usage::video_decode_dst)) {
            return vk::access::video_decode_dst;
        }
        if (encodes && vk::has(usage, vk::image_usage::video_encode_dpb)) {
            return vk::access::video_encode_dpb;
        }
        if (encodes && vk::has(usage, vk::image_usage::video_encode_src)) {
            return vk::access::video_encode_src;
        }

        return std::nullopt;
    }

    auto image::state::release_barrier(std::uint32_t sender, std::uint32_t receiver) const
        -> VkImageMemoryBarrier2 {
        const auto before = detail::use_of(resting(sender).value_or(home));
        const auto after = detail::use_of(resting(receiver).value_or(home));

        return {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = before.stages,
            .srcAccessMask = before.access,
            .dstStageMask = VK_PIPELINE_STAGE_2_NONE,
            .dstAccessMask = VK_ACCESS_2_NONE,
            .oldLayout = before.layout,
            .newLayout = after.layout,
            .srcQueueFamilyIndex = device->queues[sender]->family,
            .dstQueueFamilyIndex = device->queues[receiver]->family,
            .image = handle,
            .subresourceRange = range(),
        };
    }

    auto image::state::acquire_barrier(std::uint32_t sender, std::uint32_t receiver) const
        -> VkImageMemoryBarrier2 {
        const auto before = detail::use_of(resting(sender).value_or(home));
        const auto after = detail::use_of(resting(receiver).value_or(home));

        return {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
            .srcAccessMask = VK_ACCESS_2_NONE,
            .dstStageMask = after.stages,
            .dstAccessMask = after.access,
            .oldLayout = before.layout,
            .newLayout = after.layout,
            .srcQueueFamilyIndex = device->queues[sender]->family,
            .dstQueueFamilyIndex = device->queues[receiver]->family,
            .image = handle,
            .subresourceRange = range(),
        };
    }

    auto image::state::range() const noexcept -> VkImageSubresourceRange {
        return {
            .aspectMask = detail::info_of(format).aspects,
            .baseMipLevel = 0,
            .levelCount = mip_levels,
            .baseArrayLayer = 0,
            .layerCount = array_layers,
        };
    }

    auto image::state::extent_of(std::uint32_t mip) const noexcept -> vk::extent {
        return {
            .width = std::max(extent.width >> mip, 1U),
            .height = std::max(extent.height >> mip, 1U),
            .depth = std::max(extent.depth >> mip, 1U),
        };
    }

    auto image::state::label(const VkImageSubresourceRange& range) const -> std::string {
        auto text = detail::label(name, "image");

        if (mip_levels != 1 && range.levelCount != mip_levels) {
            text += range.levelCount == 1 ? std::format(" mip {}", range.baseMipLevel)
                                          : std::format(" mips {}-{}", range.baseMipLevel,
                                                        range.baseMipLevel + range.levelCount - 1);
        }
        if (array_layers != 1 && range.layerCount != array_layers) {
            text += range.layerCount == 1 ? std::format(" layer {}", range.baseArrayLayer)
                                          : std::format(" layers {}-{}", range.baseArrayLayer,
                                                        range.baseArrayLayer + range.layerCount - 1);
        }

        return text;
    }

    image::state::~state() {
        if (handle == VK_NULL_HANDLE) {
            return;
        }

        device->destroyed++;
        if (home == vk::access::present) {
            return;
        }

        device->retire({
            .label = detail::label(name, "image"),
            .image = handle,
            .range = range(),
            .pending_home = home == vk::access::manual || moved_home ? std::nullopt : resting(holder),
            .holder = released ? std::nullopt : std::optional{holder},
            .allocation = allocation,
            .memory = memory,
            .ticket = released.value_or(vk::ticket{}),
        });
    }

    image_view::state::~state() {
        if (handle == VK_NULL_HANDLE) {
            return;
        }

        device->destroyed++;
        device->retire({.label = own ? std::string{} : detail::label(name, "image view"), .view = handle});
    }

    auto image_view::state::quoted() const -> std::string {
        return detail::quoted(own ? image_name : name, own ? "image" : "image view");
    }

    sampler::state::~state() {
        if (handle == VK_NULL_HANDLE) {
            return;
        }

        device->retire({.label = detail::label(name, "sampler"), .sampler = handle});
    }

    image_view::image_view(std::shared_ptr<image_view::state> state) noexcept : m_state(std::move(state)) {}

    auto image_view::make(const vk::image& image, const vk::image_view_options& options)
        -> std::expected<vk::image_view, rei::error> {
        const auto& source = *image.m_state;
        const auto mips =
            options.mip_levels.value_or(source.mip_levels - std::min(options.first_mip, source.mip_levels));
        const auto layers = options.array_layers.value_or(source.array_layers -
                                                          std::min(options.first_layer, source.array_layers));

        if (mips == 0 || !detail::fits(source.mip_levels, options.first_mip, mips) || layers == 0 ||
            !detail::fits(source.array_layers, options.first_layer, layers)) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format(
                    "{}: {} mip levels from {} and {} array layers from {} don't fit in {}, which has {} "
                    "and {}",
                    detail::quoted(options.name, "image view"), mips, options.first_mip, layers,
                    options.first_layer, detail::quoted(source.name, "image"), source.mip_levels,
                    source.array_layers),
            });
        }

        const auto range = VkImageSubresourceRange{
            .aspectMask = detail::info_of(source.format).aspects,
            .baseMipLevel = options.first_mip,
            .levelCount = mips,
            .baseArrayLayer = options.first_layer,
            .layerCount = layers,
        };

        const auto format = detail::info_of(source.format);
        const auto planes = std::max(format.planes.size(), 1uz);
        if (options.plane && *options.plane >= planes) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format("{}: there is no plane {} in {}, whose format {} has {}",
                            detail::quoted(options.name, "image view"), *options.plane,
                            detail::quoted(source.name, "image"), format.name, planes),
            });
        }

        const auto plane = format.planes.empty() ? std::nullopt : options.plane;
        const auto own = plane ? format.planes[*plane].format : source.format;
        if (options.format && *options.format != own) {
            const auto what = detail::quoted(options.name, "image view");
            const auto wanted = detail::info_of(*options.format);
            const auto viewed = detail::info_of(own);
            const auto subject =
                plane ? std::format("plane {} of {}", *plane, detail::quoted(source.name, "image"))
                      : detail::quoted(source.name, "image");

            if (!source.mutable_format) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("{}: a view of {} in {} needs an image made mutable in format, and rei makes "
                                "only multi-planar images that shaders read mutable",
                                what, subject, wanted.name),
                });
            }
            if (wanted.compatibility.empty() || wanted.compatibility != viewed.compatibility) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("{}: {} ({}) isn't compatible with {} ({}), the format of {}", what,
                                wanted.name, wanted.compatibility, viewed.name, viewed.compatibility,
                                subject),
                });
            }
        }

        return image::_view(image.m_state, range, plane, options.format, options.name, false);
    }

    auto image_view::format() const noexcept -> vk::format {
        return m_state->format;
    }

    auto image_view::extent() const noexcept -> vk::extent {
        return m_state->extent;
    }

    auto image_view::handle() const noexcept -> VkImageView {
        return m_state->handle;
    }

    image::image(std::shared_ptr<image::state> state, vk::image_view view) noexcept
        : m_state(std::move(state)), m_view(std::move(view)) {}

    auto image::_view(const std::shared_ptr<image::state>& image, const VkImageSubresourceRange& range,
                      std::optional<std::uint32_t> plane, std::optional<vk::format> chosen, std::string name,
                      bool own) -> std::expected<vk::image_view, rei::error> {
        auto& context = *image->device;
        const auto format = detail::info_of(image->format);

        auto state = std::make_shared<image_view::state>();
        state->device = image->device;
        state->image = image;
        state->image_name = image->name;
        state->format = chosen.value_or(image->format);
        state->extent = image->extent_of(range.baseMipLevel);
        state->range = range;
        state->plane = plane;
        state->name = std::move(name);
        state->own = own;

        constexpr auto shaders = VkImageUsageFlags{VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT};
        constexpr auto video = VkImageUsageFlags{
            VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR | VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR |
                VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR | VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR,
        };
        constexpr auto viewable = shaders | video | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                  VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        const auto usage = static_cast<VkImageUsageFlags>(image->usage);

        auto viewed = range;
        auto view_usage = usage;
        if (plane) {
            const auto& part = format.planes[*plane];
            state->format = chosen.value_or(part.format);
            state->extent.width /= part.width_divisor;
            state->extent.height /= part.height_divisor;
            viewed.aspectMask = static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_PLANE_0_BIT << *plane);
            view_usage &= shaders;
        } else if (!format.planes.empty()) {
            view_usage &= ~shaders;
        }

        if (image->extended_usage && plane) {
            auto supported = VkFormatProperties{};
            context.instance.raw().vkGetPhysicalDeviceFormatProperties(
                context.physical.handle, static_cast<VkFormat>(state->format), &supported);
            const auto served = std::to_array<std::pair<VkImageUsageFlags, VkFormatFeatureFlags>>({
                {VK_IMAGE_USAGE_SAMPLED_BIT, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT},
                {VK_IMAGE_USAGE_STORAGE_BIT, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT},
                {VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT},
            });

            view_usage = 0;
            for (const auto& [use, feature] : served) {
                if ((usage & use) != 0 && (supported.optimalTilingFeatures & feature) != 0) {
                    view_usage |= use;
                }
            }
        } else if (image->extended_usage) {
            view_usage &= video;
        }

        state->usage = static_cast<vk::image_usage>(view_usage);
        if ((view_usage & viewable) == 0) {
            if (own) {
                return vk::image_view{std::move(state)};
            }

            auto reason = std::format("the usage of {} allows no view", detail::quoted(image->name, "image"));
            if (plane && image->extended_usage) {
                reason = std::format("{} serves none of the usages {} has for plane {}",
                                     detail::info_of(state->format).name,
                                     detail::quoted(image->name, "image"), *plane);
            } else if (plane) {
                reason = std::format("a plane is viewed for shaders, and {} has neither the sampled nor the "
                                     "storage usage",
                                     detail::quoted(image->name, "image"));
            } else if ((usage & shaders) != 0) {
                reason = std::format("shaders read {} one plane at a time, so view one of its {} planes",
                                     detail::quoted(image->name, "image"), format.planes.size());
            }

            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format("{}: {}", detail::quoted(state->name, "image view"), reason),
            });
        }

        auto type = VK_IMAGE_VIEW_TYPE_2D;
        if (image->extent.depth > 1) {
            type = VK_IMAGE_VIEW_TYPE_3D;
        } else if (image->cube && range.layerCount % 6 == 0) {
            type = range.layerCount == 6 ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        } else if (range.layerCount > 1) {
            type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        }

        if (type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY &&
            !context.features[std::to_underlying(vk::feature::image_cube_array)]) {
            return std::unexpected(rei::error{
                vk::error_code::missing_feature,
                std::format("{}: a view of {} cube layers needs the feature image_cube_array",
                            detail::quoted(state->name, "image view"), range.layerCount),
            });
        }

        if (viewed.aspectMask == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
            viewed.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        }

        const auto restricted = VkImageViewUsageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = view_usage,
        };
        const auto info = VkImageViewCreateInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = view_usage == usage ? nullptr : &restricted,
            .image = image->handle,
            .viewType = type,
            .format = static_cast<VkFormat>(state->format),
            .subresourceRange = viewed,
        };
        if (const auto result =
                context.table.vkCreateImageView(context.handle, &info, nullptr, &state->handle);
            result != VK_SUCCESS) {
            return std::unexpected(detail::vulkan_error(result, "vkCreateImageView"));
        }

        context.name(VK_OBJECT_TYPE_IMAGE_VIEW, reinterpret_cast<std::uint64_t>(state->handle), state->name);

        return vk::image_view{std::move(state)};
    }

    auto image::_complete(const vk::image_options& options, vk::access home,
                          std::shared_ptr<image::state> state) -> std::expected<vk::image, rei::error> {
        auto& context = *state->device;

        state->format = options.format;
        state->extent = options.extent;
        state->usage = options.usage;
        state->mip_levels = options.mip_levels;
        state->array_layers = options.array_layers;
        state->samples = options.samples;
        state->cube = options.cube;
        state->mutable_format = mutable_format(options);
        state->extended_usage = extended_usage(options);
        state->home = home;
        state->name = options.name;

        context.name(VK_OBJECT_TYPE_IMAGE, reinterpret_cast<std::uint64_t>(state->handle), options.name);

        auto view = image::_view(state, state->range(), std::nullopt, std::nullopt, options.name, true);
        if (!view) {
            return std::unexpected(view.error());
        }

        state->holder = context.home_queue(home);
        if (home != vk::access::manual) {
            auto& waiting = context.queues[state->holder]->new_images;

            const auto lock = std::scoped_lock{context.mutex};
            if (waiting.size() == waiting.capacity()) {
                std::erase_if(waiting, [](const std::weak_ptr<image::state>& image) -> bool {
                    return image.expired();
                });
            }
            waiting.push_back(state);
        }

        return vk::image{std::move(state), std::move(*view)};
    }

    auto image::make(const vk::device& device, const vk::image_options& options)
        -> std::expected<vk::image, rei::error> {
        const auto& context = *device.m_state;
        const auto what = detail::quoted(options.name, "image");

        const auto home = check(device, options);
        if (!home) {
            return std::unexpected(home.error());
        }

        const auto video = vk::has(options.usage, vk::image_usage::video_decode_dst) ||
                           vk::has(options.usage, vk::image_usage::video_decode_dpb) ||
                           vk::has(options.usage, vk::image_usage::video_encode_src) ||
                           vk::has(options.usage, vk::image_usage::video_encode_dpb);
        if (video && !options.video_profiles) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format("{}: a video usage needs video_profiles", what),
            });
        }
        if (!video && options.video_profiles) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format("{}: video_profiles are for video usages, and its usage has none", what),
            });
        }

        const auto& extent = options.extent;

        auto flags = VkImageCreateFlags{};
        if (options.cube) {
            flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        }
        if (mutable_format(options)) {
            flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        }
        if (extended_usage(options)) {
            flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        }

        const auto info = VkImageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = options.video_profiles ? &options.video_profiles->get() : nullptr,
            .flags = flags,
            .imageType = extent.depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
            .format = static_cast<VkFormat>(options.format),
            .extent = {.width = extent.width, .height = extent.height, .depth = extent.depth},
            .mipLevels = options.mip_levels,
            .arrayLayers = options.array_layers,
            .samples = static_cast<VkSampleCountFlagBits>(options.samples),
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = static_cast<VkImageUsageFlags>(options.usage),
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };

        const auto refuses = [](VkResult result) -> bool {
            return result == VK_ERROR_FORMAT_NOT_SUPPORTED ||
                   result == VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR ||
                   result == VK_ERROR_VIDEO_PICTURE_LAYOUT_NOT_SUPPORTED_KHR ||
                   result == VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR ||
                   result == VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR ||
                   result == VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR;
        };
        const auto unsupported = [&](std::string_view reason) -> std::unexpected<rei::error> {
            const auto usages = usage_names | std::views::filter([&](const auto& entry) -> bool {
                                    return vk::has(options.usage, entry.first);
                                }) |
                                std::views::values | std::views::join_with(std::string_view{" | "}) |
                                std::ranges::to<std::string>();
            const auto named_flags =
                flag_names |
                std::views::filter([&](const auto& entry) -> bool { return (flags & entry.first) != 0; }) |
                std::views::values | std::views::join_with(std::string_view{" | "}) |
                std::ranges::to<std::string>();

            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format(
                    "{}: '{}' doesn't support {} images with usage {} and create flags {} for its video "
                    "profiles: {}",
                    what, context.physical.name, detail::info_of(options.format).name, usages,
                    named_flags.empty() ? "none" : named_flags, reason),
            });
        };

        const auto& raw = context.instance.raw();
        if (video) {
            const auto asked = VkPhysicalDeviceVideoFormatInfoKHR{
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_FORMAT_INFO_KHR,
                .pNext = info.pNext,
                .imageUsage = info.usage,
            };
            auto count = std::uint32_t{};
            auto listed = raw.vkGetPhysicalDeviceVideoFormatPropertiesKHR(context.physical.handle, &asked,
                                                                          &count, nullptr);
            auto offered = std::vector<VkVideoFormatPropertiesKHR>(
                count, {.sType = VK_STRUCTURE_TYPE_VIDEO_FORMAT_PROPERTIES_KHR});
            if (listed == VK_SUCCESS) {
                listed = raw.vkGetPhysicalDeviceVideoFormatPropertiesKHR(context.physical.handle, &asked,
                                                                         &count, offered.data());
            }
            if (refuses(listed)) {
                return unsupported(
                    detail::vulkan_error(listed, "vkGetPhysicalDeviceVideoFormatPropertiesKHR").detail());
            }
            if (listed != VK_SUCCESS) {
                return std::unexpected(
                    detail::vulkan_error(listed, "vkGetPhysicalDeviceVideoFormatPropertiesKHR", what));
            }

            const auto matches =
                std::ranges::any_of(offered, [&](const VkVideoFormatPropertiesKHR& offer) -> bool {
                    return offer.format == info.format && offer.imageType == info.imageType &&
                           offer.imageTiling == info.tiling && (info.flags & ~offer.imageCreateFlags) == 0 &&
                           (info.usage & ~offer.imageUsageFlags) == 0;
                });
            if (!matches) {
                return unsupported("no entry of vkGetPhysicalDeviceVideoFormatPropertiesKHR matches");
            }
        }

        const auto format_info = VkPhysicalDeviceImageFormatInfo2{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
            .pNext = info.pNext,
            .format = info.format,
            .type = info.imageType,
            .tiling = info.tiling,
            .usage = info.usage,
            .flags = info.flags,
        };
        auto properties = VkImageFormatProperties2{.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};
        const auto supported =
            raw.vkGetPhysicalDeviceImageFormatProperties2(context.physical.handle, &format_info, &properties);
        const auto& limits = properties.imageFormatProperties;
        if (refuses(supported) && video) {
            return unsupported(
                detail::vulkan_error(supported, "vkGetPhysicalDeviceImageFormatProperties2").detail());
        }
        if (supported == VK_ERROR_FORMAT_NOT_SUPPORTED ||
            supported == VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format("{}: '{}' doesn't support {} images with this usage", what, context.physical.name,
                            detail::info_of(options.format).name),
            });
        }
        if (supported != VK_SUCCESS) {
            return std::unexpected(
                detail::vulkan_error(supported, "vkGetPhysicalDeviceImageFormatProperties2", what));
        }
        if (extent.width > limits.maxExtent.width || extent.height > limits.maxExtent.height ||
            extent.depth > limits.maxExtent.depth || options.mip_levels > limits.maxMipLevels ||
            options.array_layers > limits.maxArrayLayers || (limits.sampleCounts & options.samples) == 0) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format("{}: '{}' allows {} images of up to {}x{}x{}, {} mip levels, {} array layers and "
                            "sample counts {:#x}",
                            what, context.physical.name, detail::info_of(options.format).name,
                            limits.maxExtent.width, limits.maxExtent.height, limits.maxExtent.depth,
                            limits.maxMipLevels, limits.maxArrayLayers, limits.sampleCounts),
            });
        }

        auto state = std::make_shared<image::state>();
        state->device = device.m_state;

        const auto allocation = VmaAllocationCreateInfo{.usage = VMA_MEMORY_USAGE_AUTO};
        if (const auto result = vmaCreateImage(context.allocator, &info, &allocation, &state->handle,
                                               &state->allocation, nullptr);
            result != VK_SUCCESS) {
            return std::unexpected(detail::vulkan_error(result, "vmaCreateImage", what));
        }

        return image::_complete(options, *home, std::move(state));
    }

    auto image::adopt(const vk::device& device, VkImage handle, VkDeviceMemory memory,
                      const vk::image_options& options) -> std::expected<vk::image, rei::error> {
        const auto home = check(device, options);
        if (!home) {
            return std::unexpected(home.error());
        }

        auto state = std::make_shared<image::state>();
        state->device = device.m_state;
        state->handle = handle;
        state->memory = memory;

        return image::_complete(options, *home, std::move(state));
    }

    image::operator const vk::image_view&() const noexcept {
        return m_view;
    }

    auto image::view() const noexcept -> const vk::image_view& {
        return m_view;
    }

    auto image::format() const noexcept -> vk::format {
        return m_state->format;
    }

    auto image::extent() const noexcept -> vk::extent {
        return m_state->extent;
    }

    auto image::mip_levels() const noexcept -> std::uint32_t {
        return m_state->mip_levels;
    }

    auto image::array_layers() const noexcept -> std::uint32_t {
        return m_state->array_layers;
    }

    auto image::samples() const noexcept -> std::uint32_t {
        return m_state->samples;
    }

    auto image::home() const noexcept -> vk::access {
        return m_state->home;
    }

    auto image::handle() const noexcept -> VkImage {
        return m_state->handle;
    }

    auto mip_count(vk::extent extent) noexcept -> std::uint32_t {
        return static_cast<std::uint32_t>(
            std::bit_width(std::max({extent.width, extent.height, extent.depth})));
    }

    sampler::sampler(std::shared_ptr<const sampler::state> state) noexcept : m_state(std::move(state)) {}

    auto sampler::make(const vk::device& device, const vk::sampler_options& options)
        -> std::expected<vk::sampler, rei::error> {
        const auto what = detail::quoted(options.name, "sampler");

        if (options.anisotropy && !device.has(vk::feature::sampler_anisotropy)) {
            return std::unexpected(rei::error{
                vk::error_code::missing_feature,
                std::format("{}: anisotropy needs the feature sampler_anisotropy", what),
            });
        }
        if (options.anisotropy &&
            (*options.anisotropy < 1.0f || *options.anisotropy > device.limits().maxSamplerAnisotropy)) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format("{}: anisotropy {} is outside 1 to {}", what, *options.anisotropy,
                            device.limits().maxSamplerAnisotropy),
            });
        }

        if (const auto limit = device.limits().maxSamplerLodBias; !(std::abs(options.lod_bias) <= limit)) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format("{}: lod_bias {} is outside -{} to {}", what, options.lod_bias, limit, limit),
            });
        }

        const auto max_lod = options.max_lod.value_or(VK_LOD_CLAMP_NONE);
        if (!(options.min_lod <= max_lod)) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format("{}: min_lod {} is above max_lod {}", what, options.min_lod, max_lod),
            });
        }

        const auto address = static_cast<VkSamplerAddressMode>(options.address);
        const auto info = VkSamplerCreateInfo{
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter = static_cast<VkFilter>(options.mag),
            .minFilter = static_cast<VkFilter>(options.min),
            .mipmapMode = options.mip == vk::filter::nearest ? VK_SAMPLER_MIPMAP_MODE_NEAREST
                                                             : VK_SAMPLER_MIPMAP_MODE_LINEAR,
            .addressModeU = address,
            .addressModeV = address,
            .addressModeW = address,
            .mipLodBias = options.lod_bias,
            .anisotropyEnable = options.anisotropy ? VK_TRUE : VK_FALSE,
            .maxAnisotropy = options.anisotropy.value_or(1.0f),
            .compareEnable = options.compare ? VK_TRUE : VK_FALSE,
            .compareOp = static_cast<VkCompareOp>(options.compare.value_or(vk::compare_op::never)),
            .minLod = options.min_lod,
            .maxLod = max_lod,
            .borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
        };

        auto state = std::make_shared<sampler::state>();
        state->device = device.m_state;
        state->name = options.name;

        auto& context = *state->device;
        if (const auto result = context.table.vkCreateSampler(context.handle, &info, nullptr, &state->handle);
            result != VK_SUCCESS) {
            return std::unexpected(detail::vulkan_error(result, "vkCreateSampler"));
        }

        context.name(VK_OBJECT_TYPE_SAMPLER, reinterpret_cast<std::uint64_t>(state->handle), options.name);

        return vk::sampler{std::move(state)};
    }

    auto sampler::handle() const noexcept -> VkSampler {
        return m_state->handle;
    }
} // namespace rei::gpu::vk
