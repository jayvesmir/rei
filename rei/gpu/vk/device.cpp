#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <ios>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/core/detail/path_text.hpp"
#include "rei/core/error.hpp"
#include "rei/gpu/vk/detail/features.hpp"
#include "rei/gpu/vk/detail/loader.hpp"
#include "rei/gpu/vk/detail/spirv.hpp"
#include "rei/gpu/vk/detail/state.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/error_code.hpp"

namespace rei::gpu::vk {
    namespace {
        constexpr auto always_enabled = std::array{
            vk::feature::timeline_semaphore,    vk::feature::synchronization2,
            vk::feature::dynamic_rendering,     vk::feature::push_descriptor,
            vk::feature::maintenance4,          vk::feature::maintenance5,
            vk::feature::scalar_block_layout,   vk::feature::host_query_reset,
            vk::feature::subgroup_size_control,
        };

        constexpr auto preference = std::array{
            vk::device_type::discrete_gpu, vk::device_type::integrated_gpu, vk::device_type::virtual_gpu,
            vk::device_type::cpu,          vk::device_type::other,
        };

        using video_codecs = std::array<std::pair<std::string_view, VkVideoCodecOperationFlagsKHR>, 3>;

        constexpr auto decoded_codecs = std::to_array<video_codecs::value_type>({
            {VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME, VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR},
            {VK_KHR_VIDEO_DECODE_H264_EXTENSION_NAME, VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR},
            {VK_KHR_VIDEO_DECODE_H265_EXTENSION_NAME, VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR},
        });

        constexpr auto encoded_codecs = std::to_array<video_codecs::value_type>({
            {VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME, VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR},
            {VK_KHR_VIDEO_ENCODE_H264_EXTENSION_NAME, VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR},
            {VK_KHR_VIDEO_ENCODE_H265_EXTENSION_NAME, VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR},
        });

        constexpr auto video_features = std::array{
            vk::feature::video_maintenance1_khr,
            vk::feature::video_maintenance2_khr,
        };

        struct video_role {
            std::uint32_t family;
            std::vector<std::string> extensions;
        };

        struct candidate {
            vk::physical_device physical;
            VkPhysicalDeviceLimits limits;
            detail::device_properties properties;
            std::vector<VkQueueFamilyProperties> family_properties;
            std::uint32_t queue_family;
            std::optional<std::uint32_t> compute_family;
            std::optional<std::uint32_t> decode_family;
            std::optional<std::uint32_t> encode_family;
            std::vector<bool> features;
            std::vector<std::string> extensions;
        };

        auto find_video_role(const volk::VolkInstanceTable& table, const vk::physical_device& physical,
                             std::span<const VkExtensionProperties> supported, VkQueueFlags role,
                             std::string_view queue_extension, const video_codecs& codecs)
            -> std::optional<video_role> {
            if (!detail::has_extension(supported, VK_KHR_VIDEO_QUEUE_EXTENSION_NAME) ||
                !detail::has_extension(supported, queue_extension)) {
                return std::nullopt;
            }

            auto count = std::uint32_t{};
            table.vkGetPhysicalDeviceQueueFamilyProperties2(physical.handle, &count, nullptr);
            auto videos = std::vector<VkQueueFamilyVideoPropertiesKHR>(
                count, {.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR});
            auto families = std::vector<VkQueueFamilyProperties2>(
                count, {.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2});
            for (auto i = 0uz; i < families.size(); i++) {
                families[i].pNext = &videos[i];
            }
            table.vkGetPhysicalDeviceQueueFamilyProperties2(physical.handle, &count, families.data());

            for (auto i = 0U; i < count; i++) {
                if ((families[i].queueFamilyProperties.queueFlags & role) == 0) {
                    continue;
                }

                auto extensions = std::vector<std::string>{
                    VK_KHR_VIDEO_QUEUE_EXTENSION_NAME,
                    std::string{queue_extension},
                };
                auto serves = false;
                for (const auto& [name, operation] : codecs) {
                    if ((videos[i].videoCodecOperations & operation) != 0 &&
                        detail::has_extension(supported, name)) {
                        extensions.emplace_back(name);
                        serves = true;
                    }
                }

                if (serves) {
                    return video_role{.family = i, .extensions = std::move(extensions)};
                }
            }

            return std::nullopt;
        }

        auto assess(const volk::VolkInstanceTable& table, std::span<const std::string> instance_extensions,
                    const vk::physical_device& physical, const vk::device_options& options)
            -> std::expected<candidate, rei::error> {
            auto properties = VkPhysicalDeviceProperties{};
            table.vkGetPhysicalDeviceProperties(physical.handle, &properties);
            if (properties.apiVersion < VK_API_VERSION_1_4) {
                return std::unexpected(rei::error{
                    vk::error_code::no_suitable_device,
                    std::format("'{}' supports Vulkan {}.{} and rei needs 1.4", physical.name,
                                VK_API_VERSION_MAJOR(properties.apiVersion),
                                VK_API_VERSION_MINOR(properties.apiVersion)),
                });
            }

            auto shading = detail::device_properties{};
            shading.vulkan_11.pNext = &shading.vulkan_12;
            shading.vulkan_12.pNext = &shading.vulkan_13;
            auto queried = VkPhysicalDeviceProperties2{
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                .pNext = &shading.vulkan_11,
            };
            table.vkGetPhysicalDeviceProperties2(physical.handle, &queried);
            shading.vulkan_11.pNext = nullptr;
            shading.vulkan_12.pNext = nullptr;

            auto family_count = std::uint32_t{};
            table.vkGetPhysicalDeviceQueueFamilyProperties(physical.handle, &family_count, nullptr);
            auto families = std::vector<VkQueueFamilyProperties>(family_count);
            table.vkGetPhysicalDeviceQueueFamilyProperties(physical.handle, &family_count, families.data());

            const auto indices = std::views::iota(0U, family_count);
            const auto family = std::ranges::find_if(indices, [&](std::uint32_t index) -> bool {
                constexpr auto needed = VkQueueFlags{VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT};

                auto presentable = VkBool32{options.surface ? VK_FALSE : VK_TRUE};
                if (options.surface &&
                    table.vkGetPhysicalDeviceSurfaceSupportKHR(
                        physical.handle, index, options.surface->handle(), &presentable) != VK_SUCCESS) {
                    return false;
                }

                return (families[index].queueFlags & needed) == needed && presentable == VK_TRUE;
            });
            if (family == indices.end()) {
                return std::unexpected(rei::error{
                    vk::error_code::no_suitable_device,
                    std::format("'{}' has no queue for graphics and compute{}", physical.name,
                                options.surface ? " that can present to the surface" : ""),
                });
            }

            const auto computing = std::ranges::find_if(indices, [&](std::uint32_t index) -> bool {
                return (families[index].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                       VK_QUEUE_COMPUTE_BIT;
            });

            const auto supported = detail::enumerate<VkExtensionProperties>(
                "vkEnumerateDeviceExtensionProperties",
                [&](std::uint32_t* count, VkExtensionProperties* items) -> VkResult {
                    return table.vkEnumerateDeviceExtensionProperties(physical.handle, nullptr, count, items);
                });
            if (!supported) {
                return std::unexpected(supported.error());
            }

            const auto decoding =
                options.video_decode
                    ? find_video_role(table, physical, *supported, VK_QUEUE_VIDEO_DECODE_BIT_KHR,
                                      VK_KHR_VIDEO_DECODE_QUEUE_EXTENSION_NAME, decoded_codecs)
                    : std::nullopt;
            const auto encoding =
                options.video_encode
                    ? find_video_role(table, physical, *supported, VK_QUEUE_VIDEO_ENCODE_BIT_KHR,
                                      VK_KHR_VIDEO_ENCODE_QUEUE_EXTENSION_NAME, encoded_codecs)
                    : std::nullopt;

            auto wanted = std::ranges::to<std::vector>(always_enabled);
            wanted.append_range(options.require);
            const auto required = wanted.size();
            wanted.append_range(options.prefer);
            if (decoding || encoding) {
                wanted.append_range(video_features);
            }
            if (encoding &&
                std::ranges::contains(encoding->extensions, VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME)) {
                wanted.push_back(vk::feature::video_encode_av1_khr);
            }

            const auto available = detail::available_extensions{
                .instance = instance_extensions,
                .device = *supported,
            };
            const auto present = detail::supported_features(table, physical.handle, available, wanted);

            auto chosen = candidate{
                .physical = physical,
                .limits = properties.limits,
                .properties = shading,
                .family_properties = families,
                .queue_family = *family,
                .compute_family =
                    options.compute && computing != indices.end() ? std::optional{*computing} : std::nullopt,
                .decode_family = decoding ? std::optional{decoding->family} : std::nullopt,
                .encode_family = encoding ? std::optional{encoding->family} : std::nullopt,
                .features = std::vector<bool>(detail::feature_table.size()),
                .extensions = {},
            };

            for (auto i = 0uz; i < wanted.size(); i++) {
                const auto& info = detail::feature_table[std::to_underlying(wanted[i])];
                const auto missing = std::ranges::find_if_not(
                    info.extensions, [&](const detail::extension_requirement& requirement) -> bool {
                        return available.has(requirement);
                    });

                if (std::ranges::contains(present, wanted[i])) {
                    chosen.features[std::to_underlying(wanted[i])] = true;
                    for (const auto& requirement : info.extensions) {
                        if (!requirement.is_instance &&
                            !std::ranges::contains(chosen.extensions, requirement.name)) {
                            chosen.extensions.emplace_back(requirement.name);
                        }
                    }
                } else if (i < required && missing == info.extensions.end()) {
                    return std::unexpected(rei::error{
                        vk::error_code::missing_feature,
                        std::format("'{}' lacks {}", physical.name, info.name),
                    });
                } else if (i < required) {
                    return std::unexpected(rei::error{
                        vk::error_code::missing_feature,
                        std::format("'{}' lacks {}, which needs the {} extension {}", physical.name,
                                    info.name, missing->is_instance ? "instance" : "device", missing->name),
                    });
                }
            }

            auto extensions = options.extensions;
            if (detail::has_extension(*supported, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) {
                extensions.emplace_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
            }
            if (options.surface) {
                extensions.emplace_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
            }
            for (const auto& role : {decoding, encoding}) {
                if (role) {
                    extensions.append_range(role->extensions);
                }
            }

            for (const auto& name : extensions) {
                if (!detail::has_extension(*supported, name)) {
                    return std::unexpected(rei::error{
                        vk::error_code::missing_extension,
                        std::format("'{}' lacks the extension {}", physical.name, name),
                    });
                }
                if (!std::ranges::contains(chosen.extensions, name)) {
                    chosen.extensions.push_back(name);
                }
            }

            return chosen;
        }

        constexpr auto most_idle_staging = std::uint64_t{256} * 1024 * 1024;
        constexpr auto longest_idle_staging = std::uint64_t{64};

        struct cache_head {
            std::array<char, 8> mark{'r', 'e', 'i', '-', 'v', 'k', 'p', '1'};
            std::uint64_t checksum{};
        };

        auto checksum_of(std::span<const std::byte> data) noexcept -> std::uint64_t {
            auto hash = std::uint64_t{0xcbf29ce484222325};
            for (const auto value : data) {
                hash = (hash ^ std::to_integer<std::uint64_t>(value)) * 0x100000001b3;
            }

            return hash;
        }

        auto cached_in(std::span<const std::byte> bytes, const VkPhysicalDeviceProperties& device)
            -> std::expected<std::span<const std::byte>, std::string_view> {
            auto head = cache_head{};
            auto maker = VkPipelineCacheHeaderVersionOne{};
            if (bytes.size() < sizeof(head) + sizeof(maker)) {
                return std::unexpected("it is too short");
            }

            const auto data = bytes.subspan(sizeof(head));
            std::memcpy(&head, bytes.data(), sizeof(head));
            std::memcpy(&maker, data.data(), sizeof(maker));
            if (head.mark != cache_head{}.mark || head.checksum != checksum_of(data)) {
                return std::unexpected("it is damaged or something else");
            }
            if (maker.headerVersion != VK_PIPELINE_CACHE_HEADER_VERSION_ONE ||
                maker.vendorID != device.vendorID || maker.deviceID != device.deviceID ||
                !std::ranges::equal(maker.pipelineCacheUUID, device.pipelineCacheUUID)) {
                return std::unexpected("another device or driver made it");
            }

            return data;
        }
    } // namespace

    queue::state::state(vk::device::state& device, std::uint32_t index, std::uint32_t family,
                        VkQueueFlags flags, std::string_view name) noexcept
        : device(device), index(index), family(family), flags(flags), name(name) {}

    device::state::state(vk::instance instance, vk::physical_device physical) noexcept
        : instance(std::move(instance)), physical(std::move(physical)) {}

    device::state::~state() {
        if (handle == VK_NULL_HANDLE) {
            return;
        }

        table.vkDeviceWaitIdle(handle);
        if (pipeline_cache != VK_NULL_HANDLE) {
            if (const auto saved = save_pipeline_cache(); !saved) {
                instance.m_state->on_message({
                    .severity = vk::severity::warning,
                    .id = {},
                    .text = std::format("the pipeline cache wasn't saved: {} ({})", saved.error().detail(),
                                        saved.error().code().message()),
                });
            }
            table.vkDestroyPipelineCache(handle, pipeline_cache, nullptr);
        }
        release(retired);
        release(idle_staging);
        for (const auto& pool : free_pools) {
            table.vkDestroyCommandPool(handle, pool.pool, nullptr);
        }
        for (const VkDescriptorPool pool : descriptor_pools) {
            table.vkDestroyDescriptorPool(handle, pool, nullptr);
        }

        for (const auto& queue : queues) {
            table.vkDestroySemaphore(handle, queue->timeline, nullptr);
        }
        vmaDestroyAllocator(allocator);
        table.vkDestroyDevice(handle, nullptr);
    }

    auto device::state::end_commands(std::uint64_t serial, std::optional<vk::ticket> ticket,
                                     std::vector<detail::retired> items) -> void {
        const auto lock = std::scoped_lock{mutex};

        if (ticket) {
            unfinished[serial] = *ticket;
        } else {
            unfinished.erase(serial);
        }

        for (auto& item : items) {
            item.serial = serial;
            retired.push_back(std::move(item));
        }
    }

    auto device::state::take_pool(std::uint32_t family) -> std::expected<detail::command_pool, rei::error> {
        {
            const auto lock = std::scoped_lock{mutex};
            const auto found = std::ranges::find(free_pools, family, &detail::command_pool::family);
            if (found != free_pools.end()) {
                const auto pool = *found;
                free_pools.erase(found);
                return pool;
            }
        }

        auto pool = detail::command_pool{.family = family};
        const auto pool_info = VkCommandPoolCreateInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
            .queueFamilyIndex = family,
        };
        if (const auto result = table.vkCreateCommandPool(handle, &pool_info, nullptr, &pool.pool);
            result != VK_SUCCESS) {
            return std::unexpected(detail::vulkan_error(result, "vkCreateCommandPool"));
        }

        const auto buffer_info = VkCommandBufferAllocateInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = pool.pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        if (const auto result = table.vkAllocateCommandBuffers(handle, &buffer_info, &pool.buffer);
            result != VK_SUCCESS) {
            table.vkDestroyCommandPool(handle, pool.pool, nullptr);
            return std::unexpected(detail::vulkan_error(result, "vkAllocateCommandBuffers"));
        }

        return pool;
    }

    auto device::state::take_staging(std::uint64_t capacity) -> std::optional<detail::retired> {
        const auto lock = std::scoped_lock{mutex};

        auto closest = idle_staging.end();
        for (auto item = idle_staging.begin(); item != idle_staging.end(); item++) {
            if (*item->staging >= capacity && *item->staging / 2 <= capacity &&
                (closest == idle_staging.end() || *item->staging < *closest->staging)) {
                closest = item;
            }
        }
        if (closest == idle_staging.end()) {
            return std::nullopt;
        }

        auto taken = std::move(*closest);
        idle_staging.erase(closest);

        return taken;
    }

    auto device::state::open_pipeline_cache(const std::filesystem::path& file)
        -> std::expected<void, rei::error> {
        auto properties = VkPhysicalDeviceProperties{};
        instance.raw().vkGetPhysicalDeviceProperties(physical.handle, &properties);

        auto bytes = std::vector<std::byte>{};
        auto initial = std::span<const std::byte>{};
        if (auto status = std::error_code{}; std::filesystem::exists(file, status)) {
            auto flaw = std::string{};
            if (auto read = detail::read_file(file)) {
                bytes = std::move(*read);
                const auto cached = cached_in(bytes, properties);
                initial = cached.value_or(initial);
                flaw = cached ? "" : cached.error();
            } else {
                flaw = read.error().code().message();
            }

            if (flaw.empty()) {
                trace("pipeline cache: {} bytes read", initial.size());
            } else {
                instance.m_state->on_message({
                    .severity = vk::severity::info,
                    .id = {},
                    .text = std::format("the pipeline cache {} is ignored: {}", core::detail::path_text(file),
                                        flaw),
                });
            }
        }

        const auto info = VkPipelineCacheCreateInfo{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            .initialDataSize = initial.size(),
            .pInitialData = initial.data(),
        };
        if (const auto result = table.vkCreatePipelineCache(handle, &info, nullptr, &pipeline_cache);
            result != VK_SUCCESS) {
            return std::unexpected(detail::vulkan_error(result, "vkCreatePipelineCache"));
        }
        pipeline_cache_file = file;

        return {};
    }

    auto device::state::save_pipeline_cache() const -> std::expected<void, rei::error> {
        auto size = std::size_t{};
        auto result = table.vkGetPipelineCacheData(handle, pipeline_cache, &size, nullptr);
        auto data = std::vector<std::byte>(size);
        if (result == VK_SUCCESS) {
            result = table.vkGetPipelineCacheData(handle, pipeline_cache, &size, data.data());
        }
        if (result != VK_SUCCESS) {
            return std::unexpected(detail::vulkan_error(result, "vkGetPipelineCacheData"));
        }
        data.resize(size);

        const auto head =
            std::bit_cast<std::array<char, sizeof(cache_head)>>(cache_head{.checksum = checksum_of(data)});
        auto partial = pipeline_cache_file;
        partial += ".partial";

        errno = 0;
        auto output = std::ofstream{partial, std::ios::binary | std::ios::trunc};
        output.write(head.data(), static_cast<std::streamsize>(head.size()));
        output.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        output.close();

        auto failure = std::error_code{};
        if (output.fail()) {
            failure = std::error_code{errno != 0 ? errno : EIO, std::generic_category()};
        } else {
            std::filesystem::rename(partial, pipeline_cache_file, failure);
        }
        if (failure) {
            auto ignored = std::error_code{};
            std::filesystem::remove(partial, ignored);
            return std::unexpected(
                rei::error{failure, "failed to write " + core::detail::path_text(pipeline_cache_file)});
        }

        return {};
    }

    auto device::state::home_queue(vk::access home) const -> std::uint32_t {
        const auto needed = detail::use_of(home).stages;
        const auto fitting =
            std::ranges::find_if(queues, [&](const std::unique_ptr<vk::queue::state>& queue) -> bool {
                return (detail::stages_of(queue->flags) & needed) == needed;
            });

        return fitting == queues.end() ? 0U : (*fitting)->index;
    }

    auto device::state::allows(const detail::capability_enable& enable) const -> bool {
        return std::visit(
            [&]<typename EnableType>(const EnableType& alternative) -> bool {
                if constexpr (std::is_same_v<EnableType, vk::feature>) {
                    return features[std::to_underlying(alternative)];
                } else if constexpr (std::is_same_v<EnableType, detail::extension_enable>) {
                    return std::ranges::contains(extensions, alternative.name);
                } else {
                    auto value = std::uint32_t{};
                    std::memcpy(&value,
                                std::as_bytes(std::span{&properties, 1}).subspan(alternative.offset).data(),
                                sizeof(value));
                    return (value & alternative.mask) == alternative.mask;
                }
            },
            enable);
    }

    auto device::state::retire(detail::retired item) -> void {
        const auto lock = std::scoped_lock{mutex};

        item.serial = next_serial - 1;
        retired.push_back(std::move(item));
    }

    auto device::state::collect(bool idle) -> void {
        auto completed = std::vector<std::uint64_t>(queues.size(), std::numeric_limits<std::uint64_t>::max());
        for (auto i = 0uz; i < queues.size(); i++) {
            if (!idle &&
                table.vkGetSemaphoreCounterValue(handle, queues[i]->timeline, &completed[i]) != VK_SUCCESS) {
                return;
            }
        }

        const auto done = [&](vk::ticket ticket) -> bool { return ticket.value <= completed[ticket.queue]; };

        auto freed = std::string{};
        {
            const auto lock = std::scoped_lock{mutex};
            std::erase_if(unfinished,
                          [&](const auto& entry) -> bool { return entry.second && done(*entry.second); });

            const auto oldest = unfinished.empty() ? next_serial : unfinished.begin()->first;
            auto freeable = std::vector<detail::retired>{};
            auto kept = std::vector<detail::retired>{};
            for (auto& item : retired) {
                if (item.serial >= oldest || !done(item.ticket)) {
                    kept.push_back(std::move(item));
                } else if (item.staging) {
                    item.serial = next_serial;
                    idle_staging.push_back(std::move(item));
                } else {
                    freeable.push_back(std::move(item));
                }
            }
            retired = std::move(kept);

            auto room = idle ? 0 : most_idle_staging;
            auto waiting = std::vector<detail::retired>{};
            for (auto& item : idle_staging | std::views::reverse) {
                const auto keeps = *item.staging <= room && next_serial - item.serial <= longest_idle_staging;
                room -= keeps ? *item.staging : 0;
                (keeps ? waiting : freeable).push_back(std::move(item));
            }
            std::ranges::reverse(waiting);
            idle_staging = std::move(waiting);

            if (tracing) {
                freed = freeable | std::views::filter([](const detail::retired& item) -> bool {
                            return !item.label.empty();
                        }) |
                        std::views::transform(&detail::retired::label) |
                        std::views::join_with(std::string_view{", "}) | std::ranges::to<std::string>();
            }
            release(freeable);
        }

        if (!freed.empty()) {
            trace("collect: freed {}", freed);
        }
    }

    auto device::state::release(std::span<const detail::retired> items) -> void {
        for (const auto& item : items) {
            if (item.view != VK_NULL_HANDLE) {
                table.vkDestroyImageView(handle, item.view, nullptr);
            }
            if (item.sampler != VK_NULL_HANDLE) {
                table.vkDestroySampler(handle, item.sampler, nullptr);
            }

            if (item.allocation != VK_NULL_HANDLE && item.buffer != VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator, item.buffer, item.allocation);
            } else if (item.buffer != VK_NULL_HANDLE) {
                table.vkDestroyBuffer(handle, item.buffer, nullptr);
            }

            if (item.allocation != VK_NULL_HANDLE && item.image != VK_NULL_HANDLE) {
                vmaDestroyImage(allocator, item.image, item.allocation);
            } else if (item.image != VK_NULL_HANDLE) {
                table.vkDestroyImage(handle, item.image, nullptr);
            }

            if (item.memory != VK_NULL_HANDLE) {
                table.vkFreeMemory(handle, item.memory, nullptr);
            }

            if (item.pipeline != VK_NULL_HANDLE) {
                table.vkDestroyPipeline(handle, item.pipeline, nullptr);
            }
            if (item.pipeline_layout != VK_NULL_HANDLE) {
                table.vkDestroyPipelineLayout(handle, item.pipeline_layout, nullptr);
            }
            if (item.set_layout != VK_NULL_HANDLE) {
                table.vkDestroyDescriptorSetLayout(handle, item.set_layout, nullptr);
            }
            if (item.descriptor_set != VK_NULL_HANDLE) {
                const auto lock = std::scoped_lock{descriptor_mutex};
                table.vkFreeDescriptorSets(handle, item.descriptor_pool, 1, &item.descriptor_set);
            }

            if (item.query_pool != VK_NULL_HANDLE) {
                table.vkDestroyQueryPool(handle, item.query_pool, nullptr);
            }

            if (item.pool.pool != VK_NULL_HANDLE) {
                table.vkResetCommandPool(handle, item.pool.pool, 0);
                free_pools.push_back(item.pool);
            }

            if (item.swapchain != VK_NULL_HANDLE) {
                auto& surface = *item.surface->m_state;
                const auto lock = std::scoped_lock{surface.mutex};

                if (surface.live == item.swapchain) {
                    surface.live = VK_NULL_HANDLE;
                }
                table.vkDestroySwapchainKHR(handle, item.swapchain, nullptr);
            }
            for (const VkSemaphore semaphore : item.semaphores) {
                table.vkDestroySemaphore(handle, semaphore, nullptr);
            }
        }
    }

    auto device::state::name(VkObjectType type, std::uint64_t object, std::string_view name) const -> void {
        const auto& set_name = instance.raw().vkSetDebugUtilsObjectNameEXT;
        if (name.empty() || set_name == nullptr) {
            return;
        }

        const auto text = std::string{name};
        const auto info = VkDebugUtilsObjectNameInfoEXT{
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
            .objectType = type,
            .objectHandle = object,
            .pObjectName = text.c_str(),
        };
        set_name(handle, &info);
    }

    device::device(std::shared_ptr<device::state> state) noexcept : m_state(std::move(state)) {}

    auto device::make(const vk::instance& instance, const vk::device_options& options)
        -> std::expected<vk::device, rei::error> {
        const auto& context = *instance.m_state;

        if (options.surface && options.surface->m_state->instance.handle() != context.handle) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format("{}: the surface belongs to another instance",
                            detail::quoted(options.name, "device")),
            });
        }

        auto chosen = std::optional<candidate>{};
        if (options.physical) {
            auto assessed = assess(context.table, context.extensions, *options.physical, options);
            if (!assessed) {
                return std::unexpected(assessed.error());
            }

            chosen = std::move(*assessed);
        } else {
            auto reasons = std::vector<std::string>{};
            for (const auto& physical : context.physical_devices) {
                auto assessed = assess(context.table, context.extensions, physical, options);

                if (!assessed) {
                    reasons.push_back(assessed.error().detail());
                } else if (!chosen || std::ranges::find(preference, physical.type) <
                                          std::ranges::find(preference, chosen->physical.type)) {
                    chosen = std::move(*assessed);
                }
            }

            if (!chosen) {
                const auto joined =
                    reasons | std::views::join_with(std::string_view{"; "}) | std::ranges::to<std::string>();
                return std::unexpected(rei::error{
                    vk::error_code::no_suitable_device,
                    reasons.empty() ? "no Vulkan device was found" : "no suitable device: " + joined,
                });
            }
        }

        auto enabled = detail::feature_chain{};
        for (const auto [selected, info] : std::views::zip(chosen->features, detail::feature_table)) {
            if (selected) {
                enabled.enable(info);
            }
        }

        auto families = std::vector<std::uint32_t>{chosen->queue_family};
        auto names = std::vector<std::string_view>{"graphics queue"};
        const auto index_of = [&](std::optional<std::uint32_t> family,
                                  std::string_view name) -> std::optional<std::uint32_t> {
            return family.transform([&](std::uint32_t found) -> std::uint32_t {
                const auto known = std::ranges::find(families, found);
                if (known != families.end()) {
                    const auto index = static_cast<std::uint32_t>(known - families.begin());
                    if (names[index].starts_with("video")) {
                        names[index] = "video queue";
                    }

                    return index;
                }

                families.push_back(found);
                names.push_back(name);
                return static_cast<std::uint32_t>(families.size() - 1);
            });
        };
        const auto compute = index_of(chosen->compute_family, "compute queue");
        const auto video_decode = index_of(chosen->decode_family, "video decode queue");
        const auto video_encode = index_of(chosen->encode_family, "video encode queue");

        const auto priority = 1.0f;
        const auto queues = families |
                            std::views::transform([&](std::uint32_t family) -> VkDeviceQueueCreateInfo {
                                return {
                                    .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                    .queueFamilyIndex = family,
                                    .queueCount = 1,
                                    .pQueuePriorities = &priority,
                                };
                            }) |
                            std::ranges::to<std::vector>();
        const auto extension_names =
            chosen->extensions |
            std::views::transform([](const std::string& name) -> const char* { return name.c_str(); }) |
            std::ranges::to<std::vector>();
        const auto info = VkDeviceCreateInfo{
            .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .pNext = &enabled.root(),
            .queueCreateInfoCount = static_cast<std::uint32_t>(queues.size()),
            .pQueueCreateInfos = queues.data(),
            .enabledExtensionCount = static_cast<std::uint32_t>(extension_names.size()),
            .ppEnabledExtensionNames = extension_names.data(),
        };

        auto state = std::make_shared<device::state>(instance, chosen->physical);
        if (const auto result =
                context.table.vkCreateDevice(chosen->physical.handle, &info, nullptr, &state->handle);
            result != VK_SUCCESS) {
            return std::unexpected(detail::vulkan_error(result, "vkCreateDevice"));
        }

        detail::load(state->table, state->handle);
        for (auto i = 0U; i < static_cast<std::uint32_t>(families.size()); i++) {
            auto& queue = *state->queues.emplace_back(std::make_unique<vk::queue::state>(
                *state, i, families[i], chosen->family_properties[families[i]].queueFlags, names[i]));
            state->table.vkGetDeviceQueue(state->handle, families[i], 0, &queue.handle);
        }
        state->compute = compute;
        state->video_decode = video_decode;
        state->video_encode = video_encode;
        state->limits = chosen->limits;
        state->timestamp_bits =
            std::min(chosen->family_properties[chosen->queue_family].timestampValidBits,
                     chosen->family_properties[chosen->compute_family.value_or(chosen->queue_family)]
                         .timestampValidBits);
        state->properties = chosen->properties;
        state->features = std::move(chosen->features);
        state->extensions = std::move(chosen->extensions);
        state->presenting = options.surface.has_value();
        state->tracing = context.trace;
        state->labeling = (context.trace || context.validation != vk::validation::none) &&
                          context.table.vkCmdBeginDebugUtilsLabelEXT != nullptr;

        const auto timeline_type = VkSemaphoreTypeCreateInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        };
        const auto timeline = VkSemaphoreCreateInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            .pNext = &timeline_type,
        };
        for (const auto& queue : state->queues) {
            if (const auto result =
                    state->table.vkCreateSemaphore(state->handle, &timeline, nullptr, &queue->timeline);
                result != VK_SUCCESS) {
                return std::unexpected(detail::vulkan_error(result, "vkCreateSemaphore"));
            }
        }

        const auto functions = VmaVulkanFunctions{
            .vkGetInstanceProcAddr = volk::vkGetInstanceProcAddr,
            .vkGetDeviceProcAddr = context.table.vkGetDeviceProcAddr,
        };
        const auto allocator = VmaAllocatorCreateInfo{
            .flags = (state->features[std::to_underlying(vk::feature::buffer_device_address)]
                          ? VmaAllocatorCreateFlags{VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT}
                          : VmaAllocatorCreateFlags{}) |
                     (std::ranges::contains(state->extensions, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)
                          ? VmaAllocatorCreateFlags{VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT}
                          : VmaAllocatorCreateFlags{}),
            .physicalDevice = chosen->physical.handle,
            .device = state->handle,
            .pVulkanFunctions = &functions,
            .instance = context.handle,
            .vulkanApiVersion = VK_API_VERSION_1_4,
        };
        if (const auto result = vmaCreateAllocator(&allocator, &state->allocator); result != VK_SUCCESS) {
            return std::unexpected(detail::vulkan_error(result, "vmaCreateAllocator"));
        }

        if (options.pipeline_cache) {
            if (const auto opened = state->open_pipeline_cache(*options.pipeline_cache); !opened) {
                return std::unexpected(opened.error());
            }
        }

        state->name(VK_OBJECT_TYPE_DEVICE, reinterpret_cast<std::uint64_t>(state->handle), options.name);
        for (const auto& queue : state->queues) {
            const auto label =
                queue->index == 0 ? std::string{"rei timeline"} : std::format("rei {} timeline", queue->name);
            state->name(VK_OBJECT_TYPE_SEMAPHORE, reinterpret_cast<std::uint64_t>(queue->timeline), label);
        }

        return vk::device{std::move(state)};
    }

    auto device::queue() const noexcept -> vk::queue {
        return vk::queue{std::shared_ptr<queue::state>{m_state, m_state->queues.front().get()}};
    }

    auto device::compute_queue() const noexcept -> std::optional<vk::queue> {
        return m_state->compute.transform([&](std::uint32_t index) -> vk::queue {
            return vk::queue{std::shared_ptr<queue::state>{m_state, m_state->queues[index].get()}};
        });
    }

    auto device::video_decode_queue() const noexcept -> std::optional<vk::queue> {
        return m_state->video_decode.transform([&](std::uint32_t index) -> vk::queue {
            return vk::queue{std::shared_ptr<queue::state>{m_state, m_state->queues[index].get()}};
        });
    }

    auto device::video_encode_queue() const noexcept -> std::optional<vk::queue> {
        return m_state->video_encode.transform([&](std::uint32_t index) -> vk::queue {
            return vk::queue{std::shared_ptr<queue::state>{m_state, m_state->queues[index].get()}};
        });
    }

    auto device::has(vk::feature feature) const noexcept -> bool {
        return m_state->features[std::to_underlying(feature)];
    }

    auto device::has_extension(std::string_view name) const noexcept -> bool {
        return std::ranges::contains(m_state->extensions, name);
    }

    auto device::subgroups() const noexcept -> vk::subgroup_sizes {
        const auto& sizes = m_state->properties.vulkan_13;

        return {
            .min = sizes.minSubgroupSize,
            .max = sizes.maxSubgroupSize,
            .selectable = (sizes.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0,
        };
    }

    auto device::memory() const -> vk::memory_usage {
        const VkPhysicalDeviceMemoryProperties* properties{};
        vmaGetMemoryProperties(m_state->allocator, &properties);
        auto budgets = std::array<VmaBudget, VK_MAX_MEMORY_HEAPS>{};
        vmaGetHeapBudgets(m_state->allocator, budgets.data());

        auto largest = vk::memory_usage{};
        for (auto i = 0U; i < properties->memoryHeapCount; i++) {
            const auto& heap = properties->memoryHeaps[i];
            if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 && heap.size > largest.size) {
                largest = {.size = heap.size, .budget = budgets[i].budget, .used = budgets[i].usage};
            }
        }

        return largest;
    }

    auto device::limits() const noexcept -> const VkPhysicalDeviceLimits& {
        return m_state->limits;
    }

    auto device::cooperative_matrices() const
        -> std::expected<std::vector<vk::cooperative_matrix_properties>, rei::error> {
        if (!has(vk::feature::cooperative_matrix_khr)) {
            return {};
        }

        const auto query = m_state->instance.raw().vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR;
        auto* const physical = m_state->physical.handle;

        auto count = std::uint32_t{};
        if (const auto result = query(physical, &count, nullptr); result != VK_SUCCESS) {
            return std::unexpected(
                detail::vulkan_error(result, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        }
        auto listed = std::vector<VkCooperativeMatrixPropertiesKHR>(
            count, {.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
        if (const auto result = query(physical, &count, listed.data()); result != VK_SUCCESS) {
            return std::unexpected(
                detail::vulkan_error(result, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        }

        return listed |
               std::views::transform(
                   [](const VkCooperativeMatrixPropertiesKHR& entry) -> vk::cooperative_matrix_properties {
                       return {
                           .rows = entry.MSize,
                           .columns = entry.NSize,
                           .inner = entry.KSize,
                           .left = static_cast<vk::component_type>(entry.AType),
                           .right = static_cast<vk::component_type>(entry.BType),
                           .addend = static_cast<vk::component_type>(entry.CType),
                           .result = static_cast<vk::component_type>(entry.ResultType),
                           .saturating = entry.saturatingAccumulation == VK_TRUE,
                           .scope = static_cast<vk::scope>(entry.scope),
                       };
                   }) |
               std::ranges::to<std::vector>();
    }

    auto device::physical() const noexcept -> const vk::physical_device& {
        return m_state->physical;
    }

    auto device::instance() const noexcept -> const vk::instance& {
        return m_state->instance;
    }

    auto device::wait(vk::ticket ticket, std::optional<std::chrono::nanoseconds> timeout) const
        -> std::expected<void, rei::error> {
        auto& state = *m_state;

        if (ticket.queue >= state.queues.size() || ticket.value > state.queues[ticket.queue]->submitted) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format("wait for {}, which was never issued", detail::spelled(ticket)),
            });
        }

        const auto info = VkSemaphoreWaitInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1,
            .pSemaphores = &state.queues[ticket.queue]->timeline,
            .pValues = &ticket.value,
        };
        const auto nanoseconds = timeout
                                     ? static_cast<std::uint64_t>(std::max<std::int64_t>(timeout->count(), 0))
                                     : std::numeric_limits<std::uint64_t>::max();

        const auto result = state.table.vkWaitSemaphores(state.handle, &info, nanoseconds);
        if (result == VK_TIMEOUT) {
            return std::unexpected(rei::error{
                vk::error_code::timed_out,
                std::format("{} is not done after {}", detail::spelled(ticket),
                            std::chrono::duration<double, std::milli>{*timeout}),
            });
        }
        if (result != VK_SUCCESS) {
            return std::unexpected(detail::vulkan_error(result, "vkWaitSemaphores"));
        }

        state.collect();

        return {};
    }

    auto device::wait_idle() const -> std::expected<void, rei::error> {
        auto& state = *m_state;

        const auto locks =
            state.queues |
            std::views::transform(
                [](const std::unique_ptr<vk::queue::state>& queue) -> std::unique_lock<std::mutex> {
                    return std::unique_lock{queue->mutex};
                }) |
            std::ranges::to<std::vector>();
        if (const auto result = state.table.vkDeviceWaitIdle(state.handle); result != VK_SUCCESS) {
            return std::unexpected(detail::vulkan_error(result, "vkDeviceWaitIdle"));
        }

        state.collect(true);

        return {};
    }

    auto device::done(vk::ticket ticket) const noexcept -> bool {
        const auto& state = *m_state;

        auto completed = std::uint64_t{};
        return ticket.queue < state.queues.size() &&
               state.table.vkGetSemaphoreCounterValue(state.handle, state.queues[ticket.queue]->timeline,
                                                      &completed) == VK_SUCCESS &&
               completed >= ticket.value;
    }

    auto device::collect() const -> void {
        m_state->collect();
    }

    auto device::handle() const noexcept -> VkDevice {
        return m_state->handle;
    }

    auto device::raw() const noexcept -> const volk::VolkDeviceTable& {
        return m_state->table;
    }

    queue::queue(std::shared_ptr<queue::state> state) noexcept : m_state(std::move(state)) {}

    auto queue::family() const noexcept -> std::uint32_t {
        return m_state->family;
    }

    auto queue::handle() const noexcept -> VkQueue {
        return m_state->handle;
    }
} // namespace rei::gpu::vk
