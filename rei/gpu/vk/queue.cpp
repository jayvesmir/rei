#include <algorithm>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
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
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/detail/access.hpp"
#include "rei/gpu/vk/detail/state.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/error_code.hpp"

namespace rei::gpu::vk {
    auto queue::record(std::string_view name) const -> vk::commands {
        auto& device = m_state->device;

        auto lock = std::unique_lock{device.mutex};
        const auto serial = device.next_serial++;
        device.unfinished.emplace(serial, 0);
        lock.unlock();

        auto state = std::make_unique<commands::state>(std::shared_ptr<device::state>{m_state, &device},
                                                       m_state->index, serial, std::string{name});

        auto pool = device.take_pool(m_state->family);
        if (!pool) {
            state->fail(pool.error().code(),
                        std::format("record {}: {}", detail::label(name, "commands"), pool.error().detail()));
            return vk::commands{std::move(state)};
        }
        state->pool = *pool;

        const auto begin = VkCommandBufferBeginInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (const auto result = device.table.vkBeginCommandBuffer(state->pool.buffer, &begin);
            result != VK_SUCCESS) {
            const auto error = detail::vulkan_error(
                result, "vkBeginCommandBuffer", std::format("record {}", detail::label(name, "commands")));
            state->fail(error.code(), error.detail());
            return vk::commands{std::move(state)};
        }

        device.name(VK_OBJECT_TYPE_COMMAND_BUFFER, reinterpret_cast<std::uint64_t>(state->pool.buffer), name);

        return vk::commands{std::move(state)};
    }

    auto queue::submit(vk::commands commands, std::initializer_list<vk::ticket> after) const
        -> std::expected<vk::ticket, rei::error> {
        auto& queue = *m_state;
        auto& device = queue.device;

        if (!commands.m_state) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                "submit of commands that were already submitted or moved from",
            });
        }

        auto& recorded = *commands.m_state;
        if (recorded.device.get() != &device) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format("submit of {} to another device's queue",
                            detail::label(recorded.name, "commands")),
            });
        }

        if (recorded.queue != queue.index) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format("submit of {} to the {}: it was recorded for the {}",
                            detail::label(recorded.name, "commands"), queue.name,
                            device.queues[recorded.queue]->name),
            });
        }

        for (const auto& ticket : after) {
            if (ticket.queue >= device.queues.size() ||
                ticket.value > device.queues[ticket.queue]->submitted) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("submit of {} waits for {}, which was never issued",
                                detail::label(recorded.name, "commands"), detail::spelled(ticket)),
                });
            }
        }

        if (recorded.outside(std::format("submit of {}", detail::label(recorded.name, "commands")))) {
            if (!recorded.pending.empty()) {
                recorded.begin("end");
                recorded.flush("end");
                recorded.end();
            }

            if (const auto result = device.table.vkEndCommandBuffer(recorded.pool.buffer);
                result != VK_SUCCESS) {
                const auto error = detail::vulkan_error(
                    result, "vkEndCommandBuffer",
                    std::format("submit of {}", detail::label(recorded.name, "commands")));
                recorded.fail(error.code(), error.detail());
            }
        }
        if (recorded.failure) {
            return std::unexpected(std::move(*recorded.failure));
        }

        auto locks = std::vector<std::unique_lock<std::mutex>>{};
        if (recorded.takes.empty()) {
            locks.emplace_back(queue.mutex);
        } else {
            for (const auto& each : device.queues) {
                locks.emplace_back(each->mutex);
            }
        }

        auto claimed = std::vector<std::shared_ptr<image::state>>{};
        for (const auto& weak : recorded.takes) {
            if (auto image = weak.lock(); image && !std::ranges::contains(claimed, image)) {
                claimed.push_back(std::move(image));
            }
        }

        for (const auto& weak : recorded.touched) {
            const auto image = weak.lock();
            const auto taking = std::ranges::any_of(
                claimed, [&](const std::shared_ptr<image::state>& each) -> bool { return each == image; });
            if (image && image->home != vk::access::manual && image->holder != queue.index && !taking) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("submit of {} to the {}: it uses {}, which the {} holds; take it first",
                                detail::label(recorded.name, "commands"), queue.name,
                                detail::quoted(image->name, "image"), device.queues[image->holder]->name),
                });
            }
        }
        for (const auto& image : claimed) {
            if (image->holder != queue.index && image->released) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format(
                        "submit of {} to the {}: it takes {}, which the {} hasn't acquired yet; submit "
                        "there first",
                        detail::label(recorded.name, "commands"), queue.name,
                        detail::quoted(image->name, "image"), device.queues[image->holder]->name),
                });
            }
        }

        auto fresh = std::vector<std::shared_ptr<image::state>>{};
        auto awaited = std::vector<std::string>{};
        auto waits = after | std::views::transform([&](const vk::ticket& ticket) -> VkSemaphoreSubmitInfo {
                         return {
                             .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                             .semaphore = device.queues[ticket.queue]->timeline,
                             .value = ticket.value,
                             .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         };
                     }) |
                     std::ranges::to<std::vector>();

        const auto value = queue.submitted + 1;
        auto signals = std::vector<VkSemaphoreSubmitInfo>{
            {
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                .semaphore = queue.timeline,
                .value = value,
                .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            },
        };

        for (const auto& use : recorded.frames) {
            const auto frame_lock = std::scoped_lock{use.generation->mutex};
            auto& slot = use.generation->slots[use.index];
            const auto& image = slot.image.m_state;

            if (!slot.held || slot.acquisitions != use.acquisition) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("submit of {}: it uses {}, whose frame was presented or dropped",
                                detail::label(recorded.name, "commands"),
                                detail::quoted(image->name, "image")),
                });
            }

            if (slot.fresh) {
                fresh.push_back(image);
            }
            if (!slot.awaited) {
                waits.push_back({
                    .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                    .semaphore = slot.acquired,
                    .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                });
                if (device.tracing) {
                    awaited.push_back(image->name);
                }
            }

            if (slot.signaled == slot.rendered.size()) {
                const auto info = VkSemaphoreCreateInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
                VkSemaphore semaphore{};
                if (const auto result =
                        device.table.vkCreateSemaphore(device.handle, &info, nullptr, &semaphore);
                    result != VK_SUCCESS) {
                    return std::unexpected(detail::vulkan_error(
                        result, "vkCreateSemaphore",
                        std::format("submit of {}", detail::label(recorded.name, "commands"))));
                }

                slot.rendered.push_back(semaphore);
            }
            signals.push_back({
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                .semaphore = slot.rendered[slot.signaled],
                .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            });
        }

        for (const auto& source : device.queues) {
            const auto leaving = claimed |
                                 std::views::filter([&](const std::shared_ptr<image::state>& image) -> bool {
                                     return image->holder == source->index && image->holder != queue.index &&
                                            image->moved_home;
                                 }) |
                                 std::ranges::to<std::vector>();
            if (leaving.empty()) {
                continue;
            }

            const auto context = std::format("submit of {}: the hand-over from the {}",
                                             detail::label(recorded.name, "commands"), source->name);
            const auto pool = device.take_pool(source->family);
            if (!pool) {
                return std::unexpected(pool.error());
            }
            recorded.staging.push_back({.pool = *pool});
            const auto kept = recorded.staging.size() - 1;

            const auto barriers =
                leaving |
                std::views::transform(
                    [&](const std::shared_ptr<image::state>& image) -> VkImageMemoryBarrier2 {
                        const auto before =
                            detail::use_of(image->resting(source->index).value_or(image->home));
                        const auto after = detail::use_of(image->resting(queue.index).value_or(image->home));
                        return {
                            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                            .srcStageMask = before.stages,
                            .srcAccessMask = before.access,
                            .dstStageMask = VK_PIPELINE_STAGE_2_NONE,
                            .dstAccessMask = VK_ACCESS_2_NONE,
                            .oldLayout = before.layout,
                            .newLayout = after.layout,
                            .srcQueueFamilyIndex = source->family,
                            .dstQueueFamilyIndex = queue.family,
                            .image = image->handle,
                            .subresourceRange = image->range(),
                        };
                    }) |
                std::ranges::to<std::vector>();
            const auto dependency = VkDependencyInfo{
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .imageMemoryBarrierCount = static_cast<std::uint32_t>(barriers.size()),
                .pImageMemoryBarriers = barriers.data(),
            };
            const auto begin = VkCommandBufferBeginInfo{
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            };

            if (const auto result = device.table.vkBeginCommandBuffer(pool->buffer, &begin);
                result != VK_SUCCESS) {
                return std::unexpected(detail::vulkan_error(result, "vkBeginCommandBuffer", context));
            }
            device.table.vkCmdPipelineBarrier2(pool->buffer, &dependency);
            if (const auto result = device.table.vkEndCommandBuffer(pool->buffer); result != VK_SUCCESS) {
                return std::unexpected(detail::vulkan_error(result, "vkEndCommandBuffer", context));
            }

            const auto released = vk::ticket{.queue = source->index, .value = source->submitted + 1};
            const auto released_buffer = VkCommandBufferSubmitInfo{
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                .commandBuffer = pool->buffer,
            };
            const auto released_signal = VkSemaphoreSubmitInfo{
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                .semaphore = source->timeline,
                .value = released.value,
                .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            };
            const auto release = VkSubmitInfo2{
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                .commandBufferInfoCount = 1,
                .pCommandBufferInfos = &released_buffer,
                .signalSemaphoreInfoCount = 1,
                .pSignalSemaphoreInfos = &released_signal,
            };
            if (const auto result = device.table.vkQueueSubmit2(source->handle, 1, &release, VK_NULL_HANDLE);
                result != VK_SUCCESS) {
                return std::unexpected(detail::vulkan_error(result, "vkQueueSubmit2", context));
            }

            source->submitted = released.value;
            recorded.staging[kept].ticket = released;
            {
                const auto device_lock = std::scoped_lock{device.mutex};
                for (const auto& image : leaving) {
                    image->holder = queue.index;
                    image->released = released;
                    queue.arrivals.push_back(image);
                }
            }

            for (const auto& image : leaving) {
                if (device.tracing) {
                    device.trace("hand over {}: {} → {}, {} → {}; {}", detail::label(image->name, "image"),
                                 source->name, queue.name,
                                 detail::use_of(image->resting(source->index).value_or(image->home)).name,
                                 detail::use_of(image->resting(queue.index).value_or(image->home)).name,
                                 detail::spelled(released));
                }
            }
        }

        for (const auto& image : claimed) {
            if (image->holder != queue.index) {
                image->holder = queue.index;

                const auto device_lock = std::scoped_lock{device.mutex};
                queue.new_images.push_back(image);
            }
        }

        auto taken = std::vector<std::weak_ptr<image::state>>{};
        auto owed = std::vector<std::weak_ptr<image::state>>{};
        {
            const auto device_lock = std::scoped_lock{device.mutex};
            taken = std::exchange(queue.new_images, {});
            owed = std::exchange(queue.arrivals, {});
        }

        const auto main = recorded.pool;
        auto items = std::exchange(recorded.staging, {});
        items.push_back({.pool = std::exchange(recorded.pool, {})});
        recorded.settled = true;

        const auto abandon = [&](rei::error error) -> std::unexpected<rei::error> {
            device.end_commands(recorded.serial, std::nullopt, std::move(items));
            {
                const auto device_lock = std::scoped_lock{device.mutex};
                queue.new_images.append_range(taken);
                queue.arrivals.append_range(owed);
            }

            return std::unexpected(std::move(error));
        };

        for (const auto& weak : taken) {
            if (auto image = weak.lock(); image && image->holder == queue.index && !image->moved_home) {
                fresh.push_back(std::move(image));
            }
        }

        auto arriving = std::vector<std::shared_ptr<image::state>>{};
        for (const auto& weak : owed) {
            if (auto image = weak.lock()) {
                waits.push_back({
                    .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                    .semaphore = device.queues[image->released->queue]->timeline,
                    .value = image->released->value,
                    .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                });
                arriving.push_back(std::move(image));
            }
        }

        auto first_uses =
            fresh | std::views::transform([&](const std::shared_ptr<image::state>& image) -> detail::barrier {
                return {
                    .target = detail::label(image->name, "image"),
                    .image = image->handle,
                    .range = image->range(),
                    .to = detail::use_of(image->resting(queue.index).value_or(image->home)),
                };
            }) |
            std::ranges::to<std::vector>();
        {
            const auto device_lock = std::scoped_lock{device.mutex};
            for (const auto& item : device.retired) {
                if (item.pending_home && item.serial >= recorded.serial &&
                    device.home_queue(*item.pending_home) == queue.index) {
                    first_uses.push_back({
                        .target = item.label,
                        .image = item.image,
                        .range = item.range,
                        .to = detail::use_of(*item.pending_home),
                    });
                }
            }
        }

        auto buffers = std::vector<VkCommandBufferSubmitInfo>{};
        if (!first_uses.empty() || !arriving.empty()) {
            const auto prefix = device.take_pool(queue.family);
            if (!prefix) {
                return abandon(prefix.error());
            }
            items.push_back({.pool = *prefix});

            auto barriers = first_uses |
                            std::views::transform([](const detail::barrier& first) -> VkImageMemoryBarrier2 {
                                return {
                                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                    .dstStageMask = first.to.stages,
                                    .dstAccessMask = first.to.access,
                                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                                    .newLayout = first.to.layout,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .image = first.image,
                                    .subresourceRange = first.range,
                                };
                            }) |
                            std::ranges::to<std::vector>();
            for (const auto& image : arriving) {
                const auto& source = *device.queues[image->released->queue];
                const auto before = detail::use_of(image->resting(source.index).value_or(image->home));
                const auto after = detail::use_of(image->resting(queue.index).value_or(image->home));
                barriers.push_back({
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
                    .srcAccessMask = VK_ACCESS_2_NONE,
                    .dstStageMask = after.stages,
                    .dstAccessMask = after.access,
                    .oldLayout = before.layout,
                    .newLayout = after.layout,
                    .srcQueueFamilyIndex = source.family,
                    .dstQueueFamilyIndex = queue.family,
                    .image = image->handle,
                    .subresourceRange = image->range(),
                });
            }
            const auto dependency = VkDependencyInfo{
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .imageMemoryBarrierCount = static_cast<std::uint32_t>(barriers.size()),
                .pImageMemoryBarriers = barriers.data(),
            };
            const auto begin = VkCommandBufferBeginInfo{
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            };

            if (const auto result = device.table.vkBeginCommandBuffer(prefix->buffer, &begin);
                result != VK_SUCCESS) {
                return abandon(detail::vulkan_error(result, "vkBeginCommandBuffer"));
            }
            device.table.vkCmdPipelineBarrier2(prefix->buffer, &dependency);
            if (const auto result = device.table.vkEndCommandBuffer(prefix->buffer); result != VK_SUCCESS) {
                return abandon(detail::vulkan_error(result, "vkEndCommandBuffer"));
            }

            buffers.push_back(
                {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = prefix->buffer});
        }
        buffers.push_back(
            {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = main.buffer});

        const auto submit = VkSubmitInfo2{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            .waitSemaphoreInfoCount = static_cast<std::uint32_t>(waits.size()),
            .pWaitSemaphoreInfos = waits.data(),
            .commandBufferInfoCount = static_cast<std::uint32_t>(buffers.size()),
            .pCommandBufferInfos = buffers.data(),
            .signalSemaphoreInfoCount = static_cast<std::uint32_t>(signals.size()),
            .pSignalSemaphoreInfos = signals.data(),
        };

        if (const auto result = device.table.vkQueueSubmit2(queue.handle, 1, &submit, VK_NULL_HANDLE);
            result != VK_SUCCESS) {
            return abandon(detail::vulkan_error(result, "vkQueueSubmit2"));
        }

        for (const auto& use : recorded.frames) {
            const auto frame_lock = std::scoped_lock{use.generation->mutex};
            auto& slot = use.generation->slots[use.index];

            slot.awaited = true;
            slot.fresh = false;
            slot.signaled++;
        }

        for (const auto& image : fresh) {
            image->moved_home = true;
        }
        for (const auto& image : arriving) {
            image->released.reset();
        }
        if (first_uses.size() > fresh.size()) {
            const auto device_lock = std::scoped_lock{device.mutex};
            for (auto& item : device.retired) {
                if (item.pending_home &&
                    std::ranges::contains(first_uses, item.image, &detail::barrier::image)) {
                    item.pending_home.reset();
                }
            }
        }

        const auto ticket = vk::ticket{.queue = queue.index, .value = value};
        queue.submitted = value;
        device.end_commands(recorded.serial, ticket, std::move(items));
        locks.clear();

        if (device.tracing) {
            const auto moved = first_uses |
                               std::views::transform([](const detail::barrier& first) -> std::string {
                                   return std::format("{} undefined → {}", first.target, first.to.name);
                               }) |
                               std::views::join_with(std::string_view{", "}) | std::ranges::to<std::string>();

            const auto handed =
                arriving |
                std::views::transform([](const std::shared_ptr<image::state>& image) -> std::string {
                    return detail::label(image->name, "image");
                }) |
                std::views::join_with(std::string_view{", "}) | std::ranges::to<std::string>();

            const auto acquired =
                awaited | std::views::join_with(std::string_view{", "}) | std::ranges::to<std::string>();

            device.trace("submit {}: {}{}{}{}", detail::label(recorded.name, "commands"),
                         moved.empty() ? "" : std::format("first use: {}; ", moved),
                         handed.empty() ? "" : std::format("takes {}; ", handed),
                         acquired.empty() ? "" : std::format("waits for {}; ", acquired),
                         detail::spelled(ticket));
        }

        fresh.clear();
        arriving.clear();
        claimed.clear();
        device.collect();

        return ticket;
    }
} // namespace rei::gpu::vk
