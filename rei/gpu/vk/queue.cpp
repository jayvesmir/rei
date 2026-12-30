#include <algorithm>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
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
        device.unfinished.emplace(serial, std::nullopt);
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
        return submit(std::move(commands), std::span{after.begin(), after.size()});
    }

    auto queue::submit(vk::commands commands, std::span<const vk::ticket> after) const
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
        if (std::ranges::none_of(recorded.hand_overs, [](const commands::state::hand_over& handed) -> bool {
                return handed.takes || handed.claims;
            })) {
            locks.emplace_back(queue.mutex);
        } else {
            for (const auto& each : device.queues) {
                locks.emplace_back(each->mutex);
            }
        }

        struct arrival {
            std::shared_ptr<vk::image::state> image;
            vk::ticket released;
            bool taken{};
        };

        struct departure {
            std::shared_ptr<vk::image::state> image;
            std::uint32_t sender{};
            std::uint32_t receiver{};
        };

        auto handed_images =
            recorded.hand_overs |
            std::views::transform(
                [](const commands::state::hand_over& handed) -> std::shared_ptr<image::state> {
                    return handed.image.lock();
                }) |
            std::ranges::to<std::vector>();
        auto used_images =
            recorded.touched |
            std::views::transform(
                [](const commands::state::image_use& used) -> std::shared_ptr<const image::state> {
                    return used.image.lock();
                }) |
            std::ranges::to<std::vector>();

        struct claiming {
            std::shared_ptr<vk::image::state> image;
            std::uint32_t holder{};
            std::optional<vk::ticket> released;
            bool moved_home{};
            std::optional<vk::ticket> after;
            detail::use from;
        };

        auto arrivals = std::vector<arrival>{};
        auto claims = std::vector<claiming>{};
        auto sending = std::vector<departure>{};
        auto adopted = std::vector<std::shared_ptr<image::state>>{};
        auto departures = std::vector<departure>{};
        {
            const auto device_lock = std::scoped_lock{device.mutex};

            if (const auto unread =
                    std::ranges::find_if(recorded.marks,
                                         [](const commands::state::mark& mark) -> bool {
                                             return mark.timer->writers[mark.index].has_value();
                                         });
                unread != recorded.marks.end()) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("submit of {}: mark {} of {} is written already and has not been read",
                                detail::label(recorded.name, "commands"), unread->index,
                                detail::quoted(unread->timer->name, "timer")),
                });
            }
            for (const auto& mark : recorded.marks) {
                mark.timer->writers[mark.index] = recorded.serial;
            }

            const auto whereabouts = [&](const image::state& image) -> std::string {
                if (image.released) {
                    return std::format("which the {} released to the {}",
                                       device.queues[image.released->queue]->name,
                                       device.queues[image.holder]->name);
                }

                return std::format("which the {} holds", device.queues[image.holder]->name);
            };
            const auto destroyed_away = [&](VkImage handle) -> std::optional<std::string> {
                const auto item = std::ranges::find(device.retired, handle, &detail::retired::image);
                if (item == device.retired.end() || item->holder == queue.index) {
                    return std::nullopt;
                }

                return item->holder ? std::format("which was destroyed while the {} held it",
                                                  device.queues[*item->holder]->name)
                                    : std::string{"which was destroyed while it was handed over"};
            };

            for (const auto& [handed, image] : std::views::zip(recorded.hand_overs, handed_images)) {
                const auto arrives = handed.acquires || handed.takes || handed.claims;
                if (!image && arrives) {
                    auto verb = std::string_view{"acquires"};
                    if (handed.takes) {
                        verb = "takes";
                    } else if (handed.claims) {
                        verb = "claims";
                    }

                    return std::unexpected(rei::error{
                        vk::error_code::invalid_argument,
                        std::format("submit of {} to the {}: it {} {}, which was destroyed",
                                    detail::label(recorded.name, "commands"), queue.name, verb,
                                    detail::quoted(handed.name, "image")),
                    });
                }
                if (!image) {
                    if (const auto away = destroyed_away(handed.handle); away && handed.released_to) {
                        return std::unexpected(rei::error{
                            vk::error_code::invalid_argument,
                            std::format("submit of {} to the {}: it releases {}, {}",
                                        detail::label(recorded.name, "commands"), queue.name,
                                        detail::quoted(handed.name, "image"), *away),
                        });
                    }

                    continue;
                }

                const auto quoted = detail::quoted(image->name, "image");
                const auto here = image->holder == queue.index;
                const auto settled = !image->released;

                if (handed.takes) {
                    if (!here && !settled) {
                        return std::unexpected(rei::error{
                            vk::error_code::invalid_argument,
                            std::format(
                                "submit of {} to the {}: it takes {}, {}, and the {} hasn't acquired it yet",
                                detail::label(recorded.name, "commands"), queue.name, quoted,
                                whereabouts(*image), device.queues[image->holder]->name),
                        });
                    }

                    if (!settled) {
                        arrivals.push_back({.image = image, .released = *image->released, .taken = true});
                    } else if (!here && image->moved_home) {
                        sending.push_back({.image = image, .sender = image->holder, .receiver = queue.index});
                    } else if (!here) {
                        adopted.push_back(image);
                    }
                } else if (handed.acquires) {
                    if (!here || settled) {
                        auto remedy = std::string_view{};
                        if (settled && here) {
                            remedy = "; nothing released it";
                        } else if (settled) {
                            remedy = "; submit its release first";
                        }

                        return std::unexpected(rei::error{
                            vk::error_code::invalid_argument,
                            std::format("submit of {} to the {}: it acquires {}, {}{}",
                                        detail::label(recorded.name, "commands"), queue.name, quoted,
                                        whereabouts(*image), remedy),
                        });
                    }

                    arrivals.push_back({.image = image, .released = *image->released});
                }

                if (handed.released_to) {
                    if (!arrives && (!here || !settled)) {
                        return std::unexpected(rei::error{
                            vk::error_code::invalid_argument,
                            std::format("submit of {} to the {}: it releases {}, {}{}",
                                        detail::label(recorded.name, "commands"), queue.name, quoted,
                                        whereabouts(*image), here ? "; acquire it first" : ""),
                        });
                    }

                    departures.push_back(
                        {.image = image, .sender = queue.index, .receiver = *handed.released_to});
                }
            }

            for (const auto& [used, image] : std::views::zip(recorded.touched, used_images)) {
                if (!image) {
                    if (const auto away = destroyed_away(used.handle)) {
                        return std::unexpected(rei::error{
                            vk::error_code::invalid_argument,
                            std::format("submit of {} to the {}: it uses {}, {}",
                                        detail::label(recorded.name, "commands"), queue.name,
                                        detail::quoted(used.name, "image"), *away),
                        });
                    }

                    continue;
                }
                if (image->holder == queue.index && !image->released) {
                    continue;
                }

                const auto arrives = std::ranges::any_of(
                    recorded.hand_overs, [&](const commands::state::hand_over& handed) -> bool {
                        return handed.handle == image->handle &&
                               (handed.acquires || handed.takes || handed.claims);
                    });
                if (arrives) {
                    continue;
                }

                auto remedy = std::string_view{};
                if (!image->released) {
                    remedy = "; take it first";
                } else if (image->holder == queue.index) {
                    remedy = "; acquire or take it first";
                }

                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("submit of {} to the {}: it uses {}, {}{}",
                                detail::label(recorded.name, "commands"), queue.name,
                                detail::quoted(image->name, "image"), whereabouts(*image), remedy),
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
            const auto leaving = sending | std::views::filter([&](const departure& each) -> bool {
                                     return each.sender == source->index;
                                 }) |
                                 std::views::transform(&departure::image) | std::ranges::to<std::vector>();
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
                        return image->release_barrier(source->index, queue.index);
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
                }
            }

            for (const auto& image : leaving) {
                arrivals.push_back({.image = image, .released = released, .taken = true});
                if (device.tracing) {
                    device.trace("hand over {}: {} → {}, {} → {}; {}", detail::label(image->name, "image"),
                                 source->name, queue.name,
                                 detail::use_of(image->resting(source->index).value_or(image->home)).name,
                                 detail::use_of(image->resting(queue.index).value_or(image->home)).name,
                                 detail::spelled(released));
                }
            }
        }

        auto waiting = std::vector<std::weak_ptr<image::state>>{};
        {
            const auto device_lock = std::scoped_lock{device.mutex};
            for (const auto& image : adopted) {
                image->holder = queue.index;
                queue.new_images.push_back(image);
            }

            waiting = std::exchange(queue.new_images, {});
        }

        auto waiting_images =
            waiting |
            std::views::transform(
                [](const std::weak_ptr<image::state>& weak) -> std::shared_ptr<image::state> {
                    return weak.lock();
                }) |
            std::ranges::to<std::vector>();
        {
            const auto device_lock = std::scoped_lock{device.mutex};
            auto claimed = std::views::zip(recorded.hand_overs, handed_images) |
                           std::views::filter([](const auto& pair) -> bool {
                               return std::get<0>(pair).claims && std::get<1>(pair);
                           }) |
                           std::views::values;

            for (const auto& image : claimed) {
                const auto here = image->holder == queue.index && !image->released;
                const auto& holder = *device.queues[image->holder];
                auto after = image->released;
                if (!after && !here && image->moved_home && holder.submitted > 0) {
                    after = vk::ticket{.queue = holder.index, .value = holder.submitted};
                }

                auto from = detail::use{};
                if (here && image->moved_home) {
                    from = detail::use_of(image->resting(queue.index).value_or(image->home));
                }

                claims.push_back({
                    .image = image,
                    .holder = image->holder,
                    .released = image->released,
                    .moved_home = image->moved_home,
                    .after = after,
                    .from = from,
                });
                image->holder = queue.index;
                image->released.reset();
                image->moved_home = true;
            }

            for (const auto& image : waiting_images) {
                if (image && image->holder == queue.index && !image->moved_home) {
                    fresh.push_back(image);
                }
            }
        }

        const auto main = recorded.pool;
        auto items = std::exchange(recorded.staging, {});
        items.push_back({.pool = std::exchange(recorded.pool, {})});
        recorded.settled = true;

        const auto abandon = [&](rei::error error) -> std::unexpected<rei::error> {
            recorded.give_marks_back();
            device.end_commands(recorded.serial, std::nullopt, std::move(items));
            {
                const auto device_lock = std::scoped_lock{device.mutex};
                queue.new_images.append_range(waiting);
                for (const auto& claimed : claims) {
                    auto& image = *claimed.image;
                    if (image.holder == queue.index && !image.released) {
                        image.holder = claimed.holder;
                        image.released = claimed.released;
                        image.moved_home = claimed.moved_home;
                    }
                }
            }

            return std::unexpected(std::move(error));
        };

        for (const auto& incoming : arrivals) {
            waits.push_back({
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                .semaphore = device.queues[incoming.released.queue]->timeline,
                .value = incoming.released.value,
                .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            });
        }
        for (const auto& claimed : claims) {
            if (claimed.after) {
                waits.push_back({
                    .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                    .semaphore = device.queues[claimed.after->queue]->timeline,
                    .value = claimed.after->value,
                    .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                });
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
        if (!first_uses.empty() || !arrivals.empty() || !claims.empty()) {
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
            for (const auto& incoming : arrivals) {
                barriers.push_back(incoming.image->acquire_barrier(incoming.released.queue, queue.index));
            }
            for (const auto& claimed : claims) {
                const auto& image = *claimed.image;
                const auto resting = detail::use_of(image.resting(queue.index).value_or(image.home));
                barriers.push_back({
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .srcStageMask = claimed.from.stages,
                    .srcAccessMask = claimed.from.access,
                    .dstStageMask = resting.stages,
                    .dstAccessMask = resting.access,
                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                    .newLayout = resting.layout,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = image.handle,
                    .subresourceRange = image.range(),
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

        const auto ticket = vk::ticket{.queue = queue.index, .value = value};
        for (const auto& use : recorded.frames) {
            const auto frame_lock = std::scoped_lock{use.generation->mutex};
            auto& slot = use.generation->slots[use.index];

            if (!slot.awaited) {
                slot.awaited = ticket;
            }
            slot.fresh = false;
            slot.signaled++;
        }

        queue.submitted = value;
        {
            const auto device_lock = std::scoped_lock{device.mutex};
            for (const auto& image : fresh) {
                image->moved_home = true;
            }
            for (const auto& incoming : arrivals) {
                incoming.image->released.reset();
            }
            for (const auto& outgoing : departures) {
                outgoing.image->holder = outgoing.receiver;
                outgoing.image->released = ticket;
            }

            if (first_uses.size() > fresh.size()) {
                for (auto& item : device.retired) {
                    if (item.pending_home &&
                        std::ranges::contains(first_uses, item.image, &detail::barrier::image)) {
                        item.pending_home.reset();
                    }
                }
            }
        }

        device.end_commands(recorded.serial, ticket, std::move(items));
        locks.clear();

        if (device.tracing) {
            const auto moved = first_uses |
                               std::views::transform([](const detail::barrier& first) -> std::string {
                                   return std::format("{} undefined → {}", first.target, first.to.name);
                               }) |
                               std::views::join_with(std::string_view{", "}) | std::ranges::to<std::string>();

            const auto arrived = [&](bool taken) -> std::string {
                return arrivals |
                       std::views::filter([&](const arrival& each) -> bool { return each.taken == taken; }) |
                       std::views::transform([](const arrival& each) -> std::string {
                           return detail::label(each.image->name, "image");
                       }) |
                       std::views::join_with(std::string_view{", "}) | std::ranges::to<std::string>();
            };
            const auto taken = arrived(true);
            const auto acquired = arrived(false);

            const auto released =
                departures | std::views::transform([](const departure& each) -> std::string {
                    return detail::label(each.image->name, "image");
                }) |
                std::views::join_with(std::string_view{", "}) | std::ranges::to<std::string>();

            const auto waited =
                awaited | std::views::join_with(std::string_view{", "}) | std::ranges::to<std::string>();

            const auto claimed =
                claims | std::views::transform([](const claiming& each) -> std::string {
                    const auto name = detail::label(each.image->name, "image");
                    return each.after ? std::format("{} after {}", name, detail::spelled(*each.after)) : name;
                }) |
                std::views::join_with(std::string_view{", "}) | std::ranges::to<std::string>();

            device.trace("submit {}: {}{}{}{}{}{}{}", detail::label(recorded.name, "commands"),
                         moved.empty() ? "" : std::format("first use: {}; ", moved),
                         claimed.empty() ? "" : std::format("claims {}; ", claimed),
                         taken.empty() ? "" : std::format("takes {}; ", taken),
                         acquired.empty() ? "" : std::format("acquires {}; ", acquired),
                         released.empty() ? "" : std::format("releases {}; ", released),
                         waited.empty() ? "" : std::format("waits for {}; ", waited),
                         detail::spelled(ticket));
        }

        handed_images.clear();
        used_images.clear();
        waiting_images.clear();
        fresh.clear();
        arrivals.clear();
        sending.clear();
        claims.clear();
        adopted.clear();
        departures.clear();
        device.collect();

        return ticket;
    }
} // namespace rei::gpu::vk
