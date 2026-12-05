#pragma once

#include <vulkan/vulkan_core.h>

#include "gtest/gtest.h"

#include "rei/gpu/vk.hpp"
#include "rei/gpu/vk/raw.hpp"

namespace rei::gpu::tests {
    class gate {
      private:
        const vk::device& m_device;
        VkSemaphore m_semaphore{};
        VkCommandPool m_pool{};

      public:
        gate(const vk::device& device, const vk::queue& queue) : m_device(device) {
            const auto& raw = device.raw();

            const auto type = VkSemaphoreTypeCreateInfo{
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
                .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
            };
            const auto semaphore = VkSemaphoreCreateInfo{
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
                .pNext = &type,
            };
            EXPECT_EQ(raw.vkCreateSemaphore(device.handle(), &semaphore, nullptr, &m_semaphore), VK_SUCCESS);

            const auto pool = VkCommandPoolCreateInfo{
                .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                .queueFamilyIndex = queue.family(),
            };
            EXPECT_EQ(raw.vkCreateCommandPool(device.handle(), &pool, nullptr, &m_pool), VK_SUCCESS);

            const auto allocation = VkCommandBufferAllocateInfo{
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                .commandPool = m_pool,
                .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                .commandBufferCount = 1,
            };
            VkCommandBuffer commands{};
            EXPECT_EQ(raw.vkAllocateCommandBuffers(device.handle(), &allocation, &commands), VK_SUCCESS);

            const auto begin = VkCommandBufferBeginInfo{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            const auto barrier = VkMemoryBarrier2{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            };
            const auto dependency = VkDependencyInfo{
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .memoryBarrierCount = 1,
                .pMemoryBarriers = &barrier,
            };
            EXPECT_EQ(raw.vkBeginCommandBuffer(commands, &begin), VK_SUCCESS);
            raw.vkCmdPipelineBarrier2(commands, &dependency);
            EXPECT_EQ(raw.vkEndCommandBuffer(commands), VK_SUCCESS);

            const auto wait = VkSemaphoreSubmitInfo{
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                .semaphore = m_semaphore,
                .value = 1,
                .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            };
            const auto submitted = VkCommandBufferSubmitInfo{
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                .commandBuffer = commands,
            };
            const auto submit = VkSubmitInfo2{
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                .waitSemaphoreInfoCount = 1,
                .pWaitSemaphoreInfos = &wait,
                .commandBufferInfoCount = 1,
                .pCommandBufferInfos = &submitted,
            };
            EXPECT_EQ(raw.vkQueueSubmit2(queue.handle(), 1, &submit, VK_NULL_HANDLE), VK_SUCCESS);
        }

        gate(const gate& other) = delete;
        auto operator=(const gate& other) -> gate& = delete;

        ~gate() {
            m_device.raw().vkDestroyCommandPool(m_device.handle(), m_pool, nullptr);
            m_device.raw().vkDestroySemaphore(m_device.handle(), m_semaphore, nullptr);
        }

        auto open() -> void {
            const auto signal = VkSemaphoreSignalInfo{
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
                .semaphore = m_semaphore,
                .value = 1,
            };
            EXPECT_EQ(m_device.raw().vkSignalSemaphore(m_device.handle(), &signal), VK_SUCCESS);
        }
    };
} // namespace rei::gpu::tests
