#include <string>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "gtest/gtest.h"

#include "rei/gpu/tests/support.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/gpu/vk/raw.hpp"

namespace rei::gpu::tests {
    using vulkan_messages = vulkan;

    namespace {
        auto printed_by(const vk::instance& instance, const vk::device& device) -> std::string {
            const auto queue = device.queue();
            const auto hazard = VkDebugUtilsMessengerCallbackDataEXT{
                .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CALLBACK_DATA_EXT,
                .pMessageIdName = "VUID-made-up",
                .pMessage = "vkCmdDraw(): a made-up error",
            };
            const auto nameless = VkDebugUtilsMessengerCallbackDataEXT{
                .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CALLBACK_DATA_EXT,
                .pMessage = "a made-up warning",
            };

            testing::internal::CaptureStderr();
            const auto ticket = queue.submit(queue.record("nothing"));
            instance.raw().vkSubmitDebugUtilsMessageEXT(
                instance.handle(), VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
                VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT, &hazard);
            instance.raw().vkSubmitDebugUtilsMessageEXT(
                instance.handle(), VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
                VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, &nameless);
            auto printed = testing::internal::GetCapturedStderr();

            EXPECT_TRUE(ticket) << ticket.error();
            EXPECT_TRUE(!ticket || device.wait(*ticket));
            return printed;
        }
    } // namespace

    TEST_F(vulkan_messages, the_default_prints_log_lines) {
        EXPECT_EQ(printed_by(instance(), device()), "");
        EXPECT_EQ(take_messages(), (std::vector<std::string>{
                                       "VUID-made-up: vkCmdDraw(): a made-up error",
                                       ": a made-up warning",
                                   }));
        EXPECT_EQ(take_trace(), std::vector<std::string>{"submit nothing: ticket 1"});

        const auto made = vk::instance::make({.validation = vk::validation::core, .trace = true});
        ASSERT_TRUE(made) << made.error();
        const auto quiet = vk::device::make(*made);
        ASSERT_TRUE(quiet) << quiet.error();
        const auto printed = printed_by(*made, *quiet);
        EXPECT_TRUE(printed.contains(" trace    vulkan: submit nothing: ticket 1\n")) << printed;
        EXPECT_TRUE(printed.contains(" error    vulkan: VUID-made-up: vkCmdDraw(): a made-up error\n"))
            << printed;
        EXPECT_TRUE(printed.contains(" warning  vulkan: a made-up warning\n")) << printed;
    }
} // namespace rei::gpu::tests
