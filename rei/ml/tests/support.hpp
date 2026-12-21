#pragma once

#include <cstdlib>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/gpu/vk.hpp"

namespace rei::ml::tests {
    class vulkan : public testing::Test {
      private:
        struct log {
            std::mutex mutex;
            std::vector<std::string> messages;
        };

        std::shared_ptr<vulkan::log> m_log{std::make_shared<vulkan::log>()};
        std::optional<gpu::vk::instance> m_instance;
        std::optional<gpu::vk::device> m_device;

        static auto _unavailable(const rei::error& error) -> bool {
            const auto* const required = std::getenv("REI_GPU_VK_REQUIRE_DRIVER");
            const auto code = error.code();

            return (required == nullptr || std::string_view{required} != "1") &&
                   (code == gpu::vk::error_code::loader_not_found ||
                    code == gpu::vk::error_code::missing_layer ||
                    code == gpu::vk::error_code::missing_extension ||
                    code == gpu::vk::error_code::no_suitable_device);
        }

      protected:
        auto TearDown() -> void override {
            m_device.reset();
            m_instance.reset();

            if (!IsSkipped()) {
                EXPECT_TRUE(m_log->messages.empty()) << testing::PrintToString(m_log->messages);
            }
        }

        auto make_device(const gpu::vk::device_options& options = {}) -> void {
            m_device.reset();

            if (!m_instance) {
                auto instance = gpu::vk::instance::make({
                    .validation = gpu::vk::validation::full,
                    .on_message = [log = m_log](const gpu::vk::message& message) -> void {
                        const auto lock = std::scoped_lock{log->mutex};

                        if (message.severity >= gpu::vk::severity::warning) {
                            log->messages.push_back(std::format("{}: {}", message.id, message.text));
                        }
                    },
                });
                if (!instance && _unavailable(instance.error())) {
                    GTEST_SKIP() << instance.error();
                }
                ASSERT_TRUE(instance) << instance.error();

                m_instance = std::move(*instance);
            }

            auto device = gpu::vk::device::make(*m_instance, options);
            if (!device && _unavailable(device.error())) {
                GTEST_SKIP() << device.error();
            }
            ASSERT_TRUE(device) << device.error();

            m_device = std::move(*device);
        }

        [[nodiscard]] auto ready() const -> bool { return m_device.has_value(); }
        [[nodiscard]] auto device() const -> const gpu::vk::device& { return *m_device; }
    };
} // namespace rei::ml::tests
