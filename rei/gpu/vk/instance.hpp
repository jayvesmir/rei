#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/vocabulary.hpp"

namespace volk {
    struct VolkInstanceTable;
} // namespace volk

namespace rei::gpu::vk {
    struct message {
        vk::severity severity;
        std::string_view id;
        std::string_view text;
    };

    struct physical_device {
        std::string name;
        vk::device_type type;
        VkPhysicalDevice handle;
        std::uint32_t api_version{};
        std::uint64_t memory_size{};
        std::vector<vk::feature> features{};

        [[nodiscard]] auto supports(vk::feature feature) const noexcept -> bool;
    };

    struct instance_options {
        std::string application{};
        std::vector<std::string> extensions{};
        vk::validation validation{vk::validation::none};
        bool trace{false};
        std::function<void(const vk::message&)> on_message{};
    };

    class instance {
      private:
        friend class device;
        friend class surface;

        struct state;

        std::shared_ptr<instance::state> m_state;

        explicit instance(std::shared_ptr<instance::state> state) noexcept;

      public:
        [[nodiscard]] static auto make(const vk::instance_options& options = {})
            -> std::expected<vk::instance, rei::error>;

        [[nodiscard]] auto physical_devices() const -> std::vector<vk::physical_device>;
        [[nodiscard]] auto handle() const noexcept -> VkInstance;
        [[nodiscard]] auto raw() const noexcept -> const volk::VolkInstanceTable&;
    };

    class surface {
      private:
        friend class device;
        friend class swapchain;

        struct state;

        std::shared_ptr<surface::state> m_state;

        explicit surface(std::shared_ptr<surface::state> state) noexcept;

      public:
        static auto adopt(const vk::instance& instance, VkSurfaceKHR handle,
                          std::shared_ptr<const void> owner = {}) -> vk::surface;
        [[nodiscard]] static auto headless(const vk::instance& instance)
            -> std::expected<vk::surface, rei::error>;

        [[nodiscard]] auto handle() const noexcept -> VkSurfaceKHR;
    };
} // namespace rei::gpu::vk
