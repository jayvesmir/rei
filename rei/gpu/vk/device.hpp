#pragma once

#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/instance.hpp"
#include "rei/gpu/vk/ticket.hpp"
#include "rei/gpu/vk/vocabulary.hpp"

namespace volk {
    struct VolkDeviceTable;
} // namespace volk

namespace rei::gpu::vk {
    class buffer;
    class commands;
    class compute_pipeline;
    class descriptor_set;
    class graphics_pipeline;
    class image;
    class image_view;
    class queue;
    class sampler;
    class set_layout;
    class swapchain;
    class timer;

    struct device_options {
        std::vector<vk::feature> require{};
        std::vector<vk::feature> prefer{};
        std::vector<std::string> extensions{};
        std::optional<vk::surface> surface{};
        bool compute{false};
        bool video_decode{false};
        bool video_encode{false};
        std::optional<vk::physical_device> physical{};
        std::optional<std::filesystem::path> pipeline_cache{};
        std::string name{};
    };

    struct cooperative_matrix_properties {
        std::uint32_t rows;
        std::uint32_t columns;
        std::uint32_t inner;
        vk::component_type left;
        vk::component_type right;
        vk::component_type addend;
        vk::component_type result;
        bool saturating;
        vk::scope scope;
    };

    struct subgroup_sizes {
        std::uint32_t min;
        std::uint32_t max;
        bool selectable;
    };

    struct memory_usage {
        std::uint64_t size;
        std::uint64_t budget;
        std::uint64_t used;
    };

    class device {
      private:
        friend class buffer;
        friend class commands;
        friend class compute_pipeline;
        friend class descriptor_set;
        friend class graphics_pipeline;
        friend class image;
        friend class image_view;
        friend class queue;
        friend class sampler;
        friend class set_layout;
        friend class swapchain;
        friend class timer;

        struct state;

        std::shared_ptr<device::state> m_state;

        explicit device(std::shared_ptr<device::state> state) noexcept;

      public:
        [[nodiscard]] static auto make(const vk::instance& instance, const vk::device_options& options = {})
            -> std::expected<vk::device, rei::error>;

        [[nodiscard]] auto queue() const noexcept -> vk::queue;
        [[nodiscard]] auto compute_queue() const noexcept -> std::optional<vk::queue>;
        [[nodiscard]] auto video_decode_queue() const noexcept -> std::optional<vk::queue>;
        [[nodiscard]] auto video_encode_queue() const noexcept -> std::optional<vk::queue>;
        [[nodiscard]] auto has(vk::feature feature) const noexcept -> bool;
        [[nodiscard]] auto has_extension(std::string_view name) const noexcept -> bool;
        [[nodiscard]] auto subgroups() const noexcept -> vk::subgroup_sizes;
        [[nodiscard]] auto memory() const -> vk::memory_usage;
        [[nodiscard]] auto limits() const noexcept -> const VkPhysicalDeviceLimits&;
        [[nodiscard]] auto cooperative_matrices() const
            -> std::expected<std::vector<vk::cooperative_matrix_properties>, rei::error>;
        [[nodiscard]] auto physical() const noexcept -> const vk::physical_device&;
        [[nodiscard]] auto instance() const noexcept -> const vk::instance&;

        [[nodiscard]] auto wait(vk::ticket ticket, std::optional<std::chrono::nanoseconds> timeout = {}) const
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto wait_idle() const -> std::expected<void, rei::error>;
        [[nodiscard]] auto done(vk::ticket ticket) const noexcept -> bool;
        auto collect() const -> void;

        [[nodiscard]] auto handle() const noexcept -> VkDevice;
        [[nodiscard]] auto raw() const noexcept -> const volk::VolkDeviceTable&;
    };

    class queue {
      private:
        friend class commands;
        friend class device;

        struct state;

        std::shared_ptr<queue::state> m_state;

        explicit queue(std::shared_ptr<queue::state> state) noexcept;

      public:
        [[nodiscard]] auto record(std::string_view name = {}) const -> vk::commands;
        [[nodiscard]] auto submit(vk::commands commands, std::initializer_list<vk::ticket> after = {}) const
            -> std::expected<vk::ticket, rei::error>;
        [[nodiscard]] auto submit(vk::commands commands, std::span<const vk::ticket> after) const
            -> std::expected<vk::ticket, rei::error>;

        [[nodiscard]] auto family() const noexcept -> std::uint32_t;
        [[nodiscard]] auto handle() const noexcept -> VkQueue;
    };
} // namespace rei::gpu::vk
