#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <type_traits>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/vocabulary.hpp"

namespace rei::gpu::vk {
    namespace detail {
        template <typename ElementType>
        concept plain_element = std::is_trivially_copyable_v<ElementType> &&
                                !std::is_pointer_v<ElementType> && !std::ranges::view<ElementType>;

        template <typename RangeType>
        concept plain_range =
            std::ranges::contiguous_range<RangeType> && std::ranges::sized_range<RangeType> &&
            detail::plain_element<std::ranges::range_value_t<RangeType>> &&
            !std::convertible_to<RangeType, std::span<const std::byte>>;

        template <typename ValueType>
        concept plain_value = detail::plain_element<ValueType> && !std::ranges::range<ValueType> &&
                              !std::convertible_to<const ValueType&, std::span<const std::byte>> &&
                              !requires(const ValueType& value) { *value; };
    } // namespace detail

    struct buffer_options {
        std::uint64_t size;
        vk::buffer_usage usage;
        vk::host_access host{vk::host_access::none};
        std::optional<vk::video_profiles> video_profiles{};
        std::string name{};
    };

    class buffer {
      private:
        friend class commands;
        friend class compute_pass;
        friend class descriptor_set;
        friend class render_pass;
        friend class set_layout;

        struct state;

        std::shared_ptr<buffer::state> m_state;

        explicit buffer(std::shared_ptr<buffer::state> state) noexcept;

      public:
        [[nodiscard]] static auto make(const vk::device& device, const vk::buffer_options& options)
            -> std::expected<vk::buffer, rei::error>;
        [[nodiscard]] static auto adopt(const vk::device& device, VkBuffer handle, VkDeviceMemory memory,
                                        const vk::buffer_options& options)
            -> std::expected<vk::buffer, rei::error>;

        buffer(buffer&& other) noexcept = default;
        auto operator=(buffer&& other) noexcept -> buffer& = default;

        [[nodiscard]] auto write(std::span<const std::byte> data, std::uint64_t offset = 0)
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto read(std::span<std::byte> data, std::uint64_t offset = 0) const
            -> std::expected<void, rei::error>;

        template <detail::plain_range RangeType>
        [[nodiscard]] auto write(const RangeType& values, std::uint64_t offset = 0)
            -> std::expected<void, rei::error> {
            return write(std::as_bytes(std::span{values}), offset);
        }

        template <detail::plain_value ValueType>
        [[nodiscard]] auto write(const ValueType& value, std::uint64_t offset = 0)
            -> std::expected<void, rei::error> {
            return write(std::as_bytes(std::span{std::addressof(value), 1}), offset);
        }

        template <detail::plain_range RangeType>
            requires(std::ranges::borrowed_range<RangeType> &&
                     !std::is_const_v<std::remove_reference_t<std::ranges::range_reference_t<RangeType>>>)
        [[nodiscard]] auto read(RangeType&& values, std::uint64_t offset = 0) const
            -> std::expected<void, rei::error> {
            return read(std::as_writable_bytes(std::span{values}), offset);
        }

        template <detail::plain_value ValueType>
            requires(!std::is_const_v<ValueType>)
        [[nodiscard]] auto read(ValueType& value, std::uint64_t offset = 0) const
            -> std::expected<void, rei::error> {
            return read(std::as_writable_bytes(std::span{std::addressof(value), 1}), offset);
        }

        [[nodiscard]] auto bytes() noexcept -> std::span<std::byte>;
        [[nodiscard]] auto flush() -> std::expected<void, rei::error>;

        [[nodiscard]] auto size() const noexcept -> std::uint64_t;
        [[nodiscard]] auto usage() const noexcept -> vk::buffer_usage;
        [[nodiscard]] auto device() const noexcept -> vk::device;
        [[nodiscard]] auto address() const noexcept -> std::optional<std::uint64_t>;
        [[nodiscard]] auto handle() const noexcept -> VkBuffer;
    };
} // namespace rei::gpu::vk
