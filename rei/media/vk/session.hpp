#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/media/video/core.hpp"

namespace rei::media::vk::detail {
    template <typename CodecType>
    concept front_end =
        media::video_codec<CodecType> &&
        requires(typename CodecType::decoder& decoder, const typename CodecType::decoder& described,
                 const media::video_stream& stream, const media::packet& packet,
                 const typename CodecType::sequence& sequence, const typename CodecType::picture& picture) {
            {
                CodecType::decoder::make(stream)
            } -> std::same_as<std::expected<typename CodecType::decoder, rei::error>>;
            {
                described.sequence()
            } noexcept -> std::same_as<const std::optional<typename CodecType::sequence>&>;
            {
                decoder.decode(packet)
            } -> std::same_as<std::expected<std::vector<typename CodecType::picture>, rei::error>>;
            { decoder.reset() } noexcept -> std::same_as<void>;
            { sequence.frames } -> std::convertible_to<media::frame_info>;
            { picture.slot } -> std::convertible_to<std::uint8_t>;
            { picture.shown } -> std::convertible_to<bool>;
            { picture.new_sequence } -> std::convertible_to<bool>;
            { picture.frame } -> std::convertible_to<media::frame_info>;
            { picture.decode.has_value() } -> std::same_as<bool>;
        };

    struct session_shape {
        VkVideoDecodeAV1ProfileInfoKHR codec;
        media::frame_format format;
        VkExtent2D extent;
        std::optional<StdVideoAV1Level> level;
        std::uint32_t slots;
        std::uint32_t references;
    };

    struct reference {
        std::uint8_t slot;
        const VkVideoDecodeAV1DpbSlotInfoKHR& codec;
    };

    struct decode_step {
        std::shared_ptr<gpu::vk::image> output;
        std::uint8_t slot;
        VkExtent2D extent;
        const VkVideoDecodeAV1DpbSlotInfoKHR& setup;
        std::vector<detail::reference> references;
        const VkVideoDecodeAV1PictureInfoKHR& codec;
    };

    class video_session {
      private:
        struct state;

        std::unique_ptr<video_session::state> m_state;

        explicit video_session(std::unique_ptr<video_session::state> state) noexcept;

      public:
        static auto check(const gpu::vk::device& device, const detail::session_shape& shape)
            -> std::expected<void, rei::error>;
        static auto make(const gpu::vk::device& device, const detail::session_shape& shape,
                         std::string_view name) -> std::expected<video_session, rei::error>;

        video_session(video_session&& other) noexcept;
        auto operator=(video_session&& other) noexcept -> video_session&;
        ~video_session();

        [[nodiscard]] auto fits(const detail::session_shape& shape) const noexcept -> bool;
        [[nodiscard]] auto idle() const -> bool;

        auto parameters(const VkVideoDecodeAV1SessionParametersCreateInfoKHR& codec)
            -> std::expected<void, rei::error>;
        auto output() -> std::expected<std::shared_ptr<gpu::vk::image>, rei::error>;
        auto decode(std::span<const std::byte> data, std::span<const detail::decode_step> steps)
            -> std::expected<gpu::vk::ticket, rei::error>;
        auto restart() noexcept -> void;
    };
} // namespace rei::media::vk::detail
