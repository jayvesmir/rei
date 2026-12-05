#pragma once

#include <cstddef>
#include <expected>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/media/video/av1.hpp"
#include "rei/media/video/core.hpp"

namespace rei::media::vk {
    namespace detail {
        template <typename CodecType> class codec_decoder;
    } // namespace detail

    class frame {
      private:
        template <typename CodecType> friend class detail::codec_decoder;

        std::shared_ptr<const gpu::vk::image> m_picture;
        media::frame_info m_info;
        media::ticks m_time{};
        media::ticks m_duration{};
        gpu::vk::ticket m_ticket{};

        frame(std::shared_ptr<const gpu::vk::image> picture, const media::frame_info& info, media::ticks time,
              media::ticks duration, gpu::vk::ticket ticket) noexcept;

      public:
        [[nodiscard]] auto info() const noexcept -> const media::frame_info&;
        [[nodiscard]] auto time() const noexcept -> media::ticks;
        [[nodiscard]] auto duration() const noexcept -> media::ticks;
        [[nodiscard]] auto image() const noexcept -> const gpu::vk::image&;
        [[nodiscard]] auto ticket() const noexcept -> gpu::vk::ticket;
    };

    struct video_decoder_options {
        std::string name{};
    };

    namespace detail {
        template <typename CodecType> class codec_decoder {
          private:
            struct state;

            std::unique_ptr<codec_decoder::state> m_state;

            explicit codec_decoder(std::unique_ptr<codec_decoder::state> state) noexcept;

          public:
            static auto supports(const gpu::vk::device& device, const media::video_stream& stream)
                -> std::expected<void, rei::error>;
            static auto make(const gpu::vk::device& device, const media::video_stream& stream,
                             const vk::video_decoder_options& options)
                -> std::expected<codec_decoder, rei::error>;

            codec_decoder(codec_decoder&& other) noexcept;
            auto operator=(codec_decoder&& other) noexcept -> codec_decoder&;
            ~codec_decoder();

            auto decode(const media::packet& packet) -> std::expected<std::vector<vk::frame>, rei::error>;
            auto flush() -> std::expected<std::vector<vk::frame>, rei::error>;
            auto reset() noexcept -> void;
        };

        extern template class codec_decoder<media::av1>;
    } // namespace detail

    template <media::video_codec... CodecTypes>
        requires(sizeof...(CodecTypes) > 0)
    class basic_video_decoder {
      private:
        using decoders = std::variant<detail::codec_decoder<CodecTypes>...>;

        decoders m_decoder;

        explicit basic_video_decoder(decoders decoder) noexcept : m_decoder(std::move(decoder)) {}

        template <std::size_t index>
        static auto _supports(const gpu::vk::device& device, const media::video_stream& stream)
            -> std::expected<void, rei::error> {
            using codec_type = std::tuple_element_t<index, std::tuple<CodecTypes...>>;

            if (!codec_type{}.matches(stream)) {
                if constexpr (index + 1 < sizeof...(CodecTypes)) {
                    return _supports<index + 1>(device, stream);
                } else {
                    return std::unexpected(
                        media::detail::unrecognized({std::string_view{CodecTypes{}.name()}...}));
                }
            }

            return detail::codec_decoder<codec_type>::supports(device, stream);
        }

        template <std::size_t index>
        static auto _make(const gpu::vk::device& device, const media::video_stream& stream,
                          const vk::video_decoder_options& options)
            -> std::expected<basic_video_decoder, rei::error> {
            using codec_type = std::tuple_element_t<index, std::tuple<CodecTypes...>>;

            if (!codec_type{}.matches(stream)) {
                if constexpr (index + 1 < sizeof...(CodecTypes)) {
                    return _make<index + 1>(device, stream, options);
                } else {
                    return std::unexpected(
                        media::detail::unrecognized({std::string_view{CodecTypes{}.name()}...}));
                }
            }

            return detail::codec_decoder<codec_type>::make(device, stream, options)
                .transform([](detail::codec_decoder<codec_type> decoder) -> basic_video_decoder {
                    return basic_video_decoder{decoders{std::in_place_index<index>, std::move(decoder)}};
                });
        }

      public:
        static auto supports(const gpu::vk::device& device, const media::video_stream& stream)
            -> std::expected<void, rei::error> {
            return _supports<0>(device, stream);
        }

        static auto make(const gpu::vk::device& device, const media::video_stream& stream,
                         const vk::video_decoder_options& options = {})
            -> std::expected<basic_video_decoder, rei::error> {
            return _make<0>(device, stream, options);
        }

        auto decode(const media::packet& packet) -> std::expected<std::vector<vk::frame>, rei::error> {
            return std::visit(
                [&](auto& decoder) -> std::expected<std::vector<vk::frame>, rei::error> {
                    return decoder.decode(packet);
                },
                m_decoder);
        }

        auto flush() -> std::expected<std::vector<vk::frame>, rei::error> {
            return std::visit(
                [](auto& decoder) -> std::expected<std::vector<vk::frame>, rei::error> {
                    return decoder.flush();
                },
                m_decoder);
        }

        auto reset() noexcept -> void {
            std::visit([](auto& decoder) noexcept -> void { decoder.reset(); }, m_decoder);
        }
    };

    using video_decoder = vk::basic_video_decoder<media::av1>;

    [[nodiscard]] auto read(const gpu::vk::device& device, const vk::frame& frame)
        -> std::expected<media::frame, rei::error>;
} // namespace rei::media::vk
