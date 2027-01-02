#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/media/backend/apple/decode.hpp"
#include "rei/media/backend/apple/picture.hpp"
#include "rei/media/backend/apple/pixel_buffer.hpp"
#include "rei/media/backend/shared.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"
#include "rei/media/video/av1.hpp"
#include "rei/media/video/h264.hpp"
#include "rei/media/video/h265.hpp"
#include "rei/media/vk/video.hpp"

namespace rei::media::vk {
    namespace {
        template <typename CodecType> constexpr auto reordered = !std::same_as<CodecType, media::av1>;

        constexpr auto picture_usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst |
                                       gpu::vk::image_usage::transfer_src;

        template <typename FrontType>
        auto described(const media::video_stream& stream, const FrontType& front) -> media::video_stream {
            auto described = stream;
            if (const auto& sequence = front.sequence()) {
                described.frames = sequence->frames;
            }

            return described;
        }

        auto holds_none(std::uint8_t slot) -> rei::error {
            return rei::error{
                media::error_code::invalid_data,
                std::format("a picture in slot {} is shown, and that slot holds none", slot),
            };
        }
    } // namespace

    template <typename CodecType> struct detail::codec_decoder<CodecType>::state {
        struct held {
            std::optional<apple::pixel_buffer> buffer;
            std::shared_ptr<gpu::vk::image> picture;
            std::optional<gpu::vk::ticket> ticket;
            media::ticks time;
            std::optional<media::ticks> duration;
        };

        struct shown {
            std::shared_ptr<gpu::vk::image> picture;
            media::frame_info info;
            std::optional<gpu::vk::ticket> ticket;
            media::ticks time;
            std::optional<media::ticks> duration;
        };

        struct pooled {
            media::frame_format format;
            std::shared_ptr<gpu::vk::image> picture;
        };

        gpu::vk::device device;
        std::string name;
        media::video_stream stream;
        std::shared_ptr<detail::texture_pipelines> pipelines;
        typename CodecType::decoder front;
        std::optional<apple::decode_session> session;
        std::vector<std::optional<held>> slots;
        std::vector<pooled> pool;

        auto forget() noexcept -> void { slots.clear(); }

        auto picture_for(const apple::pixel_buffer& buffer, media::frame_format format)
            -> std::expected<std::shared_ptr<gpu::vk::image>, rei::error> {
            const auto width = buffer.width() + (buffer.width() % 2);
            const auto height = buffer.height() + (buffer.height() % 2);
            const auto fits = [&](const pooled& entry) -> bool {
                const auto extent = entry.picture->extent();
                return entry.format == format && extent.width == width && extent.height == height;
            };
            const auto unused = [](const pooled& entry) -> bool { return entry.picture.use_count() == 1; };

            std::erase_if(pool, [&](const pooled& entry) -> bool { return unused(entry) && !fits(entry); });
            const auto found = std::ranges::find_if(
                pool, [&](const pooled& entry) -> bool { return unused(entry) && fits(entry); });
            if (found != pool.end()) {
                return found->picture;
            }

            auto made = detail::planes_image(device, format, buffer.width(), buffer.height(), picture_usage,
                                             std::format("{} picture {}", name, pool.size()));
            if (!made) {
                return std::unexpected(std::move(made).error());
            }

            return pool.emplace_back(format, std::make_shared<gpu::vk::image>(*std::move(made))).picture;
        }

        auto uploaded(held& kept, const media::frame_info& info, std::optional<gpu::vk::commands>& uploads)
            -> std::expected<bool, rei::error> {
            if (kept.picture) {
                return true;
            }
            if (!kept.buffer) {
                return false;
            }

            const auto& buffer = *kept.buffer;
            const auto format = buffer.format();
            if (format != info.format || buffer.width() < info.width || buffer.height() < info.height) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format(
                        "VideoToolbox decodes a {}x{} {} picture where the stream shows a {}x{} {} frame",
                        buffer.width(), buffer.height(), format ? detail::kind_of(*format).name : "unknown",
                        info.width, info.height, detail::kind_of(info.format).name),
                });
            }

            auto picture = picture_for(buffer, info.format);
            if (!picture) {
                return std::unexpected(std::move(picture).error());
            }
            if (!uploads) {
                uploads = device.queue().record(std::format("{} upload", name));
            }
            if (auto copied = detail::upload(*uploads, buffer, **picture); !copied) {
                return std::unexpected(std::move(copied).error());
            }

            kept.picture = *std::move(picture);
            kept.buffer.reset();
            return true;
        }

        auto submitted(std::optional<gpu::vk::commands> uploads)
            -> std::expected<std::optional<gpu::vk::ticket>, rei::error> {
            if (!uploads) {
                return std::nullopt;
            }

            auto ticket = device.queue().submit(*std::move(uploads));
            if (!ticket) {
                return std::unexpected(std::move(ticket).error());
            }
            for (auto& kept : slots) {
                if (kept && kept->picture && !kept->ticket) {
                    kept->ticket = *ticket;
                }
            }

            return *ticket;
        }

        auto frames_of(std::span<const shown> outputs, std::optional<gpu::vk::ticket> uploaded_with)
            -> std::vector<vk::frame> {
            return outputs | std::views::transform([&](const shown& out) -> vk::frame {
                       const auto ready =
                           out.ticket ? *out.ticket : uploaded_with.value_or(gpu::vk::ticket{});
                       return vk::frame{
                           out.picture, pipelines,        out.info,     stream.orientation,
                           out.time,    stream.time_base, out.duration, ready,
                       };
                   }) |
                   std::ranges::to<std::vector>();
        }
    };

    template <typename CodecType>
    detail::codec_decoder<CodecType>::codec_decoder(std::unique_ptr<codec_decoder::state> state) noexcept
        : m_state(std::move(state)) {}

    template <typename CodecType>
    detail::codec_decoder<CodecType>::codec_decoder(codec_decoder&& other) noexcept = default;

    template <typename CodecType>
    auto detail::codec_decoder<CodecType>::operator=(codec_decoder&& other) noexcept
        -> codec_decoder& = default;

    template <typename CodecType> detail::codec_decoder<CodecType>::~codec_decoder() = default;

    template <typename CodecType>
    auto detail::codec_decoder<CodecType>::supports([[maybe_unused]] const gpu::vk::device& device,
                                                    const media::video_stream& stream)
        -> std::expected<void, rei::error> {
        return CodecType::decoder::make(stream).and_then(
            [&](const typename CodecType::decoder& front) -> std::expected<void, rei::error> {
                return apple::decode_session::make(described(stream, front))
                    .transform([](const apple::decode_session&) -> void {});
            });
    }

    template <typename CodecType>
    auto detail::codec_decoder<CodecType>::make(const gpu::vk::device& device,
                                                const media::video_stream& stream,
                                                const vk::video_decoder_options& options)
        -> std::expected<codec_decoder, rei::error> {
        auto front = CodecType::decoder::make(stream);
        if (!front) {
            return std::unexpected(std::move(front).error());
        }

        auto session = apple::decode_session::make(described(stream, *front));
        if (!session) {
            return std::unexpected(std::move(session).error());
        }

        return codec_decoder{
            std::make_unique<codec_decoder::state>(codec_decoder::state{
                .device = device,
                .name = options.name.empty() ? std::string{CodecType::name()} : options.name,
                .stream = stream,
                .pipelines = std::make_shared<detail::texture_pipelines>(device),
                .front = *std::move(front),
                .session = *std::move(session),
                .slots = {},
                .pool = {},
            }),
        };
    }

    template <typename CodecType>
    auto detail::codec_decoder<CodecType>::decode(const media::packet& packet)
        -> std::expected<std::vector<vk::frame>, rei::error> {
        using held = typename state::held;
        using shown = typename state::shown;

        auto& self = *m_state;
        auto pictures = self.front.decode(packet);
        if (!pictures) {
            self.forget();
            return std::unexpected(std::move(pictures).error());
        }
        if (pictures->empty()) {
            return std::vector<vk::frame>{};
        }

        const auto failed = [&](rei::error error) -> std::unexpected<rei::error> {
            self.front.reset();
            self.forget();
            return std::unexpected(std::move(error));
        };

        if (!self.session || pictures->front().new_sequence) {
            auto session = apple::decode_session::make(described(self.stream, self.front), packet);
            if (!session) {
                self.session.reset();
                return failed(std::move(session).error());
            }

            self.session = *std::move(session);
        }

        const auto owner = std::ranges::find_if(*pictures, [](const auto& picture) -> bool {
            return reordered<CodecType> ? picture.decode.has_value() : picture.shown;
        });
        auto decoded = std::optional<apple::pixel_buffer>{};
        if (!reordered<CodecType> || owner != pictures->end()) {
            auto out = self.session->decode(packet);
            if (!out) {
                return failed(std::move(out).error());
            }

            decoded = *std::move(out);
        }

        auto uploads = std::optional<gpu::vk::commands>{};
        auto outputs = std::vector<shown>{};
        for (auto place = pictures->begin(); place != pictures->end(); place++) {
            const auto& picture = *place;
            auto buffer = place == owner ? std::exchange(decoded, std::nullopt) : std::nullopt;
            if (picture.slot >= self.slots.size()) {
                self.slots.resize(picture.slot + 1uz);
            }

            auto& slot = self.slots[picture.slot];
            if (picture.decode) {
                slot = held{
                    .buffer = std::move(buffer),
                    .picture = nullptr,
                    .ticket = std::nullopt,
                    .time = packet.time,
                    .duration = packet.duration,
                };
            } else if (!slot) {
                return failed(holds_none(picture.slot));
            } else if (!slot->picture && buffer) {
                slot->buffer = std::move(buffer);
            }

            if (!picture.shown) {
                continue;
            }

            auto& kept = *slot;
            const auto ready = self.uploaded(kept, picture.frame, uploads);
            if (!ready) {
                return failed(ready.error());
            }
            if (*ready) {
                outputs.push_back({
                    .picture = kept.picture,
                    .info = picture.frame,
                    .ticket = kept.ticket,
                    .time = reordered<CodecType> ? kept.time : packet.time,
                    .duration = reordered<CodecType> ? kept.duration : packet.duration,
                });
                if (reordered<CodecType>) {
                    kept.picture.reset();
                    kept.ticket.reset();
                }
            }
        }

        const auto ticket = self.submitted(std::move(uploads));
        if (!ticket) {
            return failed(ticket.error());
        }

        return self.frames_of(outputs, *ticket);
    }

    template <typename CodecType>
    auto detail::codec_decoder<CodecType>::flush() -> std::expected<std::vector<vk::frame>, rei::error> {
        using shown = typename state::shown;

        auto& self = *m_state;
        if constexpr (requires { self.front.flush(); }) {
            auto uploads = std::optional<gpu::vk::commands>{};
            auto outputs = std::vector<shown>{};
            for (const auto& picture : self.front.flush()) {
                if (picture.slot >= self.slots.size() || !self.slots[picture.slot]) {
                    self.forget();
                    return std::unexpected(holds_none(picture.slot));
                }

                auto& kept = *self.slots[picture.slot];
                const auto ready = self.uploaded(kept, picture.frame, uploads);
                if (!ready) {
                    self.forget();
                    return std::unexpected(ready.error());
                }
                if (*ready) {
                    outputs.push_back({
                        .picture = kept.picture,
                        .info = picture.frame,
                        .ticket = kept.ticket,
                        .time = kept.time,
                        .duration = kept.duration,
                    });
                }
            }

            const auto ticket = self.submitted(std::move(uploads));
            if (!ticket) {
                self.forget();
                return std::unexpected(ticket.error());
            }

            auto frames = self.frames_of(outputs, *ticket);
            self.forget();
            return frames;
        } else {
            return std::vector<vk::frame>{};
        }
    }

    template <typename CodecType> auto detail::codec_decoder<CodecType>::reset() noexcept -> void {
        m_state->front.reset();
        m_state->forget();
    }

    template class detail::codec_decoder<media::av1>;
    template class detail::codec_decoder<media::h264>;
    template class detail::codec_decoder<media::h265>;
} // namespace rei::media::vk
