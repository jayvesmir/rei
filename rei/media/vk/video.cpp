#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/descriptor.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/gpu/vk/pipeline.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/yuv.hpp"
#include "rei/media/video/av1.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/vk/frame_shaders.hpp"
#include "rei/media/vk/session.hpp"
#include "rei/media/vk/texture.hpp"
#include "rei/media/vk/video.hpp"

namespace rei::media::vk {
    namespace {
        constexpr auto most_running = 4uz;

        struct av1_parameters {
            StdVideoAV1SequenceHeader header;
            VkVideoDecodeAV1SessionParametersCreateInfoKHR info;

            explicit av1_parameters(const media::av1::sequence& sequence) noexcept
                : header(sequence.header),
                  info{
                      .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR,
                      .pStdSequenceHeader = &header,
                  } {
                header.pColorConfig = &sequence.color;
                header.pTimingInfo = sequence.timing ? &*sequence.timing : nullptr;
            }

            av1_parameters(const av1_parameters& other) = delete;
            auto operator=(const av1_parameters& other) -> av1_parameters& = delete;
        };

        struct av1_picture {
            StdVideoAV1TileInfo tile_info;
            StdVideoDecodeAV1PictureInfo info;
            std::vector<std::uint32_t> offsets;
            std::vector<std::uint32_t> sizes;
            VkVideoDecodeAV1PictureInfoKHR picture;
            VkVideoDecodeAV1DpbSlotInfoKHR setup;
            std::vector<VkVideoDecodeAV1DpbSlotInfoKHR> slots;
            std::vector<detail::reference> references;

            explicit av1_picture(const media::av1::decode& decode)
                : tile_info(decode.tile_info), info(decode.info),
                  picture{.sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_PICTURE_INFO_KHR},
                  setup{
                      .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_DPB_SLOT_INFO_KHR,
                      .pStdReferenceInfo = &decode.setup,
                  } {
                tile_info.pMiColStarts = decode.mi_col_starts.data();
                tile_info.pMiRowStarts = decode.mi_row_starts.data();
                tile_info.pWidthInSbsMinus1 = decode.width_in_sbs_minus_1.data();
                tile_info.pHeightInSbsMinus1 = decode.height_in_sbs_minus_1.data();

                info.pTileInfo = &tile_info;
                info.pQuantization = &decode.quantization;
                info.pSegmentation = &decode.segmentation;
                info.pLoopFilter = &decode.loop_filter;
                info.pCDEF = &decode.cdef;
                info.pLoopRestoration = &decode.loop_restoration;
                info.pGlobalMotion = &decode.global_motion;
                info.pFilmGrain = &decode.film_grain;

                for (const auto& tile : decode.tiles) {
                    offsets.push_back(tile.offset);
                    sizes.push_back(tile.size);
                }

                picture.pStdPictureInfo = &info;
                for (auto i = 0uz; i < decode.reference_slots.size(); i++) {
                    picture.referenceNameSlotIndices[i] =
                        decode.reference_slots[i] ? std::int32_t{*decode.reference_slots[i]} : -1;
                }
                picture.frameHeaderOffset = decode.header_offset;
                picture.tileCount = static_cast<std::uint32_t>(offsets.size());
                picture.pTileOffsets = offsets.data();
                picture.pTileSizes = sizes.data();

                slots.reserve(decode.references.size());
                for (const auto& reference : decode.references) {
                    const auto& slot = slots.emplace_back(VkVideoDecodeAV1DpbSlotInfoKHR{
                        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_DPB_SLOT_INFO_KHR,
                        .pStdReferenceInfo = &reference.info,
                    });
                    references.push_back({.slot = reference.slot, .codec = slot});
                }
            }

            av1_picture(const av1_picture& other) = delete;
            auto operator=(const av1_picture& other) -> av1_picture& = delete;
        };

        auto shape_of(const media::av1::decoder& front, const media::frame_info& fallback)
            -> detail::session_shape {
            const auto& sequence = front.sequence();
            const auto& frames = sequence ? sequence->frames : fallback;
            const auto grain = sequence && sequence->header.flags.film_grain_params_present != 0;

            return {
                .codec =
                    {
                        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_PROFILE_INFO_KHR,
                        .stdProfile = STD_VIDEO_AV1_PROFILE_MAIN,
                        .filmGrainSupport = grain ? VK_TRUE : VK_FALSE,
                    },
                .format = frames.format,
                .extent = {.width = frames.width, .height = frames.height},
                .level = sequence ? sequence->level : std::nullopt,
                .slots = STD_VIDEO_AV1_NUM_REF_FRAMES + 1,
                .references = STD_VIDEO_AV1_REFS_PER_FRAME,
            };
        }

        auto fits_picture(const vk::frame& frame) -> std::expected<void, rei::error> {
            const auto& info = frame.info();
            const auto extent = frame.image().extent();
            if (info.width > extent.width || info.height > extent.height) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("the frame is {}x{}, larger than its {}x{} picture", info.width, info.height,
                                extent.width, extent.height),
                });
            }

            return {};
        }

        auto describe(const media::av1::picture& picture, std::size_t size)
            -> std::expected<std::unique_ptr<av1_picture>, rei::error> {
            const auto& decode = *picture.decode;
            const auto& tiles = decode.tile_info;

            const auto most_tiles = std::size_t{tiles.TileCols} * tiles.TileRows;
            if (decode.tiles.empty() || decode.tiles.size() > most_tiles) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("a frame has {} tiles in a grid of {}x{}", decode.tiles.size(),
                                tiles.TileCols, tiles.TileRows),
                });
            }
            for (const auto& tile : decode.tiles) {
                if (tile.size == 0 || tile.offset > size || tile.size > size - tile.offset) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("a tile of {} bytes at offset {} lies outside the packet's {} bytes",
                                    tile.size, tile.offset, size),
                    });
                }
            }
            if (decode.header_offset >= size) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("a frame header at offset {} lies outside the packet's {} bytes",
                                decode.header_offset, size),
                });
            }
            for (const auto& slot : decode.reference_slots) {
                if (slot && !std::ranges::contains(decode.references, *slot, &media::av1::reference::slot)) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("a frame names reference slot {} without referring to it", *slot),
                    });
                }
            }
            if (decode.references.size() > STD_VIDEO_AV1_REFS_PER_FRAME) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("a frame refers to {} pictures, more than av1's {}", decode.references.size(),
                                STD_VIDEO_AV1_REFS_PER_FRAME),
                });
            }

            return std::make_unique<av1_picture>(decode);
        }
    } // namespace

    struct detail::texture_pipelines {
        gpu::vk::device device;
        std::mutex mutex;
        std::optional<gpu::vk::set_layout> layout;
        std::vector<std::pair<gpu::vk::format, gpu::vk::graphics_pipeline>> made;
    };

    frame::frame(std::shared_ptr<const gpu::vk::image> picture,
                 std::shared_ptr<detail::texture_pipelines> pipelines, const media::frame_info& info,
                 media::orientation orientation, media::ticks time, std::optional<media::ticks> duration,
                 gpu::vk::ticket ticket) noexcept
        : m_picture(std::move(picture)), m_pipelines(std::move(pipelines)), m_info(info),
          m_orientation(orientation), m_time(time), m_duration(duration), m_ticket(ticket) {}

    auto frame::info() const noexcept -> const media::frame_info& {
        return m_info;
    }

    auto frame::orientation() const noexcept -> media::orientation {
        return m_orientation;
    }

    auto frame::time() const noexcept -> media::ticks {
        return m_time;
    }

    auto frame::duration() const noexcept -> std::optional<media::ticks> {
        return m_duration;
    }

    auto frame::image() const noexcept -> const gpu::vk::image& {
        return *m_picture;
    }

    auto frame::ticket() const noexcept -> gpu::vk::ticket {
        return m_ticket;
    }

    template <typename CodecType> struct detail::codec_decoder<CodecType>::state {
        struct held {
            std::shared_ptr<gpu::vk::image> picture;
            std::optional<gpu::vk::ticket> ticket;
        };

        gpu::vk::device device;
        std::string name;
        media::frame_info frames;
        media::orientation orientation;
        std::shared_ptr<detail::texture_pipelines> pipelines;
        typename CodecType::decoder front;
        std::optional<detail::video_session> session;
        std::vector<detail::video_session> retired;
        std::deque<gpu::vk::ticket> running;
        std::vector<std::optional<held>> slots;

        auto forget() noexcept -> void {
            std::ranges::fill(slots, std::nullopt);
            if (session) {
                session->restart();
            }
        }

        auto ready() -> std::expected<void, rei::error> {
            const auto shape = shape_of(front, frames);
            if (!session || !session->fits(shape)) {
                auto made = detail::video_session::make(device, shape, name);
                if (!made) {
                    return std::unexpected(std::move(made).error());
                }

                if (session) {
                    retired.push_back(*std::move(session));
                }
                session = *std::move(made);
                slots.assign(shape.slots, std::nullopt);
            }

            const auto chain = av1_parameters{*front.sequence()};
            return session->parameters(chain.info);
        }

        auto bound() -> std::expected<void, rei::error> {
            while (!running.empty() && device.done(running.front())) {
                running.pop_front();
            }
            if (running.size() < most_running) {
                return {};
            }

            return device.wait(running.front()).transform([&] -> void { running.pop_front(); });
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
    auto detail::codec_decoder<CodecType>::supports(const gpu::vk::device& device,
                                                    const media::video_stream& stream)
        -> std::expected<void, rei::error> {
        static_assert(detail::front_end<CodecType>);

        return CodecType::decoder::make(stream).and_then(
            [&](const typename CodecType::decoder& front) -> std::expected<void, rei::error> {
                return detail::video_session::check(device, shape_of(front, stream.frames));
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

        auto made = std::make_unique<codec_decoder::state>(codec_decoder::state{
            .device = device,
            .name = options.name.empty() ? std::string{CodecType::name()} : options.name,
            .frames = stream.frames,
            .orientation = stream.orientation,
            .pipelines = std::make_shared<detail::texture_pipelines>(device),
            .front = *std::move(front),
            .session = std::nullopt,
            .retired = {},
            .running = {},
            .slots = {},
        });

        auto& self = *made;
        const auto readied = self.front.sequence()
                                 ? self.ready()
                                 : detail::video_session::check(device, shape_of(self.front, self.frames));
        if (!readied) {
            return std::unexpected(readied.error());
        }

        return codec_decoder{std::move(made)};
    }

    template <typename CodecType>
    auto detail::codec_decoder<CodecType>::decode(const media::packet& packet)
        -> std::expected<std::vector<vk::frame>, rei::error> {
        struct shown {
            std::shared_ptr<gpu::vk::image> picture;
            media::frame_info info;
            std::optional<gpu::vk::ticket> ticket;
        };

        auto& self = *m_state;
        std::erase_if(self.retired, [](const detail::video_session& old) -> bool { return old.idle(); });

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
            if (auto readied = self.ready(); !readied) {
                if (self.session) {
                    self.retired.push_back(*std::move(self.session));
                    self.session.reset();
                }

                return failed(std::move(readied).error());
            }
        }

        auto slots = self.slots;
        auto steps = std::vector<detail::decode_step>{};
        auto chains = std::vector<std::unique_ptr<av1_picture>>{};
        auto outputs = std::vector<shown>{};
        for (const auto& picture : *pictures) {
            if (picture.slot >= slots.size()) {
                return failed(rei::error{
                    media::error_code::invalid_data,
                    std::format("a picture goes into slot {}, and the decoder has {}", picture.slot,
                                slots.size()),
                });
            }

            if (picture.decode) {
                auto output = self.session->output();
                if (!output) {
                    return failed(std::move(output).error());
                }
                auto chain = describe(picture, packet.data.size());
                if (!chain) {
                    return failed(std::move(chain).error());
                }

                steps.push_back({
                    .output = *output,
                    .slot = picture.slot,
                    .extent = {.width = picture.frame.width, .height = picture.frame.height},
                    .setup = (*chain)->setup,
                    .references = (*chain)->references,
                    .codec = (*chain)->picture,
                });
                chains.push_back(*std::move(chain));
                slots[picture.slot] =
                    typename state::held{.picture = *std::move(output), .ticket = std::nullopt};
            } else if (!slots[picture.slot]) {
                return failed(rei::error{
                    media::error_code::invalid_data,
                    std::format("a picture in slot {} is shown again, and that slot holds none",
                                picture.slot),
                });
            }

            if (picture.shown) {
                const auto& held = *slots[picture.slot];
                outputs.push_back({.picture = held.picture, .info = picture.frame, .ticket = held.ticket});
            }
        }

        auto ticket = std::optional<gpu::vk::ticket>{};
        if (!steps.empty()) {
            if (auto bounded = self.bound(); !bounded) {
                return failed(std::move(bounded).error());
            }

            auto submitted = self.session->decode(packet.data, steps);
            if (!submitted) {
                return failed(std::move(submitted).error());
            }

            ticket = *submitted;
            self.running.push_back(*submitted);
            for (auto& held : slots) {
                if (held && !held->ticket) {
                    held->ticket = ticket;
                }
            }
        }
        self.slots = std::move(slots);

        return outputs | std::views::transform([&](const shown& out) -> vk::frame {
                   const auto decoded = out.ticket ? *out.ticket : ticket.value_or(gpu::vk::ticket{});
                   return vk::frame{out.picture, self.pipelines,  out.info, self.orientation,
                                    packet.time, packet.duration, decoded};
               }) |
               std::ranges::to<std::vector>();
    }

    template <typename CodecType>
    auto detail::codec_decoder<CodecType>::flush() -> std::expected<std::vector<vk::frame>, rei::error> {
        return std::vector<vk::frame>{};
    }

    template <typename CodecType> auto detail::codec_decoder<CodecType>::reset() noexcept -> void {
        m_state->front.reset();
        m_state->forget();
    }

    template class detail::codec_decoder<media::av1>;

    auto texture(const gpu::vk::device& device, const vk::frame& frame,
                 const vk::frame_texture_options& options) -> std::expected<gpu::vk::image, rei::error> {
        namespace shaders = detail::frame_shaders;

        const auto& info = frame.info();
        const auto& picture = frame.image();
        if (frame.m_pipelines->device.handle() != device.handle()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "the frame was decoded on another device than the one asked to make its texture",
            });
        }
        if (auto fits = fits_picture(frame); !fits) {
            return std::unexpected(std::move(fits).error());
        }

        const auto orientation = options.orient ? frame.orientation() : media::orientation::upright;
        const auto turned =
            orientation == media::orientation::transposed || orientation == media::orientation::rotated_90 ||
            orientation == media::orientation::transversed || orientation == media::orientation::rotated_270;
        const auto planes = media::detail::yuv_planes(info);
        const auto shown = media::image_info{
            .width = turned ? info.height : info.width,
            .height = turned ? info.width : info.height,
            .format = planes.depth > 8 ? media::pixel_format::rgba16 : media::pixel_format::rgba8,
            .color = info.color,
        };
        const auto chosen = detail::format_for(shown, options.format);
        if (!chosen) {
            return std::unexpected(chosen.error());
        }

        auto made =
            gpu::vk::image::make(device, {
                                             .format = chosen->format,
                                             .extent = {.width = shown.width, .height = shown.height},
                                             .usage = options.usage | gpu::vk::image_usage::color_attachment |
                                                      gpu::vk::image_usage::transfer_src,
                                             .name = options.name,
                                         });
        if (!made) {
            return made;
        }

        const auto pipeline = [&] -> std::expected<gpu::vk::graphics_pipeline, rei::error> {
            auto& cache = *frame.m_pipelines;
            const auto lock = std::scoped_lock{cache.mutex};

            const auto found = std::ranges::find(
                cache.made, chosen->format, &std::pair<gpu::vk::format, gpu::vk::graphics_pipeline>::first);
            if (found != cache.made.end()) {
                return found->second;
            }

            if (!cache.layout) {
                auto layout = gpu::vk::set_layout::make(device, {
                                                                    .bindings = shaders::set_0::bindings(),
                                                                    .pushed = true,
                                                                    .name = "frame planes",
                                                                });
                if (!layout) {
                    return std::unexpected(std::move(layout).error());
                }

                cache.layout = *std::move(layout);
            }

            const auto vertex = shaders::vertex();
            const auto fragment = shaders::fragment();
            if (!vertex || !fragment) {
                return std::unexpected(vertex ? fragment.error() : vertex.error());
            }

            return gpu::vk::graphics_pipeline::make(device,
                                                    {
                                                        .vertex = *vertex,
                                                        .fragment = *fragment,
                                                        .color = {{.format = chosen->format}},
                                                        .sets = {*cache.layout},
                                                        .push_constant_size = sizeof(shaders::constants),
                                                        .name = "frame to texture",
                                                    })
                .transform([&](gpu::vk::graphics_pipeline made) -> gpu::vk::graphics_pipeline {
                    return cache.made.emplace_back(chosen->format, std::move(made)).second;
                });
        }();
        if (!pipeline) {
            return std::unexpected(pipeline.error());
        }

        const auto wide = planes.high_bits;
        const auto luma = gpu::vk::image_view::make(
            picture, {.plane = 0, .format = wide ? std::optional{gpu::vk::format::r16_unorm} : std::nullopt});
        if (!luma) {
            return std::unexpected(luma.error());
        }
        const auto chroma = gpu::vk::image_view::make(
            picture,
            {.plane = 1, .format = wide ? std::optional{gpu::vk::format::r16g16_unorm} : std::nullopt});
        if (!chroma) {
            return std::unexpected(chroma.error());
        }

        const auto weights = yuv::coefficients_of(planes);
        const auto output = media::detail::layout_of(chosen->storage);
        const auto constants = shaders::constants{
            .luma_scale = weights.luma_scale,
            .luma_offset = weights.luma_offset,
            .red_luma = weights.red_luma,
            .red_chroma = weights.red_chroma,
            .red_offset = weights.red_offset,
            .green_blue = weights.green_blue,
            .green_red = weights.green_red,
            .green_offset = weights.green_offset,
            .blue_luma = weights.blue_luma,
            .blue_chroma = weights.blue_chroma,
            .blue_offset = weights.blue_offset,
            .sample_top = wide ? 65535.0f : 255.0f,
            .top = output.sample_bytes == 2 ? 65535.0f : 255.0f,
            .width = info.width,
            .height = info.height,
            .orientation = std::to_underlying(orientation),
            .gray = output.color ? 0U : 1U,
            .encodes = chosen->format == gpu::vk::format::r8g8b8a8_srgb ||
                               chosen->format == gpu::vk::format::b8g8r8a8_srgb
                           ? 1U
                           : 0U,
        };

        const auto queue = device.queue();
        auto commands = queue.record("frame texture");
        commands.take(picture);
        {
            auto pass = commands.render({.color = {{.target = *made, .load = gpu::vk::load_op::dont_care}}});
            pass.bind(*pipeline);
            pass.push_descriptors(shaders::set_0{.luma = *luma, .chroma = *chroma});
            pass.push_constants(constants);
            pass.draw({.vertices = 3});
        }

        return queue.submit(std::move(commands), {frame.ticket()})
            .transform([&](gpu::vk::ticket) -> gpu::vk::image { return *std::move(made); });
    }

    auto read(const gpu::vk::device& device, const vk::frame& frame)
        -> std::expected<media::frame, rei::error> {
        const auto& info = frame.info();
        const auto& image = frame.image();
        const auto extent = image.extent();
        const auto sample = info.format == media::frame_format::nv12 ? 1uz : 2uz;
        if (auto fits = fits_picture(frame); !fits) {
            return std::unexpected(std::move(fits).error());
        }

        const auto luma_row = std::size_t{extent.width} * sample;
        const auto luma_size = luma_row * extent.height;
        const auto chroma_size = luma_row * (extent.height / 2);
        auto buffer = gpu::vk::buffer::make(device, {
                                                        .size = luma_size + chroma_size,
                                                        .usage = gpu::vk::buffer_usage::transfer_dst,
                                                        .host = gpu::vk::host_access::read_write,
                                                        .name = "frame readback",
                                                    });
        if (!buffer) {
            return std::unexpected(std::move(buffer).error());
        }

        const auto queue = device.queue();
        auto commands = queue.record("read frame");
        commands.take(image);
        commands.copy(image, *buffer, {.plane = 0});
        commands.copy(image, *buffer, {.plane = 1, .buffer_offset = luma_size});

        const auto ticket = queue.submit(std::move(commands), {frame.ticket()});
        if (!ticket) {
            return std::unexpected(ticket.error());
        }
        if (auto waited = device.wait(*ticket); !waited) {
            return std::unexpected(std::move(waited).error());
        }

        auto made = media::frame::make(info, frame.time());
        if (!made) {
            return made;
        }

        const auto copy_plane = [&](std::uint64_t offset, std::span<std::byte> target,
                                    std::size_t stride) -> std::expected<void, rei::error> {
            if (stride == luma_row) {
                return buffer->read(target, offset);
            }

            for (auto row = 0uz; row < target.size() / stride; row++) {
                if (auto fetched =
                        buffer->read(target.subspan(row * stride, stride), offset + (row * luma_row));
                    !fetched) {
                    return fetched;
                }
            }

            return {};
        };

        const auto bytes = made->bytes();
        const auto luma = made->luma();
        const auto chroma = made->chroma();
        if (auto copied = copy_plane(0, bytes.first(luma.data.size()), luma.stride); !copied) {
            return std::unexpected(std::move(copied).error());
        }
        if (auto copied = copy_plane(luma_size, bytes.subspan(luma.data.size()), chroma.stride); !copied) {
            return std::unexpected(std::move(copied).error());
        }

        return made;
    }
} // namespace rei::media::vk
