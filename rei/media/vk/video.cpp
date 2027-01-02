#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <format>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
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
#include "rei/media/backend/shared.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/yuv.hpp"
#include "rei/media/video/av1.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/detail.hpp"
#include "rei/media/video/h264.hpp"
#include "rei/media/video/h265.hpp"
#include "rei/media/vk/frame_shaders.hpp"
#include "rei/media/vk/texture.hpp"
#include "rei/media/vk/video.hpp"

namespace rei::media::vk {
    namespace {
        constexpr auto frame_kinds = std::to_array<detail::frame_kind>({
            {.format = media::frame_format::nv12, .bits = 8, .name = "nv12"},
            {.format = media::frame_format::p010, .bits = 10, .name = "p010"},
            {.format = media::frame_format::p012, .bits = 12, .name = "p012"},
        });

        struct siting_name {
            media::chroma_siting siting;
            std::string_view name;
        };

        constexpr auto siting_names = std::to_array<siting_name>({
            {.siting = media::chroma_siting::left, .name = "left"},
            {.siting = media::chroma_siting::center, .name = "center"},
            {.siting = media::chroma_siting::top_left, .name = "top_left"},
            {.siting = media::chroma_siting::top, .name = "top"},
            {.siting = media::chroma_siting::bottom_left, .name = "bottom_left"},
            {.siting = media::chroma_siting::bottom, .name = "bottom"},
            {.siting = media::chroma_siting::unspecified, .name = "unspecified"},
        });

        constexpr auto most_in_flight = 16U;

        template <typename CodecType> struct encodable;

        template <> struct encodable<media::av1> {
            static constexpr auto formats =
                std::to_array({media::frame_format::nv12, media::frame_format::p010});
            static constexpr auto sitings =
                std::to_array({media::chroma_siting::left, media::chroma_siting::top_left});
        };

        template <> struct encodable<media::h264> {
            static constexpr auto formats = std::to_array({media::frame_format::nv12});
            static constexpr auto sitings = std::to_array({
                media::chroma_siting::left,
                media::chroma_siting::center,
                media::chroma_siting::top_left,
            });
        };

        template <> struct encodable<media::h265> {
            static constexpr auto formats =
                std::to_array({media::frame_format::nv12, media::frame_format::p010});
            static constexpr auto sitings = std::to_array({
                media::chroma_siting::left,
                media::chroma_siting::center,
                media::chroma_siting::top_left,
            });
        };
    } // namespace

    auto detail::kind_of(media::frame_format format) noexcept -> const detail::frame_kind& {
        return *std::ranges::find(frame_kinds, format, &detail::frame_kind::format);
    }

    auto detail::name_of(media::chroma_siting siting) noexcept -> std::string_view {
        return std::ranges::find(siting_names, siting, &siting_name::siting)->name;
    }

    auto detail::matrix_of(const vk::video_encoder_options& options) noexcept -> media::matrix {
        return options.matrix.value_or(options.color.primaries == media::primaries::bt2020
                                           ? media::matrix::bt2020
                                           : media::matrix::bt709);
    }

    auto detail::fits_picture(const vk::frame& frame) -> std::expected<void, rei::error> {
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

    auto detail::fits_stream(const media::frame_info& frames, std::uint32_t width, std::uint32_t height,
                             const media::frame_info& info, media::orientation orientation)
        -> std::expected<void, rei::error> {
        if (info.format != frames.format) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the frame has {} bits a sample, and the encoder takes {}-bit {} frames",
                            detail::kind_of(info.format).bits, detail::kind_of(frames.format).bits,
                            detail::kind_of(frames.format).name),
            });
        }
        if (info.width != width || info.height != height) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the frame is {}x{}, and the encoder's frames are {}x{}", info.width, info.height,
                            width, height),
            });
        }

        const auto primaries = info.color.primaries;
        const auto transfer = info.color.transfer;
        if ((info.matrix != frames.matrix && info.matrix != media::matrix::unspecified) ||
            (primaries != frames.color.primaries && primaries != media::primaries::unspecified) ||
            (transfer != frames.color.transfer && transfer != media::transfer::unspecified) ||
            info.range != frames.range) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "the frame is tagged matrix {}, primaries {} and transfer {} in H.273's numbers "
                    "and {} range, and the encoder's stream is matrix {}, primaries {} and transfer {} "
                    "and limited range: it takes a frame tagged so or untagged (2), unconverted, so "
                    "convert the frame first",
                    std::to_underlying(info.matrix), std::to_underlying(primaries),
                    std::to_underlying(transfer), info.range == media::range::full ? "full" : "limited",
                    std::to_underlying(frames.matrix), std::to_underlying(frames.color.primaries),
                    std::to_underlying(frames.color.transfer)),
            });
        }
        const auto left = frames.siting == media::chroma_siting::left;
        if (info.siting == media::chroma_siting::unspecified && !left) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the frame doesn't say where its chroma sits, which rei takes as left, and the "
                            "encoder's stream sites it {}: say the siting the frame has, or resample the "
                            "frame's chroma first",
                            detail::name_of(frames.siting)),
            });
        }
        if (info.siting != frames.siting && info.siting != media::chroma_siting::unspecified) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the frame's chroma is sited {}, and the encoder's stream sites it {}: it "
                            "takes a frame sited so{}, unconverted, so resample the frame's chroma first",
                            detail::name_of(info.siting), detail::name_of(frames.siting),
                            left ? " or unspecified" : ""),
            });
        }
        if (orientation != media::orientation::upright) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the frame is shown turned, orientation {}, and the encoder's stream is "
                            "upright: turn the frame first",
                            std::to_underlying(orientation)),
            });
        }

        return {};
    }

    frame::frame(std::shared_ptr<const gpu::vk::image> picture,
                 std::shared_ptr<detail::texture_pipelines> pipelines, const media::frame_info& info,
                 media::orientation orientation, media::ticks time, media::time_base base,
                 std::optional<media::ticks> duration, gpu::vk::ticket ticket) noexcept
        : m_picture(std::move(picture)), m_pipelines(std::move(pipelines)), m_info(info),
          m_orientation(orientation), m_time(time), m_time_base(base), m_duration(duration),
          m_ticket(ticket) {}

    auto frame::info() const noexcept -> const media::frame_info& {
        return m_info;
    }

    auto frame::orientation() const noexcept -> media::orientation {
        return m_orientation;
    }

    auto frame::time() const noexcept -> media::ticks {
        return m_time;
    }

    auto frame::time_base() const noexcept -> media::time_base {
        return m_time_base;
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

    auto frame::time(media::ticks time) noexcept -> void {
        m_time = time;
    }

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
        if (auto fits = detail::fits_picture(frame); !fits) {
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
            .across = std::to_underlying(planes.across),
            .down = std::to_underlying(planes.down),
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
        if (auto fits = detail::fits_picture(frame); !fits) {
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

        auto made = media::frame::make(info, frame.time(), frame.orientation());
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

    template <typename CodecType>
    auto detail::fits_options(const vk::video_encoder_options& options, const CodecType& settings)
        -> std::expected<void, rei::error> {
        if (options.rate.numerator == 0 || options.rate.denominator == 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("an encoder's rate is the frames a second it codes, such as 30/1 or "
                            "30000/1001, and {}/{} was given: give the rate of the frames it is given",
                            options.rate.numerator, options.rate.denominator),
            });
        }

        constexpr auto& formats = encodable<CodecType>::formats;
        if (!std::ranges::contains(formats, options.format)) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format(
                    "rei encodes {} from {} frames, and {} frames were asked", CodecType::name(),
                    formats | std::views::transform([](media::frame_format format) -> std::string_view {
                        return detail::kind_of(format).name;
                    }) | std::views::join_with(std::string_view{" or "}) |
                        std::ranges::to<std::string>(),
                    detail::kind_of(options.format).name),
            });
        }

        const auto primaries = options.color.primaries;
        const auto transfer = options.color.transfer;
        const auto matrix = detail::matrix_of(options);
        if (primaries != media::primaries::bt709 && primaries != media::primaries::bt2020) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("rei writes the primaries BT.709 (1) or BT.2020 (9), and {} in H.273's numbers "
                            "was asked",
                            std::to_underlying(primaries)),
            });
        }
        if (transfer != media::transfer::bt709 && transfer != media::transfer::pq &&
            transfer != media::transfer::hlg) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("rei writes the transfer BT.709 (1), PQ (16) or HLG (18), and {} in H.273's "
                            "numbers was asked",
                            std::to_underlying(transfer)),
            });
        }
        if (matrix != media::matrix::bt709 && matrix != media::matrix::bt2020) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("rei writes the matrix BT.709 (1) or BT.2020 non-constant (9), and {} in "
                            "H.273's numbers was asked",
                            std::to_underlying(matrix)),
            });
        }
        if (options.format == media::frame_format::nv12 &&
            (primaries != media::primaries::bt709 || transfer != media::transfer::bt709 ||
             matrix != media::matrix::bt709)) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format(
                    "rei writes 8-bit nv12 frames as BT.709 (1) in primaries, transfer and matrix, "
                    "and the options give primaries {}, transfer {} and matrix {}: BT.2020, PQ and HLG "
                    "take 10-bit p010 frames",
                    std::to_underlying(primaries), std::to_underlying(transfer), std::to_underlying(matrix)),
            });
        }

        constexpr auto& sitings = encodable<CodecType>::sitings;
        if (!std::ranges::contains(sitings, options.siting)) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("rei writes {} with its chroma sited {}, and {} was asked", CodecType::name(),
                            sitings | std::views::transform(detail::name_of) |
                                std::views::join_with(std::string_view{" or "}) |
                                std::ranges::to<std::string>(),
                            detail::name_of(options.siting)),
            });
        }

        if constexpr (!detail::takes_records<CodecType>) {
            if (options.mastering || options.light_level) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("rei writes no mastering display or content light level into {}",
                                CodecType::name()),
                });
            }
        }
        if (auto checked =
                media::detail::check_records(options.color.transfer, options.mastering, options.light_level);
            !checked) {
            return std::unexpected(checked.error());
        }

        if (options.in_flight == 0 || options.in_flight > most_in_flight) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("an encoder's in_flight goes from 1 to {} pictures, and {} was asked",
                            most_in_flight, options.in_flight),
            });
        }

        auto b_frames = 0U;
        if constexpr (requires { settings.b_frames; }) {
            b_frames = settings.b_frames;
            if (b_frames > CodecType::most_b_frames) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("{}'s b_frames goes from 0 to {}, and {} was asked", CodecType::name(),
                                CodecType::most_b_frames, b_frames),
                });
            }
        }
        if (b_frames >= options.in_flight) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("{}'s b_frames goes from 0 to {}, one fewer than the encoder's in_flight of {}, "
                            "and {} was asked",
                            CodecType::name(), options.in_flight - 1, options.in_flight, b_frames),
            });
        }

        return {};
    }

    template auto detail::fits_options(const vk::video_encoder_options&, const media::av1&)
        -> std::expected<void, rei::error>;
    template auto detail::fits_options(const vk::video_encoder_options&, const media::h264&)
        -> std::expected<void, rei::error>;
    template auto detail::fits_options(const vk::video_encoder_options&, const media::h265&)
        -> std::expected<void, rei::error>;

    auto detail::stated_rate(media::frame_rate asked, std::uint64_t repeated, bool key) noexcept
        -> media::frame_rate {
        static_assert(detail::buffer_milliseconds <= 1000);

        if (key) {
            return asked;
        }

        const auto buffered = (std::uint64_t{asked.numerator} * detail::buffer_milliseconds) /
                              (std::uint64_t{asked.denominator} * 1000);
        const auto ticks = std::min(repeated + 1, std::max(buffered, std::uint64_t{1}));
        return media::frame_rate{
            .numerator = asked.numerator,
            .denominator = static_cast<std::uint32_t>(asked.denominator * ticks),
        };
    }
} // namespace rei::media::vk