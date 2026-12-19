#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/media/backend/apple/encode.hpp"
#include "rei/media/backend/apple/picture.hpp"
#include "rei/media/backend/apple/pixel_buffer.hpp"
#include "rei/media/backend/picture.hpp"
#include "rei/media/backend/shared.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/tracks.hpp"
#include "rei/media/video/av1.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/detail.hpp"
#include "rei/media/video/h264.hpp"
#include "rei/media/video/h265.hpp"
#include "rei/media/vk/video.hpp"

namespace rei::media::vk {
    namespace {
        constexpr auto widest_h264 = 4096U;
        constexpr auto lowest_qp = 0U;
        constexpr auto highest_qp = 51U;

        template <typename CodecType>
        concept driven = std::same_as<CodecType, media::h264> || std::same_as<CodecType, media::h265>;

        template <typename CodecType>
        auto shape_of(const vk::video_encoder_options& options, const CodecType& settings)
            -> std::expected<void, rei::error> {
            if (auto fits = detail::fits_options(options, settings); !fits) {
                return std::unexpected(std::move(fits).error());
            }
            if (options.width % 2 != 0 || options.height % 2 != 0) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("rei codes {} pictures of even width and height, and {}x{} was asked",
                                CodecType::name(), options.width, options.height),
                });
            }
            if (std::same_as<CodecType, media::h264> &&
                (options.width > widest_h264 || options.height > widest_h264)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("VideoToolbox encodes h264 pictures up to {} a side, and {}x{} was asked",
                                widest_h264, options.width, options.height),
                });
            }

            if (auto found = apple::encode_session::check(CodecType::name(), options.width, options.height);
                !found) {
                return std::unexpected(std::move(found).error());
            }
            if (!driven<CodecType>) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("rei drives VideoToolbox's h264 and h265 encoders, and not its {} encoder",
                                CodecType::name()),
                });
            }

            return {};
        }

        auto input_of(const gpu::vk::device& device, const vk::video_encoder_options& options,
                      std::string_view name) -> std::expected<detail::input_picture, rei::error> {
            auto image = detail::planes_image(
                device, options.format, options.width, options.height,
                gpu::vk::image_usage::storage | gpu::vk::image_usage::transfer_src, name);
            if (!image) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "rei converts a picture into a two-plane image for VideoToolbox to encode, and {}",
                        image.error().detail()),
                });
            }

            return detail::input_picture::make(*std::move(image), name);
        }
    } // namespace

    template <media::video_codec CodecType> struct basic_video_encoder<CodecType>::state {
        gpu::vk::device device;
        std::uint32_t width{};
        std::uint32_t height{};
        std::string name;
        typename CodecType::encoder front;
        apple::encode_session session;
        detail::picture_pass pass;
        detail::input_picture input;
        std::vector<gpu::vk::image> pixels;
        std::optional<std::uint32_t> since_key;

        [[nodiscard]] auto finished(const std::vector<media::packet>& arrived) const
            -> std::expected<std::vector<media::packet>, rei::error> {
            auto packets = std::vector<media::packet>{};
            for (const auto& coded : arrived) {
                const auto units = media::detail::nal_units(coded.data, 4);
                if (!units) {
                    return std::unexpected(units.error());
                }

                auto annex_b = std::vector<std::byte>{};
                for (const auto& unit : *units) {
                    annex_b.append_range(std::array{std::byte{}, std::byte{}, std::byte{}, std::byte{1}});
                    annex_b.append_range(unit.bytes);
                }

                auto packet = [&] -> std::expected<media::packet, rei::error> {
                    if constexpr (std::same_as<CodecType, media::h264>) {
                        return front.packet(annex_b,
                                            media::h264::plan{
                                                .time = coded.time,
                                                .decode_time = coded.decode_time.value_or(coded.time),
                                                .key = coded.key,
                                            });
                    } else if constexpr (std::same_as<CodecType, media::h265>) {
                        return front.packet(annex_b, media::h265::plan{.time = coded.time, .key = coded.key});
                    } else {
                        return std::unexpected(rei::error{
                            media::error_code::not_supported,
                            std::format(
                                "rei drives VideoToolbox's h264 and h265 encoders, and not its {} encoder",
                                CodecType::name()),
                        });
                    }
                }();
                if (!packet) {
                    return std::unexpected(std::move(packet).error());
                }
                packets.push_back(*std::move(packet));
            }

            return packets;
        }

        auto submit(const apple::pixel_buffer& picture, bool key)
            -> std::expected<std::vector<media::packet>, rei::error> {
            const auto keyed = key || !since_key || *since_key >= front.interval();
            auto arrived = session.encode(picture, keyed);
            if (!arrived) {
                return std::unexpected(std::move(arrived).error());
            }

            since_key = keyed ? 1 : *since_key + 1;
            return finished(*arrived);
        }

        auto converted(const gpu::vk::image& planes, gpu::vk::ticket after, bool key)
            -> std::expected<std::vector<media::packet>, rei::error> {
            auto buffer = session.picture();
            if (!buffer) {
                return std::unexpected(std::move(buffer).error());
            }
            if (auto downloaded = detail::download(device, planes, after, *buffer); !downloaded) {
                return std::unexpected(std::move(downloaded).error());
            }

            return submit(*buffer, key);
        }
    };

    template <media::video_codec CodecType>
    basic_video_encoder<CodecType>::basic_video_encoder(
        std::unique_ptr<basic_video_encoder::state> state) noexcept
        : m_state(std::move(state)) {}

    template <media::video_codec CodecType>
    basic_video_encoder<CodecType>::basic_video_encoder(basic_video_encoder&& other) noexcept = default;

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::operator=(basic_video_encoder&& other) noexcept
        -> basic_video_encoder& = default;

    template <media::video_codec CodecType> basic_video_encoder<CodecType>::~basic_video_encoder() = default;

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::supports(const gpu::vk::device& device,
                                                  const vk::video_encoder_options& options,
                                                  const CodecType& settings)
        -> std::expected<void, rei::error> {
        if (auto shaped = shape_of(options, settings); !shaped) {
            return shaped;
        }

        return input_of(device, options, CodecType::name())
            .transform([](const detail::input_picture&) -> void {});
    }

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::make(const gpu::vk::device& device,
                                              const vk::video_encoder_options& options,
                                              const CodecType& settings)
        -> std::expected<basic_video_encoder, rei::error> {
        if (auto shaped = shape_of(options, settings); !shaped) {
            return std::unexpected(std::move(shaped).error());
        }

        if constexpr (!driven<CodecType>) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("rei drives VideoToolbox's h264 and h265 encoders, and not its {} encoder",
                            CodecType::name()),
            });
        } else {
            const auto name = options.name.empty() ? std::string{CodecType::name()} : options.name;
            auto input = input_of(device, options, std::format("{} input", name));
            if (!input) {
                return std::unexpected(std::move(input).error());
            }

            const auto divisor = std::gcd(options.rate.numerator, options.rate.denominator);
            const auto tick = media::time_base{
                .numerator = options.rate.denominator / divisor,
                .denominator = options.rate.numerator / divisor,
            };
            const auto matrix = detail::matrix_of(options);
            auto reordering = false;
            if constexpr (requires { settings.b_frames; }) {
                reordering = settings.b_frames > 0;
            }
            auto asked = apple::encode_settings{
                .codec = CodecType::name(),
                .width = options.width,
                .height = options.height,
                .format = options.format,
                .color = options.color,
                .matrix = matrix,
                .siting = options.siting,
                .tick = tick,
                .bitrate = settings.bitrate,
                .reordering = reordering,
                .mastering = options.mastering,
                .light_level = options.light_level,
                .in_flight = options.in_flight,
            };

            const auto sets = apple::encode_session::parameter_sets(asked);
            if (!sets) {
                return std::unexpected(sets.error());
            }
            auto front = [&] -> std::expected<typename CodecType::encoder, rei::error> {
                if constexpr (std::same_as<CodecType, media::h265>) {
                    return CodecType::encoder::make(settings, *sets, tick, options.mastering,
                                                    options.light_level);
                } else {
                    return CodecType::encoder::make(settings, *sets, tick);
                }
            }();
            if (!front) {
                return std::unexpected(std::move(front).error());
            }

            const auto& frames = front->stream().frames;
            if (frames.width != options.width || frames.height != options.height) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("VideoToolbox codes {} frames of {}x{} where {}x{} was asked",
                                CodecType::name(), frames.width, frames.height, options.width,
                                options.height),
                });
            }
            if (frames.format != options.format || frames.color != options.color || frames.matrix != matrix ||
                frames.range != media::range::limited) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "VideoToolbox codes {} frames as {} with primaries {}, transfer {} and matrix {} in "
                        "H.273's numbers and {} range, where {} with primaries {}, transfer {} and matrix {} "
                        "and limited range was asked",
                        CodecType::name(), detail::kind_of(frames.format).name,
                        std::to_underlying(frames.color.primaries), std::to_underlying(frames.color.transfer),
                        std::to_underlying(frames.matrix),
                        frames.range == media::range::full ? "full" : "limited",
                        detail::kind_of(options.format).name, std::to_underlying(options.color.primaries),
                        std::to_underlying(options.color.transfer), std::to_underlying(matrix)),
                });
            }
            if (frames.siting != options.siting) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("VideoToolbox codes {} frames with their chroma sited {}, where {} was asked",
                                CodecType::name(), detail::name_of(frames.siting),
                                detail::name_of(options.siting)),
                });
            }

            asked.qp = front->qp(lowest_qp, highest_qp);
            auto session = apple::encode_session::make(asked, *sets);
            if (!session) {
                return std::unexpected(std::move(session).error());
            }
            auto pass = detail::picture_pass::make(device, options.format, matrix, options.siting);
            if (!pass) {
                return std::unexpected(std::move(pass).error());
            }

            return basic_video_encoder{
                std::make_unique<basic_video_encoder::state>(basic_video_encoder::state{
                    .device = device,
                    .width = options.width,
                    .height = options.height,
                    .name = name,
                    .front = *std::move(front),
                    .session = *std::move(session),
                    .pass = *std::move(pass),
                    .input = *std::move(input),
                    .pixels = {},
                    .since_key = std::nullopt,
                }),
            };
        }
    }

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::stream() const noexcept -> const media::video_stream& {
        return m_state->front.stream();
    }

    template <media::video_codec CodecType> auto basic_video_encoder<CodecType>::busy() const -> bool {
        return m_state->session.busy();
    }

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::encode(const gpu::vk::image& picture,
                                                const vk::encode_options& options)
        -> std::expected<std::vector<media::packet>, rei::error> {
        auto& self = *m_state;
        const auto size = picture.extent();
        if (size.width != self.width || size.height != self.height) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the picture is {}x{}, and the encoder's frames are {}x{}", size.width,
                            size.height, self.width, self.height),
            });
        }

        const auto graphics = self.device.queue();
        auto commands = graphics.record(std::format("picture {}", self.name));
        if (auto recorded = self.pass.record(commands, picture, self.input); !recorded) {
            return std::unexpected(std::move(recorded).error());
        }
        const auto converted = graphics.submit(std::move(commands));
        if (!converted) {
            return std::unexpected(converted.error());
        }

        return self.converted(self.input.image, *converted, options.key);
    }

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::encode(const vk::frame& picture, const vk::encode_options& options)
        -> std::expected<std::vector<media::packet>, rei::error> {
        auto& self = *m_state;
        if (picture.m_pipelines->device.handle() != self.device.handle()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "the frame was decoded on another device than the encoder's",
            });
        }
        if (auto fits = detail::fits_stream(self.front.stream().frames, self.width, self.height,
                                            picture.info(), picture.orientation());
            !fits) {
            return std::unexpected(std::move(fits).error());
        }
        if (auto fits = detail::fits_picture(picture); !fits) {
            return std::unexpected(std::move(fits).error());
        }

        return self.converted(picture.image(), picture.ticket(), options.key);
    }

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::encode(const media::image& picture,
                                                const vk::encode_options& options)
        -> std::expected<std::vector<media::packet>, rei::error> {
        auto& self = *m_state;
        const auto& frames = self.front.stream().frames;
        const auto taken =
            std::ranges::find_if(detail::taken_formats, [&](const detail::taken_format& format) -> bool {
                return format.pixels == picture.format() && format.frames == frames.format;
            });
        if (taken == detail::taken_formats.end()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "the image is in pixel format {}, and the encoder takes {} images: convert it first",
                    std::to_underlying(picture.format()),
                    detail::taken_formats |
                        std::views::filter([&](const detail::taken_format& format) -> bool {
                            return format.frames == frames.format;
                        }) |
                        std::views::transform(&detail::taken_format::name) |
                        std::views::join_with(std::string_view{" or "}) | std::ranges::to<std::string>()),
            });
        }

        const auto wanted = frames.format == media::frame_format::nv12 ? media::srgb : frames.color;
        if (picture.color() != wanted) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the image's colour is primaries {} and transfer {} in H.273's numbers, and the "
                            "encoder takes images of primaries {} and transfer {}: convert it first",
                            std::to_underlying(picture.color().primaries),
                            std::to_underlying(picture.color().transfer),
                            std::to_underlying(wanted.primaries), std::to_underlying(wanted.transfer)),
            });
        }
        if (picture.width() != self.width || picture.height() != self.height) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the image is {}x{}, and the encoder's frames are {}x{}", picture.width(),
                            picture.height(), self.width, self.height),
            });
        }

        auto pixels = std::ranges::find(self.pixels, taken->format, &gpu::vk::image::format);
        if (pixels == self.pixels.end()) {
            auto made = gpu::vk::image::make(
                self.device, {
                                 .format = taken->format,
                                 .extent = {.width = self.width, .height = self.height},
                                 .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                                 .name = std::format("{} {} pixels", self.name, taken->name),
                             });
            if (!made) {
                return std::unexpected(std::move(made).error());
            }
            self.pixels.push_back(*std::move(made));
            pixels = std::prev(self.pixels.end());
        }

        const auto graphics = self.device.queue();
        auto commands = graphics.record(std::format("pixels {}", self.name));
        commands.upload(*pixels, picture.bytes());
        if (auto uploaded = graphics.submit(std::move(commands)); !uploaded) {
            return std::unexpected(std::move(uploaded).error());
        }

        return encode(*pixels, options);
    }

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::encode(const media::frame& picture,
                                                const vk::encode_options& options)
        -> std::expected<std::vector<media::packet>, rei::error> {
        auto& self = *m_state;
        if (auto fits = detail::fits_stream(self.front.stream().frames, self.width, self.height,
                                            picture.info(), picture.orientation());
            !fits) {
            return std::unexpected(std::move(fits).error());
        }

        auto buffer = self.session.picture();
        if (!buffer) {
            return std::unexpected(std::move(buffer).error());
        }
        if (auto written = buffer->write(picture.luma().data, picture.chroma().data); !written) {
            return std::unexpected(std::move(written).error());
        }

        return self.submit(*buffer, options.key);
    }

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::repeat() -> std::expected<std::vector<media::packet>, rei::error>
        requires media::repeating_codec<CodecType>
    {
        return std::unexpected(rei::error{
            media::error_code::not_supported,
            std::format(
                "rei drives VideoToolbox's h264 and h265 encoders, and not its {} encoder, so it shows no "
                "frame again",
                CodecType::name()),
        });
    }

    template <media::video_codec CodecType>
    auto basic_video_encoder<CodecType>::flush() -> std::expected<std::vector<media::packet>, rei::error> {
        auto& self = *m_state;
        auto arrived = self.session.flush();
        if (!arrived) {
            return std::unexpected(std::move(arrived).error());
        }

        return self.finished(*arrived);
    }

    template class basic_video_encoder<media::av1>;
    template class basic_video_encoder<media::h264>;
    template class basic_video_encoder<media::h265>;
} // namespace rei::media::vk
