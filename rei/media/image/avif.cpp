#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <avif/avif.h>

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/avif.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/yuv.hpp"

namespace rei::media {
    struct avif::decoder::state {
        std::unique_ptr<avifDecoder, decltype(&avifDecoderDestroy)> codec{nullptr, &avifDecoderDestroy};
        media::image_info info;
        std::uint8_t depth;
        media::orientation orientation;
        bool converts;
        std::vector<std::byte> icc;
        std::vector<std::byte> exif;
    };

    namespace {
        constexpr auto extensions = std::to_array<std::string_view>({".avif"});
        constexpr auto largest = std::uint64_t{AVIF_DEFAULT_IMAGE_SIZE_LIMIT};
        constexpr auto converted_matrices = std::to_array<avifMatrixCoefficients>({
            AVIF_MATRIX_COEFFICIENTS_IDENTITY,
            AVIF_MATRIX_COEFFICIENTS_BT709,
            AVIF_MATRIX_COEFFICIENTS_UNSPECIFIED,
            AVIF_MATRIX_COEFFICIENTS_BT470BG,
            AVIF_MATRIX_COEFFICIENTS_BT601,
            AVIF_MATRIX_COEFFICIENTS_BT2020_NCL,
        });

        constexpr auto turns = std::to_array<std::array<media::orientation, 3>>({
            {
                media::orientation::upright,
                media::orientation::flipped,
                media::orientation::mirrored,
            },
            {
                media::orientation::rotated_270,
                media::orientation::transposed,
                media::orientation::transversed,
            },
            {
                media::orientation::rotated_180,
                media::orientation::mirrored,
                media::orientation::flipped,
            },
            {
                media::orientation::rotated_90,
                media::orientation::transversed,
                media::orientation::transposed,
            },
        });

        auto error_of(avifResult result, std::string_view detail, media::error_code otherwise) -> rei::error {
            const auto what = detail.empty() ? std::string{avifResultToString(result)}
                                             : std::format("{}: {}", avifResultToString(result), detail);
            const auto cut = detail.contains("truncated") || detail.contains("Truncated");
            if (result == AVIF_RESULT_BMFF_PARSE_FAILED && cut) {
                return rei::error{media::error_code::truncated,
                                  std::format("the avif ends early, libavif: {}", what)};
            }

            switch (result) {
            case AVIF_RESULT_TRUNCATED_DATA:
            case AVIF_RESULT_IO_ERROR:
                return rei::error{media::error_code::truncated,
                                  std::format("the avif ends early, libavif: {}", what)};
            case AVIF_RESULT_NOT_IMPLEMENTED:
            case AVIF_RESULT_UNSUPPORTED_DEPTH:
            case AVIF_RESULT_NO_CODEC_AVAILABLE:
            case AVIF_RESULT_REFORMAT_FAILED:
                return rei::error{media::error_code::not_supported, std::format("libavif: {}", what)};
            case AVIF_RESULT_OUT_OF_MEMORY:
                return rei::error{std::make_error_code(std::errc::not_enough_memory),
                                  std::format("libavif: {}", what)};
            default:
                return rei::error{otherwise, std::format("libavif: {}", what)};
            }
        }

        auto rgb_format_of(media::pixel_format format) noexcept -> avifRGBFormat {
            const auto layout = detail::layout_of(format);
            if (!layout.color) {
                return layout.alpha ? AVIF_RGB_FORMAT_GRAYA : AVIF_RGB_FORMAT_GRAY;
            }
            if (!layout.alpha) {
                return AVIF_RGB_FORMAT_RGB;
            }

            return layout.bgr ? AVIF_RGB_FORMAT_BGRA : AVIF_RGB_FORMAT_RGBA;
        }

        auto planes_of(const avifImage& image) noexcept -> yuv::planes {
            auto format = avifPixelFormatInfo{};
            avifGetPixelFormatInfo(image.yuvFormat, &format);
            const auto shift = static_cast<std::uint32_t>(format.chromaShiftY);
            const auto plane = [](const std::uint8_t* data, std::uint32_t stride,
                                  std::uint32_t rows) -> yuv::plane {
                return {.data = std::as_bytes(std::span{data, std::size_t{stride} * rows}), .stride = stride};
            };

            auto layout = yuv::layout::monochrome;
            if (image.yuvFormat == AVIF_PIXEL_FORMAT_YUV444) {
                layout = yuv::layout::yuv444;
            } else if (image.yuvFormat == AVIF_PIXEL_FORMAT_YUV422) {
                layout = yuv::layout::yuv422;
            } else if (image.yuvFormat == AVIF_PIXEL_FORMAT_YUV420) {
                layout = yuv::layout::yuv420;
            }

            auto matrix = yuv::matrix::bt601;
            if (image.matrixCoefficients == AVIF_MATRIX_COEFFICIENTS_IDENTITY) {
                matrix = yuv::matrix::identity;
            } else if (image.matrixCoefficients == AVIF_MATRIX_COEFFICIENTS_BT709) {
                matrix = yuv::matrix::bt709;
            } else if (image.matrixCoefficients == AVIF_MATRIX_COEFFICIENTS_BT2020_NCL) {
                matrix = yuv::matrix::bt2020;
            }

            const auto chroma_rows = (image.height + shift) >> shift;
            auto planes = yuv::planes{
                .width = image.width,
                .height = image.height,
                .depth = static_cast<std::uint8_t>(image.depth),
                .layout = layout,
                .matrix = matrix,
                .full_range = image.yuvRange == AVIF_RANGE_FULL,
                .y = plane(image.yuvPlanes[AVIF_CHAN_Y], image.yuvRowBytes[AVIF_CHAN_Y], image.height),
                .u = plane(image.yuvPlanes[AVIF_CHAN_U], image.yuvRowBytes[AVIF_CHAN_U], chroma_rows),
                .v = plane(image.yuvPlanes[AVIF_CHAN_V], image.yuvRowBytes[AVIF_CHAN_V], chroma_rows),
                .alpha_mode = image.alphaPremultiplied != 0 ? media::alpha_mode::premultiplied
                                                            : media::alpha_mode::straight,
            };
            if (image.alphaPlane != nullptr) {
                planes.alpha = plane(image.alphaPlane, image.alphaRowBytes, image.height);
            }

            return planes;
        }
    } // namespace

    avif::decoder::decoder(std::unique_ptr<decoder::state> state) noexcept : m_state(std::move(state)) {}

    avif::decoder::decoder(decoder&& other) noexcept = default;

    auto avif::decoder::operator=(decoder&& other) noexcept -> decoder& = default;

    avif::decoder::~decoder() = default;

    auto avif::decoder::info() const noexcept -> const media::image_info& {
        return m_state->info;
    }

    auto avif::decoder::metadata() const noexcept -> media::image_metadata {
        return {
            .depth = m_state->depth,
            .orientation = m_state->orientation,
            .icc = m_state->icc,
            .exif = m_state->exif,
        };
    }

    auto avif::decoder::accepts(media::pixel_format format, media::alpha_mode alpha) const noexcept -> bool {
        const auto& stored = m_state->info;
        const auto wanted = detail::layout_of(format);
        const auto kept = detail::layout_of(stored.format);
        if (!m_state->converts) {
            return format == stored.format && (alpha == stored.alpha || !kept.alpha);
        }

        return wanted.channels != 0 && wanted.sample_bytes == kept.sample_bytes &&
               (wanted.color || !kept.color);
    }

    auto avif::decoder::read(media::pixels destination) -> std::expected<void, rei::error> {
        const auto& stored = m_state->info;
        if (auto fits = detail::check(destination, "destination"); !fits) {
            return fits;
        }
        if (destination.info.width != stored.width || destination.info.height != stored.height) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the destination is {}x{}, the avif {}x{}", destination.info.width,
                            destination.info.height, stored.width, stored.height),
            });
        }
        if (!accepts(destination.info.format, destination.info.alpha)) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "media::avif can't write the destination's pixel format and alpha mode, a "
                "media::basic_image_decoder can",
            });
        }

        auto& codec = *m_state->codec;
        if (const auto decoded = avifDecoderNthImage(&codec, 0); decoded != AVIF_RESULT_OK) {
            return std::unexpected(error_of(decoded, codec.diag.error, media::error_code::invalid_data));
        }

        const auto& image = *codec.image;
        if (image.width != stored.width || image.height != stored.height) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the avif says it is {}x{} and decodes to {}x{}", stored.width, stored.height,
                            image.width, image.height),
            });
        }
        if (m_state->converts) {
            yuv::convert(planes_of(image), destination);
            return {};
        }

        const auto stride = destination.stride.value_or(destination.info.row_bytes());
        if (stride > std::numeric_limits<std::uint32_t>::max()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("libavif can't take a stride of {} bytes", stride),
            });
        }

        auto rgb = avifRGBImage{};
        avifRGBImageSetDefaults(&rgb, &image);
        rgb.format = rgb_format_of(destination.info.format);
        rgb.depth = detail::layout_of(destination.info.format).sample_bytes == 2 ? 16 : 8;
        rgb.avoidLibYUV = AVIF_TRUE;
        rgb.chromaUpsampling = AVIF_CHROMA_UPSAMPLING_BILINEAR;
        rgb.alphaPremultiplied = image.alphaPremultiplied;
        rgb.pixels = reinterpret_cast<std::uint8_t*>(destination.data.data());
        rgb.rowBytes = static_cast<std::uint32_t>(stride);
        if (const auto converted = avifImageYUVToRGB(&image, &rgb); converted != AVIF_RESULT_OK) {
            return std::unexpected(error_of(converted, "", media::error_code::not_supported));
        }

        return {};
    }

    auto avif::name() noexcept -> std::string_view {
        return "avif";
    }

    auto avif::extensions() noexcept -> std::span<const std::string_view> {
        return media::extensions;
    }

    auto avif::matches(std::span<const std::byte> data) noexcept -> bool {
        const auto bytes =
            avifROData{.data = reinterpret_cast<const std::uint8_t*>(data.data()), .size = data.size()};
        return avifPeekCompatibleFileType(&bytes) != AVIF_FALSE;
    }

    auto avif::open(std::span<const std::byte> data, const media::decode_options& options)
        -> std::expected<avif::decoder, rei::error> {
        if (!avif::matches(data)) {
            return std::unexpected(rei::error{media::error_code::unknown_format, "not an avif"});
        }

        auto state = std::make_unique<avif::decoder::state>();
        state->codec.reset(avifDecoderCreate());
        if (state->codec == nullptr) {
            return std::unexpected(rei::error{
                std::make_error_code(std::errc::not_enough_memory),
                "libavif couldn't allocate its decoder",
            });
        }

        auto& codec = *state->codec;
        codec.imageDimensionLimit = 0;
        codec.ignoreXMP = AVIF_TRUE;
        auto parsed =
            avifDecoderSetIOMemory(&codec, reinterpret_cast<const std::uint8_t*>(data.data()), data.size());
        if (parsed == AVIF_RESULT_OK) {
            parsed = avifDecoderParse(&codec);
        }
        if (parsed != AVIF_RESULT_OK && std::string_view{codec.diag.error}.contains("too large")) {
            if (options.max_pixels && *options.max_pixels <= largest) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the avif has more than {} pixels against a limit of {}, libavif: {}",
                                largest, *options.max_pixels, codec.diag.error),
                });
            }

            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("libavif decodes at most {} pixels: {}", largest, codec.diag.error),
            });
        }
        if (parsed != AVIF_RESULT_OK) {
            return std::unexpected(error_of(parsed, codec.diag.error, media::error_code::invalid_data));
        }

        const auto& image = *codec.image;
        const auto count = std::uint64_t{image.width} * image.height;
        if (options.max_pixels && count > *options.max_pixels) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format("the avif is {}x{}, {} pixels against a limit of {}", image.width, image.height,
                            count, *options.max_pixels),
            });
        }

        const auto wide = image.depth > 8;
        const auto alpha = codec.alphaPresent != AVIF_FALSE;
        auto format = wide ? media::pixel_format::rgb16 : media::pixel_format::rgb8;
        if (image.yuvFormat == AVIF_PIXEL_FORMAT_YUV400 && alpha) {
            format = wide ? media::pixel_format::gray_alpha16 : media::pixel_format::gray_alpha8;
        } else if (image.yuvFormat == AVIF_PIXEL_FORMAT_YUV400) {
            format = wide ? media::pixel_format::gray16 : media::pixel_format::gray8;
        } else if (alpha) {
            format = wide ? media::pixel_format::rgba16 : media::pixel_format::rgba8;
        }

        const auto code_point = [](std::uint16_t value) -> std::uint8_t {
            return value > std::numeric_limits<std::uint8_t>::max() ? 2 : static_cast<std::uint8_t>(value);
        };
        state->info = {
            .width = image.width,
            .height = image.height,
            .format = format,
            .color =
                {
                    .primaries = static_cast<media::primaries>(code_point(image.colorPrimaries)),
                    .transfer = static_cast<media::transfer>(code_point(image.transferCharacteristics)),
                },
            .alpha = image.alphaPremultiplied != 0 ? media::alpha_mode::premultiplied
                                                   : media::alpha_mode::straight,
        };
        state->depth = static_cast<std::uint8_t>(image.depth);
        state->icc =
            std::as_bytes(std::span{image.icc.data, image.icc.size}) | std::ranges::to<std::vector>();

        const auto unspecified = media::color_space{
            .primaries = media::primaries::unspecified,
            .transfer = media::transfer::unspecified,
        };
        if (state->info.color == unspecified && state->icc.empty()) {
            state->info.color = media::srgb;
        }

        auto offset = 0uz;
        if (image.exif.size != 0 &&
            avifGetExifTiffHeaderOffset(image.exif.data, image.exif.size, &offset) == AVIF_RESULT_OK) {
            state->exif = std::as_bytes(std::span{image.exif.data, image.exif.size}).subspan(offset) |
                          std::ranges::to<std::vector>();
        }

        const auto rotated = (image.transformFlags & AVIF_TRANSFORM_IROT) != 0;
        const auto mirrored = (image.transformFlags & AVIF_TRANSFORM_IMIR) != 0;
        state->orientation =
            turns[rotated ? image.irot.angle % 4U : 0U][mirrored ? 1U + (image.imir.axis % 2U) : 0U];

        const auto subsampled =
            image.yuvFormat == AVIF_PIXEL_FORMAT_YUV420 || image.yuvFormat == AVIF_PIXEL_FORMAT_YUV422;
        const auto identity = image.matrixCoefficients == AVIF_MATRIX_COEFFICIENTS_IDENTITY;
        state->converts =
            std::ranges::contains(converted_matrices, image.matrixCoefficients) && (!identity || !subsampled);

        return avif::decoder{std::move(state)};
    }

    auto avif::encode(media::const_pixels source) const -> std::expected<std::vector<std::byte>, rei::error> {
        if (auto fits = detail::check(source, "source"); !fits) {
            return std::unexpected(fits.error());
        }
        if (source.info.width == 0 || source.info.height == 0 || source.info.width > 65536 ||
            source.info.height > 65536) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("an avif can't be {}x{} pixels", source.info.width, source.info.height),
            });
        }
        if (quality > 100) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("avif quality goes from 0 to 100, not {}", quality),
            });
        }
        if (alpha_quality > 100) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("avif alpha quality goes from 0 to 100, not {}", *alpha_quality),
            });
        }
        if (speed > 10) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("avif speed goes from 0 to 10, not {}", speed),
            });
        }
        if (depth && *depth != 8 && *depth != 10 && *depth != 12) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("an avif's depth is 8, 10 or 12, not {}", *depth),
            });
        }
        if (chroma != media::chroma::yuv444 && chroma != media::chroma::yuv422 &&
            chroma != media::chroma::yuv420) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("{} isn't a chroma subsampling rei knows", std::to_underlying(chroma)),
            });
        }
        if (threads == 0) {
            return std::unexpected(
                rei::error{media::error_code::invalid_argument, "avif threads start at 1, not 0"});
        }

        const auto stride = source.stride.value_or(source.info.row_bytes());
        if (stride > std::numeric_limits<std::uint32_t>::max()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("libavif can't take a stride of {} bytes", stride),
            });
        }

        const auto layout = detail::layout_of(source.info.format);
        auto subsampling = AVIF_PIXEL_FORMAT_YUV400;
        if (layout.color && chroma == media::chroma::yuv444) {
            subsampling = AVIF_PIXEL_FORMAT_YUV444;
        } else if (layout.color && chroma == media::chroma::yuv422) {
            subsampling = AVIF_PIXEL_FORMAT_YUV422;
        } else if (layout.color) {
            subsampling = AVIF_PIXEL_FORMAT_YUV420;
        }

        const auto image = std::unique_ptr<avifImage, decltype(&avifImageDestroy)>{
            avifImageCreate(source.info.width, source.info.height,
                            depth.value_or(layout.sample_bytes == 2 ? 10 : 8), subsampling),
            &avifImageDestroy,
        };
        const auto encoder = std::unique_ptr<avifEncoder, decltype(&avifEncoderDestroy)>{avifEncoderCreate(),
                                                                                         &avifEncoderDestroy};
        if (image == nullptr || encoder == nullptr) {
            return std::unexpected(rei::error{
                std::make_error_code(std::errc::not_enough_memory),
                "libavif couldn't allocate its image and encoder",
            });
        }

        image->colorPrimaries = std::to_underlying(source.info.color.primaries);
        image->transferCharacteristics = std::to_underlying(source.info.color.transfer);
        image->matrixCoefficients = AVIF_MATRIX_COEFFICIENTS_BT601;
        image->yuvRange = AVIF_RANGE_FULL;
        image->alphaPremultiplied =
            layout.alpha && source.info.alpha == media::alpha_mode::premultiplied ? AVIF_TRUE : AVIF_FALSE;
        if (!source.icc.empty()) {
            const auto set = avifImageSetProfileICC(
                image.get(), reinterpret_cast<const std::uint8_t*>(source.icc.data()), source.icc.size());
            if (set != AVIF_RESULT_OK) {
                return std::unexpected(error_of(set, "", media::error_code::invalid_argument));
            }
        }

        auto rgb = avifRGBImage{};
        avifRGBImageSetDefaults(&rgb, image.get());
        rgb.format = rgb_format_of(source.info.format);
        rgb.depth = layout.sample_bytes == 2 ? 16 : 8;
        rgb.avoidLibYUV = AVIF_TRUE;
        rgb.alphaPremultiplied = image->alphaPremultiplied;
        rgb.pixels = const_cast<std::uint8_t*>(reinterpret_cast<const std::uint8_t*>(source.data.data()));
        rgb.rowBytes = static_cast<std::uint32_t>(stride);
        if (const auto converted = avifImageRGBToYUV(image.get(), &rgb); converted != AVIF_RESULT_OK) {
            return std::unexpected(error_of(converted, "", media::error_code::invalid_argument));
        }

        encoder->quality = quality;
        encoder->qualityAlpha = alpha_quality.value_or(AVIF_QUALITY_DEFAULT);
        encoder->speed = speed;
        encoder->maxThreads = static_cast<int>(std::min(threads, 64U));

        auto output = avifRWData{};
        const auto owned = std::unique_ptr<avifRWData, decltype(&avifRWDataFree)>{&output, &avifRWDataFree};
        if (const auto written = avifEncoderWrite(encoder.get(), image.get(), &output);
            written != AVIF_RESULT_OK) {
            return std::unexpected(
                error_of(written, encoder->diag.error, media::error_code::invalid_argument));
        }

        return std::as_bytes(std::span{output.data, output.size}) | std::ranges::to<std::vector>();
    }
} // namespace rei::media
