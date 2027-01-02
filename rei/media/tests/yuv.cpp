#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <span>
#include <vector>

#include <avif/avif.h>

#include "gtest/gtest.h"

#include "rei/media/detail/targets.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/yuv.hpp"
#include "rei/media/tests/support.hpp"

#include "hwy/targets.h"

namespace rei::media::tests {
    namespace {
        using media::pixel_format;
        using avif_image = std::unique_ptr<avifImage, decltype(&avifImageDestroy)>;

        constexpr auto width = 37U;
        constexpr auto height = 9U;

        auto random_image(std::uint32_t depth, avifPixelFormat layout, bool alpha) -> avif_image {
            auto image = avif_image{avifImageCreate(width, height, depth, layout), &avifImageDestroy};
            EXPECT_EQ(avifImageAllocatePlanes(image.get(), alpha ? AVIF_PLANES_ALL : AVIF_PLANES_YUV),
                      AVIF_RESULT_OK);

            auto info = avifPixelFormatInfo{};
            avifGetPixelFormatInfo(layout, &info);
            auto state = depth * 7919U;
            const auto fill = [&](std::uint8_t* plane, std::uint32_t stride, std::uint32_t columns,
                                  std::uint32_t rows) -> void {
                const auto bytes = std::as_writable_bytes(std::span{plane, std::size_t{stride} * rows});
                for (auto row = std::uint32_t{}; row < rows; row++) {
                    for (auto column = std::uint32_t{}; column < columns; column++) {
                        state = (state * 1664525U) + 1013904223U;
                        const auto value = static_cast<std::uint16_t>((state >> 8) % (1U << depth));
                        const auto offset =
                            (std::size_t{row} * stride) + (std::size_t{column} * (depth > 8 ? 2 : 1));
                        if (depth > 8) {
                            std::ranges::copy(std::bit_cast<std::array<std::byte, 2>>(value),
                                              bytes.subspan(offset).begin());
                        } else {
                            bytes[offset] = static_cast<std::byte>(value);
                        }
                    }
                }
            };

            fill(image->yuvPlanes[AVIF_CHAN_Y], image->yuvRowBytes[AVIF_CHAN_Y], width, height);
            if (layout != AVIF_PIXEL_FORMAT_YUV400) {
                const auto shift_x = static_cast<std::uint32_t>(info.chromaShiftX);
                const auto shift_y = static_cast<std::uint32_t>(info.chromaShiftY);
                const auto columns = (width + shift_x) >> shift_x;
                const auto rows = (height + shift_y) >> shift_y;
                fill(image->yuvPlanes[AVIF_CHAN_U], image->yuvRowBytes[AVIF_CHAN_U], columns, rows);
                fill(image->yuvPlanes[AVIF_CHAN_V], image->yuvRowBytes[AVIF_CHAN_V], columns, rows);
            }
            if (alpha) {
                fill(image->alphaPlane, image->alphaRowBytes, width, height);
            }

            return image;
        }

        auto planes_of(const avifImage& image) -> yuv::planes {
            auto info = avifPixelFormatInfo{};
            avifGetPixelFormatInfo(image.yuvFormat, &info);
            const auto plane = [&](std::uint8_t* data, std::uint32_t stride,
                                   std::uint32_t rows) -> yuv::plane {
                return {.data = std::as_bytes(std::span{data, std::size_t{stride} * rows}), .stride = stride};
            };
            const auto shift = static_cast<std::uint32_t>(info.chromaShiftY);
            const auto chroma_rows = (image.height + shift) >> shift;
            const auto layouts = std::to_array({
                yuv::layout::monochrome,
                yuv::layout::yuv444,
                yuv::layout::yuv422,
                yuv::layout::yuv420,
                yuv::layout::monochrome,
            });

            auto planes = yuv::planes{
                .width = image.width,
                .height = image.height,
                .depth = static_cast<std::uint8_t>(image.depth),
                .layout = layouts.at(image.yuvFormat),
                .matrix = static_cast<yuv::matrix>(image.matrixCoefficients),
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

        auto by_libavif(const avifImage& image, const media::image_info& info) -> std::vector<std::byte> {
            const auto formats = std::to_array({
                AVIF_RGB_FORMAT_GRAY,
                AVIF_RGB_FORMAT_GRAYA,
                AVIF_RGB_FORMAT_RGB,
                AVIF_RGB_FORMAT_RGBA,
                AVIF_RGB_FORMAT_BGRA,
                AVIF_RGB_FORMAT_GRAY,
                AVIF_RGB_FORMAT_GRAYA,
                AVIF_RGB_FORMAT_RGB,
                AVIF_RGB_FORMAT_RGBA,
            });

            auto pixels = std::vector<std::byte>(info.size_bytes());
            auto rgb = avifRGBImage{};
            avifRGBImageSetDefaults(&rgb, &image);
            rgb.format = formats.at(static_cast<std::size_t>(info.format));
            rgb.depth = detail::layout_of(info.format).sample_bytes == 2 ? 16 : 8;
            rgb.avoidLibYUV = AVIF_TRUE;
            rgb.chromaUpsampling = AVIF_CHROMA_UPSAMPLING_BILINEAR;
            rgb.alphaPremultiplied = info.alpha == media::alpha_mode::premultiplied ? AVIF_TRUE : AVIF_FALSE;
            rgb.pixels = reinterpret_cast<std::uint8_t*>(pixels.data());
            rgb.rowBytes = static_cast<std::uint32_t>(info.row_bytes());
            EXPECT_EQ(avifImageYUVToRGB(&image, &rgb), AVIF_RESULT_OK);

            return pixels;
        }

        auto by_rei(const avifImage& image, const media::image_info& info) -> std::vector<std::byte> {
            const auto stride = info.row_bytes() + 3;
            auto padded = std::vector<std::byte>(stride * info.height, std::byte{0xab});
            yuv::convert(planes_of(image), {.info = info, .data = padded, .stride = stride});

            auto packed = std::vector<std::byte>{};
            for (auto row = 0uz; row < info.height; row++) {
                EXPECT_TRUE(
                    std::ranges::all_of(std::span{padded}.subspan((row * stride) + info.row_bytes(), 3),
                                        [](std::byte value) -> bool { return value == std::byte{0xab}; }));
                packed.append_range(std::span{padded}.subspan(row * stride, info.row_bytes()));
            }

            return packed;
        }

        class media_yuv : public testing::Test {
          protected:
            auto TearDown() -> void override { hwy::SetSupportedTargetsForTest(0); }
        };
    } // namespace

    TEST_F(media_yuv, matches_libavifs_conversion_for_every_layout_depth_matrix_and_range) {
        const auto layouts = std::to_array({
            AVIF_PIXEL_FORMAT_YUV444,
            AVIF_PIXEL_FORMAT_YUV422,
            AVIF_PIXEL_FORMAT_YUV420,
            AVIF_PIXEL_FORMAT_YUV400,
        });
        const auto matrices = std::to_array({
            AVIF_MATRIX_COEFFICIENTS_IDENTITY,
            AVIF_MATRIX_COEFFICIENTS_BT709,
            AVIF_MATRIX_COEFFICIENTS_BT601,
            AVIF_MATRIX_COEFFICIENTS_BT2020_NCL,
        });
        const auto outputs = std::to_array({
            pixel_format::gray8,
            pixel_format::rgb8,
            pixel_format::rgba8,
            pixel_format::bgra8,
            pixel_format::gray16,
            pixel_format::rgb16,
            pixel_format::rgba16,
        });

        for (const auto depth : {8U, 10U, 12U}) {
            for (const auto layout : layouts) {
                const auto image = random_image(depth, layout, false);
                for (const auto matrix : matrices) {
                    const auto subsampled =
                        layout == AVIF_PIXEL_FORMAT_YUV422 || layout == AVIF_PIXEL_FORMAT_YUV420;
                    if (matrix == AVIF_MATRIX_COEFFICIENTS_IDENTITY && subsampled) {
                        continue;
                    }

                    for (const auto range : {AVIF_RANGE_FULL, AVIF_RANGE_LIMITED}) {
                        image->matrixCoefficients = static_cast<avifMatrixCoefficients>(matrix);
                        image->yuvRange = range;
                        for (const auto format : outputs) {
                            const auto info =
                                media::image_info{.width = width, .height = height, .format = format};
                            const auto wide = detail::layout_of(format).sample_bytes == 2;
                            const auto expected = by_libavif(*image, info);
                            for (const auto unit : hwy::SupportedAndGeneratedTargets()) {
                                hwy::SetSupportedTargetsForTest(unit);
                                SCOPED_TRACE(hwy::TargetName(unit));
                                EXPECT_LE(deviation(by_rei(*image, info), expected, wide), 1)
                                    << depth << " bits, layout " << layout << ", matrix " << matrix
                                    << ", range " << range << ", format " << static_cast<int>(format);
                            }
                        }
                    }
                }
            }
        }
    }

    TEST_F(media_yuv, writes_alpha_as_libavif_does_and_weighs_it_as_rei_converts) {
        for (const auto depth : {8U, 10U}) {
            for (const auto layout :
                 {AVIF_PIXEL_FORMAT_YUV420, AVIF_PIXEL_FORMAT_YUV444, AVIF_PIXEL_FORMAT_YUV400}) {
                for (const auto premultiplied : {false, true}) {
                    const auto image = random_image(depth, layout, true);
                    image->matrixCoefficients = AVIF_MATRIX_COEFFICIENTS_BT601;
                    image->alphaPremultiplied = premultiplied ? AVIF_TRUE : AVIF_FALSE;

                    const auto own =
                        premultiplied ? media::alpha_mode::premultiplied : media::alpha_mode::straight;
                    auto stored = depth > 8 ? pixel_format::rgba16 : pixel_format::rgba8;
                    if (layout == AVIF_PIXEL_FORMAT_YUV400) {
                        stored = depth > 8 ? pixel_format::gray_alpha16 : pixel_format::gray_alpha8;
                    }

                    const auto plain =
                        media::image_info{.width = width, .height = height, .format = stored, .alpha = own};
                    for (const auto unit : hwy::SupportedAndGeneratedTargets()) {
                        hwy::SetSupportedTargetsForTest(unit);
                        SCOPED_TRACE(hwy::TargetName(unit));
                        const auto native = by_rei(*image, plain);
                        EXPECT_LE(deviation(native, by_libavif(*image, plain), depth > 8), 1);

                        for (const auto format : every_format) {
                            const auto target = detail::layout_of(format);
                            if ((target.sample_bytes == 2) != (depth > 8) ||
                                (!target.color && layout != AVIF_PIXEL_FORMAT_YUV400)) {
                                continue;
                            }

                            for (const auto alpha :
                                 {media::alpha_mode::straight, media::alpha_mode::premultiplied}) {
                                const auto info = media::image_info{
                                    .width = width,
                                    .height = height,
                                    .format = format,
                                    .alpha = alpha,
                                };
                                auto expected = std::vector<std::byte>(info.size_bytes());
                                ASSERT_TRUE(media::convert({.info = plain, .data = native},
                                                           {.info = info, .data = expected}));
                                EXPECT_EQ(by_rei(*image, info), expected)
                                    << depth << " bits, layout " << layout << ", premultiplied "
                                    << premultiplied << ", format " << static_cast<int>(format) << ", alpha "
                                    << static_cast<int>(alpha);
                            }
                        }
                    }
                }
            }
        }
    }
} // namespace rei::media::tests
