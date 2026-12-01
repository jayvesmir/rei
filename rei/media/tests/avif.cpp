#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <avif/avif.h>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/avif.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/tests/support.hpp"

namespace rei::media::tests {
    namespace {
        using media::pixel_format;

        template <typename SetupType>
        auto by_libavif(const media::image& source, SetupType setup) -> std::vector<std::byte> {
            const auto gray = !detail::layout_of(source.format()).color;
            const auto image = std::unique_ptr<avifImage, decltype(&avifImageDestroy)>{
                avifImageCreate(source.width(), source.height(), 8,
                                gray ? AVIF_PIXEL_FORMAT_YUV400 : AVIF_PIXEL_FORMAT_YUV444),
                &avifImageDestroy,
            };
            image->yuvRange = AVIF_RANGE_FULL;
            image->matrixCoefficients = AVIF_MATRIX_COEFFICIENTS_BT601;
            setup(*image);

            auto rgb = avifRGBImage{};
            avifRGBImageSetDefaults(&rgb, image.get());
            rgb.format = gray ? AVIF_RGB_FORMAT_GRAY : AVIF_RGB_FORMAT_RGB;
            rgb.avoidLibYUV = AVIF_TRUE;
            rgb.pixels =
                const_cast<std::uint8_t*>(reinterpret_cast<const std::uint8_t*>(source.bytes().data()));
            rgb.rowBytes = static_cast<std::uint32_t>(source.info().row_bytes());
            EXPECT_EQ(avifImageRGBToYUV(image.get(), &rgb), AVIF_RESULT_OK);

            const auto encoder = std::unique_ptr<avifEncoder, decltype(&avifEncoderDestroy)>{
                avifEncoderCreate(), &avifEncoderDestroy};
            encoder->quality = 100;
            encoder->speed = 10;
            auto output = avifRWData{};
            EXPECT_EQ(avifEncoderWrite(encoder.get(), image.get(), &output), AVIF_RESULT_OK);

            auto file = std::as_bytes(std::span{output.data, output.size}) | std::ranges::to<std::vector>();
            avifRWDataFree(&output);
            return file;
        }

        auto parsed_by_libavif(std::span<const std::byte> file) -> avifPixelFormat {
            const auto decoder = std::unique_ptr<avifDecoder, decltype(&avifDecoderDestroy)>{
                avifDecoderCreate(), &avifDecoderDestroy};
            EXPECT_EQ(avifDecoderSetIOMemory(decoder.get(),
                                             reinterpret_cast<const std::uint8_t*>(file.data()), file.size()),
                      AVIF_RESULT_OK);
            EXPECT_EQ(avifDecoderParse(decoder.get()), AVIF_RESULT_OK);
            return decoder->image->yuvFormat;
        }

        auto converted_by_libavif(std::span<const std::byte> file) -> std::vector<std::byte> {
            const auto decoder = std::unique_ptr<avifDecoder, decltype(&avifDecoderDestroy)>{
                avifDecoderCreate(), &avifDecoderDestroy};
            const auto image = std::unique_ptr<avifImage, decltype(&avifImageDestroy)>{
                avifImageCreateEmpty(),
                &avifImageDestroy,
            };
            EXPECT_EQ(avifDecoderReadMemory(decoder.get(), image.get(),
                                            reinterpret_cast<const std::uint8_t*>(file.data()), file.size()),
                      AVIF_RESULT_OK);

            auto pixels = std::vector<std::byte>(std::size_t{image->width} * image->height * 3);
            auto rgb = avifRGBImage{};
            avifRGBImageSetDefaults(&rgb, image.get());
            rgb.format = AVIF_RGB_FORMAT_RGB;
            rgb.avoidLibYUV = AVIF_TRUE;
            rgb.pixels = reinterpret_cast<std::uint8_t*>(pixels.data());
            rgb.rowBytes = image->width * 3;
            EXPECT_EQ(avifImageYUVToRGB(image.get(), &rgb), AVIF_RESULT_OK);

            return pixels;
        }

        auto with_size(std::vector<std::byte> file, std::uint32_t width, std::uint32_t height)
            -> std::vector<std::byte> {
            const auto marker = std::as_bytes(std::span{std::string_view{"ispe"}});
            for (auto found = std::ranges::search(file, marker); !found.empty();
                 found = std::ranges::search(std::ranges::subrange(found.end(), file.end()), marker)) {
                const auto field = static_cast<std::size_t>(found.end() - file.begin()) + 4;
                for (auto i = 0uz; i < 4uz; i++) {
                    file[field + i] = static_cast<std::byte>(width >> (24 - (i * 8)));
                    file[field + 4 + i] = static_cast<std::byte>(height >> (24 - (i * 8)));
                }
            }

            return file;
        }

        auto premultiplied(const media::image& source) -> media::image {
            auto info = source.info();
            info.alpha = media::alpha_mode::premultiplied;
            auto made = media::image::make(info);
            EXPECT_TRUE(made && media::convert(source, made->pixels()));
            return *std::move(made);
        }
    } // namespace

    TEST(media_avif, round_trips_every_pixel_format_at_8_10_and_12_bits) {
        for (const auto format : every_format) {
            for (const auto alpha : {media::alpha_mode::straight, media::alpha_mode::premultiplied}) {
                const auto layout = detail::layout_of(format);
                if (alpha == media::alpha_mode::premultiplied && !layout.alpha) {
                    continue;
                }

                const auto source = alpha == media::alpha_mode::premultiplied
                                        ? premultiplied(gradient(format))
                                        : gradient(format);
                const auto encoded = source.encode(media::avif{.quality = 100, .speed = 10});
                ASSERT_TRUE(encoded) << encoded.error();

                const auto stored = format == pixel_format::bgra8 ? pixel_format::rgba8 : format;
                const auto decoder = media::avif::open(*encoded, {});
                ASSERT_TRUE(decoder) << decoder.error();
                EXPECT_EQ(decoder->info().format, stored);
                EXPECT_EQ(decoder->info().alpha, alpha);
                EXPECT_EQ(decoder->metadata().depth, layout.sample_bytes == 2 ? 10 : 8);

                auto expected = media::image::make(decoder->info());
                ASSERT_TRUE(expected && media::convert(source, expected->pixels()));
                const auto decoded = media::image::decode<media::avif>(*encoded, {.alpha = alpha});
                ASSERT_TRUE(decoded) << decoded.error();
                EXPECT_LE(deviation(decoded->bytes(), expected->bytes(), layout.sample_bytes == 2),
                          layout.sample_bytes == 2 ? 200 : 2)
                    << static_cast<int>(format) << " " << static_cast<int>(alpha);
            }
        }

        const auto deep = gradient(pixel_format::rgba16);
        const auto twelve = deep.encode(media::avif{.quality = 100, .speed = 10, .depth = 12});
        ASSERT_TRUE(twelve) << twelve.error();
        EXPECT_EQ(media::avif::open(*twelve, {})->metadata().depth, 12);
        EXPECT_LE(deviation(media::image::decode<media::avif>(*twelve)->bytes(), deep.bytes(), true), 50);

        const auto widened = gradient(pixel_format::rgb8).encode(media::avif{.depth = 10});
        ASSERT_TRUE(widened) << widened.error();
        EXPECT_EQ(media::avif::open(*widened, {})->info().format, pixel_format::rgb16);
    }

    TEST(media_avif, decodes_into_caller_memory_in_every_layout_it_accepts) {
        struct source {
            std::vector<std::byte> file;
            std::vector<pixel_format> accepted;
        };

        const auto encode = [](const media::image& image) -> std::vector<std::byte> {
            return image.encode(media::avif{.speed = 10}).value_or(std::vector<std::byte>{});
        };
        const auto ycgco = by_libavif(gradient(pixel_format::rgb8), [](avifImage& image) -> void {
            image.matrixCoefficients = AVIF_MATRIX_COEFFICIENTS_YCGCO;
        });
        const auto sources = std::to_array<source>({
            {
                .file = encode(gradient(pixel_format::rgba8)),
                .accepted = {pixel_format::rgb8, pixel_format::rgba8, pixel_format::bgra8},
            },
            {
                .file = encode(premultiplied(gradient(pixel_format::rgba8))),
                .accepted = {pixel_format::rgb8, pixel_format::rgba8, pixel_format::bgra8},
            },
            {
                .file = encode(gradient(pixel_format::gray_alpha8)),
                .accepted =
                    {
                        pixel_format::gray8,
                        pixel_format::gray_alpha8,
                        pixel_format::rgb8,
                        pixel_format::rgba8,
                        pixel_format::bgra8,
                    },
            },
            {
                .file = encode(gradient(pixel_format::rgb16)),
                .accepted = {pixel_format::rgb16, pixel_format::rgba16},
            },
            {
                .file = ycgco,
                .accepted = {pixel_format::rgb8},
            },
        });

        for (const auto& [file, accepted] : sources) {
            auto decoder = media::basic_image_decoder<media::avif>::make(file);
            auto own = media::avif::open(file, {});
            ASSERT_TRUE(decoder && own);

            auto native = media::image::make(own->info());
            ASSERT_TRUE(native);
            ASSERT_TRUE(own->read(native->pixels()));
            ASSERT_TRUE(own->read(native->pixels()));

            auto direct_formats = std::vector<pixel_format>{};
            for (const auto format : every_format) {
                for (const auto alpha : {media::alpha_mode::straight, media::alpha_mode::premultiplied}) {
                    const auto info = media::image_info{
                        .width = native->width(),
                        .height = native->height(),
                        .format = format,
                        .alpha = alpha,
                    };
                    const auto stride = info.row_bytes() + 3;

                    auto expected = std::vector<std::byte>(stride * info.height, std::byte{0xab});
                    ASSERT_TRUE(media::convert(*native, {.info = info, .data = expected, .stride = stride}));

                    auto generic = std::vector<std::byte>(expected.size(), std::byte{0xab});
                    ASSERT_TRUE(decoder->read({.info = info, .data = generic, .stride = stride}));
                    EXPECT_EQ(generic, expected)
                        << static_cast<int>(format) << " " << static_cast<int>(alpha);

                    auto direct = std::vector<std::byte>(expected.size(), std::byte{0xab});
                    const auto read = own->read({.info = info, .data = direct, .stride = stride});
                    if (!own->accepts(format, alpha)) {
                        EXPECT_TRUE(has_error(read, media::error_code::invalid_argument,
                                              "a media::basic_image_decoder can"));
                        continue;
                    }

                    ASSERT_TRUE(read) << read.error();
                    EXPECT_EQ(direct, expected) << static_cast<int>(format) << " " << static_cast<int>(alpha);
                    if (alpha == own->info().alpha) {
                        direct_formats.push_back(format);
                    }
                }
            }

            EXPECT_EQ(direct_formats, accepted);
        }

        EXPECT_TRUE(std::ranges::equal(media::image::decode<media::avif>(ycgco)->bytes(),
                                       converted_by_libavif(ycgco)));
    }

    TEST(media_avif, tells_a_cut_off_file_from_a_damaged_one) {
        const auto image = gradient(pixel_format::rgba8);
        const auto encoded = image.encode(media::avif{.speed = 10});
        ASSERT_TRUE(encoded) << encoded.error();
        const auto whole = std::span<const std::byte>{*encoded};

        ASSERT_TRUE(media::image::decode<media::avif>(whole));
        EXPECT_TRUE(has_error(media::image::decode<media::avif>(whole.first(whole.size() - 10)),
                              media::error_code::truncated, "the avif ends early, libavif: "));
        for (auto size = std::to_integer<std::size_t>(whole[3]); size < whole.size(); size++) {
            EXPECT_TRUE(
                has_error(media::image::decode<media::avif>(whole.first(size)), media::error_code::truncated))
                << size;
        }

        const auto box = [&](std::string_view name) -> std::size_t {
            const auto found = std::ranges::search(whole, std::as_bytes(std::span{name}));
            EXPECT_FALSE(found.empty());
            return static_cast<std::size_t>(found.begin() - whole.begin());
        };

        auto broken = *encoded;
        broken[box("pitm") - 1] = std::byte{0x02};
        EXPECT_TRUE(has_error(media::image::decode<media::avif>(broken), media::error_code::invalid_data,
                              "libavif: "));

        auto damaged = *encoded;
        const auto payload = box("mdat") + 4;
        for (auto i = 0uz; i < 8uz; i++) {
            damaged[payload + i] = std::byte{0xff};
        }
        EXPECT_TRUE(has_error(media::image::decode<media::avif>(damaged), media::error_code::invalid_data,
                              "libavif: "));

        EXPECT_TRUE(
            has_error(media::avif::open(std::as_bytes(std::span{std::string_view{"not an image"}}), {}),
                      media::error_code::unknown_format, "not an avif"));
    }

    TEST(media_avif, refuses_more_pixels_than_max_pixels_and_names_libavifs_own_limit) {
        const auto encoded = gradient(pixel_format::gray8).encode(media::avif{.speed = 10});
        ASSERT_TRUE(encoded) << encoded.error();

        EXPECT_TRUE(has_error(media::avif::open(*encoded, {.max_pixels = 255}),
                              media::error_code::limit_exceeded,
                              "the avif is 16x16, 256 pixels against a limit of 255"));
        EXPECT_TRUE(media::avif::open(*encoded, {.max_pixels = 256}));
        EXPECT_TRUE(media::avif::open(*encoded, {.max_pixels = std::nullopt}));
        EXPECT_TRUE(has_error(media::image::decode<media::avif>(*encoded, {.max_pixels = 100}),
                              media::error_code::limit_exceeded));

        const auto huge = with_size(*encoded, 20000, 20000);
        EXPECT_TRUE(has_error(media::avif::open(huge, {}), media::error_code::limit_exceeded,
                              "the avif has more than 268435456 pixels against a limit of 268435456"));
        EXPECT_TRUE(has_error(media::avif::open(huge, {.max_pixels = std::nullopt}),
                              media::error_code::not_supported, "libavif decodes at most 268435456 pixels"));
        EXPECT_TRUE(has_error(media::avif::open(huge, {.max_pixels = std::uint64_t{1} << 30}),
                              media::error_code::not_supported));

        const auto wide = with_size(*encoded, 40000, 16);
        EXPECT_TRUE(has_error(media::avif::open(wide, {.max_pixels = 100000}),
                              media::error_code::limit_exceeded, "the avif is 40000x16"));
    }

    TEST(media_avif, reports_irot_imir_nclx_icc_and_exif) {
        const auto upright = blocks(pixel_format::gray8);
        for (const auto angle : {0, 1, 2, 3}) {
            for (const auto axis : {-1, 0, 1}) {
                const auto file = by_libavif(upright, [&](avifImage& image) -> void {
                    image.transformFlags = (angle != 0 ? avifTransformFlags{AVIF_TRANSFORM_IROT} : 0U) |
                                           (axis >= 0 ? avifTransformFlags{AVIF_TRANSFORM_IMIR} : 0U);
                    image.irot.angle = static_cast<std::uint8_t>(angle);
                    image.imir.axis = static_cast<std::uint8_t>(std::max(axis, 0));
                });

                auto width = 3uz;
                auto height = 2uz;
                auto values = turns[0].values;
                for (auto turn = 0; turn < angle; turn++) {
                    auto rotated = values;
                    for (auto row = 0uz; row < height; row++) {
                        for (auto column = 0uz; column < width; column++) {
                            rotated[((width - 1 - column) * height) + row] = values[(row * width) + column];
                        }
                    }

                    values = rotated;
                    std::swap(width, height);
                }

                auto expected = values;
                for (auto row = 0uz; row < height && axis >= 0; row++) {
                    for (auto column = 0uz; column < width; column++) {
                        const auto source = axis == 1 ? (row * width) + (width - 1 - column)
                                                      : ((height - 1 - row) * width) + column;
                        expected[(row * width) + column] = values[source];
                    }
                }

                const auto decoder = media::basic_image_decoder<media::avif>::make(file);
                ASSERT_TRUE(decoder) << decoder.error();
                const auto orientation = decoder->metadata().orientation;
                EXPECT_EQ(turns.at(std::to_underlying(orientation) - 1uz).values, expected)
                    << angle << " " << axis;

                const auto turned = media::image::decode<media::avif>(file);
                ASSERT_TRUE(turned) << turned.error();
                EXPECT_EQ(turned->width(), width * 8);
                EXPECT_EQ(block_values(*turned), expected) << angle << " " << axis;
                EXPECT_EQ(block_values(*media::image::decode<media::avif>(file, {.orient = false})),
                          turns[0].values);
            }
        }

        for (const auto color : {media::srgb, media::linear_srgb, media::display_p3, media::rec2020_pq}) {
            auto source = gradient(pixel_format::rgb8);
            source.color(color);
            const auto encoded = source.encode(media::avif{.speed = 10});
            ASSERT_TRUE(encoded) << encoded.error();
            EXPECT_EQ(media::avif::open(*encoded, {})->info().color, color);
        }

        const auto unspecified = media::color_space{
            .primaries = media::primaries::unspecified,
            .transfer = media::transfer::unspecified,
        };
        auto untagged = gradient(pixel_format::rgb8);
        untagged.color(unspecified);
        const auto bare = untagged.encode(media::avif{.speed = 10});
        ASSERT_TRUE(bare) << bare.error();
        EXPECT_EQ(media::avif::open(*bare, {})->info().color, media::srgb);
        EXPECT_FALSE(std::ranges::search(*bare, std::as_bytes(std::span{std::string_view{"nclx"}})).empty());

        auto profiled = gradient(pixel_format::rgba8);
        auto profile = std::vector<std::byte>(300);
        for (auto i = 0uz; i < profile.size(); i++) {
            profile[i] = static_cast<std::byte>(i * 7);
        }
        profiled.icc(profile);
        profiled.color(unspecified);
        const auto path = scratch() / "profiled.avif";
        ASSERT_TRUE(profiled.save<media::avif>(path));

        const auto loaded = media::image::load<media::avif>(path);
        ASSERT_TRUE(loaded) << loaded.error();
        EXPECT_TRUE(std::ranges::equal(loaded->icc(), profile));
        EXPECT_EQ(loaded->color(), unspecified);

        const auto tiff =
            std::to_array<std::uint8_t>({0x4d, 0x4d, 0x00, 0x2a, 0x00, 0x00, 0x00, 0x08, 0, 0, 0, 0, 0, 0});
        auto block =
            std::as_bytes(std::span{std::string_view{"Exif\0\0", 6}}) | std::ranges::to<std::vector>();
        block.append_range(std::as_bytes(std::span{tiff}));
        const auto with_exif = by_libavif(gradient(pixel_format::rgb8), [&](avifImage& image) -> void {
            EXPECT_EQ(avifImageSetMetadataExif(&image, reinterpret_cast<const std::uint8_t*>(block.data()),
                                               block.size()),
                      AVIF_RESULT_OK);
        });
        const auto described = media::avif::open(with_exif, {});
        ASSERT_TRUE(described) << described.error();
        EXPECT_TRUE(std::ranges::equal(described->metadata().exif, std::as_bytes(std::span{tiff})));
        EXPECT_EQ(described->metadata().orientation, media::orientation::upright);
        EXPECT_TRUE(media::avif::open(*bare, {})->metadata().exif.empty());
    }

    TEST(media_avif, writes_its_settings_and_refuses_ones_out_of_range) {
        const auto source = gradient(pixel_format::rgba8);
        const auto encode = [&](const media::avif& settings) -> std::vector<std::byte> {
            const auto encoded = source.encode(settings);
            EXPECT_TRUE(encoded) << encoded.error();
            return encoded.value_or(std::vector<std::byte>{});
        };

        EXPECT_EQ(parsed_by_libavif(encode({.speed = 10})), AVIF_PIXEL_FORMAT_YUV444);
        EXPECT_EQ(parsed_by_libavif(encode({.speed = 10, .chroma = media::chroma::yuv422})),
                  AVIF_PIXEL_FORMAT_YUV422);
        EXPECT_EQ(parsed_by_libavif(encode({.speed = 10, .chroma = media::chroma::yuv420})),
                  AVIF_PIXEL_FORMAT_YUV420);
        EXPECT_EQ(parsed_by_libavif(
                      *gradient(pixel_format::gray8).encode(media::avif{.chroma = media::chroma::yuv420})),
                  AVIF_PIXEL_FORMAT_YUV400);
        EXPECT_LT(encode({.quality = 10, .speed = 10}).size(), encode({.quality = 90, .speed = 10}).size());
        EXPECT_LT(encode({.quality = 90, .alpha_quality = 10, .speed = 10}).size(),
                  encode({.quality = 90, .speed = 10}).size());
        EXPECT_FALSE(encode({.speed = 10, .threads = 2}).empty());

        EXPECT_TRUE(has_error(source.encode(media::avif{.quality = 101}), media::error_code::invalid_argument,
                              "avif quality goes from 0 to 100, not 101"));
        EXPECT_TRUE(has_error(source.encode(media::avif{.alpha_quality = 101}),
                              media::error_code::invalid_argument,
                              "avif alpha quality goes from 0 to 100, not 101"));
        EXPECT_TRUE(has_error(source.encode(media::avif{.speed = 11}), media::error_code::invalid_argument,
                              "avif speed goes from 0 to 10, not 11"));
        EXPECT_TRUE(has_error(source.encode(media::avif{.depth = 16}), media::error_code::invalid_argument,
                              "an avif's depth is 8, 10 or 12, not 16"));
        EXPECT_TRUE(has_error(source.encode(media::avif{.chroma = static_cast<media::chroma>(7)}),
                              media::error_code::invalid_argument, "7 isn't a chroma subsampling rei knows"));
        EXPECT_TRUE(has_error(source.encode(media::avif{.threads = 0}), media::error_code::invalid_argument,
                              "avif threads start at 1, not 0"));
    }
} // namespace rei::media::tests
