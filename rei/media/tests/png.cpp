#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/png.hpp"
#include "rei/media/tests/support.hpp"

namespace rei::media::tests {
    namespace {
        using media::pixel_format;

        namespace fixtures {
            constexpr auto palette_with_transparency = std::to_array<std::uint8_t>({
                0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
                0x44, 0x52, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x02, 0x02, 0x03, 0x00, 0x00,
                0x00, 0x02, 0xc6, 0x95, 0xf0, 0x00, 0x00, 0x00, 0x0c, 0x50, 0x4c, 0x54, 0x45, 0xff,
                0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xfb, 0x00, 0x60,
                0xf6, 0x00, 0x00, 0x00, 0x03, 0x74, 0x52, 0x4e, 0x53, 0xff, 0x80, 0x00, 0x7f, 0x6d,
                0x68, 0x78, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x90,
                0x66, 0x78, 0x02, 0x00, 0x01, 0x39, 0x01, 0x00, 0x7b, 0x99, 0x42, 0x37, 0x00, 0x00,
                0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
            });

            constexpr auto palette = std::to_array<std::uint8_t>({
                0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
                0x44, 0x52, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x02, 0x04, 0x03, 0x00, 0x00,
                0x00, 0x6f, 0x5a, 0x7b, 0x29, 0x00, 0x00, 0x00, 0x09, 0x50, 0x4c, 0x54, 0x45, 0x0a,
                0x14, 0x1e, 0x28, 0x32, 0x3c, 0x46, 0x50, 0x5a, 0x16, 0xac, 0x84, 0x74, 0x00, 0x00,
                0x00, 0x0e, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x60, 0x54, 0x60, 0x50, 0x64,
                0x00, 0x00, 0x00, 0xcd, 0x00, 0x43, 0x7a, 0x58, 0xdb, 0xad, 0x00, 0x00, 0x00, 0x00,
                0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
            });

            constexpr auto gray1 = std::to_array<std::uint8_t>({
                0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
                0x44, 0x52, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00,
                0x00, 0xcf, 0x8e, 0x02, 0xd3, 0x00, 0x00, 0x00, 0x0b, 0x49, 0x44, 0x41, 0x54, 0x78,
                0xda, 0x63, 0xd8, 0x74, 0x00, 0x00, 0x02, 0x27, 0x01, 0x73, 0x8f, 0xd6, 0x3f, 0xad,
                0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
            });

            constexpr auto gray2 = std::to_array<std::uint8_t>({
                0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
                0x44, 0x52, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x01, 0x02, 0x00, 0x00, 0x00,
                0x00, 0x96, 0xe7, 0x48, 0xb0, 0x00, 0x00, 0x00, 0x0a, 0x49, 0x44, 0x41, 0x54, 0x78,
                0xda, 0x63, 0x90, 0x06, 0x00, 0x00, 0x1d, 0x00, 0x1c, 0x23, 0x7c, 0x8f, 0xac, 0x00,
                0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
            });

            constexpr auto gray4 = std::to_array<std::uint8_t>({
                0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
                0x44, 0x52, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x01, 0x04, 0x00, 0x00, 0x00,
                0x00, 0x19, 0xa7, 0xbd, 0x10, 0x00, 0x00, 0x00, 0x0b, 0x49, 0x44, 0x41, 0x54, 0x78,
                0xda, 0x63, 0x10, 0xef, 0x07, 0x00, 0x00, 0xc0, 0x00, 0xa7, 0x48, 0x5e, 0x58, 0x73,
                0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
            });

            constexpr auto gray_with_key = std::to_array<std::uint8_t>({
                0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
                0x44, 0x52, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01, 0x08, 0x00, 0x00, 0x00,
                0x00, 0x3e, 0x8b, 0x4b, 0x68, 0x00, 0x00, 0x00, 0x02, 0x74, 0x52, 0x4e, 0x53, 0x00,
                0x07, 0xe8, 0xf7, 0x58, 0x9b, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x78,
                0xda, 0x63, 0x60, 0xe7, 0x60, 0x07, 0x00, 0x00, 0x30, 0x00, 0x17, 0x5b, 0xa7, 0xaf,
                0x9f, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
            });

            constexpr auto rgb16_with_key = std::to_array<std::uint8_t>({
                0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
                0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x10, 0x02, 0x00, 0x00,
                0x00, 0x2b, 0xd0, 0x34, 0x9e, 0x00, 0x00, 0x00, 0x06, 0x74, 0x52, 0x4e, 0x53, 0x03,
                0xe8, 0x07, 0xd0, 0x0b, 0xb8, 0xc6, 0x86, 0x16, 0xdd, 0x00, 0x00, 0x00, 0x12, 0x49,
                0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x60, 0x7e, 0xc1, 0x7e, 0x81, 0x7b, 0x07, 0x98,
                0xdc, 0x09, 0x00, 0x1f, 0x14, 0x05, 0x0c, 0xa3, 0x54, 0x35, 0x8e, 0x00, 0x00, 0x00,
                0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
            });

            constexpr auto interlaced = std::to_array<std::uint8_t>({
                0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
                0x52, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00, 0x05, 0x08, 0x02, 0x00, 0x00, 0x01, 0x71,
                0xff, 0x51, 0x19, 0x00, 0x00, 0x00, 0x67, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x0d, 0xc1,
                0xc7, 0x01, 0x42, 0x51, 0x08, 0x04, 0xc0, 0x35, 0x67, 0xbf, 0x39, 0x8b, 0xa1, 0x04, 0xce,
                0x54, 0xf2, 0xce, 0x14, 0x41, 0x25, 0x5b, 0x09, 0x45, 0x50, 0x96, 0xce, 0x00, 0x7f, 0x81,
                0x21, 0x50, 0x8f, 0xa8, 0x37, 0x0c, 0xfd, 0xc4, 0x18, 0x56, 0x92, 0xf5, 0x05, 0x7c, 0x6d,
                0xbe, 0x09, 0xdf, 0xa5, 0x1f, 0x20, 0xe8, 0x35, 0x0c, 0x88, 0x11, 0xc4, 0xbb, 0xe6, 0x5b,
                0xfa, 0x1e, 0x52, 0xcf, 0x56, 0x2f, 0xd6, 0x07, 0xd0, 0x89, 0xe8, 0xd4, 0x74, 0xd6, 0x74,
                0x1e, 0xba, 0xa0, 0x2e, 0x53, 0x57, 0x00, 0x8f, 0xc2, 0x93, 0xf1, 0xdc, 0x78, 0x09, 0x5e,
                0xc9, 0x5b, 0xf2, 0xfe, 0x03, 0xd3, 0x59, 0x1c, 0x4e, 0x6b, 0x9c, 0xd1, 0x27, 0x00, 0x00,
                0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
            });

            constexpr auto with_exif = std::to_array<std::uint8_t>({
                0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
                0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00,
                0x00, 0x90, 0x77, 0x53, 0xde, 0x00, 0x00, 0x00, 0x0e, 0x65, 0x58, 0x49, 0x66, 0x4d,
                0x4d, 0x00, 0x2a, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0xd2, 0x53, 0x93, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63,
                0x60, 0x64, 0x62, 0x06, 0x00, 0x00, 0x0e, 0x00, 0x07, 0xe9, 0x92, 0x37, 0xd4, 0x00,
                0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
            });
        } // namespace fixtures

        auto scramble(std::span<std::byte> bytes) -> void {
            auto value = std::uint8_t{11};
            for (auto& byte : bytes) {
                byte = std::byte{value};
                value = static_cast<std::uint8_t>((value * 37) + 11);
            }
        }

        auto pattern(const media::image_info& info) -> media::image {
            auto made = media::image::make(info);
            EXPECT_TRUE(made) << made.error();
            scramble(made->bytes());

            return *std::move(made);
        }

        auto profile() -> std::vector<std::byte> {
            auto bytes = std::vector<std::byte>(256);
            const auto put = [&](std::size_t offset, std::string_view text) -> void {
                std::ranges::copy(std::as_bytes(std::span{text}), std::span{bytes}.subspan(offset).begin());
            };

            scramble(std::span{bytes}.subspan(132));
            bytes[2] = std::byte{1};
            bytes[8] = std::byte{4};
            put(12, "mntr");
            put(16, "RGB ");
            put(20, "XYZ ");
            put(36, "acsp");

            return bytes;
        }
    } // namespace

    TEST(media_png, round_trips_every_pixel_format_at_8_and_16_bits) {
        for (const auto format : every_format) {
            for (const auto alpha : {media::alpha_mode::straight, media::alpha_mode::premultiplied}) {
                const auto source = pattern({.width = 5, .height = 3, .format = format, .alpha = alpha});
                const auto encoded = source.encode(media::png{});
                ASSERT_TRUE(encoded) << encoded.error();

                const auto stored = format == pixel_format::bgra8 ? pixel_format::rgba8 : format;
                const auto wide = std::ranges::contains(
                    std::array{
                        pixel_format::gray16,
                        pixel_format::gray_alpha16,
                        pixel_format::rgb16,
                        pixel_format::rgba16,
                    },
                    format);
                const auto decoder = media::png::open(*encoded, {});
                ASSERT_TRUE(decoder) << decoder.error();
                EXPECT_EQ(decoder->info().format, stored);
                EXPECT_EQ(decoder->info().alpha, media::alpha_mode::straight);
                EXPECT_EQ(decoder->metadata().depth, wide ? 16 : 8);

                auto expected = media::image::make({.width = 5, .height = 3, .format = stored});
                ASSERT_TRUE(expected);
                ASSERT_TRUE(media::convert(source, expected->pixels()));

                const auto decoded = media::image::decode<media::png>(*encoded);
                ASSERT_TRUE(decoded) << decoded.error();
                EXPECT_TRUE(std::ranges::equal(decoded->bytes(), expected->bytes()))
                    << static_cast<int>(format) << " " << static_cast<int>(alpha);
            }
        }

        const auto flat = media::image::make({.width = 64, .height = 64, .format = pixel_format::rgba8});
        ASSERT_TRUE(flat);
        const auto plain = flat->encode(media::png{.compression = 0});
        const auto packed = flat->encode(media::png{.compression = 9});
        ASSERT_TRUE(plain && packed);
        EXPECT_GT(plain->size(), packed->size() + 10000);
        EXPECT_TRUE(std::ranges::equal(media::image::decode<media::png>(*plain)->bytes(), flat->bytes()));
        EXPECT_TRUE(std::ranges::equal(media::image::decode<media::png>(*packed)->bytes(), flat->bytes()));
    }

    TEST(media_png, reads_palette_low_depth_transparency_and_interlaced_files) {
        struct expectation {
            std::span<const std::uint8_t> file;
            pixel_format format;
            std::uint8_t depth;
            std::vector<std::uint8_t> values;
        };

        auto woven = std::vector<std::uint8_t>{};
        for (auto y = 0; y < 5; y++) {
            for (auto x = 0; x < 7; x++) {
                woven.append_range(std::array{
                    static_cast<std::uint8_t>(x * 30),
                    static_cast<std::uint8_t>(y * 50),
                    static_cast<std::uint8_t>(x + (y * 7)),
                });
            }
        }

        const auto expected = std::to_array<expectation>({
            {
                .file = fixtures::palette_with_transparency,
                .format = pixel_format::rgba8,
                .depth = 2,
                .values =
                    {
                        255, 0,   0,   255, 0, 255, 0,   128, 0, 0,   255, 0,   255, 255, 255, 255,
                        255, 255, 255, 255, 0, 0,   255, 0,   0, 255, 0,   128, 255, 0,   0,   255,
                    },
            },
            {
                .file = fixtures::palette,
                .format = pixel_format::rgb8,
                .depth = 4,
                .values = {10, 20, 30, 40, 50, 60, 70, 80, 90, 70, 80, 90, 40, 50, 60, 10, 20, 30},
            },
            {
                .file = fixtures::gray1,
                .format = pixel_format::gray8,
                .depth = 1,
                .values = {255, 0, 255, 255, 0, 0, 255, 0, 255, 255},
            },
            {.file = fixtures::gray2, .format = pixel_format::gray8, .depth = 2, .values = {0, 85, 170, 255}},
            {
                .file = fixtures::gray4,
                .format = pixel_format::gray8,
                .depth = 4,
                .values = {17, 119, 136, 255},
            },
            {
                .file = fixtures::gray_with_key,
                .format = pixel_format::gray_alpha8,
                .depth = 8,
                .values = {7, 0, 8, 255, 7, 0},
            },
            {.file = fixtures::interlaced, .format = pixel_format::rgb8, .depth = 8, .values = woven},
            {.file = fixtures::with_exif, .format = pixel_format::rgb8, .depth = 8, .values = {1, 2, 3}},
        });

        for (const auto& [file, format, depth, values] : expected) {
            const auto decoder = media::png::open(std::as_bytes(file), {});
            ASSERT_TRUE(decoder) << decoder.error();
            EXPECT_EQ(decoder->info().format, format);
            EXPECT_EQ(decoder->metadata().depth, depth);

            const auto decoded = media::image::decode<media::png>(std::as_bytes(file));
            ASSERT_TRUE(decoded) << decoded.error();
            EXPECT_EQ(samples<std::uint8_t>(decoded->bytes()), values);
        }

        const auto deep =
            media::image::decode<media::png>(std::as_bytes(std::span{fixtures::rgb16_with_key}));
        ASSERT_TRUE(deep) << deep.error();
        EXPECT_EQ(deep->format(), pixel_format::rgba16);
        EXPECT_EQ(samples<std::uint16_t>(deep->bytes()),
                  (std::vector<std::uint16_t>{1000, 2000, 3000, 0, 1000, 2000, 3001, 65535}));
    }

    TEST(media_png, decodes_into_caller_memory_in_any_layout_with_a_stride) {
        auto sources = std::vector<std::vector<std::byte>>{};
        for (const auto format : {
                 pixel_format::gray8,
                 pixel_format::gray_alpha8,
                 pixel_format::rgb8,
                 pixel_format::rgba8,
                 pixel_format::gray16,
                 pixel_format::gray_alpha16,
                 pixel_format::rgba16,
             }) {
            const auto encoded = pattern({.width = 5, .height = 3, .format = format}).encode(media::png{});
            ASSERT_TRUE(encoded) << encoded.error();
            sources.push_back(*encoded);
        }
        for (const auto fixture : std::to_array<std::span<const std::uint8_t>>({
                 fixtures::palette_with_transparency,
                 fixtures::gray2,
                 fixtures::gray_with_key,
                 fixtures::rgb16_with_key,
                 fixtures::interlaced,
             })) {
            sources.push_back(std::as_bytes(fixture) | std::ranges::to<std::vector>());
        }

        for (const auto& source : sources) {
            auto decoder = media::basic_image_decoder<media::png>::make(source);
            auto own = media::png::open(source, {});
            ASSERT_TRUE(decoder && own);

            auto native = media::image::make(own->info());
            ASSERT_TRUE(native);
            ASSERT_TRUE(own->read(native->pixels()));

            for (const auto format : every_format) {
                for (const auto alpha : {media::alpha_mode::straight, media::alpha_mode::premultiplied}) {
                    const auto info = media::image_info{
                        .width = native->width(),
                        .height = native->height(),
                        .format = format,
                        .alpha = alpha,
                    };
                    const auto stride = info.row_bytes() + 5;

                    auto expected = std::vector<std::byte>(stride * info.height, std::byte{0xab});
                    ASSERT_TRUE(media::convert(*native, {.info = info, .data = expected, .stride = stride}));

                    auto generic = std::vector<std::byte>(expected.size(), std::byte{0xab});
                    ASSERT_TRUE(decoder->read({.info = info, .data = generic, .stride = stride}));
                    EXPECT_EQ(generic, expected)
                        << static_cast<int>(format) << " " << static_cast<int>(alpha);

                    auto direct = std::vector<std::byte>(expected.size(), std::byte{0xab});
                    const auto read = own->read({.info = info, .data = direct, .stride = stride});
                    if (own->accepts(format, alpha)) {
                        ASSERT_TRUE(read) << read.error();
                        EXPECT_EQ(direct, expected)
                            << static_cast<int>(format) << " " << static_cast<int>(alpha);
                    } else {
                        EXPECT_TRUE(has_error(read, media::error_code::invalid_argument,
                                              "a media::basic_image_decoder can"));
                    }
                }
            }
        }
    }

    TEST(media_png, tells_a_cut_off_file_from_a_damaged_one) {
        const auto image = pattern({.width = 16, .height = 16, .format = pixel_format::rgba8});
        const auto encoded = image.encode(media::png{.compression = 0});
        ASSERT_TRUE(encoded) << encoded.error();

        auto destination = media::image::make(image.info());
        ASSERT_TRUE(destination);
        const auto read = [&](std::span<const std::byte> data) -> std::expected<void, rei::error> {
            return media::png::open(data, {}).and_then(
                [&](media::png::decoder decoder) -> std::expected<void, rei::error> {
                    return decoder.read(destination->pixels());
                });
        };

        const auto whole = std::span{*encoded};
        ASSERT_TRUE(read(whole));
        EXPECT_TRUE(std::ranges::equal(destination->bytes(), image.bytes()));
        EXPECT_TRUE(has_error(read(whole.first(whole.size() - 40)), media::error_code::truncated,
                              "the png ends early"));
        EXPECT_TRUE(has_error(read(whole.first(whole.size() - 12)), media::error_code::truncated));
        EXPECT_TRUE(has_error(read(whole.first(20)), media::error_code::truncated));
        EXPECT_TRUE(has_error(media::image::decode<media::png>(whole.first(whole.size() / 2)),
                              media::error_code::truncated));

        auto damaged = *encoded;
        const auto data = std::ranges::search(damaged, std::as_bytes(std::span{std::string_view{"IDAT"}}));
        ASSERT_FALSE(data.empty());
        *std::next(data.end(), 20) ^= std::byte{0x40};
        EXPECT_TRUE(has_error(read(damaged), media::error_code::invalid_data, "libpng: IDAT: "));

        auto header = *encoded;
        header[24] ^= std::byte{0x01};
        EXPECT_TRUE(has_error(read(header), media::error_code::invalid_data, "libpng: IHDR: CRC error"));

        EXPECT_TRUE(
            has_error(media::png::open(std::as_bytes(std::span{std::string_view{"not an image"}}), {}),
                      media::error_code::unknown_format, "not a png"));
    }

    TEST(media_png, refuses_more_pixels_than_max_pixels_before_decoding) {
        const auto encoded =
            pattern({.width = 16, .height = 16, .format = pixel_format::gray8}).encode(media::png{});
        ASSERT_TRUE(encoded) << encoded.error();

        EXPECT_TRUE(has_error(media::png::open(*encoded, {.max_pixels = 255}),
                              media::error_code::limit_exceeded,
                              "the png is 16x16, 256 pixels against a limit of 255"));
        EXPECT_TRUE(media::png::open(*encoded, {.max_pixels = 256}));
        EXPECT_TRUE(media::png::open(*encoded, {.max_pixels = std::nullopt}));
        EXPECT_TRUE(has_error(media::image::decode<media::png>(*encoded, {.max_pixels = 100}),
                              media::error_code::limit_exceeded));

        const auto wide =
            media::image::make({.width = 1'000'001, .height = 1, .format = pixel_format::gray8});
        ASSERT_TRUE(wide);
        const auto long_row = wide->encode(media::png{});
        ASSERT_TRUE(long_row) << long_row.error();

        const auto decoded = media::image::decode<media::png>(*long_row);
        ASSERT_TRUE(decoded) << decoded.error();
        EXPECT_EQ(decoded->width(), 1'000'001U);
        EXPECT_TRUE(has_error(media::png::open(*long_row, {.max_pixels = 1'000'000}),
                              media::error_code::limit_exceeded));
    }

    TEST(media_png, carries_color_icc_and_exif_and_loads_into_the_storage_asked_for) {
        for (const auto color : {media::srgb, media::linear_srgb, media::display_p3, media::rec2020_pq}) {
            const auto encoded =
                pattern({.width = 2, .height = 1, .format = pixel_format::rgb8, .color = color})
                    .encode(media::png{});
            ASSERT_TRUE(encoded) << encoded.error();

            const auto decoded = media::image::decode<media::png>(*encoded);
            ASSERT_TRUE(decoded) << decoded.error();
            EXPECT_EQ(decoded->color(), color);
            EXPECT_TRUE(decoded->icc().empty());
        }

        const auto unspecified = media::color_space{
            .primaries = media::primaries::unspecified,
            .transfer = media::transfer::unspecified,
        };
        const auto untagged =
            pattern({.width = 2, .height = 1, .format = pixel_format::rgb8, .color = unspecified})
                .encode(media::png{});
        ASSERT_TRUE(untagged) << untagged.error();
        EXPECT_EQ(media::png::open(*untagged, {})->info().color, media::srgb);

        auto profiled = pattern({.width = 2, .height = 2, .format = pixel_format::rgba8});
        profiled.icc(profile());
        const auto path = scratch() / "profiled.png";
        ASSERT_TRUE(profiled.save<media::png>(path));

        const auto loaded = media::image::load<media::png>(
            path, {.storage = pixel_format::rgba16, .alpha = media::alpha_mode::premultiplied});
        ASSERT_TRUE(loaded) << loaded.error();
        EXPECT_TRUE(std::ranges::equal(loaded->icc(), profile()));
        EXPECT_EQ(loaded->color(), unspecified);
        EXPECT_EQ(loaded->format(), pixel_format::rgba16);
        EXPECT_EQ(loaded->info().alpha, media::alpha_mode::premultiplied);

        auto expected = media::image::make(loaded->info());
        ASSERT_TRUE(expected);
        ASSERT_TRUE(media::convert(profiled, expected->pixels()));
        EXPECT_TRUE(std::ranges::equal(loaded->bytes(), expected->bytes()));

        const auto exif =
            std::to_array<std::uint8_t>({0x4d, 0x4d, 0x00, 0x2a, 0x00, 0x00, 0x00, 0x08, 0, 0, 0, 0, 0, 0});
        const auto decoder =
            media::basic_image_decoder<media::png>::make(std::as_bytes(std::span{fixtures::with_exif}));
        ASSERT_TRUE(decoder) << decoder.error();
        EXPECT_TRUE(std::ranges::equal(decoder->metadata().exif, std::as_bytes(std::span{exif})));
        EXPECT_EQ(decoder->metadata().orientation, media::orientation::upright);
        EXPECT_TRUE(decoder->metadata().icc.empty());
    }
} // namespace rei::media::tests
