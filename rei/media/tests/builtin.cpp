#include <algorithm>
#include <array>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <format>
#include <ranges>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image.hpp"
#include "rei/media/tests/support.hpp"

namespace rei::media::tests {
    namespace {
        using media::pixel_format;

        static_assert(media::image_encoding<media::encoding>);
        static_assert(media::readable_image_format<media::jpeg> && media::writable_image_format<media::jpeg>);
        static_assert(media::readable_image_format<media::avif> && media::writable_image_format<media::avif>);

        auto written(const std::filesystem::path& file) -> std::vector<std::byte> {
            const auto bytes = detail::read_file(file);
            EXPECT_TRUE(bytes) << bytes.error();
            return bytes.value_or(std::vector<std::byte>{});
        }
    } // namespace

    TEST(media_builtin, decodes_by_content_in_the_order_png_jpeg_avif) {
        const auto image = gradient(pixel_format::rgb8);
        const auto directory = scratch();
        const auto files =
            std::to_array<std::pair<std::string_view, std::expected<std::vector<std::byte>, rei::error>>>({
                {"png", image.encode(media::png{})},
                {"jpeg", image.encode(media::jpeg{})},
                {"avif", image.encode(media::avif{.speed = 10})},
            });

        for (const auto& [name, encoded] : files) {
            ASSERT_TRUE(encoded) << encoded.error();

            const auto decoder = media::image_decoder::make(*encoded);
            ASSERT_TRUE(decoder) << decoder.error();
            EXPECT_EQ(decoder->format(), name);

            const auto decoded = media::image::decode(*encoded, {.storage = pixel_format::bgra8});
            ASSERT_TRUE(decoded) << decoded.error();
            EXPECT_EQ(decoded->format(), pixel_format::bgra8);
            EXPECT_TRUE(std::ranges::equal(decoded->bytes(),
                                           media::image::decode<media::png, media::jpeg, media::avif>(
                                               *encoded, {.storage = pixel_format::bgra8})
                                               ->bytes()));

            const auto misnamed = directory / std::format("{}.png.bin", name);
            ASSERT_TRUE(detail::write_file(misnamed, *encoded));
            const auto loaded = media::image::load(misnamed);
            ASSERT_TRUE(loaded) << loaded.error();
            EXPECT_EQ(media::image_decoder::open(misnamed)->format(), name);
        }

        const auto text = std::as_bytes(std::span{std::string_view{"not an image at all"}});
        EXPECT_TRUE(has_error(media::image::decode(text), media::error_code::unknown_format,
                              "none of png, jpeg, avif recognises it"));
        EXPECT_TRUE(has_error(media::image::load(directory / "absent.png"),
                              std::errc::no_such_file_or_directory, "absent.png"));
        EXPECT_TRUE(has_error(media::image::load(directory), std::errc::is_a_directory, directory.string()));
        EXPECT_TRUE(has_error(media::image::decode(*files[1].second, {.max_pixels = 10}),
                              media::error_code::limit_exceeded));
    }

    TEST(media_error, bad_data_and_exceeded_limits_equal_the_standard_conditions) {
        for (const auto code : {
                 media::error_code::unknown_format,
                 media::error_code::invalid_data,
                 media::error_code::truncated,
             }) {
            EXPECT_EQ(media::make_error_code(code), std::errc::bad_message);
        }
        EXPECT_EQ(media::make_error_code(media::error_code::limit_exceeded), std::errc::value_too_large);
    }

    TEST(media_builtin, saves_by_extension_or_as_the_encoding_chosen) {
        const auto image = gradient(pixel_format::rgba8);
        const auto directory = scratch();
        const auto saves = std::to_array<std::pair<std::string_view, std::string_view>>({
            {"by_extension.png", "png"},
            {"by_extension.JPG", "jpeg"},
            {"by_extension.jpeg", "jpeg"},
            {"by_extension.AVIF", "avif"},
        });

        for (const auto& [file, format] : saves) {
            ASSERT_TRUE(image.save(directory / file)) << file;
            const auto bytes = written(directory / file);
            EXPECT_EQ(media::image_decoder::make(bytes)->format(), format) << file;
        }

        ASSERT_TRUE(media::save(image.pixels(), directory / "pixels.avif"));
        EXPECT_TRUE(media::avif::matches(written(directory / "pixels.avif")));
        EXPECT_TRUE(has_error(image.save(directory / "unknown.bmp"), media::error_code::unknown_format,
                              "unknown.bmp: none of png, jpeg, avif uses the extension '.bmp'"));
        EXPECT_TRUE(has_error(media::save(image, directory / "unknown"), media::error_code::unknown_format));

        for (const auto& chosen : {
                 media::encoding{media::png{.compression = 9}},
                 media::encoding{media::jpeg{.quality = 50}},
                 media::encoding{media::avif{.speed = 10}},
             }) {
            const auto encoded = image.encode(chosen);
            ASSERT_TRUE(encoded) << encoded.error();
            ASSERT_TRUE(image.save(directory / "chosen.png", chosen));
            EXPECT_EQ(written(directory / "chosen.png"), *encoded);
        }

        std::filesystem::remove(directory / "refused.jpg");
        EXPECT_TRUE(
            has_error(image.save(directory / "refused.jpg", media::encoding{media::jpeg{.quality = 0}}),
                      media::error_code::invalid_argument, "refused.jpg: jpeg quality goes from 1 to 100"));
        EXPECT_FALSE(std::filesystem::exists(directory / "refused.jpg"));
    }
} // namespace rei::media::tests
