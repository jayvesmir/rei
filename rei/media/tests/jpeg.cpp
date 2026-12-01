#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <jpeglib.h>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/jpeg.hpp"
#include "rei/media/tests/support.hpp"

namespace rei::media::tests {
    namespace {
        using media::pixel_format;

        auto segment(std::span<const std::byte> file, std::uint8_t marker) -> std::span<const std::byte> {
            const auto start = std::ranges::search(file, std::array{std::byte{0xff}, std::byte{marker}});
            EXPECT_FALSE(start.empty());
            return file.subspan(static_cast<std::size_t>(start.begin() - file.begin()));
        }

        auto libjpeg_file(J_COLOR_SPACE space, std::int32_t components,
                          std::span<const jpeg_scan_info> scans = {}) -> std::vector<std::byte> {
            auto failed = jpeg_error_mgr{};
            auto info = jpeg_compress_struct{};
            info.err = jpeg_std_error(&failed);
            jpeg_create_compress(&info);

            unsigned char* buffer = nullptr;
            auto size = 0UL;
            jpeg_mem_dest(&info, &buffer, &size);
            info.image_width = 8;
            info.image_height = 8;
            info.input_components = components;
            info.in_color_space = space;
            jpeg_set_defaults(&info);
            if (!scans.empty()) {
                info.scan_info = scans.data();
                info.num_scans = static_cast<std::int32_t>(scans.size());
            }
            jpeg_start_compress(&info, TRUE);

            auto row = std::array<JSAMPLE, 32>{};
            for (auto y = 0; y < 8; y++) {
                JSAMPROW pointer = row.data();
                jpeg_write_scanlines(&info, &pointer, 1);
            }
            jpeg_finish_compress(&info);

            auto file = std::as_bytes(std::span{buffer, size}) | std::ranges::to<std::vector>();
            jpeg_destroy_compress(&info);
            std::free(buffer);
            return file;
        }
    } // namespace

    TEST(media_jpeg, writes_every_pixel_format_dropping_alpha_and_depth_it_cant_hold) {
        const auto encode = [](const media::image& image) -> std::vector<std::byte> {
            const auto encoded = image.encode(media::jpeg{.quality = 100, .chroma = media::chroma::yuv444});
            EXPECT_TRUE(encoded) << encoded.error();
            return encoded.value_or(std::vector<std::byte>{});
        };

        const auto color = encode(gradient(pixel_format::rgb8));
        const auto gray = encode(gradient(pixel_format::gray8));
        for (const auto format : every_format) {
            for (const auto alpha : {media::alpha_mode::straight, media::alpha_mode::premultiplied}) {
                auto source = gradient(format);
                auto expected = source.convert(detail::layout_of(format).color ? pixel_format::rgb8
                                                                               : pixel_format::gray8);
                if (alpha == media::alpha_mode::premultiplied) {
                    auto info = source.info();
                    info.alpha = alpha;
                    auto premultiplied = media::image::make(info);
                    ASSERT_TRUE(premultiplied && media::convert(source, premultiplied->pixels()));
                    source = *std::move(premultiplied);
                    expected = source.convert(expected.format());
                }

                const auto encoded = encode(source);
                EXPECT_EQ(encoded, encode(expected))
                    << static_cast<int>(format) << " " << static_cast<int>(alpha);

                const auto decoder = media::jpeg::open(encoded, {});
                ASSERT_TRUE(decoder) << decoder.error();
                EXPECT_EQ(decoder->info().format, expected.format());
                EXPECT_EQ(decoder->metadata().depth, 8);
            }
        }

        const auto source = gradient(pixel_format::rgb8);
        const auto decoded = media::image::decode<media::jpeg>(color);
        ASSERT_TRUE(decoded) << decoded.error();
        EXPECT_LE(deviation(decoded->bytes(), source.bytes(), false), 3);
        EXPECT_EQ(media::image::decode<media::jpeg>(gray)->format(), pixel_format::gray8);
    }

    TEST(media_jpeg, writes_its_settings_and_refuses_ones_out_of_range) {
        const auto source = gradient(pixel_format::rgba8);
        const auto sampling = [&](const media::jpeg& settings) -> std::uint8_t {
            const auto encoded = source.encode(settings);
            EXPECT_TRUE(encoded) << encoded.error();
            return std::to_integer<std::uint8_t>(segment(*encoded, 0xc0)[11]);
        };

        EXPECT_EQ(sampling({}), 0x22);
        EXPECT_EQ(sampling({.chroma = media::chroma::yuv422}), 0x21);
        EXPECT_EQ(sampling({.chroma = media::chroma::yuv444}), 0x11);

        const auto progressive = source.encode(media::jpeg{.progressive = true});
        ASSERT_TRUE(progressive) << progressive.error();
        EXPECT_FALSE(segment(*progressive, 0xc2).empty());
        EXPECT_TRUE(media::image::decode<media::jpeg>(*progressive));

        const auto rough = source.encode(media::jpeg{.quality = 10});
        const auto fine = source.encode(media::jpeg{.quality = 100});
        ASSERT_TRUE(rough && fine);
        EXPECT_LT(rough->size(), fine->size());

        EXPECT_TRUE(has_error(source.encode(media::jpeg{.quality = 0}), media::error_code::invalid_argument,
                              "jpeg quality goes from 1 to 100, not 0"));
        EXPECT_TRUE(
            has_error(source.encode(media::jpeg{.quality = 101}), media::error_code::invalid_argument));
        EXPECT_TRUE(has_error(source.encode(media::jpeg{.chroma = static_cast<media::chroma>(7)}),
                              media::error_code::invalid_argument, "7 isn't a chroma subsampling rei knows"));
        EXPECT_TRUE(
            has_error(media::encode({.info = {.width = 70000, .height = 1, .format = pixel_format::gray8},
                                     .data = std::vector<std::byte>(70000)},
                                    media::jpeg{}),
                      media::error_code::invalid_argument, "a jpeg can't be 70000x1 pixels"));
    }

    TEST(media_jpeg, decodes_into_caller_memory_in_every_layout_it_accepts) {
        for (const auto format : {pixel_format::rgb8, pixel_format::gray8}) {
            const auto encoded = gradient(format).encode(media::jpeg{});
            ASSERT_TRUE(encoded) << encoded.error();

            auto decoder = media::basic_image_decoder<media::jpeg>::make(*encoded);
            auto own = media::jpeg::open(*encoded, {});
            ASSERT_TRUE(decoder && own);

            auto native = media::image::make(own->info());
            ASSERT_TRUE(native);
            ASSERT_TRUE(own->read(native->pixels()));

            auto accepted = std::vector<pixel_format>{};
            for (const auto wanted : every_format) {
                for (const auto alpha : {media::alpha_mode::straight, media::alpha_mode::premultiplied}) {
                    const auto info = media::image_info{
                        .width = native->width(),
                        .height = native->height(),
                        .format = wanted,
                        .alpha = alpha,
                    };
                    const auto stride = info.row_bytes() + 3;

                    auto expected = std::vector<std::byte>(stride * info.height, std::byte{0xab});
                    ASSERT_TRUE(media::convert(*native, {.info = info, .data = expected, .stride = stride}));

                    auto generic = std::vector<std::byte>(expected.size(), std::byte{0xab});
                    ASSERT_TRUE(decoder->read({.info = info, .data = generic, .stride = stride}));
                    EXPECT_EQ(generic, expected)
                        << static_cast<int>(wanted) << " " << static_cast<int>(alpha);

                    auto direct = std::vector<std::byte>(expected.size(), std::byte{0xab});
                    const auto read = own->read({.info = info, .data = direct, .stride = stride});
                    if (!own->accepts(wanted, alpha)) {
                        EXPECT_TRUE(has_error(read, media::error_code::invalid_argument,
                                              "a media::basic_image_decoder can"));
                        continue;
                    }

                    ASSERT_TRUE(read) << read.error();
                    EXPECT_EQ(direct, expected) << static_cast<int>(wanted) << " " << static_cast<int>(alpha);
                    if (alpha == media::alpha_mode::straight) {
                        accepted.push_back(wanted);
                    }
                }
            }

            const auto colors = std::vector{pixel_format::rgb8, pixel_format::rgba8, pixel_format::bgra8};
            auto all = std::vector{pixel_format::gray8};
            all.append_range(colors);
            EXPECT_EQ(accepted, format == pixel_format::gray8 ? all : colors);
        }
    }

    TEST(media_jpeg, tells_a_cut_off_file_from_a_damaged_one_and_tolerates_camera_quirks) {
        const auto image = gradient(pixel_format::rgb8);
        const auto encoded = image.encode(media::jpeg{});
        ASSERT_TRUE(encoded) << encoded.error();
        const auto whole = std::span<const std::byte>{*encoded};

        auto destination = media::image::make(image.info());
        ASSERT_TRUE(destination);
        const auto read = [&](std::span<const std::byte> data) -> std::expected<void, rei::error> {
            return media::jpeg::open(data, {}).and_then(
                [&](media::jpeg::decoder decoder) -> std::expected<void, rei::error> {
                    return decoder.read(destination->pixels());
                });
        };

        ASSERT_TRUE(read(whole));
        EXPECT_TRUE(has_error(read(whole.first(whole.size() - 40)), media::error_code::truncated,
                              "the jpeg ends early"));
        EXPECT_TRUE(has_error(read(whole.first(whole.size() - 2)), media::error_code::truncated));
        for (auto size = 3uz; size < whole.size(); size++) {
            EXPECT_TRUE(has_error(read(whole.first(size)), media::error_code::truncated)) << size;
        }

        const auto scan = static_cast<std::size_t>(segment(whole, 0xda).data() - whole.data());
        auto damaged = *encoded;
        damaged[scan + 40] = std::byte{0xff};
        damaged[scan + 41] = std::byte{0xd9};
        EXPECT_TRUE(has_error(read(damaged), media::error_code::invalid_data, "libjpeg: Corrupt JPEG data"));

        auto header = *encoded;
        const auto frame = static_cast<std::size_t>(segment(whole, 0xc0).data() - whole.data());
        header[frame + 9] = std::byte{0};
        EXPECT_TRUE(has_error(read(header), media::error_code::invalid_data, "libjpeg: "));

        auto deep = *encoded;
        deep[frame + 4] = std::byte{12};
        EXPECT_TRUE(has_error(media::jpeg::open(deep, {}), media::error_code::not_supported,
                              "the jpeg has 12-bit samples, rei reads 8-bit ones"));
        EXPECT_TRUE(has_error(media::jpeg::open(libjpeg_file(JCS_CMYK, 4), {}),
                              media::error_code::not_supported,
                              "4 components in a colour space rei doesn't read"));
        EXPECT_TRUE(
            has_error(media::jpeg::open(std::as_bytes(std::span{std::string_view{"not an image"}}), {}),
                      media::error_code::unknown_format, "not a jpeg"));

        auto revised = *encoded;
        const auto jfif = static_cast<std::size_t>(segment(whole, 0xe0).data() - whole.data());
        revised[jfif + 9] = std::byte{2};
        ASSERT_TRUE(read(revised));
        EXPECT_TRUE(
            std::ranges::equal(destination->bytes(), media::image::decode<media::jpeg>(whole)->bytes()));

        auto padded = whole.first(frame) | std::ranges::to<std::vector>();
        padded.append_range(std::array{std::byte{0}, std::byte{0}, std::byte{0}});
        padded.append_range(whole.subspan(frame));
        ASSERT_TRUE(read(padded));
        EXPECT_TRUE(
            std::ranges::equal(destination->bytes(), media::image::decode<media::jpeg>(whole)->bytes()));
    }

    TEST(media_jpeg,
         refuses_more_pixels_than_max_pixels_when_opened_and_more_scans_than_max_scans_when_read) {
        const auto encoded = gradient(pixel_format::gray8).encode(media::jpeg{});
        ASSERT_TRUE(encoded) << encoded.error();

        EXPECT_TRUE(has_error(media::jpeg::open(*encoded, {.max_pixels = 255}),
                              media::error_code::limit_exceeded,
                              "the jpeg is 16x16, 256 pixels against a limit of 255"));
        EXPECT_TRUE(media::jpeg::open(*encoded, {.max_pixels = 256}));
        EXPECT_TRUE(media::jpeg::open(*encoded, {.max_pixels = std::nullopt}));
        EXPECT_TRUE(has_error(media::image::decode<media::jpeg>(*encoded, {.max_pixels = 100}),
                              media::error_code::limit_exceeded));

        auto scans = std::vector<jpeg_scan_info>{
            {.comps_in_scan = 3, .component_index = {0, 1, 2}, .Ss = 0, .Se = 0, .Ah = 0, .Al = 0},
        };
        for (auto component = 0; component < 3; component++) {
            for (auto coefficient = 1; coefficient < 64; coefficient++) {
                scans.push_back({
                    .comps_in_scan = 1,
                    .component_index = {component},
                    .Ss = coefficient,
                    .Se = coefficient,
                    .Ah = 0,
                    .Al = 0,
                });
            }
        }

        const auto crowded = libjpeg_file(JCS_RGB, 3, scans);
        EXPECT_TRUE(media::jpeg::open(crowded, {}));
        EXPECT_TRUE(has_error(media::image::decode<media::jpeg>(crowded), media::error_code::limit_exceeded,
                              "the jpeg has more scans than the limit of 100"));
        EXPECT_TRUE(has_error(media::image::decode<media::jpeg>(crowded, {.max_scans = 189}),
                              media::error_code::limit_exceeded));
        EXPECT_TRUE(media::image::decode<media::jpeg>(crowded, {.max_scans = 190}));
        EXPECT_TRUE(media::image::decode<media::jpeg>(crowded, {.max_scans = std::nullopt}));
        EXPECT_TRUE(media::image::decode<media::jpeg>(*encoded, {.max_scans = 1}));
    }

    TEST(media_jpeg, turns_by_its_exif_orientation_and_carries_icc_and_exif) {
        const auto upright = blocks(pixel_format::gray8).encode(media::jpeg{.quality = 100});
        ASSERT_TRUE(upright) << upright.error();

        for (const auto& [orientation, width, values] : turns) {
            const auto little = std::to_underlying(orientation) % 2 == 0;
            const auto block = tiff(std::to_underlying(orientation), little);
            const auto file = with_segment(*upright, 0xe1, exif(block));

            const auto decoder = media::basic_image_decoder<media::jpeg>::make(file);
            ASSERT_TRUE(decoder) << decoder.error();
            EXPECT_EQ(decoder->metadata().orientation, orientation);
            EXPECT_TRUE(std::ranges::equal(decoder->metadata().exif, std::as_bytes(std::span{block})));

            const auto turned = media::image::decode<media::jpeg>(file);
            ASSERT_TRUE(turned) << turned.error();
            EXPECT_EQ(turned->width(), width * 8);
            EXPECT_EQ(block_values(*turned), values) << static_cast<int>(orientation);

            const auto kept = media::image::decode<media::jpeg>(file, {.orient = false});
            ASSERT_TRUE(kept) << kept.error();
            EXPECT_EQ(block_values(*kept), turns[0].values);
        }

        auto malformed = std::vector<std::vector<std::uint8_t>>{};
        for (const auto& [offset, value] : std::to_array<std::pair<std::size_t, std::uint8_t>>({
                 {3, 43},
                 {4, 0xff},
                 {9, 0},
                 {11, 0x13},
                 {13, 4},
                 {17, 2},
                 {19, 9},
             })) {
            malformed.emplace_back(tiff(6, false));
            malformed.back()[offset] = value;
        }
        malformed.emplace_back(tiff(6, false));
        malformed.back()[8] = 0xff;
        malformed.back()[10] = 0x01;
        malformed.back()[11] = 0x00;
        malformed.push_back(tiff(6, true) | std::views::take(12) | std::ranges::to<std::vector>());
        malformed.push_back({'M', 'M'});
        malformed.emplace_back();

        for (const auto& block : malformed) {
            const auto decoder = media::jpeg::open(with_segment(*upright, 0xe1, exif(block)), {});
            ASSERT_TRUE(decoder) << decoder.error();
            EXPECT_EQ(decoder->metadata().orientation, media::orientation::upright);
            EXPECT_EQ(decoder->metadata().exif.size(), block.size());
        }

        auto profiled = gradient(pixel_format::rgb8);
        auto profile = std::vector<std::byte>(70000);
        for (auto i = 0uz; i < profile.size(); i++) {
            profile[i] = static_cast<std::byte>(i * 7);
        }
        profiled.icc(profile);
        const auto path = scratch() / "profiled.jpg";
        ASSERT_TRUE(profiled.save<media::jpeg>(path));

        const auto loaded = media::image::load<media::jpeg>(path);
        ASSERT_TRUE(loaded) << loaded.error();
        EXPECT_TRUE(std::ranges::equal(loaded->icc(), profile));
        EXPECT_EQ(loaded->color(), (media::color_space{.primaries = media::primaries::unspecified,
                                                       .transfer = media::transfer::unspecified}));

        const auto plain = media::jpeg::open(*upright, {});
        ASSERT_TRUE(plain) << plain.error();
        EXPECT_EQ(plain->info().color, media::srgb);
        EXPECT_TRUE(plain->metadata().icc.empty());
        EXPECT_TRUE(plain->metadata().exif.empty());
    }
} // namespace rei::media::tests
