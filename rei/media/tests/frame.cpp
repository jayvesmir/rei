#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/yuv.hpp"
#include "rei/media/tests/clips.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/video/core.hpp"

namespace rei::media::tests {
    namespace {
        auto store(std::span<std::byte> bytes, std::size_t index, std::uint32_t value, bool wide) -> void {
            if (!wide) {
                bytes[index] = static_cast<std::byte>(value);
                return;
            }

            bytes[index * 2] = static_cast<std::byte>(value & 0xff);
            bytes[(index * 2) + 1] = static_cast<std::byte>(value >> 8);
        }
    } // namespace

    TEST(media_frame, lays_out_luma_and_interleaved_chroma_and_refuses_frames_that_hold_nothing) {
        auto odd = media::frame::make({.width = 5, .height = 3, .format = media::frame_format::nv12}, 7,
                                      media::orientation::rotated_90);
        ASSERT_TRUE(odd) << odd.error();
        EXPECT_EQ(odd->time(), 7);
        EXPECT_EQ(odd->orientation(), media::orientation::rotated_90);
        EXPECT_EQ(odd->luma().stride, 5U);
        EXPECT_EQ(odd->luma().data.size(), 15U);
        EXPECT_EQ(odd->chroma().stride, 6U);
        EXPECT_EQ(odd->chroma().data.size(), 12U);
        EXPECT_EQ(odd->bytes().size(), 27U);

        auto deep = media::frame::make({.width = 5, .height = 3, .format = media::frame_format::p010});
        ASSERT_TRUE(deep) << deep.error();
        EXPECT_EQ(deep->luma().stride, 10U);
        EXPECT_EQ(deep->chroma().stride, 12U);
        EXPECT_EQ(deep->bytes().size(), 54U);
        EXPECT_EQ(deep->orientation(), media::orientation::upright);

        EXPECT_TRUE(has_error(media::frame::make({.width = 0, .height = 3}),
                              media::error_code::invalid_argument, "a frame of 0x3 pixels holds nothing"));

        auto image = odd->to_image(media::pixel_format::rgba8);
        ASSERT_TRUE(image) << image.error();
        EXPECT_EQ(image->width(), 5U) << "a turned frame converts as it is stored";
        auto narrow = media::image::make({.width = 4, .height = 3});
        ASSERT_TRUE(narrow) << narrow.error();
        EXPECT_TRUE(has_error(media::convert(*odd, narrow->pixels()), media::error_code::invalid_argument,
                              "the frame is 5x3 and the destination 4x3"));

        const auto taken = std::move(*odd);
        EXPECT_EQ(taken.luma().data.size(), 15U);
        EXPECT_EQ(taken.orientation(), media::orientation::rotated_90);
        EXPECT_EQ(odd->orientation(), media::orientation::upright);
        const auto copied = taken;
        EXPECT_EQ(copied.orientation(), media::orientation::rotated_90);
        auto turned = media::frame::make({.width = 2, .height = 2}, 0, media::orientation::rotated_270);
        auto assigned = media::frame::make({.width = 2, .height = 2});
        ASSERT_TRUE(turned && assigned);
        *assigned = std::move(*turned);
        EXPECT_EQ(assigned->orientation(), media::orientation::rotated_270);
        EXPECT_EQ(turned->orientation(), media::orientation::upright);
        EXPECT_TRUE(odd->luma().data.empty() && odd->chroma().data.empty());
        EXPECT_TRUE(has_error(media::convert(*odd, image->pixels()), media::error_code::invalid_argument,
                              "the frame holds nothing"));
    }

    TEST(media_frame, converts_interleaved_high_bit_samples_exactly_as_the_planar_converter_does) {
        constexpr auto width = 7U;
        constexpr auto height = 5U;
        constexpr auto chroma_width = (width + 1) / 2;
        constexpr auto chroma_height = (height + 1) / 2;

        const auto cases = std::to_array<std::tuple<media::matrix, media::range, media::pixel_format>>({
            {media::matrix::bt709, media::range::limited, media::pixel_format::rgba8},
            {media::matrix::unspecified, media::range::full, media::pixel_format::rgb16},
            {media::matrix::bt2020, media::range::limited, media::pixel_format::bgra8},
        });

        for (const auto depth : {std::uint8_t{8}, std::uint8_t{10}}) {
            const auto wide = depth > 8;
            const auto sample = wide ? 2uz : 1uz;
            const auto top = (1U << depth) - 1;

            auto luma = std::vector<std::byte>(width * height * sample);
            auto blue = std::vector<std::byte>(chroma_width * chroma_height * sample);
            auto red = std::vector<std::byte>(blue.size());
            for (auto i = 0uz; i < width * height; i++) {
                store(luma, i, static_cast<std::uint32_t>((i * 37) + 11) % (top + 1), wide);
            }
            for (auto i = 0uz; i < chroma_width * chroma_height; i++) {
                store(blue, i, static_cast<std::uint32_t>((i * 53) + 200) % (top + 1), wide);
                store(red, i, static_cast<std::uint32_t>((i * 71) + 31) % (top + 1), wide);
            }

            for (auto index = 0uz; index < cases.size(); index++) {
                const auto& [matrix, range, format] = cases[index];
                auto frame = media::frame::make({
                    .width = width,
                    .height = height,
                    .format = wide ? media::frame_format::p010 : media::frame_format::nv12,
                    .matrix = matrix,
                    .range = range,
                });
                ASSERT_TRUE(frame) << frame.error();

                const auto shift = wide ? 6U : 0U;
                const auto read = [&](std::span<const std::byte> plane, std::size_t index) -> std::uint32_t {
                    return wide ? std::to_integer<std::uint32_t>(plane[index * 2]) |
                                      (std::to_integer<std::uint32_t>(plane[(index * 2) + 1]) << 8)
                                : std::to_integer<std::uint32_t>(plane[index]);
                };
                const auto bytes = frame->bytes();
                for (auto i = 0uz; i < width * height; i++) {
                    store(bytes, i, read(luma, i) << shift, wide);
                }
                const auto interleaved = bytes.subspan(frame->luma().data.size());
                for (auto i = 0uz; i < chroma_width * chroma_height; i++) {
                    store(interleaved, i * 2, read(blue, i) << shift, wide);
                    store(interleaved, (i * 2) + 1, read(red, i) << shift, wide);
                }

                auto planar_matrix = yuv::matrix::bt601;
                if (matrix == media::matrix::bt709) {
                    planar_matrix = yuv::matrix::bt709;
                } else if (matrix == media::matrix::bt2020) {
                    planar_matrix = yuv::matrix::bt2020;
                }

                auto expected = media::image::make({.width = width, .height = height, .format = format});
                ASSERT_TRUE(expected) << expected.error();
                yuv::convert(
                    {
                        .width = width,
                        .height = height,
                        .depth = depth,
                        .layout = yuv::layout::yuv420,
                        .matrix = planar_matrix,
                        .full_range = range == media::range::full,
                        .y = {.data = luma, .stride = width * sample},
                        .u = {.data = blue, .stride = chroma_width * sample},
                        .v = {.data = red, .stride = chroma_width * sample},
                        .across = yuv::siting::on_first,
                    },
                    expected->pixels());

                const auto converted = frame->to_image(format);
                ASSERT_TRUE(converted) << converted.error();
                EXPECT_TRUE(std::ranges::equal(converted->bytes(), expected->bytes()))
                    << std::uint32_t{depth} << " bits, case " << index;
            }
        }
    }

    TEST(media_frame, converts_its_chroma_from_where_its_siting_says_it_sits_and_an_unspecified_one_as_left) {
        for (const auto [width, height] :
             std::to_array<std::pair<std::uint32_t, std::uint32_t>>({{16, 8}, {7, 5}})) {
            for (const auto deep : {false, true}) {
                const auto top = deep ? 1023U : 255U;
                for (const auto siting : {
                         media::chroma_siting::left,
                         media::chroma_siting::center,
                         media::chroma_siting::top_left,
                         media::chroma_siting::top,
                         media::chroma_siting::bottom_left,
                         media::chroma_siting::bottom,
                         media::chroma_siting::unspecified,
                     }) {
                    SCOPED_TRACE(std::format("{}x{}, {} bits, siting {}", width, height, deep ? 10 : 8,
                                             std::to_underlying(siting)));
                    auto frame = media::frame::make({
                        .width = width,
                        .height = height,
                        .format = deep ? media::frame_format::p010 : media::frame_format::nv12,
                        .matrix = media::matrix::bt709,
                        .siting = siting,
                    });
                    ASSERT_TRUE(frame) << frame.error();
                    const auto bytes = frame->bytes();
                    const auto luma_samples = frame->luma().data.size() / (deep ? 2 : 1);
                    for (auto i = 0uz; i < bytes.size() / (deep ? 2 : 1); i++) {
                        const auto value = i < luma_samples ? ((i * 37) + 11) % (top + 1)
                                                            : ((i * 149) + ((i % 2) * 400)) % (top + 1);
                        store(bytes, i, static_cast<std::uint32_t>(value) << (deep ? 6U : 0U), deep);
                    }

                    const auto converted =
                        frame->to_image(deep ? media::pixel_format::rgba16 : media::pixel_format::rgba8);
                    ASSERT_TRUE(converted) << converted.error();
                    EXPECT_LE(deviation(converted->bytes(), sited_rgba(*frame, siting), deep), 1);
                    if (siting != media::chroma_siting::center) {
                        EXPECT_GT(deviation(converted->bytes(),
                                            sited_rgba(*frame, media::chroma_siting::center), deep),
                                  1)
                            << "the planes tell this siting from centred";
                    }
                }
            }
        }
    }
} // namespace rei::media::tests
