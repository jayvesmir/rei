#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "gtest/gtest.h"

#include "rei/core/tests.hpp"
#include "rei/gpu/tests/shaders/planes.hpp"
#include "rei/gpu/tests/support.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/gpu/vk/raw.hpp"

namespace rei::gpu::tests {
    namespace {
        constexpr auto transfers = vk::image_usage::transfer_src | vk::image_usage::transfer_dst;
    } // namespace

    TEST_F(vulkan, the_planes_of_an_nv12_image_are_uploaded_sampled_copied_and_read_back_byte_for_byte) {
        constexpr auto width = 16U;
        constexpr auto height = 8U;
        const auto queue = device().queue();

        auto expected = std::vector<std::uint8_t>(width * height * 3 / 2);
        for (auto i = 0uz; i < expected.size(); i++) {
            expected[i] = static_cast<std::uint8_t>((i * 7) + 3);
        }
        const auto luma = std::span{expected}.first(width * height);
        const auto chroma = std::span{expected}.subspan(width * height);

        auto frame = vk::image::make(device(), {
                                                   .format = vk::format::g8_b8r8_2plane_420_unorm,
                                                   .extent = {.width = width, .height = height},
                                                   .usage = vk::image_usage::sampled | transfers,
                                                   .name = "frame",
                                               });
        auto copy = vk::image::make(device(), {
                                                  .format = vk::format::g8_b8r8_2plane_420_unorm,
                                                  .extent = {.width = width, .height = height},
                                                  .usage = transfers,
                                                  .name = "copy",
                                              });
        auto samples = vk::buffer::make(device(), {
                                                      .size = expected.size() * sizeof(float),
                                                      .usage = vk::buffer_usage::storage_buffer,
                                                      .host = vk::host_access::read_write,
                                                      .name = "samples",
                                                  });
        auto readback = vk::buffer::make(device(), {
                                                       .size = expected.size(),
                                                       .usage = vk::buffer_usage::transfer_dst,
                                                       .host = vk::host_access::read_write,
                                                       .name = "readback",
                                                   });
        ASSERT_TRUE(frame) << frame.error();
        ASSERT_TRUE(copy) << copy.error();
        ASSERT_TRUE(samples) << samples.error();
        ASSERT_TRUE(readback) << readback.error();
        EXPECT_EQ(frame->view().handle(), VK_NULL_HANDLE);

        const auto luma_view = vk::image_view::make(*frame, {.plane = 0, .name = "luma"});
        const auto chroma_view = vk::image_view::make(*frame, {.plane = 1, .name = "chroma"});
        ASSERT_TRUE(luma_view) << luma_view.error();
        ASSERT_TRUE(chroma_view) << chroma_view.error();
        EXPECT_EQ(luma_view->format(), vk::format::r8_unorm);
        EXPECT_EQ(chroma_view->format(), vk::format::r8g8_unorm);
        EXPECT_EQ(chroma_view->extent().width, width / 2);
        EXPECT_EQ(chroma_view->extent().height, height / 2);

        const auto shader = shaders::planes::compute();
        ASSERT_TRUE(shader) << shader.error();
        const auto layout =
            vk::set_layout::make(device(), {.bindings = shaders::planes::set_0::bindings(), .pushed = true});
        ASSERT_TRUE(layout) << layout.error();
        const auto pipeline = vk::compute_pipeline::make(device(), {.shader = *shader, .sets = {*layout}});
        ASSERT_TRUE(pipeline) << pipeline.error();

        auto commands = queue.record("planes");
        commands.upload(*frame, std::as_bytes(luma), {.plane = 0});
        commands.upload(*frame, std::as_bytes(chroma), {.plane = 1});
        {
            auto pass = commands.compute();
            pass.bind(*pipeline);
            pass.push_descriptors(
                shaders::planes::set_0{.luma = *luma_view, .chroma = *chroma_view, .samples = *samples});
            pass.dispatch(width, height);
        }
        commands.copy(*frame, *copy);
        commands.copy(*copy, *readback, {.plane = 0});
        commands.copy(*copy, *readback, {.plane = 1, .buffer_offset = luma.size()});

        const auto ticket = queue.submit(std::move(commands));
        ASSERT_TRUE(ticket) << ticket.error();
        ASSERT_TRUE(device().wait(*ticket));

        auto copied = std::vector<std::uint8_t>(expected.size());
        ASSERT_TRUE(readback->read(std::as_writable_bytes(std::span{copied})));
        EXPECT_EQ(copied, expected);

        const auto sampled = read<float>(*samples) | std::views::transform([](float value) -> std::uint8_t {
                                 return static_cast<std::uint8_t>(std::lround(value * 255.0f));
                             }) |
                             std::ranges::to<std::vector>();
        EXPECT_EQ(sampled, expected);

        EXPECT_EQ(take_trace(),
                  (std::vector<std::string>{
                      "planes: upload frame: staging buffer, 128 bytes",
                      "planes: upload frame: barrier frame: shader_read → transfer_dst",
                      "planes: upload frame: copy staging → frame plane 0",
                      "planes: upload frame: staging buffer, 64 bytes",
                      "planes: upload frame: barrier frame: transfer_dst → transfer_dst (folded)",
                      "planes: upload frame: copy staging → frame plane 1",
                      "planes: compute: barrier frame: transfer_dst → shader_read; memory: "
                      "earlier work → compute",
                      "planes: copy frame → copy: barrier memory: compute writes → later work; "
                      "frame: shader_read → transfer_src; copy: transfer_src → transfer_dst, "
                      "discard",
                      "planes: copy copy → readback: barrier frame: transfer_src → shader_read; "
                      "copy: transfer_dst → transfer_src; readback: home → transfer_dst",
                      "planes: copy copy → readback: barrier readback: transfer_dst → "
                      "transfer_dst (folded)",
                      "planes: end: barrier readback: transfer_dst → home",
                      "submit planes: first use: frame undefined → shader_read, copy undefined → "
                      "transfer_src; ticket 1",
                      "collect: freed staging, staging",
                  }));
    }

    TEST_F(vulkan, the_planes_of_a_p010_image_hold_ten_bit_words_and_views_in_r16_sample_them_as_stored) {
        constexpr auto width = 8U;
        constexpr auto height = 4U;
        const auto format = vk::format::g10x6_b10x6r10x6_2plane_420_unorm_3pack16;
        const auto queue = device().queue();

        auto properties = VkFormatProperties{};
        instance().raw().vkGetPhysicalDeviceFormatProperties(device().physical().handle,
                                                             static_cast<VkFormat>(format), &properties);
        constexpr auto needed = VkFormatFeatureFlags{
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
                VK_FORMAT_FEATURE_TRANSFER_DST_BIT,
        };
        if ((properties.optimalTilingFeatures & needed) != needed) {
            GTEST_SKIP() << "the device has no sampled P010 images";
        }

        auto expected = std::vector<std::uint16_t>(width * height * 3 / 2);
        for (auto i = 0uz; i < expected.size(); i++) {
            expected[i] = static_cast<std::uint16_t>(((i * 37) % 1024) << 6);
        }
        const auto luma = std::span{expected}.first(width * height);
        const auto chroma = std::span{expected}.subspan(width * height);

        auto frame = vk::image::make(device(), {
                                                   .format = format,
                                                   .extent = {.width = width, .height = height},
                                                   .usage = vk::image_usage::sampled | transfers,
                                                   .name = "deep",
                                               });
        auto readback = vk::buffer::make(device(), {
                                                       .size = expected.size() * sizeof(std::uint16_t),
                                                       .usage = vk::buffer_usage::transfer_dst,
                                                       .host = vk::host_access::read_write,
                                                       .name = "readback",
                                                   });
        auto samples = vk::buffer::make(device(), {
                                                      .size = expected.size() * sizeof(float),
                                                      .usage = vk::buffer_usage::storage_buffer,
                                                      .host = vk::host_access::read_write,
                                                      .name = "samples",
                                                  });
        ASSERT_TRUE(frame) << frame.error();
        ASSERT_TRUE(readback) << readback.error();
        ASSERT_TRUE(samples) << samples.error();

        const auto luma_view = vk::image_view::make(*frame, {.plane = 0});
        const auto chroma_view = vk::image_view::make(*frame, {.plane = 1});
        const auto luma_words = vk::image_view::make(*frame, {.plane = 0, .format = vk::format::r16_unorm});
        const auto chroma_words =
            vk::image_view::make(*frame, {.plane = 1, .format = vk::format::r16g16_unorm});
        ASSERT_TRUE(luma_view) << luma_view.error();
        ASSERT_TRUE(chroma_view) << chroma_view.error();
        ASSERT_TRUE(luma_words) << luma_words.error();
        ASSERT_TRUE(chroma_words) << chroma_words.error();
        EXPECT_EQ(luma_view->format(), vk::format::r10x6_unorm_pack16);
        EXPECT_EQ(chroma_view->format(), vk::format::r10x6g10x6_unorm_2pack16);
        EXPECT_EQ(luma_words->format(), vk::format::r16_unorm);
        EXPECT_EQ(chroma_words->format(), vk::format::r16g16_unorm);
        EXPECT_EQ(chroma_words->extent().width, width / 2);
        EXPECT_EQ(chroma_words->extent().height, height / 2);

        const auto shader = shaders::planes::compute();
        ASSERT_TRUE(shader) << shader.error();
        const auto layout =
            vk::set_layout::make(device(), {.bindings = shaders::planes::set_0::bindings(), .pushed = true});
        ASSERT_TRUE(layout) << layout.error();
        const auto pipeline = vk::compute_pipeline::make(device(), {.shader = *shader, .sets = {*layout}});
        ASSERT_TRUE(pipeline) << pipeline.error();

        auto commands = queue.record("deep");
        commands.upload(*frame, std::as_bytes(chroma), {.plane = 1});
        commands.upload(*frame, std::as_bytes(luma), {.plane = 0});
        commands.copy(*frame, *readback, {.plane = 0});
        commands.copy(*frame, *readback, {.plane = 1, .buffer_offset = luma.size_bytes()});
        {
            auto pass = commands.compute();
            pass.bind(*pipeline);
            pass.push_descriptors(
                shaders::planes::set_0{.luma = *luma_words, .chroma = *chroma_words, .samples = *samples});
            pass.dispatch(width, height);
        }

        const auto ticket = queue.submit(std::move(commands));
        ASSERT_TRUE(ticket) << ticket.error();
        ASSERT_TRUE(device().wait(*ticket));
        EXPECT_EQ(read<std::uint16_t>(*readback), expected);

        const auto sampled = read<float>(*samples) | std::views::transform([](float value) -> std::uint16_t {
                                 return static_cast<std::uint16_t>(std::lround(value * 65535.0f));
                             }) |
                             std::ranges::to<std::vector>();
        EXPECT_EQ(sampled, expected);
    }

    TEST_F(vulkan, a_plane_that_isnt_there_and_a_multi_planar_image_read_whole_are_refused_with_names) {
        auto frame = vk::image::make(device(), {
                                                   .format = vk::format::g8_b8r8_2plane_420_unorm,
                                                   .extent = {.width = 8, .height = 4},
                                                   .usage = vk::image_usage::sampled | transfers,
                                                   .name = "frame",
                                               });
        auto raw = vk::image::make(device(), {
                                                 .format = vk::format::g8_b8r8_2plane_420_unorm,
                                                 .extent = {.width = 8, .height = 4},
                                                 .usage = transfers,
                                                 .name = "raw",
                                             });
        auto texture = vk::image::make(device(), {
                                                     .format = vk::format::r8g8b8a8_unorm,
                                                     .extent = {.width = 4, .height = 4},
                                                     .usage = vk::image_usage::sampled | transfers,
                                                     .name = "texture",
                                                 });
        auto samples = vk::buffer::make(
            device(), {.size = 64, .usage = vk::buffer_usage::storage_buffer, .name = "samples"});
        ASSERT_TRUE(frame) << frame.error();
        ASSERT_TRUE(raw) << raw.error();
        ASSERT_TRUE(texture) << texture.error();
        ASSERT_TRUE(samples) << samples.error();

        EXPECT_TRUE(
            has_error(vk::image::make(device(),
                                      {
                                          .format = vk::format::g8_b8r8_2plane_420_unorm,
                                          .extent = {.width = 15, .height = 4},
                                          .usage = vk::image_usage::sampled,
                                          .name = "odd",
                                      }),
                      vk::error_code::invalid_argument,
                      "image 'odd': plane 1 of g8_b8r8_2plane_420_unorm needs a width that is a multiple "
                      "of 2 and a height that is a multiple of 2, and the extent is 15x4"));
        EXPECT_TRUE(has_error(vk::image_view::make(*frame, {.plane = 2, .name = "third"}),
                              vk::error_code::invalid_argument,
                              "image view 'third': there is no plane 2 in image 'frame', whose format "
                              "g8_b8r8_2plane_420_unorm has 2"));
        EXPECT_TRUE(has_error(vk::image_view::make(*texture, {.plane = 1, .name = "second"}),
                              vk::error_code::invalid_argument,
                              "image view 'second': there is no plane 1 in image 'texture', whose format "
                              "r8g8b8a8_unorm has 1"));
        EXPECT_TRUE(
            has_error(vk::image_view::make(*frame, {.name = "whole"}), vk::error_code::invalid_argument,
                      "image view 'whole': shaders read image 'frame' one plane at a time, so view one "
                      "of its 2 planes"));
        EXPECT_TRUE(has_error(vk::image_view::make(*raw, {.plane = 0, .name = "luma"}),
                              vk::error_code::invalid_argument,
                              "image view 'luma': a plane is viewed for shaders, and image 'raw' has neither "
                              "the sampled nor the storage usage"));

        const auto first = vk::image_view::make(*texture, {.plane = 0});
        ASSERT_TRUE(first) << first.error();
        EXPECT_EQ(first->format(), vk::format::r8g8b8a8_unorm);
        const auto same = vk::image_view::make(*texture, {.format = vk::format::r8g8b8a8_unorm});
        ASSERT_TRUE(same) << same.error();

        EXPECT_TRUE(
            has_error(vk::image_view::make(*texture, {.format = vk::format::r8g8b8a8_srgb, .name = "srgb"}),
                      vk::error_code::invalid_argument,
                      "image view 'srgb': a view of image 'texture' in r8g8b8a8_srgb needs an image made "
                      "mutable in format, and rei makes only multi-planar images that shaders read "
                      "mutable"));
        EXPECT_TRUE(has_error(
            vk::image_view::make(*frame, {.plane = 0, .format = vk::format::r16_unorm, .name = "wide"}),
            vk::error_code::invalid_argument,
            "image view 'wide': r16_unorm (16-bit) isn't compatible with r8_unorm (8-bit), the format of "
            "plane 0 "
            "of image 'frame'"));
        const auto paired = vk::image_view::make(*frame, {.plane = 1, .format = vk::format::r16_unorm});
        ASSERT_TRUE(paired) << paired.error();
        EXPECT_EQ(paired->format(), vk::format::r16_unorm);

        EXPECT_TRUE(misuse([&](vk::commands& commands)
                               -> void { commands.upload(*frame, std::vector<std::byte>(16), {.plane = 2}); },
                           "upload into image 'frame': plane 2 isn't in it, g8_b8r8_2plane_420_unorm has 2"));
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                commands.upload(*frame, std::vector<std::byte>(32), {.plane = 1});
            },
            "upload into image 'frame': 32 bytes given, and mip 0 plane 1 of r8g8_unorm 4x2x1 holds 16"));
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                commands.upload(*texture, std::vector<std::byte>(64), {.plane = 1});
            },
            "upload into image 'texture': plane 1 isn't in it, r8g8b8a8_unorm has 1"));

        const auto chroma = vk::image_view::make(*frame, {.plane = 1});
        const auto shader = shaders::planes::compute();
        ASSERT_TRUE(chroma) << chroma.error();
        ASSERT_TRUE(shader) << shader.error();
        const auto layout =
            vk::set_layout::make(device(), {.bindings = shaders::planes::set_0::bindings(), .pushed = true});
        ASSERT_TRUE(layout) << layout.error();
        const auto pipeline = vk::compute_pipeline::make(device(), {.shader = *shader, .sets = {*layout}});
        ASSERT_TRUE(pipeline) << pipeline.error();

        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                auto pass = commands.compute();
                pass.bind(*pipeline);
                pass.push_descriptors(
                    shaders::planes::set_0{.luma = frame->view(), .chroma = *chroma, .samples = *samples});
            },
            "binding 0: shaders read image 'frame' one plane at a time, so write a view of one of its "
            "planes"));
    }
} // namespace rei::gpu::tests
