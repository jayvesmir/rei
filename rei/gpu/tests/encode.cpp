#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/gpu/tests/shaders/picture.hpp"
#include "rei/gpu/tests/shaders/stores.hpp"
#include "rei/gpu/tests/support.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/gpu/vk/raw.hpp"

namespace rei::gpu::tests {
    namespace {
        struct av1_encoding {
            VkVideoEncodeAV1ProfileInfoKHR codec{
                .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PROFILE_INFO_KHR,
                .stdProfile = STD_VIDEO_AV1_PROFILE_MAIN,
            };
            VkVideoProfileInfoKHR profile{
                .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
                .pNext = &codec,
                .videoCodecOperation = VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR,
                .chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
                .lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
                .chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
            };
            VkVideoProfileListInfoKHR list{
                .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR,
                .profileCount = 1,
                .pProfiles = &profile,
            };

            av1_encoding() = default;
            av1_encoding(const av1_encoding& other) = delete;
            auto operator=(const av1_encoding& other) -> av1_encoding& = delete;
        };

        constexpr auto input_usage = vk::image_usage::video_encode_src | vk::image_usage::color_attachment |
                                     vk::image_usage::storage | vk::image_usage::transfer_src |
                                     vk::image_usage::transfer_dst;

        template <typename LumaType, typename ChromaType>
        auto picture_bytes(std::uint32_t width, std::uint32_t height, const LumaType& luma,
                           const ChromaType& chroma) -> std::vector<std::uint8_t> {
            auto bytes = std::vector<std::uint8_t>{};
            for (auto row = 0U; row < height; row++) {
                for (auto column = 0U; column < width; column++) {
                    bytes.push_back(static_cast<std::uint8_t>(luma(column, row)));
                }
            }
            for (auto row = 0U; row < height / 2; row++) {
                for (auto column = 0U; column < width / 2; column++) {
                    const auto [blue, red] = chroma(column, row);
                    bytes.push_back(static_cast<std::uint8_t>(blue));
                    bytes.push_back(static_cast<std::uint8_t>(red));
                }
            }

            return bytes;
        }
    } // namespace

    TEST_F(vulkan, a_device_asked_for_video_encoding_is_made_and_says_whether_it_has_a_queue_for_it) {
        const auto made = vk::device::make(instance(), {.video_encode = true, .name = "encoding"});
        ASSERT_TRUE(made) << made.error();

        const auto& raw = instance().raw();
        const VkPhysicalDevice physical = made->physical().handle;
        auto count = std::uint32_t{};
        raw.vkGetPhysicalDeviceQueueFamilyProperties2(physical, &count, nullptr);
        auto videos = std::vector<VkQueueFamilyVideoPropertiesKHR>(
            count, {.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR});
        auto families = std::vector<VkQueueFamilyProperties2>(
            count, {.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2});
        for (auto i = 0uz; i < families.size(); i++) {
            families[i].pNext = &videos[i];
        }
        raw.vkGetPhysicalDeviceQueueFamilyProperties2(physical, &count, families.data());
        raw.vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr);
        auto extensions = std::vector<VkExtensionProperties>(count);
        raw.vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data());

        auto operations = VkVideoCodecOperationFlagsKHR{};
        for (const auto& [family, video] : std::views::zip(families, videos)) {
            if ((family.queueFamilyProperties.queueFlags & VK_QUEUE_VIDEO_ENCODE_BIT_KHR) != 0) {
                operations |= video.videoCodecOperations;
            }
        }
        const auto codecs = std::to_array<std::pair<std::string_view, VkVideoCodecOperationFlagsKHR>>({
            {VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME, VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR},
            {VK_KHR_VIDEO_ENCODE_H264_EXTENSION_NAME, VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR},
            {VK_KHR_VIDEO_ENCODE_H265_EXTENSION_NAME, VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR},
        });
        const auto offered = [&](std::string_view name, VkVideoCodecOperationFlagsKHR operation) -> bool {
            return (operations & operation) != 0 &&
                   std::ranges::contains(extensions, name,
                                         [](const VkExtensionProperties& extension) -> std::string_view {
                                             return extension.extensionName;
                                         });
        };
        const auto encodes = std::ranges::any_of(
            codecs, [&](const auto& codec) -> bool { return offered(codec.first, codec.second); });

        const auto encoding = made->video_encode_queue();
        EXPECT_EQ(encoding.has_value(), encodes) << "the device has a family that encodes a codec it offers";
        EXPECT_EQ(encoding.has_value(), made->has_extension(VK_KHR_VIDEO_ENCODE_QUEUE_EXTENSION_NAME));
        for (const auto& [name, operation] : codecs) {
            EXPECT_EQ(made->has_extension(name), encoding && offered(name, operation)) << name;
        }
        EXPECT_EQ(encoding.has_value(), made->has_extension(VK_KHR_VIDEO_QUEUE_EXTENSION_NAME));
        EXPECT_EQ(made->has(vk::feature::video_encode_av1_khr),
                  made->has_extension(VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME));
        EXPECT_FALSE(made->video_decode_queue());
        EXPECT_FALSE(made->has_extension(VK_KHR_VIDEO_DECODE_QUEUE_EXTENSION_NAME));
        EXPECT_FALSE(device().video_encode_queue());

        const auto queues = encoding && encoding->family() != made->queue().family() ? 2U : 1U;
        const auto beyond = vk::ticket{.queue = queues, .value = 1};
        EXPECT_TRUE(has_error(made->wait(beyond), vk::error_code::invalid_argument,
                              std::format("wait for {}, which was never issued",
                                          queues == 2 ? "ticket 1 on queue 2" : "ticket 1 on queue 1")));

        if (!encoding) {
            return;
        }

        const auto encoded = encoding->submit(encoding->record("encode"));
        ASSERT_TRUE(encoded) << encoded.error();
        ASSERT_TRUE(made->wait(*encoded));
        EXPECT_EQ(encoded->queue, queues - 1);
        EXPECT_EQ(take_trace(), std::vector<std::string>{std::format(
                                    "submit encode: {}", queues == 2 ? "ticket 1 on queue 1" : "ticket 1")});
    }

    TEST_F(vulkan,
           video_encode_usages_need_a_video_encode_queue_and_encode_accesses_stay_off_the_graphics_queue) {
        const auto profiles =
            VkVideoProfileListInfoKHR{.sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR};

        EXPECT_TRUE(has_error(vk::image::make(device(),
                                              {
                                                  .format = vk::format::g8_b8r8_2plane_420_unorm,
                                                  .extent = {.width = 64, .height = 64},
                                                  .usage = input_usage,
                                                  .video_profiles = profiles,
                                                  .name = "picture",
                                              }),
                              vk::error_code::missing_extension,
                              std::format("image 'picture': a video usage needs a device with a video encode "
                                          "queue, and '{}' was made without one",
                                          device().physical().name)));
        EXPECT_TRUE(has_error(vk::buffer::make(device(),
                                               {
                                                   .size = 1024,
                                                   .usage = vk::buffer_usage::video_encode_dst,
                                                   .host = vk::host_access::read_write,
                                                   .video_profiles = profiles,
                                                   .name = "bitstream",
                                               }),
                              vk::error_code::missing_extension,
                              "buffer 'bitstream': a video usage needs a device with a video encode queue"));
        EXPECT_TRUE(has_error(vk::image::make(device(),
                                              {
                                                  .format = vk::format::r8g8b8a8_unorm,
                                                  .extent = {.width = 4, .height = 4},
                                                  .usage = vk::image_usage::sampled,
                                                  .home = vk::access::video_encode_src,
                                                  .name = "misplaced",
                                              }),
                              vk::error_code::invalid_argument,
                              "image 'misplaced': home video_encode_src needs the video_encode_src usage"));
        const auto unencoded =
            vk::image::make(device(), {
                                          .format = vk::format::g8_b8r8_2plane_420_unorm,
                                          .extent = {.width = 64, .height = 64},
                                          .usage = vk::image_usage::storage | vk::image_usage::transfer_dst,
                                          .name = "unencoded",
                                      });
        EXPECT_TRUE(unencoded ||
                    has_error(unencoded, vk::error_code::invalid_argument,
                              std::format("image 'unencoded': '{}' doesn't support g8_b8r8_2plane_420_unorm "
                                          "images with this usage",
                                          device().physical().name)))
            << "a multi-planar image written by passes without an encode usage is made only where the driver "
               "has such images";

        const auto texture = vk::image::make(device(), {
                                                           .format = vk::format::r8g8b8a8_unorm,
                                                           .extent = {.width = 4, .height = 4},
                                                           .usage = vk::image_usage::sampled,
                                                           .name = "texture",
                                                       });
        ASSERT_TRUE(texture) << texture.error();
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                commands.barrier({{.target = *texture,
                                   .from = vk::access::shader_read,
                                   .to = vk::access::video_encode_src}});
            },
            "barrier: texture can't go shader_read → video_encode_src on the graphics queue"));
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                commands.barrier({{.target = *texture,
                                   .from = vk::access::video_encode_dpb,
                                   .to = vk::access::shader_read}});
            },
            "barrier: texture can't go video_encode_dpb → shader_read on the graphics queue"));
    }

    TEST_F(vulkan, the_planes_of_input_pictures_are_written_by_two_render_passes_and_by_one_compute_pass) {
        const auto made = vk::device::make(instance(), {.video_encode = true, .name = "encoding"});
        ASSERT_TRUE(made) << made.error();

        if (!made->video_encode_queue() || !made->has_extension(VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME)) {
            GTEST_SKIP() << "the device has no video encode queue for AV1";
        }

        constexpr auto width = 64U;
        constexpr auto height = 32U;
        constexpr auto size = width * height * 3 / 2;
        const auto queue = made->queue();
        const auto profiles = av1_encoding{};

        EXPECT_TRUE(has_error(vk::image::make(*made,
                                              {
                                                  .format = vk::format::g8_b8r8_2plane_420_unorm,
                                                  .extent = {.width = width, .height = height},
                                                  .usage = input_usage,
                                                  .name = "unprofiled",
                                              }),
                              vk::error_code::invalid_argument,
                              "image 'unprofiled': a video usage needs video_profiles"));

        const auto rendered = vk::image::make(*made, {
                                                         .format = vk::format::g8_b8r8_2plane_420_unorm,
                                                         .extent = {.width = width, .height = height},
                                                         .usage = vk::image_usage::video_encode_src |
                                                                  vk::image_usage::color_attachment |
                                                                  vk::image_usage::transfer_src,
                                                         .home = vk::access::transfer_src,
                                                         .video_profiles = profiles.list,
                                                         .name = "rendered",
                                                     });
        const auto stored = vk::image::make(
            *made, {
                       .format = vk::format::g8_b8r8_2plane_420_unorm,
                       .extent = {.width = width, .height = height},
                       .usage = vk::image_usage::video_encode_src | vk::image_usage::storage |
                                vk::image_usage::color_attachment | vk::image_usage::transfer_src,
                       .video_profiles = profiles.list,
                       .name = "stored",
                   });
        ASSERT_TRUE(rendered) << rendered.error();
        ASSERT_TRUE(stored) << stored.error();
        EXPECT_EQ(stored->home(), vk::access::shader_write);

        const auto luma = vk::image_view::make(*rendered, {.plane = 0, .name = "luma"});
        const auto chroma = vk::image_view::make(*rendered, {.plane = 1, .name = "chroma"});
        const auto stored_luma = vk::image_view::make(*stored, {.plane = 0});
        const auto stored_chroma = vk::image_view::make(*stored, {.plane = 1});
        ASSERT_TRUE(luma) << luma.error();
        ASSERT_TRUE(chroma) << chroma.error();
        ASSERT_TRUE(stored_luma) << stored_luma.error();
        ASSERT_TRUE(stored_chroma) << stored_chroma.error();
        EXPECT_EQ(luma->format(), vk::format::r8_unorm);
        EXPECT_EQ(chroma->format(), vk::format::r8g8_unorm);
        EXPECT_EQ(chroma->extent().width, width / 2);
        EXPECT_EQ(chroma->extent().height, height / 2);

        const auto readback = vk::buffer::make(*made, {
                                                          .size = size * 2,
                                                          .usage = vk::buffer_usage::transfer_dst,
                                                          .host = vk::host_access::read_write,
                                                          .name = "readback",
                                                      });
        ASSERT_TRUE(readback) << readback.error();

        const auto vertex = shaders::picture::vertex();
        const auto fragment = shaders::picture::fragment();
        const auto stores = shaders::stores::compute();
        ASSERT_TRUE(vertex) << vertex.error();
        ASSERT_TRUE(fragment) << fragment.error();
        ASSERT_TRUE(stores) << stores.error();

        const auto luma_pipeline =
            vk::graphics_pipeline::make(*made, {
                                                   .vertex = *vertex,
                                                   .fragment = *fragment,
                                                   .color = {{.format = luma->format()}},
                                               });
        const auto chroma_pipeline =
            vk::graphics_pipeline::make(*made, {
                                                   .vertex = *vertex,
                                                   .fragment = *fragment,
                                                   .color = {{.format = chroma->format()}},
                                               });
        const auto layout =
            vk::set_layout::make(*made, {.bindings = shaders::stores::set_0::bindings(), .pushed = true});
        ASSERT_TRUE(luma_pipeline) << luma_pipeline.error();
        ASSERT_TRUE(chroma_pipeline) << chroma_pipeline.error();
        ASSERT_TRUE(layout) << layout.error();
        const auto storing = vk::compute_pipeline::make(*made, {.shader = *stores, .sets = {*layout}});
        ASSERT_TRUE(storing) << storing.error();

        auto commands = queue.record("planes");
        {
            auto pass = commands.render({.color = {{.target = *chroma}}, .name = "chroma"});
            pass.bind(*chroma_pipeline);
            pass.draw({.vertices = 3});
        }
        {
            auto pass = commands.render({.color = {{.target = *luma}}, .name = "luma"});
            pass.bind(*luma_pipeline);
            pass.draw({.vertices = 3});
        }
        {
            auto pass = commands.compute({.name = "stores"});
            pass.bind(*storing);
            pass.push_descriptors(shaders::stores::set_0{.luma = *stored_luma, .chroma = *stored_chroma});
            pass.dispatch(width / 8, height / 8);
        }
        commands.copy(*rendered, *readback, {.plane = 0});
        commands.copy(*rendered, *readback, {.plane = 1, .buffer_offset = width * height});
        commands.copy(*stored, *readback, {.plane = 0, .buffer_offset = size});
        commands.copy(*stored, *readback, {.plane = 1, .buffer_offset = size + (width * height)});

        const auto ticket = queue.submit(std::move(commands));
        ASSERT_TRUE(ticket) << ticket.error();
        ASSERT_TRUE(made->wait(*ticket));

        const auto drawn = picture_bytes(
            width, height,
            [](std::uint32_t column, std::uint32_t row) -> std::uint32_t {
                return (column * 7) + (row * 13) + 1;
            },
            [](std::uint32_t column, std::uint32_t row) -> std::pair<std::uint32_t, std::uint32_t> {
                return {(column * 7) + (row * 13) + 1, (column * 11) + (row * 5) + 3};
            });
        const auto written = picture_bytes(
            width, height,
            [](std::uint32_t column, std::uint32_t row) -> std::uint32_t {
                return (column * 3) + (row * 29) + 101;
            },
            [](std::uint32_t column, std::uint32_t row) -> std::pair<std::uint32_t, std::uint32_t> {
                return {(column * 17) + (row * 2) + 50, (column * 23) + (row * 19) + 77};
            });

        const auto copied = read<std::uint8_t>(*readback);
        EXPECT_TRUE(std::ranges::equal(std::span{copied}.first(size), drawn))
            << "the two render passes, chroma first";
        EXPECT_TRUE(std::ranges::equal(std::span{copied}.subspan(size), written)) << "the compute pass";
        EXPECT_EQ(
            take_trace(),
            (std::vector<std::string>{
                "planes: render chroma: barrier rendered: transfer_src → color_attachment",
                "planes: render luma: barrier rendered: color_attachment → color_attachment (folded)",
                "planes: compute stores: barrier rendered: color_attachment → transfer_src; memory: earlier "
                "work → compute",
                "planes: copy rendered → readback: barrier memory: compute writes → later work; readback: "
                "home → transfer_dst",
                "planes: copy rendered → readback: barrier readback: transfer_dst → transfer_dst (folded)",
                "planes: copy stored → readback: barrier readback: transfer_dst → transfer_dst (folded); "
                "stored: shader_write → transfer_src",
                "planes: copy stored → readback: barrier stored: transfer_src → transfer_src (folded); "
                "readback: transfer_dst → transfer_dst (folded)",
                "planes: end: barrier stored: transfer_src → shader_write; readback: transfer_dst → home",
                "submit planes: first use: rendered undefined → transfer_src, stored undefined → "
                "shader_write; ticket 1",
            }))
            << "one image's barriers around its plane targets, none of them discarding";

        const auto gamma =
            vk::image_view::make(*stored, {.plane = 0, .format = vk::format::r8_srgb, .name = "gamma"});
        ASSERT_TRUE(gamma) << "a plane viewed in a format without storage: " << gamma.error();
        EXPECT_TRUE(has_error(
            vk::image_view::make(*rendered, {.plane = 0, .format = vk::format::r8_uscaled, .name = "scaled"}),
            vk::error_code::invalid_argument,
            "image view 'scaled': r8_uscaled serves none of the usages image 'rendered' has for plane 0"));

        auto whole = queue.record("whole");
        whole.render({.color = {{.target = rendered->view()}}, .name = "whole"}).end();
        EXPECT_TRUE(
            has_error(queue.submit(std::move(whole)), vk::error_code::invalid_argument,
                      "render into image 'rendered' in render pass 'whole': a pass renders into image "
                      "'rendered' one plane at a time, so render into a view of one of its 2 planes"));
        const auto refused_views = std::to_array<
            std::pair<std::reference_wrapper<const vk::image_view>, std::string_view>>({
            {
                stored->view(),
                "binding 0: shaders read image 'stored' one plane at a time, so write a view of one of its "
                "planes",
            },
            {*gamma, "binding 0 is a storage_image, and image view 'gamma' in r8_srgb can't be one"},
        });
        for (const auto& [target, refusal] : refused_views) {
            auto storing_into = queue.record("storing");
            {
                auto pass = storing_into.compute();
                pass.bind(*storing);
                pass.push_descriptors(shaders::stores::set_0{.luma = target, .chroma = *stored_chroma});
            }
            EXPECT_TRUE(
                has_error(queue.submit(std::move(storing_into)), vk::error_code::invalid_argument, refusal));
        }
    }

    TEST_F(vulkan,
           an_input_picture_takes_a_copied_frame_to_the_video_encode_queue_and_back_with_its_contents) {
        const auto made = vk::device::make(instance(), {.video_encode = true, .name = "encoding"});
        ASSERT_TRUE(made) << made.error();

        const auto graphics = made->queue();
        const auto encoding = made->video_encode_queue();
        if (!encoding || !made->has_extension(VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME)) {
            GTEST_SKIP() << "the device has no video encode queue for AV1";
        }
        if (encoding->family() == graphics.family()) {
            GTEST_SKIP() << "the graphics queue encodes video itself";
        }

        constexpr auto width = 64U;
        constexpr auto height = 32U;
        constexpr auto size = width * height * 3 / 2;
        const auto profiles = av1_encoding{};

        auto copied = std::vector<std::uint8_t>(size);
        auto refilled = std::vector<std::uint8_t>(size);
        for (auto i = 0uz; i < size; i++) {
            copied[i] = static_cast<std::uint8_t>((i * 13) + 7);
            refilled[i] = static_cast<std::uint8_t>((i * 29) + 5);
        }

        const auto frame =
            vk::image::make(*made, {
                                       .format = vk::format::g8_b8r8_2plane_420_unorm,
                                       .extent = {.width = width, .height = height},
                                       .usage = vk::image_usage::transfer_src | vk::image_usage::transfer_dst,
                                       .name = "frame",
                                   });
        const auto picture = vk::image::make(*made, {
                                                        .format = vk::format::g8_b8r8_2plane_420_unorm,
                                                        .extent = {.width = width, .height = height},
                                                        .usage = input_usage,
                                                        .video_profiles = profiles.list,
                                                        .name = "picture",
                                                    });
        const auto readback = vk::buffer::make(*made, {
                                                          .size = size * 2,
                                                          .usage = vk::buffer_usage::transfer_dst,
                                                          .host = vk::host_access::read_write,
                                                          .name = "readback",
                                                      });
        ASSERT_TRUE(frame) << frame.error();
        ASSERT_TRUE(picture) << picture.error();
        ASSERT_TRUE(readback) << readback.error();

        const auto planes = std::span{copied};
        auto fill = graphics.record("fill");
        fill.upload(*frame, std::as_bytes(planes.first(width * height)), {.plane = 0});
        fill.upload(*frame, std::as_bytes(planes.subspan(width * height)), {.plane = 1});
        fill.claim(*picture);
        fill.copy(*frame, *picture);
        fill.release(*picture, *encoding);
        ASSERT_TRUE(graphics.submit(std::move(fill)))
            << "step 1, a frame copied into the picture, which is released to the video encode queue";

        auto encode = encoding->record("encode");
        encode.acquire(*picture);
        encode.barrier(
            {{.target = *picture, .from = vk::access::video_encode_src, .to = vk::access::video_encode_src}});
        encode.release(*picture, graphics);
        ASSERT_TRUE(encoding->submit(std::move(encode)))
            << "step 2, acquired and used on the video encode queue, then released back";

        auto reading = graphics.record("read");
        reading.acquire(*picture);
        reading.copy(*picture, *readback, {.plane = 0});
        reading.copy(*picture, *readback, {.plane = 1, .buffer_offset = width * height});
        ASSERT_TRUE(graphics.submit(std::move(reading))) << "step 3, acquired back and read";

        auto again = encoding->record("again");
        again.take(*picture);
        ASSERT_TRUE(encoding->submit(std::move(again))) << "step 4, taken to the video encode queue";

        const auto refills = std::span{refilled};
        auto refill = graphics.record("refill");
        refill.claim(*picture);
        refill.upload(*picture, std::as_bytes(refills.first(width * height)), {.plane = 0});
        refill.upload(*picture, std::as_bytes(refills.subspan(width * height)), {.plane = 1});
        refill.copy(*picture, *readback, {.plane = 0, .buffer_offset = size});
        refill.copy(*picture, *readback, {.plane = 1, .buffer_offset = size + (width * height)});
        const auto refilled_ticket = graphics.submit(std::move(refill));
        ASSERT_TRUE(refilled_ticket) << "step 5, claimed back without its contents and written again: "
                                     << refilled_ticket.error();
        ASSERT_TRUE(made->wait(*refilled_ticket));

        const auto bytes = read<std::uint8_t>(*readback);
        EXPECT_TRUE(std::ranges::equal(std::span{bytes}.first(size), copied))
            << "the copied frame after two hand-overs";
        EXPECT_TRUE(std::ranges::equal(std::span{bytes}.subspan(size), refilled))
            << "the picture written again";

        auto trace = take_trace();
        std::erase_if(trace, [](const std::string& line) -> bool {
            return line.starts_with("collect") || !line.contains("picture");
        });
        EXPECT_EQ(
            trace,
            (std::vector<std::string>{
                "fill: copy frame → picture: barrier frame: transfer_dst → transfer_src; picture: "
                "shader_write → transfer_dst, discard",
                "fill: release picture: barrier picture: transfer_dst → shader_write",
                "fill: release picture: graphics queue → video encode queue, shader_write → "
                "video_encode_src",
                "submit fill: first use: frame undefined → transfer_src; claims picture; releases picture; "
                "ticket 1",
                "encode: release picture: barrier picture: video_encode_src → video_encode_src",
                "encode: release picture: video encode queue → graphics queue, video_encode_src → "
                "shader_write",
                "submit encode: acquires picture; releases picture; ticket 1 on queue 1",
                "read: copy picture → readback: barrier picture: shader_write → transfer_src; readback: "
                "home → transfer_dst",
                "read: copy picture → readback: barrier picture: transfer_src → transfer_src (folded); "
                "readback: transfer_dst → transfer_dst (folded)",
                "read: end: barrier picture: transfer_src → shader_write; readback: transfer_dst → home",
                "submit read: acquires picture; ticket 2",
                "hand over picture: graphics queue → video encode queue, shader_write → video_encode_src; "
                "ticket 3",
                "submit again: takes picture; ticket 2 on queue 1",
                "refill: upload picture: staging buffer, 2048 bytes",
                "refill: upload picture: barrier picture: shader_write → transfer_dst",
                "refill: upload picture: copy staging → picture plane 0",
                "refill: upload picture: staging buffer, 1024 bytes",
                "refill: upload picture: barrier picture: transfer_dst → transfer_dst (folded)",
                "refill: upload picture: copy staging → picture plane 1",
                "refill: copy picture → readback: barrier picture: transfer_dst → transfer_src (folded); "
                "readback: home → transfer_dst",
                "refill: copy picture → readback: barrier picture: transfer_src → transfer_src (folded); "
                "readback: transfer_dst → transfer_dst (folded)",
                "refill: end: barrier picture: transfer_src → shader_write; readback: transfer_dst → home",
                "submit refill: claims picture after ticket 2 on queue 1; ticket 4",
            }))
            << "the copy, the release and acquire both ways, the take and the claim after it, in order";
    }

    TEST_F(vulkan, a_reference_picture_is_moved_home_by_the_video_encode_queue_alone) {
        const auto made = vk::device::make(instance(), {.video_encode = true, .name = "encoding"});
        ASSERT_TRUE(made) << made.error();

        const auto graphics = made->queue();
        const auto encoding = made->video_encode_queue();
        if (!encoding || !made->has_extension(VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME)) {
            GTEST_SKIP() << "the device has no video encode queue for AV1";
        }
        if (encoding->family() == graphics.family()) {
            GTEST_SKIP() << "the graphics queue encodes video itself";
        }

        const auto profiles = av1_encoding{};
        auto references = std::optional<vk::image>{};
        {
            auto made_references = vk::image::make(*made, {
                                                              .format = vk::format::g8_b8r8_2plane_420_unorm,
                                                              .extent = {.width = 64, .height = 64},
                                                              .usage = vk::image_usage::video_encode_dpb,
                                                              .video_profiles = profiles.list,
                                                              .name = "references",
                                                          });
            ASSERT_TRUE(made_references) << made_references.error();
            references = std::move(*made_references);
        }
        EXPECT_EQ(references->home(), vk::access::video_encode_dpb);
        EXPECT_NE(references->view().handle(), VK_NULL_HANDLE);

        auto leaving = graphics.record("leaving");
        leaving.barrier(
            {{.target = *references, .from = vk::access::video_encode_dpb, .to = vk::access::undefined}});
        EXPECT_TRUE(
            has_error(graphics.submit(std::move(leaving)), vk::error_code::invalid_argument,
                      "barrier: references can't go video_encode_dpb → undefined on the graphics queue"));
        auto taking = graphics.record("taking");
        taking.take(*references);
        EXPECT_TRUE(
            has_error(graphics.submit(std::move(taking)), vk::error_code::invalid_argument,
                      "take of image 'references': its usage gives it no place on the graphics queue"));

        auto blocked = gate{*made, graphics};
        const auto shown = graphics.submit(graphics.record("show"));
        ASSERT_TRUE(shown) << shown.error();
        const auto encoded = encoding->submit(encoding->record("encode"), {*shown});
        ASSERT_TRUE(encoded) << encoded.error();
        references.reset();

        made->collect();
        EXPECT_FALSE(made->done(*encoded)) << "the video encode queue waits for the graphics queue's gate";
        EXPECT_TRUE(has_error(made->wait(*encoded, std::chrono::milliseconds{1}), vk::error_code::timed_out,
                              "ticket 1 on queue 1 is not done"));
        EXPECT_EQ(
            take_trace(),
            (std::vector<std::string>{
                "submit show: ticket 1",
                "submit encode: first use: references undefined → video_encode_dpb; ticket 1 on queue 1",
            }))
            << "the references are kept while the work that moves them home waits";

        blocked.open();
        ASSERT_TRUE(made->wait(*encoded));
        EXPECT_EQ(take_trace(), std::vector<std::string>{"collect: freed references"})
            << "the wait for the video encode queue's ticket frees them";

        const auto last = graphics.submit(graphics.record("last"));
        ASSERT_TRUE(last) << last.error();
        ASSERT_TRUE(encoding->submit(encoding->record("last"), {*last}))
            << "work left on both queues for the device's teardown";
    }

    TEST_F(vulkan, three_queues_wait_for_each_other_hand_over_and_leave_work_on_all_three_at_teardown) {
        const auto made =
            vk::device::make(instance(), {.video_decode = true, .video_encode = true, .name = "video"});
        ASSERT_TRUE(made) << made.error();

        const auto graphics = made->queue();
        const auto decoding = made->video_decode_queue();
        const auto encoding = made->video_encode_queue();
        if (!decoding || !encoding || !made->has_extension(VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME)) {
            GTEST_SKIP() << "the device has no video decode queue or no video encode queue for AV1";
        }
        if (decoding->family() == graphics.family() || encoding->family() == graphics.family() ||
            decoding->family() == encoding->family()) {
            GTEST_SKIP() << "two of the three queues share a family";
        }

        const auto profiles = av1_encoding{};
        auto picture = std::optional<vk::image>{};
        {
            auto made_picture = vk::image::make(*made, {
                                                           .format = vk::format::g8_b8r8_2plane_420_unorm,
                                                           .extent = {.width = 64, .height = 32},
                                                           .usage = input_usage,
                                                           .video_profiles = profiles.list,
                                                           .name = "picture",
                                                       });
            ASSERT_TRUE(made_picture) << made_picture.error();
            picture = std::move(*made_picture);
        }

        const auto decoded = decoding->submit(decoding->record("decode"));
        ASSERT_TRUE(decoded) << "step 1, work on the video decode queue: " << decoded.error();

        auto send = graphics.record("send");
        send.claim(*picture);
        send.release(*picture, *encoding);
        const auto sent = graphics.submit(std::move(send), {*decoded});
        ASSERT_TRUE(sent) << "step 2, the graphics queue releases the picture after the decode: "
                          << sent.error();

        auto encode = encoding->record("encode");
        encode.acquire(*picture);
        const auto encoded = encoding->submit(std::move(encode), {*decoded});
        ASSERT_TRUE(encoded) << "step 3, the video encode queue acquires it after the decode: "
                             << encoded.error();
        ASSERT_TRUE(made->wait(*encoded));
        EXPECT_TRUE(made->done(*decoded));
        EXPECT_TRUE(made->done(*sent));

        {
            auto blocked = gate{*made, graphics};
            const auto held = graphics.submit(graphics.record("held"));
            ASSERT_TRUE(held) << held.error();
            const auto behind = decoding->submit(decoding->record("behind"), {*held});
            ASSERT_TRUE(behind) << behind.error();
            const auto last = encoding->submit(encoding->record("last"), {*behind});
            ASSERT_TRUE(last) << last.error();
            picture.reset();

            made->collect();
            EXPECT_FALSE(made->done(*last))
                << "step 4, the encode waits for the decode, which waits for the gate";
            EXPECT_TRUE(has_error(made->wait(*last, std::chrono::milliseconds{1}), vk::error_code::timed_out,
                                  "ticket 2 on queue 2 is not done"));

            blocked.open();
            ASSERT_TRUE(made->wait_idle()) << "step 5, the gate opened, all three queues idle";
        }

        EXPECT_EQ(take_trace(),
                  (std::vector<std::string>{
                      "submit decode: ticket 1 on queue 1",
                      "send: release picture: graphics queue → video encode queue, shader_write → "
                      "video_encode_src",
                      "submit send: claims picture; releases picture; ticket 1",
                      "submit encode: acquires picture; ticket 1 on queue 2",
                      "submit held: ticket 2",
                      "submit behind: ticket 2 on queue 1",
                      "submit last: ticket 2 on queue 2",
                      "collect: freed picture",
                  }))
            << "the tickets of the three queues, the hand-over, and the picture freed once all three are "
               "idle";

        const auto shown = graphics.submit(graphics.record("shown"));
        ASSERT_TRUE(shown) << shown.error();
        ASSERT_TRUE(decoding->submit(decoding->record("left"), {*shown}));
        ASSERT_TRUE(encoding->submit(encoding->record("left"), {*shown}))
            << "work left on all three queues for the device's teardown";
    }

    TEST_F(vulkan, a_hand_over_among_three_queues_refuses_each_step_out_of_order_by_name) {
        const auto made =
            vk::device::make(instance(), {.video_decode = true, .video_encode = true, .name = "video"});
        ASSERT_TRUE(made) << made.error();

        const auto graphics = made->queue();
        const auto decoding = made->video_decode_queue();
        const auto encoding = made->video_encode_queue();
        if (!decoding || !encoding || !made->has_extension(VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME)) {
            GTEST_SKIP() << "the device has no video decode queue or no video encode queue for AV1";
        }
        if (decoding->family() == graphics.family() || encoding->family() == graphics.family() ||
            decoding->family() == encoding->family()) {
            GTEST_SKIP() << "two of the three queues share a family";
        }

        const auto profiles = av1_encoding{};
        const auto picture = vk::image::make(*made, {
                                                        .format = vk::format::g8_b8r8_2plane_420_unorm,
                                                        .extent = {.width = 64, .height = 32},
                                                        .usage = input_usage,
                                                        .video_profiles = profiles.list,
                                                        .name = "picture",
                                                    });
        const auto readback = vk::buffer::make(
            *made, {.size = 64 * 32 * 3 / 2, .usage = vk::buffer_usage::transfer_dst, .name = "readback"});
        ASSERT_TRUE(picture) << picture.error();
        ASSERT_TRUE(readback) << readback.error();

        auto send = graphics.record("send");
        send.release(*picture, *encoding);

        auto encode = encoding->record("encode");
        encode.acquire(*picture);
        EXPECT_TRUE(
            has_error(encoding->submit(std::move(encode)), vk::error_code::invalid_argument,
                      "submit of encode to the video encode queue: it acquires image 'picture', which "
                      "the graphics queue holds; submit its release first"))
            << "step 1, an acquire submitted before its release";

        auto stray = decoding->record("stray");
        stray.release(*picture, graphics);
        EXPECT_TRUE(
            has_error(decoding->submit(std::move(stray)), vk::error_code::invalid_argument,
                      "release of image 'picture': its usage gives it no place on the video decode queue"))
            << "step 2, a release by the queue whose job the picture has no part in";
        auto astray = graphics.record("astray");
        astray.release(*picture, *decoding);
        EXPECT_TRUE(
            has_error(graphics.submit(std::move(astray)), vk::error_code::invalid_argument,
                      "release of image 'picture': its usage gives it no place on the video decode queue"))
            << "step 3, a release to that queue";
        auto misplaced = decoding->record("misplaced");
        misplaced.barrier(
            {{.target = *picture, .from = vk::access::video_encode_src, .to = vk::access::video_encode_src}});
        EXPECT_TRUE(
            has_error(decoding->submit(std::move(misplaced)), vk::error_code::invalid_argument,
                      "barrier: picture can't go video_encode_src → video_encode_src on the video decode "
                      "queue"))
            << "step 4, an encode access on the video decode queue";

        const auto sent = graphics.submit(std::move(send));
        ASSERT_TRUE(sent) << "step 5, the release: " << sent.error();

        auto late = graphics.record("late");
        late.copy(*picture, *readback, {.plane = 0});
        EXPECT_TRUE(
            has_error(graphics.submit(std::move(late)), vk::error_code::invalid_argument,
                      "submit of late to the graphics queue: it uses image 'picture', which the graphics "
                      "queue released to the video encode queue"))
            << "step 6, a copy on the releasing queue after its release";
        auto back = graphics.record("back");
        back.take(*picture);
        EXPECT_TRUE(
            has_error(graphics.submit(std::move(back)), vk::error_code::invalid_argument,
                      "submit of back to the graphics queue: it takes image 'picture', which the graphics "
                      "queue released to the video encode queue, and the video encode queue hasn't "
                      "acquired it yet"))
            << "step 7, a take on the releasing queue before the acquire";
        auto early = encoding->record("early");
        early.barrier(
            {{.target = *picture, .from = vk::access::video_encode_src, .to = vk::access::video_encode_src}});
        EXPECT_TRUE(has_error(encoding->submit(std::move(early)), vk::error_code::invalid_argument,
                              "submit of early to the video encode queue: it uses image 'picture', which the "
                              "graphics queue released to the video encode queue; acquire or take it first"))
            << "step 8, a use on the receiving queue before the acquire";

        auto uploading = encoding->record("uploading");
        uploading.upload(*readback, std::vector<std::byte>(16));
        EXPECT_TRUE(
            has_error(encoding->submit(std::move(uploading)), vk::error_code::invalid_argument,
                      "upload into a buffer: the video encode queue runs barriers and raw commands only"))
            << "step 9, a workflow of the layer on the video encode queue";
        auto decoded = encoding->record("decoded");
        decoded.acquire(*picture);
        decoded.barrier(
            {{.target = *picture, .from = vk::access::video_encode_src, .to = vk::access::video_decode_dst}});
        EXPECT_TRUE(
            has_error(encoding->submit(std::move(decoded)), vk::error_code::invalid_argument,
                      "barrier: picture can't go video_encode_src → video_decode_dst on the video encode "
                      "queue"))
            << "step 10, a decode access on the video encode queue";

        auto retry = encoding->record("retry");
        retry.acquire(*picture);
        retry.release(*picture, graphics);
        ASSERT_TRUE(encoding->submit(std::move(retry)))
            << "step 11, the acquire after the refusals, released back";
        auto reading = graphics.record("reading");
        reading.acquire(*picture);
        reading.copy(*picture, *readback, {.plane = 0});
        ASSERT_TRUE(graphics.submit(std::move(reading))) << "step 12, acquired back on the graphics queue";
        ASSERT_TRUE(made->wait_idle());
    }
} // namespace rei::gpu::tests
