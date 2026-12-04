#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "gtest/gtest.h"

#include "rei/core/tests.hpp"
#include "rei/gpu/tests/shaders/lanes.hpp"
#include "rei/gpu/tests/shaders/numbered.hpp"
#include "rei/gpu/tests/support.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/gpu/vk/raw.hpp"

namespace rei::gpu::tests {
    namespace {
        struct av1_main {
            VkVideoDecodeAV1ProfileInfoKHR codec{
                .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_PROFILE_INFO_KHR,
                .stdProfile = STD_VIDEO_AV1_PROFILE_MAIN,
                .filmGrainSupport = VK_FALSE,
            };
            VkVideoProfileInfoKHR profile{
                .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
                .pNext = &codec,
                .videoCodecOperation = VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR,
                .chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
                .lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
                .chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
            };
            VkVideoProfileListInfoKHR list{
                .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR,
                .profileCount = 1,
                .pProfiles = &profile,
            };

            av1_main() = default;
            av1_main(const av1_main& other) = delete;
            auto operator=(const av1_main& other) -> av1_main& = delete;
        };

        auto decode_format(const vk::instance& instance, const vk::device& device,
                           const VkVideoProfileListInfoKHR& profiles, VkImageUsageFlags usage,
                           VkImageUsageFlags also) -> std::optional<vk::format> {
            const auto asked = VkPhysicalDeviceVideoFormatInfoKHR{
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_FORMAT_INFO_KHR,
                .pNext = &profiles,
                .imageUsage = usage,
            };
            const auto& raw = instance.raw();

            auto count = std::uint32_t{};
            if (raw.vkGetPhysicalDeviceVideoFormatPropertiesKHR(device.physical().handle, &asked, &count,
                                                                nullptr) != VK_SUCCESS) {
                return std::nullopt;
            }
            auto offered = std::vector<VkVideoFormatPropertiesKHR>(
                count, {.sType = VK_STRUCTURE_TYPE_VIDEO_FORMAT_PROPERTIES_KHR});
            if (raw.vkGetPhysicalDeviceVideoFormatPropertiesKHR(device.physical().handle, &asked, &count,
                                                                offered.data()) != VK_SUCCESS) {
                return std::nullopt;
            }

            const auto fitting =
                std::ranges::find_if(offered, [&](const VkVideoFormatPropertiesKHR& format) -> bool {
                    return format.imageTiling == VK_IMAGE_TILING_OPTIMAL &&
                           (format.imageUsageFlags & also) == also;
                });
            if (fitting == offered.end()) {
                return std::nullopt;
            }

            return static_cast<vk::format>(fitting->format);
        }
    } // namespace

    TEST_F(vulkan, a_device_has_what_was_required_and_what_it_supports_of_what_was_preferred) {
        const auto options = vk::device_options{
            .require = {vk::feature::sampler_anisotropy},
            .prefer = {vk::feature::unified_image_layouts_khr, vk::feature::invocation_mask_huawei},
            .name = "preferring",
        };

        const auto made = vk::device::make(instance(), options);
        ASSERT_TRUE(made) << made.error();

        EXPECT_TRUE(made->has(vk::feature::sampler_anisotropy));
        EXPECT_TRUE(made->has(vk::feature::dynamic_rendering));
        EXPECT_FALSE(made->has(vk::feature::invocation_mask_huawei));
        EXPECT_FALSE(made->has(vk::feature::geometry_shader));

        EXPECT_FALSE(made->physical().name.empty());
        EXPECT_GT(made->limits().maxImageDimension2D, 0U);
        EXPECT_NE(made->queue().handle(), VK_NULL_HANDLE);
    }

    TEST_F(vulkan, a_feature_that_two_extensions_offer_is_enabled_only_through_those_the_device_has) {
        const auto options = vk::device_options{
            .prefer =
                {
                    vk::feature::compute_derivative_group_quads_khr,
                    vk::feature::compute_derivative_group_quads_nv,
                },
        };

        const auto made = vk::device::make(instance(), options);
        ASSERT_TRUE(made) << made.error();
    }

    TEST_F(vulkan, a_device_that_lacks_what_was_required_is_refused_and_the_error_names_what) {
        const auto physical = device().physical();
        const auto missing = vk::feature::invocation_mask_huawei;

        EXPECT_TRUE(has_error(vk::device::make(instance(), {.require = {missing}}),
                              vk::error_code::no_suitable_device,
                              std::format("'{}' lacks invocation_mask_huawei", physical.name)));
        EXPECT_TRUE(has_error(vk::device::make(instance(), {.require = {missing}, .physical = physical}),
                              vk::error_code::missing_feature, "lacks invocation_mask_huawei"));
        EXPECT_TRUE(
            has_error(vk::device::make(instance(), {.extensions = {"VK_REI_missing"}, .physical = physical}),
                      vk::error_code::missing_extension, "lacks the extension VK_REI_missing"));
    }

    TEST_F(vulkan, a_device_asked_for_video_decoding_is_made_and_says_whether_it_has_a_queue_for_it) {
        const auto made = vk::device::make(instance(), {.video_decode = true, .name = "video"});
        ASSERT_TRUE(made) << made.error();

        const auto decoding = made->video_decode_queue();
        EXPECT_EQ(decoding.has_value(), made->has_extension(VK_KHR_VIDEO_DECODE_QUEUE_EXTENSION_NAME));
        EXPECT_EQ(decoding.has_value(), made->has_extension(VK_KHR_VIDEO_QUEUE_EXTENSION_NAME));
        EXPECT_FALSE(made->has_extension("VK_REI_missing"));
        EXPECT_FALSE(device().video_decode_queue());

        const auto beyond = vk::ticket{.queue = 2, .value = 1};
        EXPECT_TRUE(has_error(made->wait(beyond), vk::error_code::invalid_argument,
                              "wait for ticket 1 on queue 2, which was never issued"));
        EXPECT_FALSE(made->done(beyond));
        EXPECT_TRUE(has_error(made->queue().submit(made->queue().record("late"), {beyond}),
                              vk::error_code::invalid_argument,
                              "submit of late waits for ticket 1 on queue 2, which was never issued"));
    }

    TEST_F(vulkan,
           work_on_the_video_decode_queue_gets_tickets_of_its_own_that_the_graphics_queue_can_wait_for) {
        const auto made = vk::device::make(instance(), {.video_decode = true, .name = "video"});
        ASSERT_TRUE(made) << made.error();

        const auto decoding = made->video_decode_queue();
        if (!decoding) {
            GTEST_SKIP() << "the device has no video decode queue";
        }

        const auto graphics = made->queue();
        const auto decoded = decoding->submit(decoding->record("decode"));
        ASSERT_TRUE(decoded) << decoded.error();
        const auto shown = graphics.submit(graphics.record("show"), {*decoded});
        ASSERT_TRUE(shown) << shown.error();
        ASSERT_TRUE(made->wait(*shown));
        ASSERT_TRUE(made->wait(*decoded));
        EXPECT_TRUE(made->done(*decoded));
        ASSERT_TRUE(made->wait_idle());

        if (decoding->family() == graphics.family()) {
            GTEST_SKIP() << "the graphics queue decodes video itself";
        }

        EXPECT_EQ(decoded->queue, 1U);
        EXPECT_EQ(shown->queue, 0U);
        EXPECT_EQ(take_trace(), (std::vector<std::string>{
                                    "submit decode: ticket 1 on queue 1",
                                    "submit show: ticket 1",
                                }));

        EXPECT_TRUE(
            has_error(graphics.submit(decoding->record("crossed")), vk::error_code::invalid_argument,
                      "submit of crossed to the graphics queue: it was recorded for the video decode queue"));

        auto bitstream = vk::buffer::make(*made, {.size = 64, .usage = vk::buffer_usage::transfer_dst});
        ASSERT_TRUE(bitstream) << bitstream.error();
        auto uploading = decoding->record("uploading");
        uploading.upload(*bitstream, std::vector<std::byte>(64));
        EXPECT_TRUE(
            has_error(decoding->submit(std::move(uploading)), vk::error_code::invalid_argument,
                      "upload into a buffer: the video decode queue runs barriers and raw commands only"));
    }

    TEST_F(vulkan, video_usages_need_a_video_decode_queue_and_video_accesses_stay_off_the_graphics_queue) {
        const auto profiles =
            VkVideoProfileListInfoKHR{.sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR};

        EXPECT_TRUE(
            has_error(vk::image::make(device(),
                                      {
                                          .format = vk::format::g8_b8r8_2plane_420_unorm,
                                          .extent = {.width = 64, .height = 64},
                                          .usage = vk::image_usage::video_decode_dpb,
                                          .video_profiles = profiles,
                                          .name = "pictures",
                                      }),
                      vk::error_code::missing_extension,
                      std::format("image 'pictures': a video usage needs a device with a video decode "
                                  "queue, and '{}' was made without one",
                                  device().physical().name)));
        EXPECT_TRUE(has_error(vk::buffer::make(device(),
                                               {
                                                   .size = 1024,
                                                   .usage = vk::buffer_usage::video_decode_src,
                                                   .video_profiles = profiles,
                                                   .name = "bitstream",
                                               }),
                              vk::error_code::missing_extension,
                              "buffer 'bitstream': a video usage needs a device with a video decode queue"));
        EXPECT_TRUE(
            has_error(vk::image::make(device(),
                                      {
                                          .format = vk::format::r8g8b8a8_unorm,
                                          .extent = {.width = 4, .height = 4},
                                          .usage = vk::image_usage::sampled,
                                          .video_profiles = profiles,
                                          .name = "texture",
                                      }),
                      vk::error_code::invalid_argument,
                      "image 'texture': video_profiles are for video usages, and its usage has none"));
        EXPECT_TRUE(has_error(vk::image::make(device(),
                                              {
                                                  .format = vk::format::r8g8b8a8_unorm,
                                                  .extent = {.width = 4, .height = 4},
                                                  .usage = vk::image_usage::sampled,
                                                  .home = vk::access::video_decode_dst,
                                                  .name = "misplaced",
                                              }),
                              vk::error_code::invalid_argument,
                              "image 'misplaced': home video_decode_dst needs the video_decode_dst usage"));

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
                                   .to = vk::access::video_decode_dst}});
            },
            "barrier: texture can't go shader_read → video_decode_dst on the graphics queue"));
    }

    TEST_F(vulkan, a_picture_made_for_a_video_profile_is_moved_home_by_the_video_decode_queue_alone) {
        const auto made = vk::device::make(instance(), {.video_decode = true, .name = "video"});
        ASSERT_TRUE(made) << made.error();

        const auto graphics = made->queue();
        const auto decoding = made->video_decode_queue();
        if (!decoding || !made->has_extension(VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME)) {
            GTEST_SKIP() << "the device has no video decode queue for AV1";
        }
        if (decoding->family() == graphics.family()) {
            GTEST_SKIP() << "the graphics queue decodes video itself";
        }

        const auto profiles = av1_main{};
        const auto format =
            decode_format(instance(), *made, profiles.list, VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR, 0);
        if (!format) {
            GTEST_SKIP() << "the device has no optimally tiled reference pictures for AV1 Main";
        }

        const auto pictures = vk::image::make(*made, {
                                                         .format = *format,
                                                         .extent = {.width = 256, .height = 256},
                                                         .usage = vk::image_usage::video_decode_dpb,
                                                         .video_profiles = profiles.list,
                                                         .name = "pictures",
                                                     });
        ASSERT_TRUE(pictures) << pictures.error();
        EXPECT_EQ(pictures->home(), vk::access::video_decode_dpb);
        EXPECT_NE(pictures->view().handle(), VK_NULL_HANDLE);

        const auto shown = graphics.submit(graphics.record("show"));
        const auto decoded = decoding->submit(decoding->record("decode"));
        ASSERT_TRUE(shown) << shown.error();
        ASSERT_TRUE(decoded) << decoded.error();
        ASSERT_TRUE(made->wait_idle());

        EXPECT_EQ(take_trace(),
                  (std::vector<std::string>{
                      "submit show: ticket 1",
                      "submit decode: first use: pictures undefined → video_decode_dpb; ticket 1 on "
                      "queue 1",
                  }));

        auto leaving = graphics.record("leaving");
        leaving.barrier(
            {{.target = *pictures, .from = vk::access::video_decode_dpb, .to = vk::access::undefined}});
        EXPECT_TRUE(
            has_error(graphics.submit(std::move(leaving)), vk::error_code::invalid_argument,
                      "barrier: pictures can't go video_decode_dpb → undefined on the graphics queue"));
    }

    TEST_F(vulkan, taking_an_image_its_queue_already_holds_adds_nothing_and_a_manual_one_is_refused) {
        const auto queue = device().queue();
        const auto pixels = std::vector<std::byte>(64, std::byte{5});

        auto texture =
            vk::image::make(device(), {
                                          .format = vk::format::r8g8b8a8_unorm,
                                          .extent = {.width = 4, .height = 4},
                                          .usage = vk::image_usage::sampled | vk::image_usage::transfer_src |
                                                   vk::image_usage::transfer_dst,
                                          .name = "texture",
                                      });
        auto readback = vk::buffer::make(device(), {
                                                       .size = pixels.size(),
                                                       .usage = vk::buffer_usage::transfer_dst,
                                                       .host = vk::host_access::read_write,
                                                       .name = "readback",
                                                   });
        auto manual = vk::image::make(device(), {
                                                    .format = vk::format::r8g8b8a8_unorm,
                                                    .extent = {.width = 4, .height = 4},
                                                    .usage = vk::image_usage::sampled,
                                                    .home = vk::access::manual,
                                                    .name = "manual",
                                                });
        ASSERT_TRUE(texture) << texture.error();
        ASSERT_TRUE(readback) << readback.error();
        ASSERT_TRUE(manual) << manual.error();

        auto commands = queue.record("taking");
        commands.take(*texture);
        commands.upload(*texture, pixels);
        commands.copy(*texture, *readback);
        commands.take(*texture);

        const auto ticket = queue.submit(std::move(commands));
        ASSERT_TRUE(ticket) << ticket.error();
        ASSERT_TRUE(device().wait(*ticket));

        auto copied = std::vector<std::byte>(pixels.size());
        ASSERT_TRUE(readback->read(copied));
        EXPECT_EQ(copied, pixels);
        EXPECT_EQ(
            take_trace(),
            (std::vector<std::string>{
                "taking: upload texture: staging buffer, 64 bytes",
                "taking: upload texture: barrier texture: shader_read → transfer_dst, discard",
                "taking: upload texture: copy staging → texture",
                "taking: copy texture → readback: barrier texture: transfer_dst → transfer_src (folded); "
                "readback: home → transfer_dst",
                "taking: end: barrier texture: transfer_src → shader_read; readback: transfer_dst → home",
                "submit taking: first use: texture undefined → shader_read; ticket 1",
                "collect: freed staging",
            }));

        EXPECT_TRUE(misuse([&](vk::commands& recording) -> void { recording.take(*manual); },
                           "take of image 'manual': its home is manual, so handing it over is yours"));
    }

    TEST_F(vulkan, a_decode_output_goes_to_the_video_decode_queue_and_back_by_hand_overs_in_the_trace) {
        const auto made = vk::device::make(instance(), {.video_decode = true, .name = "video"});
        ASSERT_TRUE(made) << made.error();

        const auto graphics = made->queue();
        const auto decoding = made->video_decode_queue();
        if (!decoding || !made->has_extension(VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME)) {
            GTEST_SKIP() << "the device has no video decode queue for AV1";
        }
        if (decoding->family() == graphics.family()) {
            GTEST_SKIP() << "the graphics queue decodes video itself";
        }

        const auto profiles = av1_main{};
        const auto format =
            decode_format(instance(), *made, profiles.list, VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR,
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        if (!format) {
            GTEST_SKIP() << "the device's AV1 output can't be read back by a copy";
        }

        auto frame = std::optional<vk::image>{};
        {
            auto made_frame = vk::image::make(
                *made, {
                           .format = *format,
                           .extent = {.width = 256, .height = 256},
                           .usage = vk::image_usage::video_decode_dst | vk::image_usage::transfer_src,
                           .video_profiles = profiles.list,
                           .name = "frame",
                       });
            ASSERT_TRUE(made_frame) << "making the output picture: " << made_frame.error();
            frame = std::move(*made_frame);
        }
        const auto readback = vk::buffer::make(
            *made, {.size = 256 * 256 * 2, .usage = vk::buffer_usage::transfer_dst, .name = "readback"});
        ASSERT_TRUE(readback) << readback.error();
        EXPECT_EQ(frame->home(), vk::access::transfer_src);

        auto decode = decoding->record("decode");
        decode.take(*frame);
        const auto decoded = decoding->submit(std::move(decode));
        ASSERT_TRUE(decoded) << "step 1, taking the unused picture to the video decode queue: "
                             << decoded.error();

        auto early = graphics.record("early");
        early.copy(*frame, *readback);
        EXPECT_TRUE(has_error(graphics.submit(std::move(early)), vk::error_code::invalid_argument,
                              "submit of early to the graphics queue: it uses image 'frame', which the video "
                              "decode queue holds; take it first"))
            << "step 2, a copy on the graphics queue without taking the picture";

        auto read = graphics.record("read");
        read.take(*frame);
        read.copy(*frame, *readback);
        const auto shown = graphics.submit(std::move(read));
        ASSERT_TRUE(shown) << "step 3, taking the picture back to the graphics queue: " << shown.error();

        auto again = decoding->record("again");
        again.take(*frame);
        const auto redecoded = decoding->submit(std::move(again));
        ASSERT_TRUE(redecoded) << "step 4, taking it to the video decode queue again: " << redecoded.error();

        frame.reset();
        ASSERT_TRUE(made->wait_idle())
            << "step 5, waiting with the picture destroyed while its hand-over runs";

        auto trace = take_trace();
        std::erase_if(trace, [](const std::string& line) -> bool { return line.starts_with("collect"); });
        EXPECT_EQ(trace,
                  (std::vector<std::string>{
                      "submit decode: first use: frame undefined → video_decode_dst; ticket 1 on queue 1",
                      "early: copy frame → readback: barrier readback: home → transfer_dst",
                      "early: end: barrier readback: transfer_dst → home",
                      "read: copy frame → readback: barrier readback: home → transfer_dst",
                      "read: end: barrier readback: transfer_dst → home",
                      "hand over frame: video decode queue → graphics queue, video_decode_dst → "
                      "transfer_src; ticket 2 on queue 1",
                      "submit read: takes frame; ticket 1",
                      "hand over frame: graphics queue → video decode queue, transfer_src → "
                      "video_decode_dst; ticket 2",
                      "submit again: takes frame; ticket 3 on queue 1",
                  }))
            << "the first use, the refused copy, and the two hand-overs, in order";
    }

    TEST_F(vulkan, a_picture_handed_to_the_video_decode_queue_and_back_keeps_its_contents) {
        const auto made = vk::device::make(instance(), {.video_decode = true, .name = "video"});
        ASSERT_TRUE(made) << made.error();

        const auto graphics = made->queue();
        const auto decoding = made->video_decode_queue();
        if (!decoding || !made->has_extension(VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME)) {
            GTEST_SKIP() << "the device has no video decode queue for AV1";
        }
        if (decoding->family() == graphics.family()) {
            GTEST_SKIP() << "the graphics queue decodes video itself";
        }

        const auto profiles = av1_main{};
        const auto format =
            decode_format(instance(), *made, profiles.list, VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR,
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        if (format != vk::format::g8_b8r8_2plane_420_unorm) {
            GTEST_SKIP() << "the device's AV1 output isn't NV12 that copies can fill and read";
        }

        auto expected = std::vector<std::uint8_t>(256 * 256 * 3 / 2);
        for (auto i = 0uz; i < expected.size(); i++) {
            expected[i] = static_cast<std::uint8_t>((i * 13) + 7);
        }
        const auto luma = std::span{expected}.first(256 * 256);
        const auto chroma = std::span{expected}.subspan(256 * 256);

        const auto frame =
            vk::image::make(*made, {
                                       .format = *format,
                                       .extent = {.width = 256, .height = 256},
                                       .usage = vk::image_usage::video_decode_dst |
                                                vk::image_usage::transfer_src | vk::image_usage::transfer_dst,
                                       .video_profiles = profiles.list,
                                       .name = "frame",
                                   });
        const auto readback = vk::buffer::make(*made, {
                                                          .size = expected.size(),
                                                          .usage = vk::buffer_usage::transfer_dst,
                                                          .host = vk::host_access::read_write,
                                                          .name = "readback",
                                                      });
        ASSERT_TRUE(frame) << "making the output picture: " << frame.error();
        ASSERT_TRUE(readback) << readback.error();

        auto fill = graphics.record("fill");
        fill.upload(*frame, std::as_bytes(luma), {.plane = 0});
        fill.upload(*frame, std::as_bytes(chroma), {.plane = 1});
        ASSERT_TRUE(graphics.submit(std::move(fill))) << "step 1, filling the planes on the graphics queue";

        auto decode = decoding->record("decode");
        decode.take(*frame);
        ASSERT_TRUE(decoding->submit(std::move(decode))) << "step 2, handing it to the video decode queue";

        auto read = graphics.record("read");
        read.take(*frame);
        read.copy(*frame, *readback, {.plane = 0});
        read.copy(*frame, *readback, {.plane = 1, .buffer_offset = luma.size()});
        const auto shown = graphics.submit(std::move(read));
        ASSERT_TRUE(shown) << "step 3, handing it back and reading it: " << shown.error();
        ASSERT_TRUE(made->wait(*shown));

        auto copied = std::vector<std::uint8_t>(expected.size());
        ASSERT_TRUE(readback->read(std::as_writable_bytes(std::span{copied})));
        EXPECT_EQ(copied, expected) << "step 4, the planes after two hand-overs";
    }

    TEST_F(vulkan, what_a_decoding_device_refuses_is_named_and_a_refused_copy_records_nothing) {
        const auto made = vk::device::make(instance(), {.video_decode = true, .name = "video"});
        ASSERT_TRUE(made) << made.error();

        const auto graphics = made->queue();
        const auto decoding = made->video_decode_queue();
        if (!decoding || !made->has_extension(VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME)) {
            GTEST_SKIP() << "the device has no video decode queue for AV1";
        }
        if (decoding->family() == graphics.family()) {
            GTEST_SKIP() << "the graphics queue decodes video itself";
        }

        const auto profiles = av1_main{};
        EXPECT_TRUE(
            has_error(vk::image::make(*made,
                                      {
                                          .format = vk::format::r8g8b8a8_unorm,
                                          .extent = {.width = 256, .height = 256},
                                          .usage = vk::image_usage::video_decode_dst,
                                          .video_profiles = profiles.list,
                                          .name = "unfit",
                                      }),
                      vk::error_code::invalid_argument,
                      std::format("image 'unfit': '{}' doesn't support r8g8b8a8_unorm images with usage "
                                  "video_decode_dst and create flags none for its video profiles: "
                                  "vkGetPhysicalDeviceImageFormatProperties2 returned",
                                  made->physical().name)))
            << "step 1, a format no AV1 decode writes";

        const auto format =
            decode_format(instance(), *made, profiles.list, VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR,
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        if (!format) {
            GTEST_SKIP() << "the device's AV1 output can't be read back by a copy";
        }

        const auto frame = vk::image::make(
            *made, {
                       .format = *format,
                       .extent = {.width = 256, .height = 256},
                       .usage = vk::image_usage::video_decode_dst | vk::image_usage::transfer_src,
                       .home = vk::access::video_decode_dst,
                       .video_profiles = profiles.list,
                       .name = "frame",
                   });
        const auto readback = vk::buffer::make(
            *made, {.size = 256 * 256 * 2, .usage = vk::buffer_usage::transfer_dst, .name = "readback"});
        ASSERT_TRUE(frame) << "making the output picture: " << frame.error();
        ASSERT_TRUE(readback) << readback.error();

        auto copying = graphics.record("copying");
        copying.copy(*frame, *readback);
        EXPECT_TRUE(
            has_error(graphics.submit(std::move(copying)), vk::error_code::invalid_argument,
                      "copy frame → readback: frame can't go video_decode_dst → transfer_src on the graphics "
                      "queue"))
            << "step 2, a copy from a picture whose home is on the video decode queue";
        EXPECT_TRUE(std::ranges::none_of(take_trace(), [](const std::string& line) -> bool {
            return line.starts_with("copying");
        })) << "step 3, the refused copy flushed no barrier";
    }

    TEST_F(vulkan,
           a_pipeline_whose_shader_needs_a_feature_the_device_has_not_enabled_is_refused_with_its_name) {
        const auto numbered = shaders::numbered::vertex();
        const auto lanes = shaders::lanes::compute();
        ASSERT_TRUE(numbered) << numbered.error();
        ASSERT_TRUE(lanes) << lanes.error();

        EXPECT_TRUE(
            has_error(vk::graphics_pipeline::make(device(), {.vertex = *numbered, .name = "numbered"}),
                      vk::error_code::missing_feature,
                      "graphics pipeline 'numbered': the vertex shader declares DrawParameters, which needs "
                      "the feature shader_draw_parameters or the extension VK_KHR_shader_draw_parameters"));

        const auto drawing = vk::device::make(instance(), {.require = {vk::feature::shader_draw_parameters}});
        ASSERT_TRUE(drawing) << drawing.error();
        const auto made = vk::graphics_pipeline::make(*drawing, {.vertex = *numbered, .name = "numbered"});
        EXPECT_TRUE(made) << made.error();

        const auto layout =
            vk::set_layout::make(device(), {.bindings = shaders::lanes::set_0::bindings(), .pushed = true});
        ASSERT_TRUE(layout) << layout.error();
        const auto counted = vk::compute_pipeline::make(device(), {.shader = *lanes, .sets = {*layout}});
        EXPECT_TRUE(counted) << counted.error();
    }
} // namespace rei::gpu::tests
