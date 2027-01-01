#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <ios>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/gpu/tests/shaders/doubling.hpp"
#include "rei/gpu/tests/shaders/fill.hpp"
#include "rei/gpu/tests/shaders/halves.hpp"
#include "rei/gpu/tests/shaders/lanes.hpp"
#include "rei/gpu/tests/shaders/layered.hpp"
#include "rei/gpu/tests/shaders/numbered.hpp"
#include "rei/gpu/tests/shaders/planes.hpp"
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
                           VkImageUsageFlags also, VkImageCreateFlags flags = 0)
            -> std::optional<vk::format> {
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
                           (format.imageUsageFlags & also) == also &&
                           (format.imageCreateFlags & flags) == flags;
                });
            if (fitting == offered.end()) {
                return std::nullopt;
            }

            return static_cast<vk::format>(fitting->format);
        }

        auto fillable_picture(const vk::device& device, const av1_main& profiles, vk::format format,
                              std::string_view name) -> std::expected<vk::image, rei::error> {
            const auto& raw = device.raw();
            const auto usage = vk::image_usage::video_decode_dst | vk::image_usage::transfer_src |
                               vk::image_usage::transfer_dst;
            const auto info = VkImageCreateInfo{
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .pNext = &profiles.list,
                .flags = VK_IMAGE_CREATE_EXTENDED_USAGE_BIT,
                .imageType = VK_IMAGE_TYPE_2D,
                .format = static_cast<VkFormat>(format),
                .extent = {.width = 256, .height = 256, .depth = 1},
                .mipLevels = 1,
                .arrayLayers = 1,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .usage = static_cast<VkImageUsageFlags>(usage),
            };

            VkImage image{};
            EXPECT_EQ(raw.vkCreateImage(device.handle(), &info, nullptr, &image), VK_SUCCESS);

            auto requirements = VkMemoryRequirements{};
            raw.vkGetImageMemoryRequirements(device.handle(), image, &requirements);
            const auto allocation = VkMemoryAllocateInfo{
                .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                .allocationSize = requirements.size,
                .memoryTypeIndex = static_cast<std::uint32_t>(std::countr_zero(requirements.memoryTypeBits)),
            };
            VkDeviceMemory memory{};
            EXPECT_EQ(raw.vkAllocateMemory(device.handle(), &allocation, nullptr, &memory), VK_SUCCESS);
            EXPECT_EQ(raw.vkBindImageMemory(device.handle(), image, memory, 0), VK_SUCCESS);

            return vk::image::adopt(device, image, memory,
                                    {
                                        .format = format,
                                        .extent = {.width = 256, .height = 256},
                                        .usage = usage,
                                        .video_profiles = profiles.list,
                                        .name = std::string{name},
                                    });
        }
    } // namespace

    TEST_F(vulkan, a_pipeline_cache_file_is_read_again_and_ignored_when_damaged_or_from_another_driver) {
        const auto file = std::filesystem::path{testing::TempDir()} / "rei_gpu_pipelines.cache";
        std::filesystem::remove(file);

        const auto contents = [&] -> std::string {
            auto source = std::ifstream{file, std::ios::binary};
            return {std::istreambuf_iterator<char>{source}, {}};
        };
        const auto replace = [&](const std::string& bytes) -> void {
            std::ofstream{file, std::ios::binary | std::ios::trunc} << bytes;
        };
        const auto run = [&] -> std::vector<std::string> {
            auto told = std::vector<std::string>{};
            {
                const auto own = vk::instance::make({
                    .validation = vk::validation::full,
                    .trace = true,
                    .on_message = [&](const vk::message& message) -> void {
                        if (message.text.contains("pipeline cache") ||
                            message.severity >= vk::severity::warning) {
                            told.emplace_back(message.text);
                        }
                    },
                });
                EXPECT_TRUE(own) << own.error();
                const auto device = vk::device::make(*own, {.pipeline_cache = file});
                EXPECT_TRUE(device) << device.error();
                const auto shader = shaders::doubling::compute();
                EXPECT_TRUE(shader) << shader.error();
                const auto layout = vk::set_layout::make(
                    *device, {.bindings = shaders::doubling::set_0::bindings(), .pushed = true});
                EXPECT_TRUE(layout) << layout.error();
                EXPECT_TRUE(vk::compute_pipeline::make(*device, {.shader = *shader, .sets = {*layout}}));
            }
            return told;
        };

        EXPECT_EQ(run(), std::vector<std::string>{});
        const auto saved = contents();
        if (saved.size() < 16U + sizeof(VkPipelineCacheHeaderVersionOne)) {
            const auto told = run();
            ASSERT_EQ(told.size(), 1U) << testing::PrintToString(told);
            EXPECT_TRUE(told.front().contains("is ignored: it is too short")) << told.front();
            GTEST_SKIP()
                << "the driver gives less than the header of a cache, as lavapipe does before Mesa 26.2.7";
        }
        EXPECT_EQ(run(),
                  std::vector<std::string>{std::format("pipeline cache: {} bytes read", saved.size() - 16)});

        auto damaged = saved;
        damaged.back() = static_cast<char>(damaged.back() + 1);
        auto foreign = saved;
        foreign[16 + offsetof(VkPipelineCacheHeaderVersionOne, pipelineCacheUUID)]++;
        auto checksum = std::uint64_t{0xcbf29ce484222325};
        for (const auto symbol : std::string_view{foreign}.substr(16)) {
            checksum = (checksum ^ static_cast<std::uint8_t>(symbol)) * 0x100000001b3;
        }
        std::ranges::copy(std::bit_cast<std::array<char, 8>>(checksum), foreign.begin() + 8);

        for (const auto& [bytes, reason] : {
                 std::pair{saved.substr(0, 20), "is ignored: it is too short"},
                 std::pair{damaged, "is ignored: it is damaged"},
                 std::pair{foreign, "is ignored: another device or driver made it"},
             }) {
            replace(bytes);
            const auto told = run();
            ASSERT_EQ(told.size(), 1U) << testing::PrintToString(told);
            EXPECT_TRUE(told.front().contains(reason)) << told.front();
            EXPECT_NE(contents(), bytes);
        }
    }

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
        EXPECT_EQ(made->instance().handle(), instance().handle());
        EXPECT_GT(made->limits().maxImageDimension2D, 0U);
        EXPECT_NE(made->queue().handle(), VK_NULL_HANDLE);
    }

    TEST_F(vulkan, a_physical_device_supports_what_a_device_made_from_it_can_enable) {
        const auto asked = std::vector{
            vk::feature::geometry_shader,
            vk::feature::shader_float16,
            vk::feature::mesh_shader_ext,
            vk::feature::invocation_mask_huawei,
        };
        const auto& physical = device().physical();
        const auto made = vk::device::make(instance(), {.prefer = asked, .physical = physical});
        ASSERT_TRUE(made) << made.error();

        for (const auto feature : asked) {
            EXPECT_EQ(physical.supports(feature), made->has(feature)) << vk::to_string(feature);
        }
        EXPECT_TRUE(physical.supports(vk::feature::timeline_semaphore));
        EXPECT_GE(physical.api_version, VK_API_VERSION_1_4);
        EXPECT_EQ(physical.memory_size, made->memory().size);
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

        auto pictures = std::optional<vk::image>{};
        {
            auto made_pictures = vk::image::make(*made, {
                                                            .format = *format,
                                                            .extent = {.width = 256, .height = 256},
                                                            .usage = vk::image_usage::video_decode_dpb,
                                                            .video_profiles = profiles.list,
                                                            .name = "pictures",
                                                        });
            ASSERT_TRUE(made_pictures) << made_pictures.error();
            pictures = std::move(*made_pictures);
        }
        EXPECT_EQ(pictures->home(), vk::access::video_decode_dpb);
        EXPECT_NE(pictures->view().handle(), VK_NULL_HANDLE);

        auto leaving = graphics.record("leaving");
        leaving.barrier(
            {{.target = *pictures, .from = vk::access::video_decode_dpb, .to = vk::access::undefined}});
        EXPECT_TRUE(
            has_error(graphics.submit(std::move(leaving)), vk::error_code::invalid_argument,
                      "barrier: pictures can't go video_decode_dpb → undefined on the graphics queue"));

        auto blocked = gate{*made, made->queue()};
        const auto shown = graphics.submit(graphics.record("show"));
        ASSERT_TRUE(shown) << shown.error();
        const auto decoded = decoding->submit(decoding->record("decode"), {*shown});
        ASSERT_TRUE(decoded) << decoded.error();
        pictures.reset();

        made->collect();
        EXPECT_FALSE(made->done(*decoded)) << "the video decode queue waits for the graphics queue's gate";
        EXPECT_TRUE(has_error(made->wait(*decoded, std::chrono::milliseconds{1}), vk::error_code::timed_out,
                              "ticket 1 on queue 1 is not done"));
        EXPECT_EQ(take_trace(),
                  (std::vector<std::string>{
                      "submit show: ticket 1",
                      "submit decode: first use: pictures undefined → video_decode_dpb; ticket 1 on "
                      "queue 1",
                  }))
            << "the pictures are kept while the work that moves them home waits";

        blocked.open();
        ASSERT_TRUE(made->wait(*decoded));
        EXPECT_EQ(take_trace(), std::vector<std::string>{"collect: freed pictures"})
            << "the wait for the video decode queue's ticket frees them";

        const auto last = graphics.submit(graphics.record("last"));
        ASSERT_TRUE(last) << last.error();
        ASSERT_TRUE(decoding->submit(decoding->record("last"), {*last}))
            << "work left on both queues for the device's teardown";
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
            }));

        EXPECT_TRUE(misuse([&](vk::commands& recording) -> void { recording.take(*manual); },
                           "take of image 'manual': its home is manual, so handing it over is yours"));
    }

    TEST_F(vulkan, an_image_released_to_its_own_queue_is_used_there_again_only_once_acquired_or_taken) {
        const auto queue = device().queue();
        const auto first = std::vector<std::byte>(64, std::byte{3});
        const auto second = std::vector<std::byte>(64, std::byte{7});

        const auto texture =
            vk::image::make(device(), {
                                          .format = vk::format::r8g8b8a8_unorm,
                                          .extent = {.width = 4, .height = 4},
                                          .usage = vk::image_usage::sampled | vk::image_usage::transfer_src |
                                                   vk::image_usage::transfer_dst,
                                          .name = "texture",
                                      });
        const auto readback = vk::buffer::make(device(), {
                                                             .size = first.size(),
                                                             .usage = vk::buffer_usage::transfer_dst,
                                                             .host = vk::host_access::read_write,
                                                             .name = "readback",
                                                         });
        ASSERT_TRUE(texture) << texture.error();
        ASSERT_TRUE(readback) << readback.error();

        auto sending = queue.record("sending");
        sending.upload(*texture, first);
        sending.release(*texture, queue);
        ASSERT_TRUE(queue.submit(std::move(sending)));

        auto early = queue.record("early");
        early.copy(*texture, *readback);
        EXPECT_TRUE(
            has_error(queue.submit(std::move(early)), vk::error_code::invalid_argument,
                      "submit of early to the graphics queue: it uses image 'texture', which the graphics "
                      "queue released to the graphics queue; acquire or take it first"));

        auto receiving = queue.record("receiving");
        receiving.copy(*texture, *readback);
        receiving.acquire(*texture);
        const auto received = queue.submit(std::move(receiving));
        ASSERT_TRUE(received) << received.error();
        ASSERT_TRUE(device().wait(*received));
        EXPECT_EQ(read<std::byte>(*readback), first);

        auto resending = queue.record("resending");
        resending.upload(*texture, second);
        resending.release(*texture, queue);
        ASSERT_TRUE(queue.submit(std::move(resending)));

        auto taking = queue.record("taking");
        taking.take(*texture);
        taking.copy(*texture, *readback);
        const auto taken = queue.submit(std::move(taking));
        ASSERT_TRUE(taken) << taken.error();
        ASSERT_TRUE(device().wait(*taken));
        EXPECT_EQ(read<std::byte>(*readback), second);

        auto trace = take_trace();
        std::erase_if(trace, [](const std::string& line) -> bool { return line.starts_with("collect"); });
        EXPECT_EQ(
            trace,
            (std::vector<std::string>{
                "sending: upload texture: staging buffer, 64 bytes",
                "sending: upload texture: barrier texture: shader_read → transfer_dst, discard",
                "sending: upload texture: copy staging → texture",
                "sending: release texture: barrier texture: transfer_dst → shader_read",
                "sending: release texture: graphics queue → graphics queue, shader_read → shader_read",
                "submit sending: first use: texture undefined → shader_read; releases texture; ticket 1",
                "early: copy texture → readback: barrier texture: shader_read → transfer_src; "
                "readback: home → transfer_dst",
                "early: end: barrier texture: transfer_src → shader_read; readback: transfer_dst → home",
                "receiving: copy texture → readback: barrier texture: shader_read → transfer_src; "
                "readback: home → transfer_dst",
                "receiving: end: barrier texture: transfer_src → shader_read; readback: transfer_dst "
                "→ home",
                "submit receiving: acquires texture; ticket 2",
                "resending: upload texture: staging buffer, 64 bytes",
                "resending: upload texture: barrier texture: shader_read → transfer_dst, discard",
                "resending: upload texture: copy staging → texture",
                "resending: release texture: barrier texture: transfer_dst → shader_read",
                "resending: release texture: graphics queue → graphics queue, shader_read → "
                "shader_read",
                "submit resending: releases texture; ticket 3",
                "taking: copy texture → readback: barrier texture: shader_read → transfer_src; "
                "readback: home → transfer_dst",
                "taking: end: barrier texture: transfer_src → shader_read; readback: transfer_dst → "
                "home",
                "submit taking: takes texture; ticket 4",
            }));
    }

    TEST_F(vulkan, what_a_hand_over_refuses_is_named_and_a_release_that_never_ran_changes_nothing) {
        const auto queue = device().queue();
        const auto image_options = vk::image_options{
            .format = vk::format::r8g8b8a8_unorm,
            .extent = {.width = 4, .height = 4},
            .usage = vk::image_usage::sampled | vk::image_usage::transfer_src,
            .name = "texture",
        };

        const auto texture = vk::image::make(device(), image_options);
        auto doomed = std::optional<vk::image>{};
        auto manual = vk::image::make(device(), {
                                                    .format = vk::format::r8g8b8a8_unorm,
                                                    .extent = {.width = 4, .height = 4},
                                                    .usage = vk::image_usage::sampled,
                                                    .home = vk::access::manual,
                                                    .name = "manual",
                                                });
        const auto readback = vk::buffer::make(
            device(), {.size = 64, .usage = vk::buffer_usage::transfer_dst, .name = "readback"});
        const auto other = vk::device::make(instance(), {.name = "other"});
        ASSERT_TRUE(texture) << texture.error();
        ASSERT_TRUE(manual) << manual.error();
        ASSERT_TRUE(readback) << readback.error();
        ASSERT_TRUE(other) << other.error();
        {
            auto made = vk::image::make(device(), {
                                                      .format = image_options.format,
                                                      .extent = image_options.extent,
                                                      .usage = image_options.usage,
                                                      .name = "doomed",
                                                  });
            ASSERT_TRUE(made) << made.error();
            doomed = std::move(*made);
        }

        EXPECT_TRUE(misuse([&](vk::commands& commands) -> void { commands.release(*manual, queue); },
                           "release of image 'manual': its home is manual, so handing it over is yours"));
        EXPECT_TRUE(
            misuse([&](vk::commands& commands) -> void { commands.release(*texture, other->queue()); },
                   "release of image 'texture': the queue belongs to another device"));
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                commands.release(*texture, queue);
                commands.copy(*texture, *readback);
            },
            "copy texture → readback: image 'texture' was released to the graphics queue earlier in these "
            "commands"));
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                commands.release(*texture, queue);
                commands.acquire(*texture);
            },
            "acquire of image 'texture': these commands released it to the graphics queue before"));
        EXPECT_TRUE(
            misuse([&](vk::commands& commands) -> void { commands.acquire(*texture); },
                   "submit of unnamed commands to the graphics queue: it acquires image 'texture', which "
                   "the graphics queue holds; nothing released it"));

        auto refused = queue.record("refused");
        refused.release(*texture, queue);
        refused.upload(*texture, std::vector<std::byte>(64));
        EXPECT_TRUE(has_error(queue.submit(std::move(refused)), vk::error_code::invalid_argument,
                              "upload into image 'texture': its usage lacks transfer_dst"));
        {
            auto dropped = queue.record("dropped");
            dropped.release(*texture, queue);
        }
        auto after = queue.record("after");
        after.copy(*texture, *readback);
        const auto copied = queue.submit(std::move(after));
        EXPECT_TRUE(copied) << "the refused and the dropped release left the texture where it was: "
                            << copied.error();

        auto sending = queue.record("sending");
        sending.release(*doomed, queue);
        const auto sent = queue.submit(std::move(sending));
        ASSERT_TRUE(sent) << sent.error();
        auto late = queue.record("late");
        late.acquire(*doomed);
        doomed.reset();
        EXPECT_TRUE(has_error(queue.submit(std::move(late)), vk::error_code::invalid_argument,
                              "submit of late to the graphics queue: it acquires image 'doomed', which was "
                              "destroyed"));
        ASSERT_TRUE(device().wait(*sent));
        EXPECT_EQ(take_trace().back(), "collect: freed doomed")
            << "an image destroyed while released is freed once its release has run";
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
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_CREATE_EXTENDED_USAGE_BIT);
        if (format != vk::format::g8_b8r8_2plane_420_unorm) {
            GTEST_SKIP()
                << "the device's AV1 output isn't NV12 that copies can read and, with extended usage, "
                   "fill";
        }

        auto expected = std::vector<std::uint8_t>(256 * 256 * 3 / 2);
        for (auto i = 0uz; i < expected.size(); i++) {
            expected[i] = static_cast<std::uint8_t>((i * 13) + 7);
        }
        const auto luma = std::span{expected}.first(256 * 256);
        const auto chroma = std::span{expected}.subspan(256 * 256);

        const auto frame = fillable_picture(*made, profiles, *format, "frame");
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
        EXPECT_TRUE(has_error(
            vk::image::make(*made,
                            {
                                .format = vk::format::r8g8b8a8_unorm,
                                .extent = {.width = 256, .height = 256},
                                .usage = vk::image_usage::video_decode_dst,
                                .video_profiles = profiles.list,
                                .name = "unfit",
                            }),
            vk::error_code::invalid_argument,
            std::format("image 'unfit': '{}' doesn't support r8g8b8a8_unorm images with usage "
                        "video_decode_dst and create flags none for its video profiles: no entry of "
                        "vkGetPhysicalDeviceVideoFormatPropertiesKHR matches",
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

    TEST_F(vulkan, a_decode_output_goes_to_the_video_decode_queue_and_back_by_release_and_acquire) {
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

        const auto frame = vk::image::make(
            *made, {
                       .format = *format,
                       .extent = {.width = 256, .height = 256},
                       .usage = vk::image_usage::video_decode_dst | vk::image_usage::transfer_src,
                       .video_profiles = profiles.list,
                       .name = "frame",
                   });
        const auto readback = vk::buffer::make(
            *made, {.size = 256 * 256 * 2, .usage = vk::buffer_usage::transfer_dst, .name = "readback"});
        ASSERT_TRUE(frame) << "making the output picture: " << frame.error();
        ASSERT_TRUE(readback) << readback.error();

        auto send = graphics.record("send");
        send.release(*frame, *decoding);
        const auto sent = graphics.submit(std::move(send));
        ASSERT_TRUE(sent) << "step 1, releasing the unused picture to the video decode queue: "
                          << sent.error();

        auto decode = decoding->record("decode");
        decode.acquire(*frame);
        decode.release(*frame, graphics);
        const auto decoded = decoding->submit(std::move(decode));
        ASSERT_TRUE(decoded) << "step 2, acquiring it there and releasing it back in the same commands: "
                             << decoded.error();

        auto early = graphics.record("early");
        early.copy(*frame, *readback);
        EXPECT_TRUE(has_error(graphics.submit(std::move(early)), vk::error_code::invalid_argument,
                              "submit of early to the graphics queue: it uses image 'frame', which the video "
                              "decode queue released to the graphics queue; acquire or take it first"))
            << "step 3, a copy on the graphics queue before the acquire";

        auto read = graphics.record("read");
        read.acquire(*frame);
        read.copy(*frame, *readback);
        const auto shown = graphics.submit(std::move(read));
        ASSERT_TRUE(shown) << "step 4, acquiring it on the graphics queue and reading it: " << shown.error();
        ASSERT_TRUE(made->wait_idle()) << "step 5, waiting for both queues";

        auto trace = take_trace();
        std::erase_if(trace, [](const std::string& line) -> bool { return line.starts_with("collect"); });
        EXPECT_EQ(trace,
                  (std::vector<std::string>{
                      "send: release frame: graphics queue → video decode queue, transfer_src → "
                      "video_decode_dst",
                      "submit send: first use: frame undefined → transfer_src; releases frame; ticket 1",
                      "decode: release frame: video decode queue → graphics queue, video_decode_dst → "
                      "transfer_src",
                      "submit decode: acquires frame; releases frame; ticket 1 on queue 1",
                      "early: copy frame → readback: barrier readback: home → transfer_dst",
                      "early: end: barrier readback: transfer_dst → home",
                      "read: copy frame → readback: barrier readback: home → transfer_dst",
                      "read: end: barrier readback: transfer_dst → home",
                      "submit read: acquires frame; ticket 2",
                  }))
            << "the first use and the two releases, the refused copy and the acquire, in order";
    }

    TEST_F(vulkan, pictures_handed_over_by_release_and_acquire_and_by_take_end_alike_with_their_contents) {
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
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_CREATE_EXTENDED_USAGE_BIT);
        if (format != vk::format::g8_b8r8_2plane_420_unorm) {
            GTEST_SKIP()
                << "the device's AV1 output isn't NV12 that copies can read and, with extended usage, "
                   "fill";
        }

        auto expected = std::vector<std::uint8_t>(256 * 256 * 3 / 2);
        for (auto i = 0uz; i < expected.size(); i++) {
            expected[i] = static_cast<std::uint8_t>((i * 29) + 5);
        }
        const auto luma = std::span{expected}.first(256 * 256);
        const auto chroma = std::span{expected}.subspan(256 * 256);

        const auto paired = fillable_picture(*made, profiles, *format, "paired");
        const auto taken = fillable_picture(*made, profiles, *format, "taken");
        const auto readback = vk::buffer::make(*made, {
                                                          .size = expected.size() * 2,
                                                          .usage = vk::buffer_usage::transfer_dst,
                                                          .host = vk::host_access::read_write,
                                                          .name = "readback",
                                                      });
        ASSERT_TRUE(paired) << "making the output pictures: " << paired.error();
        ASSERT_TRUE(taken) << "making the output pictures: " << taken.error();
        ASSERT_TRUE(readback) << readback.error();

        auto fill = graphics.record("fill");
        for (const auto& each : {std::cref(*paired), std::cref(*taken)}) {
            fill.upload(each, std::as_bytes(luma), {.plane = 0});
            fill.upload(each, std::as_bytes(chroma), {.plane = 1});
        }
        ASSERT_TRUE(graphics.submit(std::move(fill)))
            << "step 1, filling both pictures on the graphics queue";

        auto send = graphics.record("send");
        send.release(*paired, *decoding);
        ASSERT_TRUE(graphics.submit(std::move(send)))
            << "step 2, releasing one picture to the video decode queue";

        auto decode = decoding->record("decode");
        decode.acquire(*paired);
        decode.take(*taken);
        decode.release(*paired, graphics);
        const auto decoded = decoding->submit(std::move(decode));
        ASSERT_TRUE(decoded) << "step 3, acquiring one and taking the other on the video decode queue: "
                             << decoded.error();

        auto reading = graphics.record("read");
        reading.acquire(*paired);
        reading.take(*taken);
        reading.copy(*paired, *readback, {.plane = 0});
        reading.copy(*paired, *readback, {.plane = 1, .buffer_offset = luma.size()});
        reading.copy(*taken, *readback, {.plane = 0, .buffer_offset = expected.size()});
        reading.copy(*taken, *readback, {.plane = 1, .buffer_offset = expected.size() + luma.size()});
        const auto shown = graphics.submit(std::move(reading));
        ASSERT_TRUE(shown) << "step 4, bringing both back to the graphics queue and reading them: "
                           << shown.error();
        ASSERT_TRUE(made->wait(*shown));

        const auto copied = read<std::uint8_t>(*readback);
        EXPECT_TRUE(std::ranges::equal(std::span{copied}.first(expected.size()), expected))
            << "step 5, the planes of the picture handed over by release and acquire";
        EXPECT_TRUE(std::ranges::equal(std::span{copied}.subspan(expected.size()), expected))
            << "step 5, the planes of the picture handed over by take";

        auto again = graphics.record("again");
        again.copy(*paired, *readback, {.plane = 0});
        again.copy(*taken, *readback, {.plane = 0, .buffer_offset = expected.size()});
        const auto reread = graphics.submit(std::move(again));
        EXPECT_TRUE(reread) << "step 6, both are the graphics queue's without a hand-over: "
                            << reread.error();
        for (const auto& each : {std::cref(*paired), std::cref(*taken)}) {
            auto acquiring = graphics.record("acquiring");
            acquiring.acquire(each);
            EXPECT_TRUE(has_error(graphics.submit(std::move(acquiring)), vk::error_code::invalid_argument,
                                  "which the graphics queue holds; nothing released it"))
                << "step 7, nothing is left to acquire for either picture";
        }
        ASSERT_TRUE(made->wait_idle());
    }

    TEST_F(vulkan, a_hand_over_between_two_queues_refuses_each_step_out_of_order_by_name) {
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

        auto send = graphics.record("send");
        send.release(*frame, *decoding);

        auto decode = decoding->record("decode");
        decode.acquire(*frame);
        EXPECT_TRUE(
            has_error(decoding->submit(std::move(decode)), vk::error_code::invalid_argument,
                      "submit of decode to the video decode queue: it acquires image 'frame', which the "
                      "graphics queue holds; submit its release first"))
            << "step 1, an acquire submitted before its release";

        auto stray = decoding->record("stray");
        stray.release(*frame, graphics);
        EXPECT_TRUE(
            has_error(decoding->submit(std::move(stray)), vk::error_code::invalid_argument,
                      "submit of stray to the video decode queue: it releases image 'frame', which the "
                      "graphics queue holds"))
            << "step 2, a release on the queue that doesn't hold the picture";

        const auto sent = graphics.submit(std::move(send));
        ASSERT_TRUE(sent) << "step 3, the release: " << sent.error();

        auto late = graphics.record("late");
        late.copy(*frame, *readback);
        EXPECT_TRUE(
            has_error(graphics.submit(std::move(late)), vk::error_code::invalid_argument,
                      "submit of late to the graphics queue: it uses image 'frame', which the graphics "
                      "queue released to the video decode queue"))
            << "step 4, a copy on the releasing queue after its release";

        auto back = graphics.record("back");
        back.take(*frame);
        EXPECT_TRUE(
            has_error(graphics.submit(std::move(back)), vk::error_code::invalid_argument,
                      "submit of back to the graphics queue: it takes image 'frame', which the graphics "
                      "queue released to the video decode queue, and the video decode queue hasn't "
                      "acquired it yet"))
            << "step 5, a take on the releasing queue before the acquire";

        auto retry = decoding->record("retry");
        retry.acquire(*frame);
        retry.release(*frame, graphics);
        const auto retried = decoding->submit(std::move(retry));
        ASSERT_TRUE(retried) << "step 6, the acquire after the refusals, with a release back: "
                             << retried.error();

        frame.reset();
        ASSERT_TRUE(made->wait(*retried)) << "step 7, waiting for the video decode queue's release with the "
                                             "picture destroyed between it and its acquire";
        EXPECT_TRUE(std::ranges::contains(take_trace(), std::string{"collect: freed frame"}))
            << "step 7, the picture is freed once its release has run";

        auto doomed = std::optional<vk::image>{};
        {
            auto made_doomed = vk::image::make(
                *made, {
                           .format = *format,
                           .extent = {.width = 256, .height = 256},
                           .usage = vk::image_usage::video_decode_dst | vk::image_usage::transfer_src,
                           .video_profiles = profiles.list,
                           .name = "doomed",
                       });
            ASSERT_TRUE(made_doomed) << "making the output picture: " << made_doomed.error();
            doomed = std::move(*made_doomed);
        }
        auto astray = decoding->record("astray");
        astray.release(*doomed, graphics);
        auto misused = decoding->record("misused");
        misused.barrier(
            {{.target = *doomed, .from = vk::access::video_decode_dst, .to = vk::access::video_decode_dst}});
        auto kept = graphics.record("kept");
        kept.release(*doomed, *decoding);
        doomed.reset();

        EXPECT_TRUE(
            has_error(decoding->submit(std::move(astray)), vk::error_code::invalid_argument,
                      "submit of astray to the video decode queue: it releases image 'doomed', which was "
                      "destroyed while the graphics queue held it"))
            << "step 8, a release by the queue that didn't hold the picture when it was destroyed";
        EXPECT_TRUE(
            has_error(decoding->submit(std::move(misused)), vk::error_code::invalid_argument,
                      "submit of misused to the video decode queue: it uses image 'doomed', which was "
                      "destroyed while the graphics queue held it"))
            << "step 8, a use on the queue that didn't hold the picture when it was destroyed";
        const auto released = graphics.submit(std::move(kept));
        ASSERT_TRUE(released) << "step 9, the release by the queue that held it: " << released.error();
        ASSERT_TRUE(made->wait(*released));
        EXPECT_TRUE(std::ranges::contains(take_trace(), std::string{"collect: freed doomed"}))
            << "step 9, the picture is freed once that release has run";
    }

    TEST_F(vulkan, a_take_submitted_before_a_recorded_release_wins_and_a_take_after_a_release_acquires) {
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
                          VK_IMAGE_USAGE_SAMPLED_BIT);
        if (!format) {
            GTEST_SKIP() << "the device's AV1 output can't be sampled";
        }

        const auto picture = [&](std::string_view name) -> std::expected<vk::image, rei::error> {
            return vk::image::make(*made,
                                   {
                                       .format = *format,
                                       .extent = {.width = 256, .height = 256},
                                       .usage = vk::image_usage::video_decode_dst | vk::image_usage::sampled,
                                       .video_profiles = profiles.list,
                                       .name = std::string{name},
                                   });
        };
        const auto first = picture("first");
        const auto second = picture("second");
        ASSERT_TRUE(first) << "making a sampled output picture: " << first.error();
        ASSERT_TRUE(second) << "making a sampled output picture: " << second.error();
        EXPECT_EQ(first->home(), vk::access::shader_read);

        const auto chroma = vk::image_view::make(*first, {.plane = 1, .name = "chroma"});
        ASSERT_TRUE(chroma) << "viewing a plane of a sampled output picture: " << chroma.error();
        EXPECT_EQ(chroma->extent().width, 128U);

        auto send = graphics.record("send");
        send.release(*first, *decoding);
        send.release(*second, *decoding);

        auto decode = decoding->record("decode");
        decode.take(*first);
        ASSERT_TRUE(decoding->submit(std::move(decode)))
            << "step 1, a take submitted before a recorded release";
        EXPECT_TRUE(
            has_error(graphics.submit(std::move(send)), vk::error_code::invalid_argument,
                      "submit of send to the graphics queue: it releases image 'first', which the video "
                      "decode queue holds"))
            << "step 2, the release that lost to the take";

        auto resend = graphics.record("resend");
        resend.release(*second, *decoding);
        ASSERT_TRUE(graphics.submit(std::move(resend)))
            << "step 3, the refused release left the other picture";

        auto again = decoding->record("again");
        again.take(*second);
        ASSERT_TRUE(decoding->submit(std::move(again)))
            << "step 4, a take of a picture released to its queue";

        auto show = graphics.record("show");
        show.take(*first);
        show.take(*second);
        const auto shown = graphics.submit(std::move(show));
        ASSERT_TRUE(shown) << "step 5, both back to the graphics queue: " << shown.error();
        ASSERT_TRUE(made->wait(*shown));

        EXPECT_EQ(
            take_trace(),
            (std::vector<std::string>{
                "send: release first: graphics queue → video decode queue, shader_read → video_decode_dst",
                "send: release second: graphics queue → video decode queue, shader_read → "
                "video_decode_dst",
                "submit decode: first use: first undefined → video_decode_dst; ticket 1 on queue 1",
                "resend: release second: graphics queue → video decode queue, shader_read → "
                "video_decode_dst",
                "submit resend: first use: second undefined → shader_read; releases second; ticket 1",
                "submit again: takes second; ticket 2 on queue 1",
                "hand over first: video decode queue → graphics queue, video_decode_dst → shader_read; "
                "ticket 3 on queue 1",
                "hand over second: video decode queue → graphics queue, video_decode_dst → shader_read; "
                "ticket 3 on queue 1",
                "submit show: takes first, second; ticket 2",
            }))
            << "the take of the unused picture, the refused release, the take that acquires and the two "
               "hidden releases, in order";
    }

    TEST_F(vulkan, a_sampled_decode_output_read_whole_by_a_shader_is_refused_by_name) {
        const auto made = vk::device::make(instance(), {.video_decode = true, .name = "video"});
        ASSERT_TRUE(made) << made.error();

        if (!made->video_decode_queue() || !made->has_extension(VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME)) {
            GTEST_SKIP() << "the device has no video decode queue for AV1";
        }

        const auto profiles = av1_main{};
        const auto format =
            decode_format(instance(), *made, profiles.list, VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR,
                          VK_IMAGE_USAGE_SAMPLED_BIT);
        if (!format) {
            GTEST_SKIP() << "the device's AV1 output can't be sampled";
        }

        const auto frame =
            vk::image::make(*made, {
                                       .format = *format,
                                       .extent = {.width = 256, .height = 256},
                                       .usage = vk::image_usage::video_decode_dst | vk::image_usage::sampled,
                                       .video_profiles = profiles.list,
                                       .name = "frame",
                                   });
        const auto samples = vk::buffer::make(
            *made, {.size = 64, .usage = vk::buffer_usage::storage_buffer, .name = "samples"});
        ASSERT_TRUE(frame) << "making a sampled output picture: " << frame.error();
        ASSERT_TRUE(samples) << samples.error();
        const auto chroma = vk::image_view::make(*frame, {.plane = 1});
        ASSERT_TRUE(chroma) << chroma.error();

        const auto shader = shaders::planes::compute();
        ASSERT_TRUE(shader) << shader.error();
        const auto layout =
            vk::set_layout::make(*made, {.bindings = shaders::planes::set_0::bindings(), .pushed = true});
        ASSERT_TRUE(layout) << layout.error();
        const auto pipeline = vk::compute_pipeline::make(*made, {.shader = *shader, .sets = {*layout}});
        ASSERT_TRUE(pipeline) << pipeline.error();

        auto commands = made->queue().record("whole");
        {
            auto pass = commands.compute();
            pass.bind(*pipeline);
            pass.push_descriptors(
                shaders::planes::set_0{.luma = frame->view(), .chroma = *chroma, .samples = *samples});
        }
        EXPECT_TRUE(has_error(made->queue().submit(std::move(commands)), vk::error_code::invalid_argument,
                              "binding 0: shaders read image 'frame' one plane at a time, so write a view of "
                              "one of its planes"));
    }

    TEST_F(vulkan, a_claim_drops_contents_and_a_pending_release_on_one_family_and_refuses_by_name) {
        const auto queue = device().queue();
        const auto first = std::vector<std::byte>(64, std::byte{3});
        const auto second = std::vector<std::byte>(64, std::byte{7});

        const auto texture =
            vk::image::make(device(), {
                                          .format = vk::format::r8g8b8a8_unorm,
                                          .extent = {.width = 4, .height = 4},
                                          .usage = vk::image_usage::sampled | vk::image_usage::transfer_src |
                                                   vk::image_usage::transfer_dst,
                                          .name = "texture",
                                      });
        auto manual = vk::image::make(device(), {
                                                    .format = vk::format::r8g8b8a8_unorm,
                                                    .extent = {.width = 4, .height = 4},
                                                    .usage = vk::image_usage::sampled,
                                                    .home = vk::access::manual,
                                                    .name = "manual",
                                                });
        auto doomed = std::optional<vk::image>{};
        const auto readback = vk::buffer::make(device(), {
                                                             .size = first.size(),
                                                             .usage = vk::buffer_usage::transfer_dst,
                                                             .host = vk::host_access::read_write,
                                                             .name = "readback",
                                                         });
        ASSERT_TRUE(texture) << texture.error();
        ASSERT_TRUE(manual) << manual.error();
        ASSERT_TRUE(readback) << readback.error();
        {
            auto made = vk::image::make(device(), {
                                                      .format = vk::format::r8g8b8a8_unorm,
                                                      .extent = {.width = 4, .height = 4},
                                                      .usage = vk::image_usage::sampled,
                                                      .name = "doomed",
                                                  });
            ASSERT_TRUE(made) << made.error();
            doomed = std::move(*made);
        }

        auto sending = queue.record("sending");
        sending.upload(*texture, first);
        sending.release(*texture, queue);
        ASSERT_TRUE(queue.submit(std::move(sending))) << "step 1, a release nobody acquires";

        auto refused = queue.record("refused");
        refused.claim(*texture);
        refused.acquire(*manual);
        EXPECT_FALSE(queue.submit(std::move(refused)))
            << "step 2, a claiming submit refused for another image";

        auto claiming = queue.record("claiming");
        claiming.claim(*texture);
        claiming.upload(*texture, second);
        claiming.copy(*texture, *readback);
        const auto claimed = queue.submit(std::move(claiming));
        ASSERT_TRUE(claimed) << "step 3, claiming the released texture: " << claimed.error();
        ASSERT_TRUE(device().wait(*claimed));
        EXPECT_EQ(read<std::byte>(*readback), second);

        auto late = queue.record("late");
        late.acquire(*texture);
        EXPECT_TRUE(has_error(queue.submit(std::move(late)), vk::error_code::invalid_argument,
                              "submit of late to the graphics queue: it acquires image 'texture', which the "
                              "graphics queue holds; nothing released it"))
            << "step 4, the claim dropped the release";

        auto again = queue.record("again");
        again.claim(*texture);
        again.copy(*texture, *readback);
        ASSERT_TRUE(queue.submit(std::move(again))) << "step 5, claiming what the queue holds";

        auto trace = take_trace();
        std::erase_if(trace, [](const std::string& line) -> bool { return line.starts_with("collect"); });
        EXPECT_EQ(
            trace,
            (std::vector<std::string>{
                "sending: upload texture: staging buffer, 64 bytes",
                "sending: upload texture: barrier texture: shader_read → transfer_dst, discard",
                "sending: upload texture: copy staging → texture",
                "sending: release texture: barrier texture: transfer_dst → shader_read",
                "sending: release texture: graphics queue → graphics queue, shader_read → shader_read",
                "submit sending: first use: texture undefined → shader_read, doomed undefined → shader_read; "
                "releases texture; ticket 1",
                "claiming: upload texture: staging buffer, 64 bytes",
                "claiming: upload texture: barrier texture: shader_read → transfer_dst, discard",
                "claiming: upload texture: copy staging → texture",
                "claiming: copy texture → readback: barrier texture: transfer_dst → transfer_src (folded); "
                "readback: home → transfer_dst",
                "claiming: end: barrier texture: transfer_src → shader_read; readback: transfer_dst → home",
                "submit claiming: claims texture after ticket 1; ticket 2",
                "again: copy texture → readback: barrier texture: shader_read → transfer_src; "
                "readback: home → transfer_dst",
                "again: end: barrier texture: transfer_src → shader_read; readback: transfer_dst → home",
                "submit again: claims texture; ticket 3",
            }));

        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                commands.copy(*texture, *readback);
                commands.claim(*texture);
            },
            "claim of image 'texture': these commands use it before, and a claim drops its contents"));
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                commands.acquire(*texture);
                commands.claim(*texture);
            },
            "claim of image 'texture': these commands acquire it, which keeps its contents"));
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                commands.claim(*texture);
                commands.take(*texture);
            },
            "take of image 'texture': these commands claim it, which drops its contents"));
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                commands.release(*texture, queue);
                commands.claim(*texture);
            },
            "claim of image 'texture': these commands released it to the graphics queue before"));
        EXPECT_TRUE(misuse([&](vk::commands& commands) -> void { commands.claim(*manual); },
                           "claim of image 'manual': its home is manual, so handing it over is yours"));

        auto orphaned = queue.record("orphaned");
        orphaned.claim(*doomed);
        doomed.reset();
        EXPECT_TRUE(has_error(queue.submit(std::move(orphaned)), vk::error_code::invalid_argument,
                              "submit of orphaned to the graphics queue: it claims image 'doomed', which was "
                              "destroyed"));
        ASSERT_TRUE(device().wait_idle());
    }

    TEST_F(vulkan, a_claim_takes_a_picture_from_every_state_a_pooled_picture_is_in_without_a_hidden_submit) {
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

        const auto frame = vk::image::make(
            *made, {
                       .format = *format,
                       .extent = {.width = 256, .height = 256},
                       .usage = vk::image_usage::video_decode_dst | vk::image_usage::transfer_src,
                       .video_profiles = profiles.list,
                       .name = "frame",
                   });
        const auto readback = vk::buffer::make(
            *made, {.size = 256 * 256 * 2, .usage = vk::buffer_usage::transfer_dst, .name = "readback"});
        ASSERT_TRUE(frame) << "making the output picture: " << frame.error();
        ASSERT_TRUE(readback) << readback.error();

        const auto decode = [&](std::string_view name,
                                bool released) -> std::expected<vk::ticket, rei::error> {
            auto commands = decoding->record(name);
            commands.claim(*frame);
            commands.barrier({
                {
                    .target = *frame,
                    .from = vk::access::video_decode_dst,
                    .to = vk::access::video_decode_dst,
                },
            });
            if (released) {
                commands.release(*frame, graphics);
            }

            return decoding->submit(std::move(commands));
        };

        ASSERT_TRUE(decode("unused", true)) << "step 1, claiming a picture never used";
        ASSERT_TRUE(decode("unread", false)) << "step 2, claiming it released and never acquired";

        auto late = graphics.record("late");
        late.acquire(*frame);
        EXPECT_TRUE(
            has_error(graphics.submit(std::move(late)), vk::error_code::invalid_argument,
                      "submit of late to the graphics queue: it acquires image 'frame', which the video "
                      "decode queue holds; submit its release first"))
            << "step 3, the claim dropped the release";

        ASSERT_TRUE(decode("released", true)) << "step 4, claiming what the video decode queue holds";

        auto read = graphics.record("read");
        read.acquire(*frame);
        read.copy(*frame, *readback, {.plane = 0});
        ASSERT_TRUE(graphics.submit(std::move(read))) << "step 5, acquiring the released picture";

        const auto reclaimed = decode("reread", true);
        ASSERT_TRUE(reclaimed) << "step 6, claiming it from the graphics queue: " << reclaimed.error();
        ASSERT_TRUE(made->wait_idle());

        auto trace = take_trace();
        std::erase_if(trace, [](const std::string& line) -> bool { return line.starts_with("collect"); });
        EXPECT_EQ(trace,
                  (std::vector<std::string>{
                      "unused: release frame: barrier frame: video_decode_dst → video_decode_dst",
                      "unused: release frame: video decode queue → graphics queue, video_decode_dst → "
                      "transfer_src",
                      "submit unused: claims frame; releases frame; ticket 1 on queue 1",
                      "unread: end: barrier frame: video_decode_dst → video_decode_dst",
                      "submit unread: claims frame after ticket 1 on queue 1; ticket 2 on queue 1",
                      "released: release frame: barrier frame: video_decode_dst → video_decode_dst",
                      "released: release frame: video decode queue → graphics queue, video_decode_dst → "
                      "transfer_src",
                      "submit released: claims frame; releases frame; ticket 3 on queue 1",
                      "read: copy frame → readback: barrier readback: home → transfer_dst",
                      "read: end: barrier readback: transfer_dst → home",
                      "submit read: acquires frame; ticket 1",
                      "reread: release frame: barrier frame: video_decode_dst → video_decode_dst",
                      "reread: release frame: video decode queue → graphics queue, video_decode_dst → "
                      "transfer_src",
                      "submit reread: claims frame after ticket 1; releases frame; ticket 4 on queue 1",
                  }))
            << "a claim from each state, no hand over line, the late acquire refused";
    }

    TEST_F(vulkan, a_claim_waits_for_what_the_holding_queue_submitted_before_it) {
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

        const auto frame = vk::image::make(
            *made, {
                       .format = *format,
                       .extent = {.width = 256, .height = 256},
                       .usage = vk::image_usage::video_decode_dst | vk::image_usage::transfer_src,
                       .video_profiles = profiles.list,
                       .name = "frame",
                   });
        const auto readback = vk::buffer::make(
            *made, {.size = 256 * 256 * 2, .usage = vk::buffer_usage::transfer_dst, .name = "readback"});
        ASSERT_TRUE(frame) << "making the output picture: " << frame.error();
        ASSERT_TRUE(readback) << readback.error();

        auto first = graphics.record("first");
        first.copy(*frame, *readback, {.plane = 0});
        ASSERT_TRUE(graphics.submit(std::move(first))) << "step 1, the graphics queue uses the picture";

        auto claimed = std::expected<vk::ticket, rei::error>{};
        {
            auto blocked = gate{*made, made->queue()};
            auto copying = graphics.record("copying");
            copying.copy(*frame, *readback, {.plane = 0});
            ASSERT_TRUE(graphics.submit(std::move(copying))) << "step 2, a copy held back by the gate";

            auto claiming = decoding->record("claiming");
            claiming.claim(*frame);
            claimed = decoding->submit(std::move(claiming));
            ASSERT_TRUE(claimed) << "step 3, claiming the picture: " << claimed.error();
            EXPECT_FALSE(made->wait(*claimed, std::chrono::milliseconds{50}))
                << "step 4, the claim waits for the held-back copy";

            blocked.open();
            ASSERT_TRUE(made->wait(*claimed)) << "step 5, the gate opened";
            ASSERT_TRUE(made->wait_idle());
        }

        auto trace = take_trace();
        std::erase_if(trace, [](const std::string& line) -> bool {
            return line.starts_with("collect") || !line.starts_with("submit");
        });
        EXPECT_EQ(trace, (std::vector<std::string>{
                             "submit first: first use: frame undefined → transfer_src; ticket 1",
                             "submit copying: ticket 2",
                             "submit claiming: claims frame after ticket 2; ticket 1 on queue 1",
                         }));
    }

    TEST_F(vulkan, claims_racing_releases_on_the_other_queue_wait_for_them) {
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

        const auto frame = vk::image::make(
            *made, {
                       .format = *format,
                       .extent = {.width = 64, .height = 32},
                       .usage = vk::image_usage::video_decode_dst | vk::image_usage::transfer_src,
                       .video_profiles = profiles.list,
                       .name = "frame",
                   });
        const auto readback = vk::buffer::make(
            *made, {.size = 64 * 32, .usage = vk::buffer_usage::transfer_dst, .name = "readback"});
        ASSERT_TRUE(frame) << "making the output picture: " << frame.error();
        ASSERT_TRUE(readback) << readback.error();

        constexpr auto rounds = 200U;
        auto refused = std::atomic<std::uint32_t>{};
        {
            const auto reading = std::jthread([&] -> void {
                for (auto round = 0U; round < rounds; round++) {
                    auto commands = graphics.record("read");
                    commands.claim(*frame);
                    commands.copy(*frame, *readback, {.plane = 0});
                    commands.release(*frame, *decoding);
                    refused += graphics.submit(std::move(commands)) ? 0U : 1U;
                }
            });
            for (auto round = 0U; round < rounds; round++) {
                auto commands = decoding->record("decode");
                commands.claim(*frame);
                commands.barrier({
                    {
                        .target = *frame,
                        .from = vk::access::video_decode_dst,
                        .to = vk::access::video_decode_dst,
                    },
                });
                commands.release(*frame, graphics);
                refused += decoding->submit(std::move(commands)) ? 0U : 1U;
            }
        }
        ASSERT_TRUE(made->wait_idle());
        EXPECT_EQ(refused.load(), 0U)
            << "a claim takes the picture from every state the other queue leaves it in";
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

    TEST_F(vulkan, implied_capabilities_need_their_features_like_declared_ones) {
        const auto halves = shaders::halves::compute();
        const auto layered = shaders::layered::compute();
        ASSERT_TRUE(halves) << halves.error();
        ASSERT_TRUE(layered) << layered.error();

        const auto partial = vk::device::make(
            instance(),
            {.prefer = {vk::feature::uniform_and_storage_buffer16_bit_access, vk::feature::shader_float16}});
        const auto complete =
            vk::device::make(instance(), {
                                             .prefer =
                                                 {
                                                     vk::feature::storage_buffer16_bit_access,
                                                     vk::feature::uniform_and_storage_buffer16_bit_access,
                                                     vk::feature::shader_float16,
                                                 },
                                         });
        ASSERT_TRUE(partial) << partial.error();
        ASSERT_TRUE(complete) << complete.error();
        if (!partial->has(vk::feature::uniform_and_storage_buffer16_bit_access) ||
            !partial->has(vk::feature::shader_float16) ||
            !complete->has(vk::feature::storage_buffer16_bit_access)) {
            GTEST_SKIP() << "the device lacks 16-bit storage or half floats";
        }

        const auto partial_layout =
            vk::set_layout::make(*partial, {.bindings = shaders::halves::set_0::bindings(), .pushed = true});
        ASSERT_TRUE(partial_layout) << partial_layout.error();
        EXPECT_TRUE(has_error(
            vk::compute_pipeline::make(*partial,
                                       {.shader = *halves, .sets = {*partial_layout}, .name = "halves"}),
            vk::error_code::missing_feature,
            "compute pipeline 'halves': the compute shader declares UniformAndStorageBuffer16BitAccess, "
            "which implies StorageBuffer16BitAccess, which needs the feature storage_buffer16_bit_access"));

        const auto layout =
            vk::set_layout::make(*complete, {.bindings = shaders::halves::set_0::bindings(), .pushed = true});
        ASSERT_TRUE(layout) << layout.error();
        const auto pipeline =
            vk::compute_pipeline::make(*complete, {.shader = *halves, .sets = {*layout}, .name = "halves"});
        ASSERT_TRUE(pipeline) << pipeline.error();

        auto input = vk::buffer::make(*complete, {
                                                     .size = 2 * sizeof(std::uint16_t),
                                                     .usage = vk::buffer_usage::storage_buffer,
                                                     .host = vk::host_access::write,
                                                     .name = "halves",
                                                 });
        const auto output = vk::buffer::make(*complete, {
                                                            .size = 2 * sizeof(float),
                                                            .usage = vk::buffer_usage::storage_buffer,
                                                            .host = vk::host_access::read_write,
                                                            .name = "floats",
                                                        });
        ASSERT_TRUE(input) << input.error();
        ASSERT_TRUE(output) << output.error();
        const auto bits = std::array<std::uint16_t, 2>{0x3C00, 0xC000};
        ASSERT_TRUE(input->write(std::as_bytes(std::span{bits})));

        const auto queue = complete->queue();
        auto commands = queue.record("widen");
        {
            auto pass = commands.compute();
            pass.bind(*pipeline);
            pass.push_descriptors(shaders::halves::set_0{.halves = *input, .floats = *output});
            pass.dispatch(2);
        }
        const auto ticket = queue.submit(std::move(commands));
        ASSERT_TRUE(ticket) << ticket.error();
        ASSERT_TRUE(complete->wait(*ticket));
        EXPECT_EQ(read<float>(*output), (std::vector<float>{1.0F, -2.0F}));

        const auto layering =
            vk::device::make(instance(), {
                                             .require =
                                                 {
                                                     vk::feature::multi_viewport,
                                                     vk::feature::shader_output_viewport_index,
                                                     vk::feature::shader_output_layer,
                                                 },
                                             .extensions = {"VK_EXT_shader_viewport_index_layer"},
                                         });
        ASSERT_TRUE(layering) << layering.error();
        const auto layered_layout = vk::set_layout::make(
            *layering, {.bindings = shaders::layered::set_0::bindings(), .pushed = true});
        ASSERT_TRUE(layered_layout) << layered_layout.error();
        EXPECT_TRUE(
            has_error(vk::compute_pipeline::make(
                          *layering, {.shader = *layered, .sets = {*layered_layout}, .name = "layered"}),
                      vk::error_code::missing_feature,
                      "compute pipeline 'layered': the compute shader declares ShaderViewportIndexLayerEXT, "
                      "which implies Geometry, which needs the feature geometry_shader"));
    }

    TEST_F(vulkan, lists_cooperative_matrices_only_with_the_feature_enabled) {
        const auto without = device().cooperative_matrices();
        ASSERT_TRUE(without) << without.error();
        EXPECT_TRUE(without->empty());

        const auto made = vk::device::make(instance(), {.prefer = {vk::feature::cooperative_matrix_khr}});
        ASSERT_TRUE(made) << made.error();
        if (!made->has(vk::feature::cooperative_matrix_khr)) {
            GTEST_SKIP() << "the device lacks cooperative_matrix_khr";
        }

        const auto listed = made->cooperative_matrices();
        ASSERT_TRUE(listed) << listed.error();
        EXPECT_FALSE(listed->empty());
        for (const auto& entry : *listed) {
            EXPECT_GT(entry.rows, 0U);
            EXPECT_GT(entry.columns, 0U);
            EXPECT_GT(entry.inner, 0U);
        }
    }

    TEST_F(vulkan, a_device_asked_for_a_compute_queue_is_made_and_says_whether_it_has_one) {
        const auto made = vk::device::make(instance(), {.compute = true, .name = "computing"});
        ASSERT_TRUE(made) << made.error();

        const auto& raw = instance().raw();
        auto count = std::uint32_t{};
        raw.vkGetPhysicalDeviceQueueFamilyProperties(made->physical().handle, &count, nullptr);
        auto families = std::vector<VkQueueFamilyProperties>(count);
        raw.vkGetPhysicalDeviceQueueFamilyProperties(made->physical().handle, &count, families.data());
        const auto computes_only = [](const VkQueueFamilyProperties& family) -> bool {
            return (family.queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                   VK_QUEUE_COMPUTE_BIT;
        };

        const auto computing = made->compute_queue();
        EXPECT_EQ(computing.has_value(), std::ranges::any_of(families, computes_only));
        EXPECT_TRUE(!computing || computes_only(families[computing->family()]));
        EXPECT_FALSE(device().compute_queue());

        const auto queue = computing.value_or(made->queue());
        const auto ticket = queue.submit(queue.record("either"));
        ASSERT_TRUE(ticket) << ticket.error();
        EXPECT_TRUE(made->wait(*ticket));
    }

    TEST_F(vulkan, work_on_the_compute_queue_is_seen_by_the_graphics_queue_after_its_ticket) {
        const auto made = vk::device::make(instance(), {.compute = true, .name = "computing"});
        ASSERT_TRUE(made) << made.error();
        const auto computing = made->compute_queue();
        if (!computing) {
            GTEST_SKIP() << "the device has no compute queue without graphics";
        }

        const auto numbers = vk::buffer::make(
            *made, {
                       .size = 256 * sizeof(float),
                       .usage = vk::buffer_usage::storage_buffer | vk::buffer_usage::transfer_src |
                                vk::buffer_usage::transfer_dst | vk::buffer_usage::uniform_buffer |
                                vk::buffer_usage::vertex_buffer | vk::buffer_usage::index_buffer,
                       .name = "numbers",
                   });
        const auto copied = vk::buffer::make(*made, {
                                                        .size = 256 * sizeof(float),
                                                        .usage = vk::buffer_usage::storage_buffer |
                                                                 vk::buffer_usage::transfer_src |
                                                                 vk::buffer_usage::transfer_dst,
                                                        .name = "copied",
                                                    });
        const auto readback = vk::buffer::make(*made, {
                                                          .size = 256 * sizeof(float),
                                                          .usage = vk::buffer_usage::transfer_dst,
                                                          .host = vk::host_access::read_write,
                                                          .name = "readback",
                                                      });
        const auto canvas =
            vk::image::make(*made, {
                                       .format = vk::format::r8g8b8a8_unorm,
                                       .extent = {.width = 4, .height = 4},
                                       .usage = vk::image_usage::storage | vk::image_usage::color_attachment |
                                                vk::image_usage::transfer_dst,
                                       .name = "canvas",
                                   });
        ASSERT_TRUE(numbers) << numbers.error();
        ASSERT_TRUE(copied) << copied.error();
        ASSERT_TRUE(readback) << readback.error();
        ASSERT_TRUE(canvas) << canvas.error();

        const auto doubling_shader = shaders::doubling::compute();
        const auto filling_shader = shaders::fill::compute();
        ASSERT_TRUE(doubling_shader) << doubling_shader.error();
        ASSERT_TRUE(filling_shader) << filling_shader.error();
        const auto buffers =
            vk::set_layout::make(*made, {.bindings = shaders::doubling::set_0::bindings(), .pushed = true});
        const auto images =
            vk::set_layout::make(*made, {.bindings = shaders::fill::set_0::bindings(), .pushed = true});
        ASSERT_TRUE(buffers) << buffers.error();
        ASSERT_TRUE(images) << images.error();
        const auto doubling =
            vk::compute_pipeline::make(*made, {.shader = *doubling_shader, .sets = {*buffers}});
        const auto filling =
            vk::compute_pipeline::make(*made, {
                                                  .shader = *filling_shader,
                                                  .sets = {*images},
                                                  .push_constant_size = sizeof(shaders::fill::constants),
                                                  .name = "filling",
                                              });
        ASSERT_TRUE(doubling) << doubling.error();
        ASSERT_TRUE(filling) << filling.error();
        const auto timer = vk::timer::make(*made, {.marks = 1});
        ASSERT_TRUE(timer) << timer.error();

        const auto threes = std::vector<float>(256, 3.0f);
        auto blocked = gate{*made, *computing};
        auto work = computing->record("work");
        work.mark(*timer, 0);
        work.upload(*numbers, std::as_bytes(std::span{threes}));
        {
            auto pass = work.compute();
            pass.bind(*doubling);
            pass.push_descriptors(shaders::doubling::set_0{.numbers = *numbers});
            pass.dispatch(256 / shaders::doubling::local_size.width);
        }
        work.barrier(
            {{.target = *numbers, .from = vk::access::shader_write, .to = vk::access::transfer_src}});
        work.copy(*numbers, *copied);
        const auto worked = computing->submit(std::move(work));
        ASSERT_TRUE(worked) << worked.error();
        EXPECT_EQ(worked->queue, 1U);

        auto show = made->queue().record("show");
        show.copy(*copied, *readback);
        const auto shown = made->queue().submit(std::move(show), {*worked});
        ASSERT_TRUE(shown) << shown.error();
        EXPECT_FALSE(made->done(*shown));
        blocked.open();
        ASSERT_TRUE(made->wait(*shown));
        EXPECT_EQ(read<float>(*readback), std::vector<float>(256, 6.0f));

        const auto refused = [&](const auto& record, std::string_view mentioned) -> testing::AssertionResult {
            auto commands = computing->record();
            record(commands);
            return has_error(computing->submit(std::move(commands)), vk::error_code::invalid_argument,
                             mentioned);
        };
        EXPECT_TRUE(refused(
            [&](vk::commands& commands) -> void { commands.upload(*canvas, std::vector<std::byte>(64)); },
            "upload into an image: the compute queue has no graphics"));
        EXPECT_TRUE(refused(
            [&](vk::commands& commands) -> void {
                const auto pass = commands.render({.color = {{.target = *canvas}}});
            },
            "render: the compute queue has no graphics"));
        EXPECT_TRUE(refused(
            [&](vk::commands& commands) -> void {
                auto pass = commands.compute();
                pass.bind(*filling);
            },
            "bind of compute pipeline 'filling' in an unnamed compute pass: it uses images, which stay on "
            "the "
            "graphics queue"));
        ASSERT_TRUE(made->wait_idle());
    }

    TEST_F(vulkan, memory_in_use_grows_by_a_new_buffer) {
        constexpr auto size = std::uint64_t{64} << 20;

        const auto& raw = instance().raw();
        auto count = std::uint32_t{};
        raw.vkEnumerateDeviceExtensionProperties(device().physical().handle, nullptr, &count, nullptr);
        auto extensions = std::vector<VkExtensionProperties>(count);
        raw.vkEnumerateDeviceExtensionProperties(device().physical().handle, nullptr, &count,
                                                 extensions.data());
        const auto reported =
            std::ranges::contains(extensions, std::string_view{VK_EXT_MEMORY_BUDGET_EXTENSION_NAME},
                                  [](const VkExtensionProperties& extension) -> std::string_view {
                                      return extension.extensionName;
                                  });
        EXPECT_EQ(device().has_extension(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME), reported);

        const auto before = device().memory();
        const auto buffer = vk::buffer::make(
            device(), {.size = size, .usage = vk::buffer_usage::storage_buffer, .name = "large"});
        ASSERT_TRUE(buffer) << buffer.error();
        const auto after = device().memory();

        EXPECT_GE(after.used, before.used + size);
        EXPECT_EQ(after.size, before.size);
        EXPECT_GT(after.budget, 0U);
        EXPECT_LE(after.budget, after.size);
    }
} // namespace rei::gpu::tests
