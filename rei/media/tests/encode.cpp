#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/gpu/tests/gate.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/gpu/vk/raw.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/video/av1.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/vk/session.hpp"
#include "rei/media/vk/video.hpp"

namespace rei::media::tests {
    namespace {
        constexpr auto patience = std::chrono::seconds{10};

        class media_encode : public testing::Test {
          private:
            struct log {
                std::mutex mutex;
                std::vector<std::string> messages;
            };

            std::shared_ptr<media_encode::log> m_log{std::make_shared<media_encode::log>()};
            std::optional<gpu::vk::instance> m_instance;
            std::optional<gpu::vk::device> m_device;

          protected:
            auto SetUp() -> void override {
                const auto* const required = std::getenv("REI_GPU_VK_REQUIRE_DRIVER");
                const auto unavailable = [&](const rei::error& error) -> bool {
                    const auto code = error.code();
                    return (required == nullptr || std::string_view{required} != "1") &&
                           (code == gpu::vk::error_code::loader_not_found ||
                            code == gpu::vk::error_code::missing_layer ||
                            code == gpu::vk::error_code::missing_extension ||
                            code == gpu::vk::error_code::no_suitable_device);
                };

                auto instance = gpu::vk::instance::make({
                    .validation = gpu::vk::validation::full,
                    .on_message = [log = m_log](const gpu::vk::message& message) -> void {
                        if (message.severity >= gpu::vk::severity::warning) {
                            const auto lock = std::scoped_lock{log->mutex};
                            log->messages.push_back(std::format("{}: {}", message.id, message.text));
                        }
                    },
                });
                if (!instance && unavailable(instance.error())) {
                    GTEST_SKIP() << instance.error();
                }
                ASSERT_TRUE(instance) << instance.error();

                auto device = gpu::vk::device::make(*instance, {
                                                                   .video_decode = true,
                                                                   .video_encode = true,
                                                                   .name = "encode",
                                                               });
                if (!device && unavailable(device.error())) {
                    GTEST_SKIP() << device.error();
                }
                ASSERT_TRUE(device) << device.error();

                m_instance = std::move(*instance);
                m_device = std::move(*device);
            }

            auto TearDown() -> void override {
                m_device.reset();
                m_instance.reset();

                if (!IsSkipped()) {
                    EXPECT_TRUE(m_log->messages.empty()) << testing::PrintToString(m_log->messages);
                }
            }

            [[nodiscard]] auto instance() const -> const gpu::vk::instance& { return *m_instance; }
            [[nodiscard]] auto device() const -> const gpu::vk::device& { return *m_device; }
            [[nodiscard]] auto encodes() const -> bool {
                return m_device->video_encode_queue() &&
                       m_device->has_extension(VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME);
            }
        };

        struct av1_profiles {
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

            av1_profiles() = default;
            av1_profiles(const av1_profiles& other) = delete;
            auto operator=(const av1_profiles& other) -> av1_profiles& = delete;
        };

        auto moving(std::uint32_t across, std::uint32_t down, std::uint32_t time, VkExtent2D extent)
            -> std::array<std::uint8_t, 3> {
            const auto wave = [](std::uint32_t value) -> std::uint8_t {
                const auto phase = value % 512;
                return static_cast<std::uint8_t>(phase < 256 ? phase : 511 - phase);
            };
            const auto side = extent.height / 8;
            const auto left = (time * 4) % extent.width;
            const auto top = (extent.height / 4) + ((time * 3) % (extent.height / 2));
            if (across >= left && across < left + (2 * side) && down >= top && down < top + (2 * side)) {
                return {230, 40, 60};
            }

            return {
                wave((across * 2) + (time * 6)),
                wave((down * 3) + (time * 4) + 128),
                wave(across + down + (time * 10) + 300),
            };
        }

        auto rounded(double value) -> std::int32_t {
            return static_cast<std::int32_t>(std::clamp(std::floor(value + 0.5), 0.0, 255.0));
        }

        template <typename ColourType>
        auto reference(VkExtent2D extent, const ColourType& colour_of) -> std::vector<std::int32_t> {
            const auto luma_of = [](std::array<double, 3> rgb) -> double {
                return (0.2126 * rgb[0]) + (0.7152 * rgb[1]) + (0.0722 * rgb[2]);
            };
            const auto unit = [&](std::uint32_t across, std::uint32_t down) -> std::array<double, 3> {
                const auto [red, green, blue] = colour_of(across, down);
                return {red / 255.0, green / 255.0, blue / 255.0};
            };

            auto planes = std::vector<std::int32_t>{};
            for (auto down = 0U; down < extent.height; down++) {
                for (auto across = 0U; across < extent.width; across++) {
                    planes.push_back(rounded(16.0 + (219.0 * luma_of(unit(across, down)))));
                }
            }
            for (auto down = 0U; down < extent.height; down += 2) {
                for (auto across = 0U; across < extent.width; across += 2) {
                    auto mean = std::array<double, 3>{};
                    for (const auto [column, row] : std::to_array<std::pair<std::uint32_t, std::uint32_t>>({
                             {across, down},
                             {across + 1, down},
                             {across, down + 1},
                             {across + 1, down + 1},
                         })) {
                        const auto colour = unit(column, row);
                        for (auto channel = 0uz; channel < 3; channel++) {
                            mean[channel] += colour[channel] / 4.0;
                        }
                    }

                    const auto level = luma_of(mean);
                    planes.push_back(rounded(128.0 + (224.0 * (mean[2] - level) / (2.0 * (1.0 - 0.0722)))));
                    planes.push_back(rounded(128.0 + (224.0 * (mean[0] - level) / (2.0 * (1.0 - 0.2126)))));
                }
            }

            return planes;
        }

        struct bound {
            double luma;
            double blue;
            double red;
        };

        constexpr auto psnr_bound = bound{.luma = 47.0, .blue = 44.0, .red = 44.0};

        auto encoded(const gpu::vk::device& device, media::vk::video_encoder& encoder, VkExtent2D extent,
                     std::uint32_t frames, std::span<const std::uint32_t> forced)
            -> std::vector<media::packet> {
            auto source = gpu::vk::image::make(
                device, {
                            .format = gpu::vk::format::r8g8b8a8_unorm,
                            .extent = {.width = extent.width, .height = extent.height},
                            .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                            .name = "moving",
                        });
            EXPECT_TRUE(source) << source.error();
            if (!source) {
                return {};
            }

            auto packets = std::vector<media::packet>{};
            auto pixels =
                std::vector<std::byte>(std::size_t{extent.width} * extent.height * 4, std::byte{0xff});
            for (auto time = 0U; time < frames; time++) {
                for (auto down = 0U; down < extent.height; down++) {
                    for (auto across = 0U; across < extent.width; across++) {
                        const auto colour = moving(across, down, time, extent);
                        const auto place = ((std::size_t{down} * extent.width) + across) * 4;
                        for (auto channel = 0uz; channel < 3; channel++) {
                            pixels[place + channel] = std::byte{colour[channel]};
                        }
                    }
                }

                auto drawing = device.queue().record("draw");
                drawing.upload(*source, pixels);
                EXPECT_TRUE(device.queue().submit(std::move(drawing)));
                auto made = encoder.encode(*source, {.key = std::ranges::contains(forced, time)});
                EXPECT_TRUE(made) << "frame " << time << ": " << made.error();
                packets.append_range(std::move(made).value_or(std::vector<media::packet>{}));
            }

            auto rest = encoder.flush();
            EXPECT_TRUE(rest) << rest.error();
            packets.append_range(std::move(rest).value_or(std::vector<media::packet>{}));
            return packets;
        }

        auto worst_psnr(const gpu::vk::device& device, const media::video_stream& stream,
                        std::span<const media::packet> packets) -> std::array<double, 3> {
            const auto extent = VkExtent2D{.width = stream.frames.width, .height = stream.frames.height};
            auto worst = std::array{99.0, 99.0, 99.0};
            auto decoder = media::vk::video_decoder::make(device, stream);
            EXPECT_TRUE(decoder) << decoder.error();
            if (!decoder) {
                return {};
            }

            auto decoded = 0uz;
            const auto compare = [&](const media::vk::frame& frame) -> void {
                const auto planes = media::vk::read(device, frame);
                ASSERT_TRUE(planes) << planes.error();
                const auto time = static_cast<std::uint32_t>(frame.time());
                const auto expected = reference(
                    extent, [&](std::uint32_t across, std::uint32_t down) -> std::array<std::uint8_t, 3> {
                        return moving(across, down, time, extent);
                    });

                auto squared = std::array<double, 3>{};
                const auto luma = planes->luma();
                const auto chroma = planes->chroma();
                for (auto down = 0uz; down < extent.height; down++) {
                    for (auto across = 0uz; across < extent.width; across++) {
                        const auto apart =
                            std::to_integer<std::int32_t>(luma.data[(down * luma.stride) + across]) -
                            expected[(down * extent.width) + across];
                        squared[0] += static_cast<double>(apart * apart);
                    }
                }
                const auto luma_size = std::size_t{extent.width} * extent.height;
                for (auto down = 0uz; down < extent.height / 2; down++) {
                    for (auto across = 0uz; across < extent.width; across++) {
                        const auto apart =
                            std::to_integer<std::int32_t>(chroma.data[(down * chroma.stride) + across]) -
                            expected[luma_size + (down * extent.width) + across];
                        squared[1 + (across % 2)] += static_cast<double>(apart * apart);
                    }
                }

                const auto counts = std::array{luma_size, luma_size / 4, luma_size / 4};
                for (auto plane = 0uz; plane < 3; plane++) {
                    const auto mean = std::max(squared[plane] / static_cast<double>(counts[plane]), 1e-10);
                    worst[plane] = std::min(worst[plane], 10.0 * std::log10(255.0 * 255.0 / mean));
                }
                decoded++;
            };

            for (const auto& packet : packets) {
                const auto frames = decoder->decode(packet);
                EXPECT_TRUE(frames) << "at " << packet.time << ": " << frames.error();
                for (const auto& frame : frames.value_or(std::vector<media::vk::frame>{})) {
                    compare(frame);
                }
            }
            EXPECT_EQ(decoded, packets.size()) << "every packet decodes to a frame";

            return worst;
        }
    } // namespace

    TEST(media_vk_encode, a_new_encode_takes_an_output_no_encode_in_flight_uses_and_none_while_four_run) {
        static_assert(media::vk::detail::encode_outputs == 4);
        for (auto set = 0U; set < 16; set++) {
            auto running = std::vector<std::size_t>{};
            for (auto output = 0uz; output < 4; output++) {
                if (((set >> output) & 1U) != 0) {
                    running.push_back(output);
                }
            }

            const auto chosen = media::vk::detail::free_output(running);
            EXPECT_EQ(chosen.has_value(), running.size() < 4) << "running " << set;
            if (chosen) {
                EXPECT_LT(*chosen, 4uz);
                EXPECT_FALSE(std::ranges::contains(running, *chosen)) << "running " << set;
            }
        }
        EXPECT_EQ(media::vk::detail::free_output(std::vector<std::size_t>{2, 3, 0}), 1uz);
    }

    TEST(media_vk_encode, feedback_that_says_failure_or_lies_outside_the_buffer_is_an_error_by_name) {
        namespace detail = media::vk::detail;
        constexpr auto complete = static_cast<std::uint64_t>(VK_QUERY_RESULT_STATUS_COMPLETE_KHR);
        EXPECT_TRUE(detail::check_feedback({0, 1000, complete}, 61440));
        EXPECT_TRUE(detail::check_feedback({256, 61184, complete}, 61440)) << "the last byte of the buffer";

        const auto refused =
            std::to_array<std::tuple<std::array<std::uint64_t, 3>, std::error_code, std::string_view>>({
                {
                    {
                        0,
                        0,
                        static_cast<std::uint64_t>(
                            VK_QUERY_RESULT_STATUS_INSUFFICIENT_BITSTREAM_BUFFER_RANGE_KHR),
                    },
                    media::error_code::limit_exceeded,
                    "the encoded picture didn't fit its bitstream buffer of 61440 bytes",
                },
                {{0, 0, 0}, gpu::vk::error_code::driver_error, "the encode ended with query status 0"},
                {
                    {0, 0, static_cast<std::uint64_t>(VK_QUERY_RESULT_STATUS_ERROR_KHR)},
                    gpu::vk::error_code::driver_error,
                    "the encode ended with query status -1",
                },
                {
                    {256, 61185, complete},
                    media::error_code::limit_exceeded,
                    "the encoder reports 61185 bytes at offset 256 in a bitstream buffer of 61440 bytes",
                },
                {{61441, 0, complete}, media::error_code::limit_exceeded, "at offset 61441"},
            });
        for (const auto& [results, code, mentioned] : refused) {
            const auto checked = detail::check_feedback(results, 61440);
            ASSERT_FALSE(checked) << mentioned;
            EXPECT_EQ(checked.error().code(), code) << checked.error();
            EXPECT_TRUE(checked.error().detail().contains(mentioned)) << checked.error();
        }
    }

    TEST_F(media_encode, the_conversion_pass_writes_bt709_limited_planes_from_every_rgba_layout_it_takes) {
        if (!encodes()) {
            GTEST_SKIP() << "the device has no video encode queue for AV1";
        }

        constexpr auto width = 64U;
        constexpr auto height = 32U;
        const auto rgb_of = [](std::uint32_t across, std::uint32_t down) -> std::array<std::uint8_t, 3> {
            return {
                static_cast<std::uint8_t>(std::min((across * 9) + (down * 3), 255U)),
                static_cast<std::uint8_t>(((across * 37) + (down * 11)) & 255U),
                static_cast<std::uint8_t>(255 - std::min(((across ^ down) & 7U) * 40, 255U)),
            };
        };
        const auto profiles = av1_profiles{};
        const auto pass = media::vk::detail::picture_pass::make(device());
        ASSERT_TRUE(pass) << pass.error();
        const auto picture = media::vk::detail::input_picture::make(
            device(), profiles.list, {.width = width, .height = height}, "converted");
        ASSERT_TRUE(picture) << picture.error();

        const auto expected = reference({.width = width, .height = height}, rgb_of);

        for (const auto format : {
                 gpu::vk::format::r8g8b8a8_unorm,
                 gpu::vk::format::r8g8b8a8_srgb,
                 gpu::vk::format::b8g8r8a8_unorm,
                 gpu::vk::format::b8g8r8a8_srgb,
             }) {
            SCOPED_TRACE(std::format("VkFormat {}", std::to_underlying(format)));
            const auto swapped =
                format == gpu::vk::format::b8g8r8a8_unorm || format == gpu::vk::format::b8g8r8a8_srgb;
            auto pixels = std::vector<std::byte>{};
            for (auto down = 0U; down < height; down++) {
                for (auto across = 0U; across < width; across++) {
                    const auto [red, green, blue] = rgb_of(across, down);
                    pixels.append_range(std::array{
                        static_cast<std::byte>(swapped ? blue : red),
                        static_cast<std::byte>(green),
                        static_cast<std::byte>(swapped ? red : blue),
                        std::byte{0xff},
                    });
                }
            }

            const auto source = gpu::vk::image::make(
                device(), {
                              .format = format,
                              .extent = {.width = width, .height = height},
                              .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                              .name = "rendered",
                          });
            const auto readback =
                gpu::vk::buffer::make(device(), {
                                                    .size = width * height * 3 / 2,
                                                    .usage = gpu::vk::buffer_usage::transfer_dst,
                                                    .host = gpu::vk::host_access::read_write,
                                                    .name = "readback",
                                                });
            ASSERT_TRUE(source) << source.error();
            ASSERT_TRUE(readback) << readback.error();

            const auto queue = device().queue();
            auto commands = queue.record("convert");
            commands.upload(*source, pixels);
            ASSERT_TRUE(pass->record(commands, *source, *picture));
            commands.copy(picture->image, *readback, {.plane = 0});
            commands.copy(picture->image, *readback, {.plane = 1, .buffer_offset = width * height});
            const auto ticket = queue.submit(std::move(commands));
            ASSERT_TRUE(ticket) << ticket.error();
            ASSERT_TRUE(device().wait(*ticket, patience));

            auto planes = std::vector<std::byte>(width * height * 3 / 2);
            ASSERT_TRUE(readback->read(planes));
            const auto furthest = [&](std::span<const std::byte> written,
                                      std::span<const std::int32_t> expected) -> std::int32_t {
                auto most = std::int32_t{};
                for (auto i = 0uz; i < expected.size(); i++) {
                    most = std::max(most, std::abs(std::to_integer<std::int32_t>(written[i]) - expected[i]));
                }
                return most;
            };
            EXPECT_LE(
                furthest(std::span{planes}.first(width * height), std::span{expected}.first(width * height)),
                1)
                << "luma";
            EXPECT_LE(furthest(std::span{planes}.subspan(width * height),
                               std::span{expected}.subspan(width * height)),
                      1)
                << "chroma";
        }

        const auto floating =
            gpu::vk::image::make(device(), {
                                               .format = gpu::vk::format::r16g16b16a16_sfloat,
                                               .extent = {.width = width, .height = height},
                                               .usage = gpu::vk::image_usage::sampled,
                                               .name = "floating",
                                           });
        ASSERT_TRUE(floating) << floating.error();
        auto refused = device().queue().record("refused");
        EXPECT_TRUE(has_error(pass->record(refused, *floating, *picture), media::error_code::invalid_argument,
                              "an encoder takes r8g8b8a8 or b8g8r8a8 pictures, unorm or srgb"));
    }

    TEST_F(media_encode,
           a_moving_picture_comes_back_through_rei_s_decoder_within_the_psnr_bound_at_three_sizes) {
        if (!encodes()) {
            GTEST_SKIP() << "the device has no video encode queue for AV1";
        }

        for (const auto [width, height, frames, level] : std::to_array<std::array<std::uint32_t, 4>>({
                 {320, 128, 20, STD_VIDEO_AV1_LEVEL_2_0},
                 {640, 360, 20, STD_VIDEO_AV1_LEVEL_2_1},
                 {1920, 1080, 4, STD_VIDEO_AV1_LEVEL_4_0},
             })) {
            SCOPED_TRACE(std::format("{}x{}", width, height));
            auto encoder = media::vk::video_encoder::make(
                device(), {.width = width, .height = height, .rate = {.numerator = 30, .denominator = 1}},
                {.key_interval = 8});
            ASSERT_TRUE(encoder) << encoder.error();

            const auto& stream = encoder->stream();
            EXPECT_EQ(stream.codec, "av1");
            EXPECT_EQ(stream.frames.width, width);
            EXPECT_EQ(stream.frames.height, height);
            EXPECT_EQ(stream.frames.format, media::frame_format::nv12);
            EXPECT_EQ(stream.frames.color, (media::color_space{.primaries = media::primaries::bt709,
                                                               .transfer = media::transfer::bt709}));
            EXPECT_EQ(stream.frames.matrix, media::matrix::bt709);
            EXPECT_EQ(stream.frames.range, media::range::limited);
            EXPECT_EQ(stream.orientation, media::orientation::upright);
            EXPECT_EQ(stream.time_base.numerator, 1U);
            EXPECT_EQ(stream.time_base.denominator, 30U);
            EXPECT_FALSE(stream.duration);
            ASSERT_GE(stream.config.size(), 4U);
            EXPECT_EQ(std::to_integer<std::uint32_t>(stream.config[1]) & 31U, level)
                << "the smallest level that holds the size at 30 frames a second";

            const auto packets = encoded(device(), *encoder, {.width = width, .height = height}, frames, {});
            ASSERT_EQ(packets.size(), frames);
            for (auto i = 0uz; i < packets.size(); i++) {
                EXPECT_EQ(packets[i].time, static_cast<media::ticks>(i));
                EXPECT_EQ(packets[i].duration, 1);
                EXPECT_FALSE(packets[i].decode_time);
                EXPECT_EQ(packets[i].key, i % 8 == 0) << "packet " << i;
            }

            const auto worst = worst_psnr(device(), stream, packets);
            RecordProperty(std::format("psnr_{}x{}", width, height),
                           std::format("{:.2f} {:.2f} {:.2f}", worst[0], worst[1], worst[2]));
            EXPECT_GE(worst[0], psnr_bound.luma);
            EXPECT_GE(worst[1], psnr_bound.blue);
            EXPECT_GE(worst[2], psnr_bound.red);
        }
    }

    TEST_F(media_encode,
           the_stream_is_what_the_planner_said_across_the_order_hint_wrap_with_a_forced_key_frame) {
        if (!encodes()) {
            GTEST_SKIP() << "the device has no video encode queue for AV1";
        }

        constexpr auto extent = VkExtent2D{.width = 320, .height = 128};
        constexpr auto frames = 270U;
        auto encoder = media::vk::video_encoder::make(
            device(),
            {.width = extent.width, .height = extent.height, .rate = {.numerator = 30, .denominator = 1}},
            {.key_interval = 100});
        ASSERT_TRUE(encoder) << encoder.error();

        const auto forced = std::to_array({7U});
        const auto packets = encoded(device(), *encoder, extent, frames, forced);
        ASSERT_EQ(packets.size(), frames);

        auto front = media::av1::decoder::make(encoder->stream());
        ASSERT_TRUE(front) << front.error();
        auto previous = std::optional<std::uint8_t>{};
        auto q_indices = std::vector<std::uint32_t>{};
        for (auto i = 0U; i < frames; i++) {
            SCOPED_TRACE(std::format("frame {}", i));
            const auto& packet = packets[i];
            const auto key = i == 0 || i == 7 || i == 107 || i == 207;
            EXPECT_EQ(packet.key, key);
            ASSERT_FALSE(packet.data.empty());
            EXPECT_EQ((std::to_integer<std::uint32_t>(packet.data[0]) >> 3) & 15U, key ? 1U : 6U)
                << "a key frame begins with the sequence header, any other with its frame";

            const auto pictures = front->decode(packet);
            ASSERT_TRUE(pictures) << pictures.error();
            ASSERT_EQ(pictures->size(), 1U);
            const auto& picture = pictures->front();
            ASSERT_TRUE(picture.shown && picture.decode);
            const auto& info = picture.decode->info;
            EXPECT_EQ(info.frame_type, key ? STD_VIDEO_AV1_FRAME_TYPE_KEY : STD_VIDEO_AV1_FRAME_TYPE_INTER);
            EXPECT_EQ(info.OrderHint, i % 256);
            EXPECT_EQ(info.refresh_frame_flags, key ? 0xffU : 1U << (i % 2));
            EXPECT_EQ(info.primary_ref_frame, key ? STD_VIDEO_AV1_PRIMARY_REF_NONE : 0U);
            EXPECT_EQ(info.flags.error_resilient_mode, key ? 1U : 0U);
            if (!key) {
                EXPECT_TRUE(std::ranges::all_of(
                    picture.decode->reference_slots,
                    [&](std::optional<std::uint8_t> slot) -> bool { return slot == previous; }))
                    << "every reference name is the frame before";
            }
            q_indices.push_back(picture.decode->quantization.base_q_idx);
            previous = picture.slot;
        }
        auto codec =
            VkVideoEncodeAV1CapabilitiesKHR{.sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_CAPABILITIES_KHR};
        auto encoding = VkVideoEncodeCapabilitiesKHR{
            .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_CAPABILITIES_KHR,
            .pNext = &codec,
        };
        auto capabilities =
            VkVideoCapabilitiesKHR{.sType = VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR, .pNext = &encoding};
        const auto profiles = av1_profiles{};
        ASSERT_EQ(instance().raw().vkGetPhysicalDeviceVideoCapabilitiesKHR(device().physical().handle,
                                                                           &profiles.profile, &capabilities),
                  VK_SUCCESS);
        const auto planner = media::av1::encoder::make({}, std::span{encoder->stream().config}.subspan(4),
                                                       encoder->stream().time_base);
        ASSERT_TRUE(planner) << planner.error();
        const auto expected = planner->q_index(codec.minQIndex, codec.maxQIndex);
        ASSERT_TRUE(expected);
        EXPECT_TRUE(
            std::ranges::all_of(q_indices, [&](std::uint32_t index) -> bool { return index == *expected; }))
            << "without a bitrate every frame has the q index quality 75 gives on the device's range, "
            << *expected;

        const auto worst = worst_psnr(device(), encoder->stream(), packets);
        RecordProperty("psnr_270_frames", std::format("{:.2f} {:.2f} {:.2f}", worst[0], worst[1], worst[2]));
        EXPECT_GE(worst[0], psnr_bound.luma);
        EXPECT_GE(worst[1], psnr_bound.blue);
        EXPECT_GE(worst[2], psnr_bound.red);
    }

    TEST_F(media_encode, encode_waits_only_while_four_run_busy_says_so_and_encoding_goes_on_after_a_flush) {
        if (!encodes()) {
            GTEST_SKIP() << "the device has no video encode queue for AV1";
        }

        constexpr auto extent = VkExtent2D{.width = 320, .height = 128};
        auto encoder = media::vk::video_encoder::make(
            device(),
            {.width = extent.width, .height = extent.height, .rate = {.numerator = 30, .denominator = 1}});
        ASSERT_TRUE(encoder) << encoder.error();
        auto source = gpu::vk::image::make(
            device(), {
                          .format = gpu::vk::format::r8g8b8a8_unorm,
                          .extent = {.width = extent.width, .height = extent.height},
                          .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                          .name = "still",
                      });
        ASSERT_TRUE(source) << source.error();
        auto pixels = std::vector<std::byte>(std::size_t{extent.width} * extent.height * 4, std::byte{0x80});
        auto drawing = device().queue().record("draw");
        drawing.upload(*source, pixels);
        ASSERT_TRUE(device().queue().submit(std::move(drawing)));

        auto packets = std::vector<media::packet>{};
        {
            auto held = gpu::tests::gate{device(), *device().video_encode_queue()};
            for (auto i = 0U; i < 4; i++) {
                EXPECT_FALSE(encoder->busy()) << "before encode " << i;
                const auto made = encoder->encode(*source);
                ASSERT_TRUE(made) << made.error();
                EXPECT_TRUE(made->empty()) << "the gate holds every encode";
            }
            EXPECT_TRUE(encoder->busy()) << "four encodes are running";

            auto opener = std::thread{[&] -> void {
                std::this_thread::sleep_for(std::chrono::milliseconds{300});
                held.open();
            }};
            const auto fifth = encoder->encode(*source);
            opener.join();
            ASSERT_TRUE(fifth) << fifth.error();
            ASSERT_FALSE(fifth->empty()) << "the fifth encode waited for the first";
            EXPECT_EQ(fifth->front().time, 0);
            packets.append_range(*fifth);
            ASSERT_TRUE(device().wait_idle());
        }

        const auto rest = encoder->flush();
        ASSERT_TRUE(rest) << rest.error();
        packets.append_range(*rest);
        EXPECT_FALSE(encoder->busy());
        ASSERT_TRUE(
            encoder->flush()
                .transform([](const std::vector<media::packet>& none) -> bool { return none.empty(); })
                .value_or(false))
            << "a second flush has nothing left";

        for (auto i = 0U; i < 2; i++) {
            const auto made = encoder->encode(*source);
            ASSERT_TRUE(made) << made.error();
            packets.append_range(*made);
        }
        const auto last = encoder->flush();
        ASSERT_TRUE(last) << last.error();
        packets.append_range(*last);

        ASSERT_EQ(packets.size(), 7U);
        for (auto i = 0uz; i < packets.size(); i++) {
            EXPECT_EQ(packets[i].time, static_cast<media::ticks>(i));
            EXPECT_EQ(packets[i].key, i == 0) << "encoding goes on after a flush without a key frame";
        }

        auto front = media::av1::decoder::make(encoder->stream());
        ASSERT_TRUE(front) << front.error();
        for (const auto& packet : packets) {
            const auto pictures = front->decode(packet);
            ASSERT_TRUE(pictures) << packet.time << ": " << pictures.error();
            EXPECT_EQ(pictures->size(), 1U);
        }
    }

    TEST_F(media_encode, a_bitrate_turns_rate_control_on_and_the_stream_keeps_near_it) {
        if (!encodes()) {
            GTEST_SKIP() << "the device has no video encode queue for AV1";
        }

        constexpr auto extent = VkExtent2D{.width = 640, .height = 360};
        constexpr auto frames = 90U;
        constexpr auto target = 150'000U;
        const auto measure = [&](const media::av1& settings) -> double {
            auto encoder = media::vk::video_encoder::make(
                device(),
                {.width = extent.width, .height = extent.height, .rate = {.numerator = 30, .denominator = 1}},
                settings);
            EXPECT_TRUE(encoder) << encoder.error();
            if (!encoder) {
                return 0.0;
            }

            const auto packets = encoded(device(), *encoder, extent, frames, {});
            EXPECT_EQ(packets.size(), frames);
            auto bytes = 0uz;
            for (const auto& packet : packets) {
                bytes += packet.data.size();
            }
            return static_cast<double>(bytes) * 8.0 * 30.0 / frames;
        };

        const auto constant = measure({.key_interval = 60});
        const auto limited = measure({.bitrate = target, .key_interval = 60});
        RecordProperty("bits_a_second",
                       std::format("{:.0f} at quality 75, {:.0f} at {}", constant, limited, target));
        EXPECT_GT(constant, target * 2.0) << "the picture needs more than the target at quality 75";
        EXPECT_GE(limited, target * 0.65);
        EXPECT_LE(limited, target * 1.35);
    }

    TEST_F(media_encode, what_an_encoder_refuses_it_refuses_by_name_and_a_refused_picture_leaves_no_gap) {
        constexpr auto extent = VkExtent2D{.width = 320, .height = 128};
        const auto options = media::vk::video_encoder_options{.width = extent.width, .height = extent.height};
        const auto plain = gpu::vk::device::make(instance(), {.name = "plain"});
        ASSERT_TRUE(plain) << plain.error();
        EXPECT_TRUE(has_error(media::vk::video_encoder::supports(*plain, options),
                              media::error_code::not_supported, "was made without a video encode queue"));
        EXPECT_TRUE(has_error(media::vk::video_encoder::make(*plain, options),
                              media::error_code::not_supported, "was made without a video encode queue"));

        if (!encodes()) {
            GTEST_SKIP() << "the device has no video encode queue for AV1";
        }

        EXPECT_TRUE(media::vk::video_encoder::supports(device(), options));
        const auto refused = std::to_array<
            std::tuple<media::vk::video_encoder_options, media::av1, media::error_code, std::string_view>>({
            {
                {.width = 9000, .height = 4000},
                {},
                media::error_code::not_supported,
                "and 9000x4000 was asked",
            },
            {{.width = 160, .height = 128}, {}, media::error_code::not_supported, "and 160x128 was asked"},
            {
                {.width = 1366, .height = 768},
                {},
                media::error_code::not_supported,
                "codes av1 pictures in steps of 8x2, and 1366x768 is no multiple of them",
            },
            {
                {.width = 320, .height = 128, .rate = {.numerator = 0, .denominator = 1}},
                {},
                media::error_code::invalid_argument,
                "a frame rate of 0/1 frames a second",
            },
            {
                options,
                {.bitrate = 4'000'000'000},
                media::error_code::not_supported,
                "and 4000000000 was asked",
            },
        });
        for (const auto& [asked, settings, code, mentioned] : refused) {
            EXPECT_TRUE(
                has_error(media::vk::video_encoder::supports(device(), asked, settings), code, mentioned));
            EXPECT_TRUE(
                has_error(media::vk::video_encoder::make(device(), asked, settings), code, mentioned));
        }
        EXPECT_TRUE(has_error(media::vk::video_encoder::make(device(), options, {.quality = 101}),
                              media::error_code::invalid_argument, "quality goes from 0 to 100"));

        auto encoder = media::vk::video_encoder::make(device(), options);
        ASSERT_TRUE(encoder) << encoder.error();
        const auto picture = [&](VkExtent2D size, gpu::vk::format format, gpu::vk::image_usage usage,
                                 std::string_view name) -> gpu::vk::image {
            auto made =
                gpu::vk::image::make(device(), {
                                                   .format = format,
                                                   .extent = {.width = size.width, .height = size.height},
                                                   .usage = usage,
                                                   .name = std::string{name},
                                               });
            EXPECT_TRUE(made) << made.error();
            return *std::move(made);
        };
        const auto sampled = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst;
        const auto good = picture(extent, gpu::vk::format::r8g8b8a8_unorm, sampled, "good");
        auto drawing = device().queue().record("draw");
        drawing.upload(
            good, std::vector<std::byte>(std::size_t{extent.width} * extent.height * 4, std::byte{0x40}));
        ASSERT_TRUE(device().queue().submit(std::move(drawing)));

        const auto wide =
            picture({.width = 640, .height = 128}, gpu::vk::format::r8g8b8a8_unorm, sampled, "wide");
        const auto floating = picture(extent, gpu::vk::format::r16g16b16a16_sfloat, sampled, "floating");
        const auto unsampled =
            picture(extent, gpu::vk::format::r8g8b8a8_unorm, gpu::vk::image_usage::transfer_dst, "unsampled");

        auto packets = std::vector<media::packet>{};
        const auto take = [&](const gpu::vk::image& image) -> void {
            const auto made = encoder->encode(image);
            ASSERT_TRUE(made) << made.error();
            packets.append_range(*made);
        };
        take(good);
        EXPECT_TRUE(has_error(encoder->encode(wide), media::error_code::invalid_argument,
                              "the picture is 640x128, and the encoder's frames are 320x128"));
        EXPECT_TRUE(has_error(encoder->encode(floating), media::error_code::invalid_argument,
                              "an encoder takes r8g8b8a8 or b8g8r8a8 pictures, unorm or srgb"));
        EXPECT_TRUE(has_error(encoder->encode(unsampled), gpu::vk::error_code::invalid_argument,
                              "image 'unsampled' lacks the sampled usage"));
        take(good);
        const auto rest = encoder->flush();
        ASSERT_TRUE(rest) << rest.error();
        packets.append_range(*rest);

        ASSERT_EQ(packets.size(), 2U);
        EXPECT_EQ(packets[0].time, 0);
        EXPECT_EQ(packets[1].time, 1) << "a refused picture takes no time of the stream";
        EXPECT_FALSE(packets[1].key);
    }
} // namespace rei::media::tests
