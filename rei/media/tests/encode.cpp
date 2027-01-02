#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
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
#include "rei/media/audio/core.hpp"
#include "rei/media/backend/vk/session.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/tests/clips.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/tracks.hpp"
#include "rei/media/video/av1.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/detail.hpp"
#include "rei/media/video/h264.hpp"
#include "rei/media/video/h265.hpp"
#include "rei/media/video/matroska.hpp"
#include "rei/media/video/mp4.hpp"
#include "rei/media/vk/video.hpp"

namespace rei::media::tests {
    namespace {
        using namespace std::chrono_literals;

        constexpr auto patience = std::chrono::seconds{10};

        static_assert(media::vk::frame_encoder<media::vk::video_encoder>);
        static_assert(std::same_as<media::vk::video_encoder::codec, media::av1>);
        static_assert(!media::vk::frame_encoder<media::vk::video_decoder>);

        static_assert(media::repeating_codec<media::av1>);
        static_assert(!media::repeating_codec<media::h264> && !media::repeating_codec<media::h265>);
        static_assert(media::vk::repeating_encoder<media::vk::video_encoder> &&
                      media::vk::repeating_writer<media::vk::video_writer>);
        static_assert(!media::vk::repeating_encoder<media::vk::basic_video_encoder<media::h264>>);
        static_assert(!media::vk::repeating_writer<media::vk::basic_video_writer<
                          media::basic_muxer<media::mp4>, media::vk::basic_video_encoder<media::h265>>>);
        static_assert(!media::vk::repeating_writer<media::vk::mp4_writer>);

        template <typename CodecType>
        concept holds_b_pictures = requires(CodecType& settings) { settings.b_frames; };

        static_assert(holds_b_pictures<media::h264>);
        static_assert(!holds_b_pictures<media::h265> && !holds_b_pictures<media::av1>);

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
            [[nodiscard]] auto converts() const -> bool {
                return encodes() && m_device->video_decode_queue() &&
                       m_device->has_extension(VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME) &&
                       m_device->has_extension(VK_KHR_VIDEO_DECODE_H264_EXTENSION_NAME);
            }
        };

        using answer = std::expected<std::vector<media::packet>, rei::error>;

        struct script {
            media::video_stream stream;
            std::deque<answer> answers;
            std::vector<std::string> calls;
            bool busy;
        };

        class scripted_encoder {
          private:
            std::shared_ptr<tests::script> m_plan;

            explicit scripted_encoder(std::shared_ptr<tests::script> plan) noexcept
                : m_plan(std::move(plan)) {}

            auto _answer(std::string_view call) -> answer {
                m_plan->calls.emplace_back(call);
                if (m_plan->answers.empty()) {
                    ADD_FAILURE() << "the script has no answer left for " << call;
                    return answer{};
                }

                auto next = std::move(m_plan->answers.front());
                m_plan->answers.pop_front();
                return next;
            }

          public:
            using codec = std::shared_ptr<tests::script>;

            static auto make([[maybe_unused]] const gpu::vk::device& device,
                             [[maybe_unused]] const media::vk::video_encoder_options& options,
                             const std::shared_ptr<tests::script>& plan)
                -> std::expected<scripted_encoder, rei::error> {
                return scripted_encoder{plan};
            }

            [[nodiscard]] auto stream() const noexcept -> const media::video_stream& {
                return m_plan->stream;
            }

            [[nodiscard]] auto busy() const -> bool { return m_plan->busy; }

            auto encode([[maybe_unused]] const gpu::vk::image& picture,
                        [[maybe_unused]] const media::vk::encode_options& options) -> answer {
                return _answer("encode an image");
            }

            auto encode([[maybe_unused]] const media::vk::frame& picture,
                        [[maybe_unused]] const media::vk::encode_options& options) -> answer {
                return _answer("encode a frame");
            }

            auto encode([[maybe_unused]] const media::image& picture,
                        [[maybe_unused]] const media::vk::encode_options& options) -> answer {
                return _answer("encode pixels");
            }

            auto encode([[maybe_unused]] const media::frame& picture,
                        [[maybe_unused]] const media::vk::encode_options& options) -> answer {
                return _answer("encode planes");
            }

            auto repeat() -> answer { return _answer("repeat"); }

            auto flush() -> answer { return _answer("flush"); }
        };

        static_assert(media::vk::repeating_encoder<scripted_encoder>);

        using scripted_writer =
            media::vk::basic_video_writer<media::basic_muxer<media::matroska>, scripted_encoder>;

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

            explicit av1_profiles(
                VkVideoComponentBitDepthFlagBitsKHR depth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR) noexcept {
                profile.lumaBitDepth = depth;
                profile.chromaBitDepth = depth;
            }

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
        auto sited_mean(VkExtent2D extent, media::chroma_siting siting, std::uint32_t across,
                        std::uint32_t down, const ColourType& colour_of) -> std::array<double, 3> {
            const auto taps = [](bool cosited) -> std::array<double, 3> {
                return cosited ? std::array{0.25, 0.5, 0.25} : std::array{0.0, 0.5, 0.5};
            };
            const auto columns =
                taps(siting == media::chroma_siting::left || siting == media::chroma_siting::top_left);
            const auto rows = taps(siting == media::chroma_siting::top_left);
            const auto inside = [](std::uint32_t place, std::size_t tap,
                                   std::uint32_t size) -> std::uint32_t {
                return static_cast<std::uint32_t>(std::clamp<std::int64_t>(
                    std::int64_t{place} + static_cast<std::int64_t>(tap) - 1, 0, size - 1));
            };

            auto mean = std::array<double, 3>{};
            for (auto row = 0uz; row < 3; row++) {
                for (auto column = 0uz; column < 3; column++) {
                    const auto colour =
                        colour_of(inside(across, column, extent.width), inside(down, row, extent.height));
                    for (auto channel = 0uz; channel < 3; channel++) {
                        mean[channel] += rows[row] * columns[column] * colour[channel];
                    }
                }
            }

            return mean;
        }

        template <typename ColourType>
        auto reference(VkExtent2D extent, media::chroma_siting siting, const ColourType& colour_of)
            -> std::vector<std::int32_t> {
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
                    const auto mean = sited_mean(extent, siting, across, down, unit);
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
        constexpr auto conversion_bound = bound{.luma = 44.0, .blue = 40.0, .red = 40.0};

        auto moving_pixels(VkExtent2D extent, std::uint32_t time) -> std::vector<std::byte> {
            auto pixels =
                std::vector<std::byte>(std::size_t{extent.width} * extent.height * 4, std::byte{0xff});
            for (auto down = 0U; down < extent.height; down++) {
                for (auto across = 0U; across < extent.width; across++) {
                    const auto colour = moving(across, down, time, extent);
                    const auto place = ((std::size_t{down} * extent.width) + across) * 4;
                    for (auto channel = 0uz; channel < 3; channel++) {
                        pixels[place + channel] = std::byte{colour[channel]};
                    }
                }
            }

            return pixels;
        }

        auto draw(const gpu::vk::device& device, const gpu::vk::image& source, VkExtent2D extent,
                  std::uint32_t time) -> void {
            auto drawing = device.queue().record("draw");
            drawing.upload(source, moving_pixels(extent, time));
            EXPECT_TRUE(device.queue().submit(std::move(drawing)));
        }

        auto bytes_of(const std::filesystem::path& file) -> std::vector<char> {
            auto read = std::ifstream{file, std::ios::binary};
            return {std::istreambuf_iterator<char>{read}, std::istreambuf_iterator<char>{}};
        }

        template <typename EncoderType>
        auto encoded(const gpu::vk::device& device, EncoderType& encoder, VkExtent2D extent,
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
            for (auto time = 0U; time < frames; time++) {
                draw(device, *source, extent, time);
                auto made = encoder.encode(*source, {.key = std::ranges::contains(forced, time)});
                EXPECT_TRUE(made) << "frame " << time << ": " << made.error();
                packets.append_range(std::move(made).value_or(std::vector<media::packet>{}));
            }

            auto rest = encoder.flush();
            EXPECT_TRUE(rest) << rest.error();
            packets.append_range(std::move(rest).value_or(std::vector<media::packet>{}));
            return packets;
        }

        auto psnr_of(const media::frame& planes, std::span<const std::int32_t> expected, VkExtent2D extent)
            -> std::array<double, 3> {
            const auto deep = planes.info().format == media::frame_format::p010;
            const auto sample_bytes = deep ? 2uz : 1uz;
            const auto top = deep ? 1023.0 : 255.0;
            const auto sample = [&](const media::frame_plane& plane, std::size_t down,
                                    std::size_t across) -> std::int32_t {
                const auto place = (down * plane.stride) + (across * sample_bytes);
                if (!deep) {
                    return std::to_integer<std::int32_t>(plane.data[place]);
                }
                return ((std::to_integer<std::int32_t>(plane.data[place + 1]) << 8) |
                        std::to_integer<std::int32_t>(plane.data[place])) >>
                       6;
            };

            auto squared = std::array<double, 3>{};
            const auto luma = planes.luma();
            const auto chroma = planes.chroma();
            for (auto down = 0uz; down < extent.height; down++) {
                for (auto across = 0uz; across < extent.width; across++) {
                    const auto apart = sample(luma, down, across) - expected[(down * extent.width) + across];
                    squared[0] += static_cast<double>(apart * apart);
                }
            }
            const auto luma_size = std::size_t{extent.width} * extent.height;
            for (auto down = 0uz; down < extent.height / 2; down++) {
                for (auto across = 0uz; across < extent.width; across++) {
                    const auto apart =
                        sample(chroma, down, across) - expected[luma_size + (down * extent.width) + across];
                    squared[1 + (across % 2)] += static_cast<double>(apart * apart);
                }
            }

            const auto counts = std::array{luma_size, luma_size / 4, luma_size / 4};
            auto measured = std::array<double, 3>{};
            for (auto plane = 0uz; plane < 3; plane++) {
                const auto mean = std::max(squared[plane] / static_cast<double>(counts[plane]), 1e-10);
                measured[plane] = 10.0 * std::log10(top * top / mean);
            }

            return measured;
        }

        auto edge_repeated(std::span<const std::byte> frame, VkExtent2D extent, VkExtent2D coded,
                           std::size_t sample_bytes) -> std::vector<std::byte> {
            const auto row = std::size_t{extent.width} * sample_bytes;
            const auto chroma = frame.subspan(row * extent.height);
            auto planes = std::vector<std::byte>{};
            for (auto down = 0U; down < coded.height; down++) {
                for (auto across = 0U; across < coded.width; across++) {
                    const auto place = (std::min(down, extent.height - 1) * row) +
                                       (std::min(across, extent.width - 1) * sample_bytes);
                    planes.append_range(frame.subspan(place, sample_bytes));
                }
            }
            for (auto down = 0U; down < coded.height / 2; down++) {
                for (auto across = 0U; across < coded.width; across++) {
                    const auto column = (std::min(across / 2, (extent.width / 2) - 1) * 2) + (across % 2);
                    const auto place =
                        (std::min(down, (extent.height / 2) - 1) * row) + (column * sample_bytes);
                    planes.append_range(chroma.subspan(place, sample_bytes));
                }
            }

            return planes;
        }

        auto decoded_frames(const gpu::vk::device& device, const media::video_stream& stream,
                            std::span<const media::packet> packets) -> std::vector<media::vk::frame> {
            auto frames = std::vector<media::vk::frame>{};
            auto decoder = media::vk::video_decoder::make(device, stream);
            EXPECT_TRUE(decoder) << decoder.error();
            if (!decoder) {
                return frames;
            }

            for (const auto& packet : packets) {
                auto made = decoder->decode(packet);
                EXPECT_TRUE(made) << "at " << packet.time << ": " << made.error();
                frames.append_range(std::move(made).value_or(std::vector<media::vk::frame>{}));
            }
            auto rest = decoder->flush();
            EXPECT_TRUE(rest) << rest.error();
            frames.append_range(std::move(rest).value_or(std::vector<media::vk::frame>{}));
            return frames;
        }

        auto worst_psnr(const gpu::vk::device& device, const media::video_stream& stream,
                        std::span<const media::packet> packets, media::chroma_siting siting)
            -> std::array<double, 3> {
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
                EXPECT_EQ(frame.info().siting, siting) << "the decoder reads the siting the stream says";
                const auto measured = psnr_of(
                    *planes,
                    reference(extent, siting,
                              [&](std::uint32_t across, std::uint32_t down) -> std::array<std::uint8_t, 3> {
                                  return moving(across, down, time, extent);
                              }),
                    extent);
                for (auto plane = 0uz; plane < 3; plane++) {
                    worst[plane] = std::min(worst[plane], measured[plane]);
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
            const auto rest = decoder->flush();
            EXPECT_TRUE(rest) << rest.error();
            for (const auto& frame : rest.value_or(std::vector<media::vk::frame>{})) {
                compare(frame);
            }
            EXPECT_EQ(decoded, packets.size()) << "every packet decodes to a frame";

            return worst;
        }
    } // namespace

    TEST(media_vk_encode,
         a_new_encode_takes_an_output_no_encode_in_flight_or_held_picture_uses_and_none_else) {
        for (auto outputs = 1uz; outputs <= 6; outputs++) {
            auto states = 1U;
            for (auto i = 0uz; i < outputs; i++) {
                states *= 3;
            }
            for (auto set = 0U; set < states; set++) {
                auto running = std::vector<std::size_t>{};
                auto held = std::vector<std::size_t>{};
                auto place = set;
                for (auto output = 0uz; output < outputs; output++) {
                    if (place % 3 == 1) {
                        running.push_back(output);
                    } else if (place % 3 == 2) {
                        held.push_back(output);
                    }
                    place /= 3;
                }

                SCOPED_TRACE(std::format("{} outputs, case {}", outputs, set));
                const auto chosen = media::vk::detail::free_output(outputs, running, held);
                EXPECT_EQ(chosen.has_value(), running.size() + held.size() < outputs);
                if (chosen) {
                    EXPECT_LT(*chosen, outputs);
                    EXPECT_FALSE(std::ranges::contains(running, *chosen));
                    EXPECT_FALSE(std::ranges::contains(held, *chosen))
                        << "a held picture's input is never handed to another picture";
                }
            }
        }
        EXPECT_EQ(media::vk::detail::free_output(4, std::vector<std::size_t>{2, 3, 0}, {}), 1uz);
        EXPECT_EQ(
            media::vk::detail::free_output(4, std::vector<std::size_t>{2}, std::vector<std::size_t>{0, 1}),
            3uz);
        EXPECT_EQ(
            media::vk::detail::free_output(16, std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
                                           std::vector<std::size_t>{12, 14, 15}),
            13uz)
            << "the last free output of sixteen";
    }

    TEST(media_vk_encode,
         a_coded_frame_states_the_rate_of_the_ticks_it_stands_after_up_to_a_second_and_a_key_frame_the_rate) {
        struct row {
            media::frame_rate asked;
            std::uint64_t repeated;
            bool key;
            media::frame_rate stated;
        };
        const auto thirty = media::frame_rate{.numerator = 30, .denominator = 1};
        const auto ntsc = media::frame_rate{.numerator = 30000, .denominator = 1001};
        const auto half = media::frame_rate{.numerator = 1, .denominator = 2};
        const auto rows = std::to_array<row>({
            {.asked = thirty, .repeated = 0, .key = false, .stated = thirty},
            {.asked = thirty, .repeated = 1, .key = false, .stated = {.numerator = 30, .denominator = 2}},
            {.asked = thirty, .repeated = 3, .key = false, .stated = {.numerator = 30, .denominator = 4}},
            {.asked = thirty, .repeated = 1, .key = true, .stated = thirty},
            {.asked = thirty, .repeated = 29, .key = false, .stated = {.numerator = 30, .denominator = 30}},
            {.asked = thirty, .repeated = 30, .key = false, .stated = {.numerator = 30, .denominator = 30}},
            {.asked = thirty, .repeated = 299, .key = false, .stated = {.numerator = 30, .denominator = 30}},
            {
                .asked = thirty,
                .repeated = 4'294'967'296,
                .key = false,
                .stated = {.numerator = 30, .denominator = 30},
            },
            {.asked = ntsc, .repeated = 0, .key = false, .stated = ntsc},
            {.asked = ntsc, .repeated = 2, .key = false, .stated = {.numerator = 30000, .denominator = 3003}},
            {.asked = ntsc,
             .repeated = 28,
             .key = false,
             .stated = {.numerator = 30000, .denominator = 29029}},
            {.asked = ntsc,
             .repeated = 29,
             .key = false,
             .stated = {.numerator = 30000, .denominator = 29029}},
            {
                .asked = ntsc,
                .repeated = 4'290'676,
                .key = false,
                .stated = {.numerator = 30000, .denominator = 29029},
            },
            {.asked = ntsc, .repeated = 4'290'676, .key = true, .stated = ntsc},
            {
                .asked = {.numerator = 1, .denominator = 1},
                .repeated = 4'294'967'294,
                .key = false,
                .stated = {.numerator = 1, .denominator = 1},
            },
            {.asked = half, .repeated = 0, .key = false, .stated = half},
            {.asked = half, .repeated = 5, .key = false, .stated = half},
        });
        for (const auto& [asked, repeated, key, stated] : rows) {
            SCOPED_TRACE(
                std::format("{}/{}, {} repeated, key {}", asked.numerator, asked.denominator, repeated, key));
            const auto made = media::vk::detail::stated_rate(asked, repeated, key);
            EXPECT_EQ(made.numerator, stated.numerator);
            EXPECT_EQ(made.denominator, stated.denominator);
        }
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

    TEST_F(media_encode,
           the_conversion_pass_writes_bt709_limited_planes_sited_as_asked_from_every_rgba_layout_it_takes) {
        if (!encodes()) {
            GTEST_SKIP() << "the device has no video encode queue for AV1";
        }

        constexpr auto width = 64U;
        constexpr auto height = 32U;
        constexpr auto coded = VkExtent2D{.width = 80, .height = 48};
        const auto rgb_of = [](std::uint32_t across, std::uint32_t down) -> std::array<std::uint8_t, 3> {
            return {
                static_cast<std::uint8_t>(std::min((across * 9) + (down * 3), 255U)),
                static_cast<std::uint8_t>(((across * 37) + (down * 11)) & 255U),
                static_cast<std::uint8_t>(255 - std::min(((across ^ down) & 7U) * 40, 255U)),
            };
        };
        const auto profiles = av1_profiles{};
        const auto picture = media::vk::detail::encode_input(device(), profiles.list,
                                                             media::frame_format::nv12, coded, "converted");
        ASSERT_TRUE(picture) << picture.error();

        for (const auto siting : {
                 media::chroma_siting::center,
                 media::chroma_siting::left,
                 media::chroma_siting::top_left,
             }) {
            const auto pass = media::vk::detail::picture_pass::make(device(), media::frame_format::nv12,
                                                                    media::matrix::bt709, siting);
            ASSERT_TRUE(pass) << pass.error();
            const auto expected = reference(
                coded, siting, [&](std::uint32_t across, std::uint32_t down) -> std::array<std::uint8_t, 3> {
                    return rgb_of(std::min(across, width - 1), std::min(down, height - 1));
                });

            for (const auto format : {
                     gpu::vk::format::r8g8b8a8_unorm,
                     gpu::vk::format::r8g8b8a8_srgb,
                     gpu::vk::format::b8g8r8a8_unorm,
                     gpu::vk::format::b8g8r8a8_srgb,
                 }) {
                SCOPED_TRACE(std::format("siting {}, VkFormat {}", std::to_underlying(siting),
                                         std::to_underlying(format)));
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
                const auto luma_size = coded.width * coded.height;
                const auto readback =
                    gpu::vk::buffer::make(device(), {
                                                        .size = luma_size * 3 / 2,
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
                commands.copy(picture->image, *readback, {.plane = 1, .buffer_offset = luma_size});
                const auto ticket = queue.submit(std::move(commands));
                ASSERT_TRUE(ticket) << ticket.error();
                ASSERT_TRUE(device().wait(*ticket, patience));

                auto planes = std::vector<std::byte>(luma_size * 3 / 2);
                ASSERT_TRUE(readback->read(planes));
                const auto furthest = [&](std::span<const std::byte> written,
                                          std::span<const std::int32_t> wanted) -> std::int32_t {
                    auto most = std::int32_t{};
                    for (auto i = 0uz; i < wanted.size(); i++) {
                        most =
                            std::max(most, std::abs(std::to_integer<std::int32_t>(written[i]) - wanted[i]));
                    }
                    return most;
                };
                EXPECT_LE(furthest(std::span{planes}.first(luma_size), std::span{expected}.first(luma_size)),
                          1)
                    << "luma, the picture's edge repeated past it";
                EXPECT_LE(
                    furthest(std::span{planes}.subspan(luma_size), std::span{expected}.subspan(luma_size)), 1)
                    << "chroma, the picture's edge repeated past it";
            }
        }

        const auto pass = media::vk::detail::picture_pass::make(
            device(), media::frame_format::nv12, media::matrix::bt709, media::chroma_siting::left);
        ASSERT_TRUE(pass) << pass.error();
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
            EXPECT_EQ(stream.frames.siting, media::chroma_siting::left)
                << "the default, as the driver's sets say it";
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

            const auto worst = worst_psnr(device(), stream, packets, media::chroma_siting::left);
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

        const auto worst = worst_psnr(device(), encoder->stream(), packets, media::chroma_siting::left);
        RecordProperty("psnr_270_frames", std::format("{:.2f} {:.2f} {:.2f}", worst[0], worst[1], worst[2]));
        EXPECT_GE(worst[0], psnr_bound.luma);
        EXPECT_GE(worst[1], psnr_bound.blue);
        EXPECT_GE(worst[2], psnr_bound.red);
    }

    TEST_F(media_encode,
           encode_waits_only_while_in_flight_encodes_run_busy_says_so_and_encoding_goes_on_after_a_flush) {
        if (!encodes()) {
            GTEST_SKIP() << "the device has no video encode queue for AV1";
        }

        constexpr auto extent = VkExtent2D{.width = 320, .height = 128};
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

        for (const auto in_flight : {1U, 4U, 6U, 16U}) {
            SCOPED_TRACE(std::format("{} in flight", in_flight));
            auto encoder =
                media::vk::video_encoder::make(device(), {
                                                             .width = extent.width,
                                                             .height = extent.height,
                                                             .rate = {.numerator = 30, .denominator = 1},
                                                             .in_flight = in_flight,
                                                         });
            ASSERT_TRUE(encoder) << encoder.error();

            auto packets = std::vector<media::packet>{};
            {
                auto held = gpu::tests::gate{device(), *device().video_encode_queue()};
                for (auto i = 0U; i < in_flight; i++) {
                    EXPECT_FALSE(encoder->busy()) << "before encode " << i;
                    const auto made = encoder->encode(*source);
                    ASSERT_TRUE(made) << made.error();
                    EXPECT_TRUE(made->empty()) << "the gate holds every encode";
                }
                EXPECT_TRUE(encoder->busy()) << "as many encodes run as the encoder keeps in flight";

                auto opener = std::thread{[&] -> void {
                    std::this_thread::sleep_for(std::chrono::milliseconds{300});
                    held.open();
                }};
                const auto next = encoder->encode(*source);
                opener.join();
                ASSERT_TRUE(next) << next.error();
                ASSERT_FALSE(next->empty()) << "the next encode waited for the first";
                EXPECT_EQ(next->front().time, 0);
                packets.append_range(*next);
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

            ASSERT_EQ(packets.size(), in_flight + 3);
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
        const auto options = media::vk::video_encoder_options{
            .width = extent.width,
            .height = extent.height,
            .rate = {.numerator = 30, .denominator = 1},
        };
        const auto plain = gpu::vk::device::make(instance(), {.name = "plain"});
        ASSERT_TRUE(plain) << plain.error();
#if defined(__APPLE__)
        EXPECT_TRUE(has_error(media::vk::video_encoder::supports(*plain, options),
                              media::error_code::not_supported, "av1 encoder"))
            << "VideoToolbox needs no video encode queue, and rei drives no AV1 encoder through it";
        EXPECT_TRUE(has_error(media::vk::video_encoder::make(*plain, options),
                              media::error_code::not_supported, "av1 encoder"));
#else
        EXPECT_TRUE(has_error(media::vk::video_encoder::supports(*plain, options),
                              media::error_code::not_supported, "was made without a video encode queue"));
        EXPECT_TRUE(has_error(media::vk::video_encoder::make(*plain, options),
                              media::error_code::not_supported, "was made without a video encode queue"));
#endif

        if (!encodes()) {
            GTEST_SKIP() << "the device has no video encode queue for AV1";
        }

        EXPECT_TRUE(media::vk::video_encoder::supports(device(), options));
        const auto refused = std::to_array<
            std::tuple<media::vk::video_encoder_options, media::av1, media::error_code, std::string_view>>({
            {
                {.width = 9000, .height = 4000, .rate = {.numerator = 30, .denominator = 1}},
                {},
                media::error_code::not_supported,
                "and 9000x4000 was asked",
            },
            {{.width = 160, .height = 128, .rate = {.numerator = 30, .denominator = 1}},
             {},
             media::error_code::not_supported,
             "and 160x128 was asked"},
            {
                {.width = 1366, .height = 768, .rate = {.numerator = 30, .denominator = 1}},
                {},
                media::error_code::not_supported,
                "codes av1 pictures in steps of 8x2, and 1366x768 is no multiple of them",
            },
            {
                {.width = 320, .height = 128},
                {},
                media::error_code::invalid_argument,
                "an encoder's rate is the frames a second it codes, such as 30/1 or 30000/1001, and 0/0 was "
                "given: give the rate of the frames it is given",
            },
            {
                {.width = 320, .height = 128, .rate = {.numerator = 0, .denominator = 1}},
                {},
                media::error_code::invalid_argument,
                "and 0/1 was given",
            },
            {
                options,
                {.bitrate = 4'000'000'000},
                media::error_code::not_supported,
                "and 4000000000 was asked",
            },
            {
                {.width = 320, .height = 128, .rate = {.numerator = 30, .denominator = 1}, .in_flight = 0},
                {},
                media::error_code::invalid_argument,
                "an encoder's in_flight goes from 1 to 16 pictures, and 0 was asked",
            },
            {
                {.width = 320, .height = 128, .rate = {.numerator = 30, .denominator = 1}, .in_flight = 17},
                {},
                media::error_code::invalid_argument,
                "an encoder's in_flight goes from 1 to 16 pictures, and 17 was asked",
            },
            {
                {.width = 320,
                 .height = 128,
                 .rate = {.numerator = 30, .denominator = 1},
                 .siting = media::chroma_siting::center},
                {},
                media::error_code::not_supported,
                "rei writes av1 with its chroma sited left or top_left, and center was asked",
            },
            {
                {.width = 320,
                 .height = 128,
                 .rate = {.numerator = 30, .denominator = 1},
                 .siting = media::chroma_siting::unspecified},
                {},
                media::error_code::not_supported,
                "and unspecified was asked",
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

    TEST_F(
        media_encode,
        a_writer_gives_its_file_every_packet_in_order_and_goes_on_after_a_refused_picture_or_failed_encode) {
        const auto clip = read_clip("av1_8bit.mp4");
        ASSERT_GE(clip.packets.size(), 6U);
        const auto& packets = clip.packets;
        const auto plan = std::make_shared<script>(script{
            .stream = clip.video,
            .answers =
                {
                    answer{std::vector{packets[0]}},
                    answer{std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        "the picture is 640x128, and the encoder's frames are 176x144",
                    })},
                    answer{std::vector{packets[1], packets[2]}},
                    answer{std::unexpected(rei::error{
                        media::error_code::invalid_argument,
                        "the frame at time 2 is a key frame, which av1 can't show again",
                    })},
                    answer{std::vector{packets[3]}},
                    answer{std::unexpected(
                        rei::error{gpu::vk::error_code::driver_error, "the frame at time 4 wasn't encoded"})},
                    answer{std::vector{packets[4]}},
                    answer{std::unexpected(
                        rei::error{gpu::vk::error_code::driver_error, "the frame at time 6 wasn't encoded"})},
                    answer{std::vector{packets[5]}},
                },
            .calls = {},
            .busy = false,
        });

        const auto file = scratch() / "scripted.mkv";
        auto writer = scripted_writer::create(device(), file, {}, plan);
        ASSERT_TRUE(writer) << writer.error();
        EXPECT_EQ(&writer->stream(), &plan->stream) << "the writer's stream is its encoder's";
        plan->busy = true;
        EXPECT_TRUE(writer->busy()) << "busy() is the encoder's";
        plan->busy = false;
        EXPECT_FALSE(writer->busy());

        const auto picture = gpu::vk::image::make(device(), {
                                                                .format = gpu::vk::format::r8g8b8a8_unorm,
                                                                .extent = {.width = 16, .height = 16},
                                                                .usage = gpu::vk::image_usage::sampled,
                                                                .name = "given",
                                                            });
        ASSERT_TRUE(picture) << picture.error();
        EXPECT_TRUE(writer->write(*picture));
        EXPECT_TRUE(has_error(writer->write(*picture), media::error_code::invalid_argument,
                              "the picture is 640x128, and the encoder's frames are 176x144"));
        EXPECT_TRUE(writer->write(*picture)) << "a refused picture changes nothing";
        EXPECT_TRUE(has_error(writer->repeat(), media::error_code::invalid_argument,
                              "the frame at time 2 is a key frame, which av1 can't show again"));
        EXPECT_TRUE(writer->repeat())
            << "a refused repeat changes nothing, and a repeat's packets go in order";
        EXPECT_TRUE(has_error(writer->write(*picture), gpu::vk::error_code::driver_error,
                              "the frame at time 4 wasn't encoded"));
        EXPECT_TRUE(writer->write(*picture)) << "a failed encode leaves the writer writing";
        EXPECT_TRUE(has_error(writer->close(), gpu::vk::error_code::driver_error,
                              "the frame at time 6 wasn't encoded"))
            << "close returns its flush's error";
        EXPECT_EQ(plan->calls, (std::vector<std::string>{
                                   "encode an image",
                                   "encode an image",
                                   "encode an image",
                                   "repeat",
                                   "repeat",
                                   "encode an image",
                                   "encode an image",
                                   "flush",
                                   "flush",
                               }))
            << "a failed flush is followed by one more, which hands over what finished before it";
        EXPECT_TRUE(plan->answers.empty());

        const auto written = read_clip(file.string());
        ASSERT_EQ(written.packets.size(), 6U);
        for (auto i = 0uz; i < written.packets.size(); i++) {
            EXPECT_EQ(written.packets[i].data, packets[i].data) << "packet " << i;
            EXPECT_EQ(written.packets[i].key, packets[i].key) << "packet " << i;
        }
        EXPECT_TRUE(written.video.duration) << "close finished the file";
    }

    TEST_F(media_encode,
           a_writer_refuses_decoded_frames_off_their_step_and_a_second_run_until_its_times_go_on) {
        auto clip = read_clip("av1_8bit.mp4");
        if (!media::vk::video_decoder::supports(device(), clip.video)) {
            GTEST_SKIP() << "the device doesn't decode AV1";
        }

        constexpr auto times = std::to_array<media::ticks>({4958, 5000, 5042, 5205, 5167});
        ASSERT_GE(clip.packets.size(), times.size());
        clip.packets.resize(times.size());
        clip.video.time_base = {.numerator = 1, .denominator = 1000};
        auto decoder = media::vk::video_decoder::make(device(), clip.video);
        ASSERT_TRUE(decoder) << decoder.error();
        auto frames = std::vector<media::vk::frame>{};
        for (auto i = 0uz; i < times.size(); i++) {
            clip.packets[i].time = times[i];
            auto shown = decoder->decode(clip.packets[i]);
            ASSERT_TRUE(shown) << shown.error();
            frames.append_range(*std::move(shown));
        }
        ASSERT_EQ(frames.size(), times.size());
        EXPECT_EQ(frames[0].time(), times[0]);
        EXPECT_EQ(frames[0].time_base().denominator, 1000U);

        const auto plan = std::make_shared<script>(script{
            .stream = clip.video,
            .answers =
                {
                    answer{std::unexpected(
                        rei::error{gpu::vk::error_code::driver_error, "the frame at time 0 wasn't encoded"})},
                    answer{},
                    answer{},
                    answer{},
                    answer{},
                    answer{},
                    answer{},
                    answer{},
                    answer{},
                },
            .calls = {},
            .busy = false,
        });
        auto writer = scripted_writer::create(device(), scratch() / "stepped.mkv", {.rate = {24, 1}}, plan);
        ASSERT_TRUE(writer) << writer.error();
        EXPECT_FALSE(writer->write(frames[0]));
        EXPECT_TRUE(writer->write(frames[1])) << "times count from the first frame written";
        EXPECT_TRUE(writer->write(frames[2])) << "a time rounded to milliseconds is on its step";
        EXPECT_TRUE(has_error(writer->write(frames[3]), media::error_code::invalid_argument,
                              "the frame is shown at 5.205 s, and picture 3 of the file is due at 5.083 s, "
                              "at 24/1 frames a second"));
        EXPECT_TRUE(writer->write(frames[2])) << "a frame given again takes the next step";
        EXPECT_TRUE(writer->repeat()) << "and so does a repeat";
        EXPECT_TRUE(writer->write(frames[4])) << "a refused frame takes no step";
        EXPECT_TRUE(has_error(writer->write(frames[1]), media::error_code::invalid_argument,
                              "the frame is shown at 5.000 s, and picture 6 of the file is due at 5.208 s"));
        for (auto& again : std::span{frames}.subspan(1, 2)) {
            again.time(again.time() + 208);
            EXPECT_TRUE(writer->write(again)) << "a second run is taken once its times go on";
        }
        EXPECT_TRUE(writer->close());
        EXPECT_EQ(plan->calls, (std::vector<std::string>{
                                   "encode a frame",
                                   "encode a frame",
                                   "encode a frame",
                                   "encode a frame",
                                   "repeat",
                                   "encode a frame",
                                   "encode a frame",
                                   "encode a frame",
                                   "flush",
                               }))
            << "a refused frame never reaches the encoder";
    }

    TEST_F(media_encode, a_video_writer_muxes_sound_beside_its_pictures_and_says_how_far_ahead_it_is) {
        const auto clip = read_clip("av1_8bit.mp4");
        ASSERT_GE(clip.packets.size(), 10U);
        const auto plan = std::make_shared<script>(script{
            .stream = clip.video,
            .answers = {},
            .calls = {},
            .busy = false,
        });
        for (auto i = 0uz; i < 10; i++) {
            plan->answers.emplace_back(std::vector{clip.packets[i]});
        }
        plan->answers.emplace_back(std::vector<media::packet>{});

        const auto picture = gpu::vk::image::make(device(), {
                                                                .format = gpu::vk::format::r8g8b8a8_unorm,
                                                                .extent = {.width = 16, .height = 16},
                                                                .usage = gpu::vk::image_usage::sampled,
                                                                .name = "given",
                                                            });
        ASSERT_TRUE(picture) << picture.error();
        const auto file = scratch() / "sounded.mkv";
        const auto info = media::sound_info{.rate = 48'000, .channels = media::stereo};
        auto writer = scripted_writer::create(device(), file, {.rate = {10, 1}}, info, plan);
        ASSERT_TRUE(writer) << writer.error();

        const auto tenth = std::vector<float>(std::size_t{4'800} * 2, 0.25F);
        ASSERT_TRUE(writer->write(media::const_samples{.info = info, .data = tenth}));
        EXPECT_EQ(writer->lead(), 100ms);
        EXPECT_TRUE(has_error(writer->write(media::const_samples{.info = {.rate = 44'100}, .data = tenth}),
                              media::error_code::invalid_argument, "44100 Hz"));
        EXPECT_EQ(writer->lead(), 100ms) << "refused sound doesn't count";

        for (auto i = 0; i < 10; i++) {
            ASSERT_TRUE(writer->write(*picture));
        }
        EXPECT_EQ(writer->lead(), -900ms);
        for (auto i = 0; i < 9; i++) {
            ASSERT_TRUE(writer->write(media::const_samples{.info = info, .data = tenth}));
        }
        EXPECT_EQ(writer->lead(), 0ms);
        const auto closed = writer->close();
        ASSERT_TRUE(closed) << closed.error();

        const auto opened = media::basic_demuxer<media::matroska>::open(file);
        ASSERT_TRUE(opened) << opened.error();
        ASSERT_EQ(opened->tracks().size(), 2U);
        auto sound = opened->audio(1);
        ASSERT_TRUE(sound) << sound.error();
        EXPECT_EQ(sound->stream().sound, info);

        auto heard = media::ticks{};
        auto expected = media::ticks{-312};
        while (true) {
            const auto packet = sound->read();
            ASSERT_TRUE(packet) << packet.error();
            if (!*packet) {
                break;
            }

            EXPECT_EQ((*packet)->time, expected);
            expected += 960;
            heard = (*packet)->time + *(*packet)->duration;
        }
        EXPECT_EQ(heard, 48'000);
        EXPECT_EQ(read_clip(file.string()).packets.size(), 10U);

        plan->answers.emplace_back(std::vector<media::packet>{});
        auto silent = scripted_writer::create(device(), scratch() / "silent.mkv", {.rate = {10, 1}}, plan);
        ASSERT_TRUE(silent) << silent.error();
        EXPECT_TRUE(has_error(silent->write(media::const_samples{.info = info, .data = tenth}),
                              media::error_code::invalid_argument, "created without sound"));
        EXPECT_TRUE(silent->close());
    }

    TEST_F(media_encode, a_failed_write_to_the_file_is_final_and_close_still_finishes_it_without_a_flush) {
        const auto clip = read_clip("av1_8bit.mp4");
        ASSERT_GE(clip.packets.size(), 3U);
        const auto& packets = clip.packets;
        auto early = packets[1];
        early.time = -1;
        const auto plan = std::make_shared<script>(script{
            .stream = clip.video,
            .answers = {answer{std::vector{packets[0]}}, answer{std::vector{early, packets[2]}}},
            .calls = {},
            .busy = false,
        });
        const auto picture = gpu::vk::image::make(device(), {
                                                                .format = gpu::vk::format::r8g8b8a8_unorm,
                                                                .extent = {.width = 16, .height = 16},
                                                                .usage = gpu::vk::image_usage::sampled,
                                                                .name = "given",
                                                            });
        ASSERT_TRUE(picture) << picture.error();

        const auto file = scratch() / "failed.mkv";
        auto writer = scripted_writer::create(device(), file, {}, plan);
        ASSERT_TRUE(writer) << writer.error();
        EXPECT_TRUE(writer->write(*picture));
        EXPECT_TRUE(has_error(writer->write(*picture), media::error_code::invalid_argument,
                              "the packet's time is -1 ticks"));
        EXPECT_TRUE(
            has_error(writer->write(*picture), media::error_code::invalid_argument,
                      "takes no more frames after a failed write to its file: the packet's time is -1"));
        EXPECT_TRUE(
            has_error(writer->repeat(), media::error_code::invalid_argument,
                      "takes no more frames after a failed write to its file: the packet's time is -1"));
        EXPECT_TRUE(
            has_error(writer->close(), media::error_code::invalid_argument, "the packet's time is -1 ticks"))
            << "close returns the failure again";
        EXPECT_TRUE(has_error(writer->write(*picture), media::error_code::invalid_argument,
                              "the video writer is closed"));
        EXPECT_TRUE(
            has_error(writer->repeat(), media::error_code::invalid_argument, "the video writer is closed"));
        EXPECT_TRUE(
            has_error(writer->close(), media::error_code::invalid_argument, "the video writer is closed"));
        EXPECT_EQ(plan->calls, (std::vector<std::string>{"encode an image", "encode an image"}))
            << "after the failure the encoder is given no frame and not flushed";

        const auto finished = read_clip(file.string());
        ASSERT_EQ(finished.packets.size(), 1U);
        EXPECT_EQ(finished.packets[0].data, packets[0].data);
        EXPECT_TRUE(finished.video.duration) << "close finished the file up to its last packet";

        const auto twice = std::make_shared<script>(script{
            .stream = clip.video,
            .answers =
                {
                    answer{std::unexpected(
                        rei::error{gpu::vk::error_code::driver_error, "the frame at time 0 wasn't encoded"})},
                    answer{std::vector{early}},
                },
            .calls = {},
            .busy = false,
        });
        auto failing = scripted_writer::create(device(), scratch() / "twice.mkv", {}, twice);
        ASSERT_TRUE(failing) << failing.error();
        EXPECT_TRUE(has_error(failing->close(), gpu::vk::error_code::driver_error,
                              "the frame at time 0 wasn't encoded"))
            << "close returns the first of its errors, the flush's before a write's";

        const auto dropped = std::make_shared<script>(script{
            .stream = clip.video,
            .answers = {answer{std::vector{packets[0]}}, answer{std::vector{packets[1]}}},
            .calls = {},
            .busy = false,
        });
        const auto unclosed = scratch() / "dropped.mkv";
        {
            auto left = scripted_writer::create(device(), unclosed, {}, dropped);
            ASSERT_TRUE(left) << left.error();
            EXPECT_TRUE(left->write(*picture));
            EXPECT_TRUE(left->write(*picture));
        }
        EXPECT_EQ(dropped->calls, (std::vector<std::string>{"encode an image", "encode an image"}))
            << "a writer dropped without close flushes nothing";
        const auto crashed = read_clip(unclosed.string());
        EXPECT_EQ(crashed.packets.size(), 2U);
        EXPECT_FALSE(crashed.video.duration) << "and finishes nothing: the file is as a crash leaves it";
    }

    TEST_F(media_encode, a_writer_makes_its_encoder_before_its_file_so_a_refused_size_leaves_no_file_behind) {
        const auto missing = scratch() / "refused.mkv";
        std::filesystem::remove(missing);
        const auto refused = media::vk::video_writer::create(
            device(), missing, {.width = 1366, .height = 768, .rate = {.numerator = 30, .denominator = 1}});
        ASSERT_FALSE(refused);
        if (encodes()) {
            EXPECT_TRUE(has_error(refused, media::error_code::not_supported,
                                  "codes av1 pictures in steps of 8x2, and 1366x768 is no multiple of them"));
        }
        EXPECT_FALSE(std::filesystem::exists(missing));

        const auto kept = scratch() / "kept.mkv";
        {
            auto old = std::ofstream{kept};
            old << "an older file";
        }
        EXPECT_FALSE(media::vk::video_writer::create(
            device(), kept, {.width = 1366, .height = 768, .rate = {.numerator = 30, .denominator = 1}}));
        auto left = std::ifstream{kept};
        auto text = std::string{};
        std::getline(left, text);
        EXPECT_EQ(text, "an older file") << "a refused writer leaves a file of that name as it was";
    }

    TEST_F(media_encode,
           the_frame_pass_copies_the_visible_part_of_both_planes_code_for_code_and_repeats_its_edge_past_it) {
        if (!converts()) {
            GTEST_SKIP() << "the device doesn't encode AV1 and decode AV1 and H.264";
        }

        const auto [stream, packets] = read_clip("h264_cropped.mp4");
        const auto frames = decoded_frames(device(), stream, packets);
        ASSERT_EQ(frames.size(), packets.size());

        constexpr auto extent = VkExtent2D{.width = 320, .height = 180};
        constexpr auto coded = VkExtent2D{.width = 336, .height = 208};
        constexpr auto luma_size = coded.width * coded.height;
        const auto profiles = av1_profiles{};
        const auto pass = media::vk::detail::picture_pass::make(
            device(), media::frame_format::nv12, media::matrix::bt709, media::chroma_siting::left);
        ASSERT_TRUE(pass) << pass.error();
        const auto picture = media::vk::detail::encode_input(device(), profiles.list,
                                                             media::frame_format::nv12, coded, "copied");
        ASSERT_TRUE(picture) << picture.error();
        const auto readback =
            gpu::vk::buffer::make(device(), {
                                                .size = luma_size * 3 / 2,
                                                .usage = gpu::vk::buffer_usage::transfer_dst,
                                                .host = gpu::vk::host_access::read_write,
                                                .name = "readback",
                                            });
        ASSERT_TRUE(readback) << readback.error();

        for (auto i = 0uz; i < frames.size(); i++) {
            SCOPED_TRACE(std::format("frame {}", i));
            const auto& frame = frames[i];
            ASSERT_EQ(frame.info().width, extent.width);
            ASSERT_EQ(frame.info().height, extent.height);
            const auto held = frame.image().extent();
            ASSERT_GT(held.height, extent.height) << "the frame's picture is larger than the frame";
            ASSERT_LT(held.height, coded.height) << "and smaller than the input picture";
            auto expected = media::vk::read(device(), frame);
            ASSERT_TRUE(expected) << expected.error();

            const auto queue = device().queue();
            auto commands = queue.record("copy");
            commands.take(frame.image());
            ASSERT_TRUE(pass->copy(commands, frame.image(), extent, *picture));
            commands.copy(picture->image, *readback, {.plane = 0});
            commands.copy(picture->image, *readback, {.plane = 1, .buffer_offset = luma_size});
            const auto ticket = queue.submit(std::move(commands), {frame.ticket()});
            ASSERT_TRUE(ticket) << ticket.error();
            ASSERT_TRUE(device().wait(*ticket, patience));

            auto planes = std::vector<std::byte>(luma_size * 3 / 2);
            ASSERT_TRUE(readback->read(planes));
            const auto wanted = edge_repeated(expected->bytes(), extent, coded, 1);
            ASSERT_EQ(wanted.size(), planes.size());
            EXPECT_TRUE(
                std::ranges::equal(std::span{planes}.first(luma_size), std::span{wanted}.first(luma_size)))
                << "luma";
            EXPECT_TRUE(std::ranges::equal(std::span{planes}.subspan(luma_size),
                                           std::span{wanted}.subspan(luma_size)))
                << "chroma";
        }
    }

    TEST_F(media_encode, a_frame_the_encoder_can_t_take_is_refused_by_name_and_takes_no_time_of_the_stream) {
        if (!converts()) {
            GTEST_SKIP() << "the device doesn't encode AV1 and decode AV1 and H.264";
        }

        const auto [stream, packets] = read_clip("h264_cropped.mp4");
        const auto first_of = [](const gpu::vk::device& decoding, const media::video_stream& described,
                                 std::span<const media::packet> coded) -> std::optional<media::vk::frame> {
            auto made = decoded_frames(decoding, described, coded);
            return made.empty() ? std::nullopt : std::optional{made.front()};
        };
        const auto frames = decoded_frames(device(), stream, packets);
        ASSERT_GE(frames.size(), 2U);
        ASSERT_EQ(frames[0].info().matrix, media::matrix::unspecified) << "the fixture is untagged";
        ASSERT_EQ(frames[0].info().siting, media::chroma_siting::left)
            << "its VUI says no chroma position, which H.264 reads as left";

        auto bt601 = stream;
        bt601.frames.matrix = media::matrix::bt601;
        auto full = stream;
        full.frames.matrix = media::matrix::bt709;
        full.frames.range = media::range::full;
        auto wide = stream;
        wide.frames.color.primaries = media::primaries::bt2020;
        auto bright = stream;
        bright.frames.color.transfer = media::transfer::pq;
        auto turned = stream;
        turned.orientation = media::orientation::rotated_90;
        auto centred = stream;
        centred.frames.siting = media::chroma_siting::center;
        auto top = stream;
        top.frames.siting = media::chroma_siting::top;
        const auto other = gpu::vk::device::make(instance(), {.video_decode = true, .name = "other"});
        ASSERT_TRUE(other) << other.error();
        const auto deep = read_clip("av1_10bit.mp4");
        const auto small = read_clip("av1_8bit.mp4");
        const auto refused = std::to_array<std::pair<std::optional<media::vk::frame>, std::string_view>>({
            {first_of(*other, stream, packets), "the frame was decoded on another device than the encoder's"},
            {
                first_of(device(), deep.video, deep.packets),
                "the frame has 10 bits a sample, and the encoder takes 8-bit nv12 frames",
            },
            {
                first_of(device(), small.video, small.packets),
                "the frame is 176x144, and the encoder's frames are 320x180",
            },
            {
                first_of(device(), bt601, packets),
                "the frame is tagged matrix 6, primaries 2 and transfer 2 in H.273's numbers"
                " and limited range, and the encoder's stream is matrix 1, primaries 1 and transfer 1",
            },
            {
                first_of(device(), full, packets),
                "tagged matrix 1, primaries 2 and transfer 2 in H.273's numbers and full range",
            },
            {first_of(device(), wide, packets), "tagged matrix 2, primaries 9 and transfer 2"},
            {first_of(device(), bright, packets), "tagged matrix 2, primaries 2 and transfer 16"},
            {
                first_of(device(), turned, packets),
                "the frame is shown turned, orientation 6, and the encoder's stream is upright",
            },
            {
                first_of(device(), centred, packets),
                "the frame's chroma is sited center, and the encoder's stream sites it left: it takes a "
                "frame "
                "sited so or unspecified, unconverted, so resample the frame's chroma first",
            },
            {first_of(device(), top, packets), "the frame's chroma is sited top"},
        });

        auto encoder = media::vk::video_encoder::make(
            device(), {.width = 320, .height = 180, .rate = {.numerator = 30, .denominator = 1}});
        ASSERT_TRUE(encoder) << encoder.error();
        auto written = std::vector<media::packet>{};
        const auto take = [&](const media::vk::frame& frame) -> void {
            auto made = encoder->encode(frame);
            ASSERT_TRUE(made) << made.error();
            written.append_range(*std::move(made));
        };
        take(frames[0]);
        for (const auto& [frame, mentioned] : refused) {
            ASSERT_TRUE(frame) << mentioned;
            EXPECT_TRUE(has_error(encoder->encode(*frame), media::error_code::invalid_argument, mentioned));
        }
        take(frames[1]);
        auto rest = encoder->flush();
        ASSERT_TRUE(rest) << rest.error();
        written.append_range(*std::move(rest));

        ASSERT_EQ(written.size(), 2U) << "an untagged frame is taken, the refused ones aren't";
        EXPECT_EQ(written[0].time, 0);
        EXPECT_EQ(written[1].time, 1) << "a refused frame takes no time of the stream";
        EXPECT_FALSE(written[1].key);
    }

    TEST_F(media_encode,
           pictures_given_to_a_writer_come_back_from_its_file_frame_for_frame_within_the_psnr_bound) {
        if (!converts()) {
            GTEST_SKIP() << "the device doesn't encode AV1 and decode AV1 and H.264";
        }

        constexpr auto extent = VkExtent2D{.width = 320, .height = 128};
        constexpr auto frames = 24U;
        const auto forced = std::to_array({13U});
        const auto file = scratch() / "pictures.mkv";
        auto source = gpu::vk::image::make(
            device(), {
                          .format = gpu::vk::format::r8g8b8a8_unorm,
                          .extent = {.width = extent.width, .height = extent.height},
                          .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                          .name = "moving",
                      });
        ASSERT_TRUE(source) << source.error();
        {
            auto writer = media::vk::video_writer::create(device(), file,
                                                          {
                                                              .width = extent.width,
                                                              .height = extent.height,
                                                              .rate = {.numerator = 30, .denominator = 1},
                                                              .siting = media::chroma_siting::top_left,
                                                          },
                                                          {.key_interval = 8});
            ASSERT_TRUE(writer) << writer.error();
            EXPECT_EQ(writer->stream().frames.siting, media::chroma_siting::top_left);
            for (auto time = 0U; time < frames; time++) {
                draw(device(), *source, extent, time);
                const auto written = writer->write(*source, {.key = std::ranges::contains(forced, time)});
                ASSERT_TRUE(written) << "frame " << time << ": " << written.error();
            }
            const auto closed = writer->close();
            ASSERT_TRUE(closed) << closed.error();
        }

        const auto [stream, packets] = read_clip(file.string());
        EXPECT_EQ(stream.codec, "av1");
        EXPECT_EQ(stream.frames.width, extent.width);
        EXPECT_EQ(stream.frames.height, extent.height);
        ASSERT_TRUE(stream.rate);
        EXPECT_EQ(stream.rate->numerator, 30U);
        EXPECT_EQ(stream.rate->denominator, 1U);
        ASSERT_EQ(packets.size(), frames);
        for (auto i = 0uz; i < packets.size(); i++) {
            const auto due = std::chrono::nanoseconds{static_cast<std::int64_t>(i) * 1'000'000'000 / 30};
            EXPECT_LE(std::chrono::abs(stream.time_base.to_duration(packets[i].time) - due),
                      std::chrono::microseconds{500})
                << "packet " << i;
            EXPECT_EQ(packets[i].key, i == 0 || i == 8 || i == 13 || i == 21) << "packet " << i;
        }

        auto video = media::vk::video::open(device(), file);
        ASSERT_TRUE(video) << video.error();
        auto worst = std::array{99.0, 99.0, 99.0};
        auto shown = 0U;
        while (true) {
            const auto next = video->next();
            ASSERT_TRUE(next) << next.error();
            if (!*next) {
                break;
            }

            ASSERT_LT(shown, frames);
            EXPECT_EQ((*next)->time(), packets[shown].time);
            EXPECT_EQ((*next)->info().siting, media::chroma_siting::top_left);
            const auto planes = media::vk::read(device(), **next);
            ASSERT_TRUE(planes) << planes.error();
            const auto measured = psnr_of(
                *planes,
                reference(extent, media::chroma_siting::top_left,
                          [&](std::uint32_t across, std::uint32_t down) -> std::array<std::uint8_t, 3> {
                              return moving(across, down, shown, extent);
                          }),
                extent);
            for (auto plane = 0uz; plane < 3; plane++) {
                worst[plane] = std::min(worst[plane], measured[plane]);
            }
            shown++;
        }

        EXPECT_EQ(shown, frames);
        RecordProperty("psnr_written", std::format("{:.2f} {:.2f} {:.2f}", worst[0], worst[1], worst[2]));
        EXPECT_GE(worst[0], psnr_bound.luma);
        EXPECT_GE(worst[1], psnr_bound.blue);
        EXPECT_GE(worst[2], psnr_bound.red);
    }

    TEST_F(media_encode,
           a_file_written_from_decoded_frames_of_another_codec_decodes_to_those_frames_within_the_bound) {
        if (!converts()) {
            GTEST_SKIP() << "the device doesn't encode AV1 and decode AV1 and H.264";
        }

        auto source = media::vk::video::open(device(), fixture("h264_cropped.mp4"));
        ASSERT_TRUE(source) << source.error();
        const auto extent =
            VkExtent2D{.width = source->stream().frames.width, .height = source->stream().frames.height};
        const auto file = scratch() / "converted.mkv";
        auto originals = std::vector<media::frame>{};
        {
            auto writer = media::vk::video_writer::create(device(), file,
                                                          {
                                                              .width = extent.width,
                                                              .height = extent.height,
                                                              .rate = {.numerator = 30, .denominator = 1},
                                                          });
            ASSERT_TRUE(writer) << writer.error();
            while (true) {
                const auto next = source->next();
                ASSERT_TRUE(next) << next.error();
                if (!*next) {
                    break;
                }

                const auto& frame = **next;
                ASSERT_GT(frame.image().extent().height, extent.height) << "the frame's picture is larger";
                auto planes = media::vk::read(device(), frame);
                ASSERT_TRUE(planes) << planes.error();
                originals.push_back(*std::move(planes));
                const auto written = writer->write(frame, {.key = originals.size() == 6});
                ASSERT_TRUE(written) << written.error();
            }
            const auto closed = writer->close();
            ASSERT_TRUE(closed) << closed.error();
        }
        ASSERT_EQ(originals.size(), 12U);

        const auto [stream, packets] = read_clip(file.string());
        ASSERT_EQ(packets.size(), originals.size());
        for (auto i = 0uz; i < packets.size(); i++) {
            EXPECT_EQ(packets[i].key, i == 0 || i == 5) << "packet " << i;
        }

        auto written = media::vk::video::open(device(), file);
        ASSERT_TRUE(written) << written.error();
        auto worst = std::array{99.0, 99.0, 99.0};
        auto shown = 0uz;
        while (true) {
            const auto next = written->next();
            ASSERT_TRUE(next) << next.error();
            if (!*next) {
                break;
            }

            ASSERT_LT(shown, originals.size());
            const auto planes = media::vk::read(device(), **next);
            ASSERT_TRUE(planes) << planes.error();
            const auto& original = originals[shown];
            ASSERT_EQ(original.luma().stride, extent.width);
            ASSERT_EQ(original.chroma().stride, extent.width);
            auto expected = std::vector<std::int32_t>{};
            for (const auto plane : {original.luma(), original.chroma()}) {
                for (const auto code : plane.data) {
                    expected.push_back(std::to_integer<std::int32_t>(code));
                }
            }
            const auto measured = psnr_of(*planes, expected, extent);
            for (auto plane = 0uz; plane < 3; plane++) {
                worst[plane] = std::min(worst[plane], measured[plane]);
            }
            shown++;
        }

        EXPECT_EQ(shown, originals.size());
        RecordProperty("psnr_converted", std::format("{:.2f} {:.2f} {:.2f}", worst[0], worst[1], worst[2]));
        EXPECT_GE(worst[0], conversion_bound.luma);
        EXPECT_GE(worst[1], conversion_bound.blue);
        EXPECT_GE(worst[2], conversion_bound.red);
    }

    TEST_F(media_encode,
           the_same_pictures_given_with_a_pause_between_them_or_without_one_make_the_same_file) {
        if (!encodes()) {
            GTEST_SKIP() << "the device has no video encode queue for AV1";
        }

        constexpr auto extent = VkExtent2D{.width = 320, .height = 128};
        constexpr auto frames = 12U;
        auto source = gpu::vk::image::make(
            device(), {
                          .format = gpu::vk::format::r8g8b8a8_unorm,
                          .extent = {.width = extent.width, .height = extent.height},
                          .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                          .name = "moving",
                      });
        ASSERT_TRUE(source) << source.error();
        const auto write_all = [&](const std::filesystem::path& file,
                                   std::chrono::milliseconds pause) -> void {
            auto writer = media::vk::video_writer::create(
                device(), file,
                {.width = extent.width, .height = extent.height, .rate = {.numerator = 30, .denominator = 1}},
                {.key_interval = 5});
            ASSERT_TRUE(writer) << writer.error();
            for (auto time = 0U; time < frames; time++) {
                draw(device(), *source, extent, time);
                const auto written = writer->write(*source);
                ASSERT_TRUE(written) << written.error();
                std::this_thread::sleep_for(pause);
            }
            const auto closed = writer->close();
            ASSERT_TRUE(closed) << closed.error();
        };
        const auto straight = scratch() / "straight.mkv";
        const auto paused = scratch() / "paused.mkv";
        write_all(straight, std::chrono::milliseconds{0});
        write_all(paused, std::chrono::milliseconds{40});

        const auto first = read_clip(straight.string());
        const auto second = read_clip(paused.string());
        ASSERT_EQ(first.packets.size(), frames);
        ASSERT_EQ(second.packets.size(), frames);
        for (auto i = 0uz; i < frames; i++) {
            EXPECT_EQ(first.packets[i].time, second.packets[i].time) << "packet " << i;
            EXPECT_EQ(first.packets[i].duration, second.packets[i].duration) << "packet " << i;
            EXPECT_EQ(first.packets[i].key, second.packets[i].key) << "packet " << i;
            EXPECT_EQ(first.packets[i].data, second.packets[i].data) << "packet " << i;
        }

        EXPECT_EQ(bytes_of(straight), bytes_of(paused));
    }

    namespace {
        constexpr auto h264_bound = bound{.luma = 51.0, .blue = 48.5, .red = 48.5};

        auto codes_h264(const gpu::vk::device& device) -> bool {
            return device.video_encode_queue() &&
                   device.has_extension(VK_KHR_VIDEO_ENCODE_H264_EXTENSION_NAME) &&
                   device.video_decode_queue() &&
                   device.has_extension(VK_KHR_VIDEO_DECODE_H264_EXTENSION_NAME);
        }

        template <typename CodecType>
        auto round_trips(const gpu::vk::device& device, const media::vk::video_encoder_options& options,
                         const CodecType& settings = {}) -> bool {
            const auto clip = std::same_as<CodecType, media::h264> ? "h264_bframes.mp4" : "h265_10bit.mp4";
            return media::vk::basic_video_encoder<CodecType>::supports(device, options, settings) &&
                   media::vk::video_decoder::supports(device, read_clip(clip).video);
        }

        template <typename ContainerType>
        auto written_h264(const gpu::vk::device& device, const std::filesystem::path& file, VkExtent2D extent,
                          std::uint32_t frames, std::span<const std::uint32_t> forced,
                          const media::h264& settings) -> media::video_stream {
            auto source = gpu::vk::image::make(
                device, {
                            .format = gpu::vk::format::r8g8b8a8_unorm,
                            .extent = {.width = extent.width, .height = extent.height},
                            .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                            .name = "moving",
                        });
            EXPECT_TRUE(source) << source.error();
            using writer_type = media::vk::basic_video_writer<media::basic_muxer<ContainerType>,
                                                              media::vk::basic_video_encoder<media::h264>>;
            const auto options = media::vk::video_encoder_options{
                .width = extent.width,
                .height = extent.height,
                .rate = {.numerator = 30, .denominator = 1},
            };
            auto writer = writer_type::create(device, file, options, settings);
            EXPECT_TRUE(writer) << writer.error();
            if (!source || !writer) {
                return {};
            }

            for (auto time = 0U; time < frames; time++) {
                draw(device, *source, extent, time);
                const auto written = writer->write(*source, {.key = std::ranges::contains(forced, time)});
                EXPECT_TRUE(written) << "frame " << time << ": " << written.error();
            }
            auto stream = writer->stream();
            const auto closed = writer->close();
            EXPECT_TRUE(closed) << closed.error();
            return stream;
        }
    } // namespace

    TEST_F(media_encode, h264_pictures_come_back_through_rei_s_decoder_as_planned_and_within_the_psnr_bound) {
        if (!codes_h264(device())) {
            GTEST_SKIP() << "the device doesn't encode and decode H.264";
        }

        for (const auto [width, height, frames, interval, level] :
             std::to_array<std::array<std::uint32_t, 5>>({
                 {320, 128, 270, 300, 12},
                 {1280, 720, 12, 5, 31},
                 {330, 130, 12, 5, 12},
                 {1920, 1080, 2, 5, 40},
             })) {
            SCOPED_TRACE(std::format("{}x{}", width, height));
            const auto extent = VkExtent2D{.width = width, .height = height};
            auto encoder = media::vk::basic_video_encoder<media::h264>::make(
                device(), {.width = width, .height = height, .rate = {.numerator = 30, .denominator = 1}},
                {.key_interval = interval});
            ASSERT_TRUE(encoder) << encoder.error();

            const auto& stream = encoder->stream();
            EXPECT_EQ(stream.codec, "h264");
            EXPECT_EQ(stream.frames.width, width);
            EXPECT_EQ(stream.frames.height, height);
            EXPECT_EQ(stream.frames.format, media::frame_format::nv12);
            EXPECT_EQ(stream.frames.color, (media::color_space{.primaries = media::primaries::bt709,
                                                               .transfer = media::transfer::bt709}));
            EXPECT_EQ(stream.frames.matrix, media::matrix::bt709);
            EXPECT_EQ(stream.frames.range, media::range::limited);
            EXPECT_EQ(stream.frames.siting, media::chroma_siting::left)
                << "the default, as the driver's sets say it";
            EXPECT_EQ(stream.orientation, media::orientation::upright);
            EXPECT_EQ(stream.time_base.numerator, 1U);
            EXPECT_EQ(stream.time_base.denominator, 30U);
            EXPECT_FALSE(stream.duration);
            ASSERT_GE(stream.config.size(), 4U);
            EXPECT_EQ(std::to_integer<std::uint32_t>(stream.config[3]), level)
                << "the smallest level that holds the size, padded to whole macroblocks, at 30 frames a "
                   "second";

            const auto described = media::h264::decoder::make(stream);
            ASSERT_TRUE(described && described->sequence()) << "rei's reader takes the record";
            EXPECT_EQ(described->sequence()->header.pic_order_cnt_type, STD_VIDEO_H264_POC_TYPE_2)
                << "without b_frames, which is the default, the stream is the one without B pictures";
            EXPECT_EQ(described->sequence()->header.max_num_ref_frames, 1U);

            const auto forced = std::to_array({7U});
            const auto packets = encoded(device(), *encoder, extent, frames, forced);
            ASSERT_EQ(packets.size(), frames);

            auto front = media::h264::decoder::make(stream);
            ASSERT_TRUE(front) << front.error();
            auto last_key = 0U;
            auto longest = 0U;
            for (auto i = 0U; i < frames; i++) {
                SCOPED_TRACE(std::format("frame {}", i));
                const auto& packet = packets[i];
                const auto key = i == 0 || i == 7 || i - last_key == interval;
                last_key = key ? i : last_key;
                const auto since = i - last_key;
                longest = std::max(longest, since);
                EXPECT_EQ(packet.time, static_cast<media::ticks>(i));
                EXPECT_EQ(packet.decode_time, static_cast<media::ticks>(i));
                EXPECT_EQ(packet.duration, 1);
                EXPECT_EQ(packet.key, key);

                const auto pictures = front->decode(packet);
                ASSERT_TRUE(pictures) << pictures.error();
                EXPECT_EQ(std::ranges::count_if(*pictures, &media::h264::picture::shown), 1)
                    << "each picture comes out with its own packet";
                const auto decoded =
                    std::ranges::find_if(*pictures, [](const media::h264::picture& picture) -> bool {
                        return picture.decode.has_value();
                    });
                ASSERT_NE(decoded, pictures->end());
                const auto& info = decoded->decode->info;
                EXPECT_EQ(info.flags.IdrPicFlag, key ? 1U : 0U);
                EXPECT_EQ(info.flags.is_reference, 1U);
                EXPECT_EQ(info.frame_num, static_cast<std::uint16_t>(since % 256))
                    << "frame numbers wrap at the SPS's 256";
                EXPECT_EQ(info.PicOrderCnt[0], static_cast<std::int32_t>(2 * since));
                const auto& references = decoded->decode->references;
                ASSERT_EQ(references.size(), key ? 0U : 1U);
                if (!key) {
                    EXPECT_EQ(references.front().info.FrameNum, static_cast<std::uint16_t>((since - 1) % 256))
                        << "a P picture refers to the picture before it";
                    EXPECT_EQ(references.front().info.PicOrderCnt[0],
                              static_cast<std::int32_t>(2 * (since - 1)));
                }
            }
            if (width == 320) {
                EXPECT_GE(longest, 256U) << "the run crosses the frame number wrap";
            }

            const auto worst = worst_psnr(device(), stream, packets, media::chroma_siting::left);
            RecordProperty(std::format("h264_psnr_{}x{}", width, height),
                           std::format("{:.2f} {:.2f} {:.2f}", worst[0], worst[1], worst[2]));
            EXPECT_GE(worst[0], h264_bound.luma);
            EXPECT_GE(worst[1], h264_bound.blue);
            EXPECT_GE(worst[2], h264_bound.red);
        }
    }

    TEST_F(media_encode,
           an_h264_stream_written_into_matroska_and_mp4_reads_back_and_decodes_within_the_bound) {
        constexpr auto extent = VkExtent2D{.width = 330, .height = 130};
        if (!round_trips<media::h264>(
                device(),
                {.width = extent.width, .height = extent.height, .rate = {.numerator = 30, .denominator = 1}},
                {.key_interval = 8})) {
            GTEST_SKIP() << "the device doesn't encode and decode H.264";
        }

        constexpr auto frames = 24U;
        const auto forced = std::to_array({13U});
        const auto into_matroska = scratch() / "h264.mkv";
        const auto into_mp4 = scratch() / "h264.mp4";
        const auto by_matroska = written_h264<media::matroska>(device(), into_matroska, extent, frames,
                                                               forced, {.key_interval = 8});
        const auto by_mp4 =
            written_h264<media::mp4>(device(), into_mp4, extent, frames, forced, {.key_interval = 8});

        for (const auto& [file, written, timed] : {
                 std::tuple{into_matroska, by_matroska, false},
                 std::tuple{into_mp4, by_mp4, true},
             }) {
            SCOPED_TRACE(file.filename().string());
            const auto [stream, packets] = read_clip(file.string());
            EXPECT_EQ(stream.codec, "h264");
            EXPECT_EQ(stream.config, written.config) << "the avcC record reads back byte for byte";
            EXPECT_EQ(stream.frames.width, extent.width);
            EXPECT_EQ(stream.frames.height, extent.height);
            EXPECT_EQ(stream.frames.color, (media::color_space{.primaries = media::primaries::bt709,
                                                               .transfer = media::transfer::bt709}));
            EXPECT_EQ(stream.frames.matrix, media::matrix::bt709);
            EXPECT_EQ(stream.frames.range, media::range::limited);
            ASSERT_EQ(packets.size(), frames);

            auto indexed = packets;
            for (auto i = 0uz; i < packets.size(); i++) {
                EXPECT_EQ(packets[i].key, i == 0 || i == 8 || i == 13 || i == 21) << "packet " << i;
                if (timed) {
                    EXPECT_EQ(packets[i].time, static_cast<media::ticks>(i)) << "packet " << i;
                    EXPECT_EQ(packets[i].decode_time, packets[i].time) << "packet " << i;
                }
                indexed[i].time = static_cast<media::ticks>(i);
            }

            const auto worst = worst_psnr(device(), stream, indexed, media::chroma_siting::left);
            RecordProperty(std::format("h264_psnr_{}", file.extension().string().substr(1)),
                           std::format("{:.2f} {:.2f} {:.2f}", worst[0], worst[1], worst[2]));
            EXPECT_GE(worst[0], h264_bound.luma);
            EXPECT_GE(worst[1], h264_bound.blue);
            EXPECT_GE(worst[2], h264_bound.red);
        }
    }

    TEST_F(media_encode, what_an_h264_encoder_refuses_it_refuses_by_name) {
        using encoder = media::vk::basic_video_encoder<media::h264>;
        if (!encoder::supports(device(),
                               {.width = 320, .height = 128, .rate = {.numerator = 30, .denominator = 1}})) {
            GTEST_SKIP() << "the device doesn't encode H.264";
        }

        const auto refused = std::to_array<std::pair<media::vk::video_encoder_options, std::string_view>>({
            {
                {.width = 321, .height = 128, .rate = {.numerator = 30, .denominator = 1}},
                "rei codes h264 pictures of even width and height, and 321x128 was asked",
            },
            {{.width = 320, .height = 129, .rate = {.numerator = 30, .denominator = 1}},
             "and 320x129 was asked"},
#if defined(__APPLE__)
            {
                {.width = 4112, .height = 2160, .rate = {.numerator = 30, .denominator = 1}},
                "VideoToolbox encodes h264 pictures up to 4096 a side, and 4112x2160 was asked",
            },
#else
            {{.width = 80, .height = 32, .rate = {.numerator = 30, .denominator = 1}}, "and 80x32 was asked"},
            {
                {.width = 320, .height = 64, .rate = {.numerator = 30, .denominator = 1}},
                "rei encodes h264 pictures of 128 rows and more, and 320x64 was asked",
            },
            {
                {.width = 96, .height = 112, .rate = {.numerator = 30, .denominator = 1}},
                "rei encodes h264 pictures of 128 rows and more, and 96x112 was asked",
            },
            {
                {.width = 320, .height = 110, .rate = {.numerator = 30, .denominator = 1}},
                "rei encodes h264 pictures of 128 rows and more, and 320x110 was asked",
            },
            {{.width = 4096, .height = 4096, .rate = {.numerator = 30, .denominator = 1}},
             "encodes h264 up to level 5.2, and 4096x4096 needs level 6.0"},
            {
                {.width = 320, .height = 128, .rate = {.numerator = 200'000, .denominator = 1}},
                "no level of h264 holds 320x128 at the rate and bitrate asked",
            },
#endif
            {
                {.width = 320,
                 .height = 128,
                 .rate = {.numerator = 30, .denominator = 1},
                 .siting = media::chroma_siting::top},
                "rei writes h264 with its chroma sited left or center or top_left, and top was asked",
            },
            {
                {.width = 320,
                 .height = 128,
                 .rate = {.numerator = 30, .denominator = 1},
                 .siting = media::chroma_siting::bottom_left},
                "and bottom_left was asked",
            },
        });
        for (const auto& [asked, mentioned] : refused) {
            EXPECT_TRUE(
                has_error(encoder::supports(device(), asked), media::error_code::not_supported, mentioned));
            EXPECT_TRUE(
                has_error(encoder::make(device(), asked), media::error_code::not_supported, mentioned));
        }

        const auto options = media::vk::video_encoder_options{
            .width = 320,
            .height = 128,
            .rate = {.numerator = 30, .denominator = 1},
        };
        EXPECT_TRUE(encoder::supports(device(), options));
        auto padded = options;
        padded.height = 114;
        EXPECT_TRUE(encoder::supports(device(), padded)) << "114 rows are coded as 128";
        EXPECT_TRUE(has_error(encoder::make(device(), options, {.quality = 101}),
                              media::error_code::invalid_argument,
                              "h264's quality goes from 0 to 100, and 101 was asked"));
        EXPECT_TRUE(has_error(encoder::make(device(), options, {.key_interval = (1U << 30) + 1}),
                              media::error_code::invalid_argument,
                              "h264's key frame interval goes from 1 to"));
        EXPECT_TRUE(encoder::supports(device(), options, {.b_frames = 3}));
        auto single = options;
        single.in_flight = 1;
        auto shallow = options;
        shallow.in_flight = 3;
        auto deepest = options;
        deepest.in_flight = 16;
        EXPECT_TRUE(encoder::supports(device(), deepest, {.b_frames = 3}));
        const auto refused_by_count = std::to_array<
            std::tuple<media::vk::video_encoder_options, std::uint32_t, std::string_view>>({
            {options, 4, "h264's b_frames goes from 0 to 3, and 4 was asked"},
            {deepest, 15, "h264's b_frames goes from 0 to 3, and 15 was asked"},
            {
                shallow,
                3,
                "h264's b_frames goes from 0 to 2, one fewer than the encoder's in_flight of 3, and 3 was "
                "asked",
            },
            {single, 1, "h264's b_frames goes from 0 to 0, one fewer than the encoder's in_flight of 1"},
        });
        for (const auto& [asked, b_frames, mentioned] : refused_by_count) {
            SCOPED_TRACE(mentioned);
            EXPECT_TRUE(has_error(encoder::supports(device(), asked, {.b_frames = b_frames}),
                                  media::error_code::invalid_argument, mentioned));
            EXPECT_TRUE(has_error(encoder::make(device(), asked, {.b_frames = b_frames}),
                                  media::error_code::invalid_argument, mentioned));
        }
    }

    TEST_F(media_encode,
           h264_b_pictures_come_back_through_rei_s_decoder_each_at_its_time_in_decode_order_at_the_p_qp) {
        if (!codes_h264(device())) {
            GTEST_SKIP() << "the device doesn't encode and decode H.264";
        }

        struct coded_slice {
            std::uint32_t reference_idc;
            std::uint32_t type;
            std::int64_t qp;
        };

        const auto slice_of = [](const media::packet& packet) -> coded_slice {
            const auto units = media::detail::nal_units(packet.data, 4);
            EXPECT_TRUE(units && units->size() == 1) << "one slice a picture at " << packet.time;
            if (!units || units->empty()) {
                return {};
            }

            const auto bytes = units->front().bytes;
            const auto head = std::to_integer<std::uint32_t>(bytes[0]);
            const auto rbsp = media::detail::unescaped(bytes.subspan(1), bytes.size());
            auto fields = media::detail::bit_reader{rbsp};
            const auto idr = (head & 0x1fU) == 5;
            fields.golomb();
            const auto type = fields.golomb() % 5;
            const auto predicted = type != 2;
            const auto bidirectional = type == 1;
            fields.golomb();
            fields.bits(8);
            if (idr) {
                fields.golomb();
            }
            fields.bits(8);
            if (bidirectional) {
                EXPECT_TRUE(fields.flag()) << "spatial direct prediction at " << packet.time;
            }
            if (predicted && fields.flag()) {
                fields.golomb();
                if (bidirectional) {
                    fields.golomb();
                }
            }
            if (predicted) {
                EXPECT_FALSE(fields.flag()) << "the default list 0 at " << packet.time;
            }
            if (bidirectional) {
                EXPECT_FALSE(fields.flag()) << "the default list 1 at " << packet.time;
            }
            if ((head >> 5) != 0) {
                fields.bits(idr ? 2 : 1);
            }
            if (predicted) {
                fields.golomb();
            }

            return {.reference_idc = head >> 5, .type = type, .qp = 26 + fields.signed_golomb()};
        };

        constexpr auto extent = VkExtent2D{.width = 320, .height = 128};
        constexpr auto frames = 20U;
        auto source = gpu::vk::image::make(
            device(), {
                          .format = gpu::vk::format::r8g8b8a8_unorm,
                          .extent = {.width = extent.width, .height = extent.height},
                          .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                          .name = "moving",
                      });
        ASSERT_TRUE(source) << source.error();
        auto odd = gpu::vk::image::make(device(), {
                                                      .format = gpu::vk::format::r8g8b8a8_unorm,
                                                      .extent = {.width = 336, .height = 128},
                                                      .usage = gpu::vk::image_usage::sampled,
                                                      .name = "odd",
                                                  });
        ASSERT_TRUE(odd) << odd.error();

        const auto bidirectional = std::to_array<std::pair<std::uint32_t, std::vector<media::ticks>>>({
            {1, {1, 3, 5, 9, 13, 15, 17}},
            {2, {1, 2, 4, 5, 9, 13, 14, 16, 17}},
        });
        for (const auto& [b_frames, b_times] : bidirectional) {
            SCOPED_TRACE(std::format("b_frames {}", b_frames));
            auto encoder = media::vk::basic_video_encoder<media::h264>::make(
                device(),
                {.width = extent.width, .height = extent.height, .rate = {.numerator = 30, .denominator = 1}},
                {.key_interval = 8, .b_frames = b_frames});
            ASSERT_TRUE(encoder) << encoder.error();

            const auto described = media::h264::decoder::make(encoder->stream());
            ASSERT_TRUE(described && described->sequence());
            const auto& sequence = *described->sequence();
            EXPECT_EQ(sequence.header.pic_order_cnt_type, STD_VIDEO_H264_POC_TYPE_0);
            EXPECT_EQ(sequence.header.max_num_ref_frames, 2U);
            EXPECT_EQ(sequence.vui.flags.bitstream_restriction_flag, 0U)
                << "no restriction, whose motion vector limits the driver would have to make up";

            auto packets = std::vector<media::packet>{};
            for (auto time = 0U; time < frames; time++) {
                if (time == 5) {
                    EXPECT_TRUE(has_error(encoder->encode(*odd), media::error_code::invalid_argument,
                                          "the picture is 336x128"))
                        << "a refused picture in a group takes no time";
                }
                draw(device(), *source, extent, time);
                auto made = encoder->encode(*source, {.key = time == 11});
                ASSERT_TRUE(made) << "frame " << time << ": " << made.error();
                packets.append_range(*std::move(made));
                if (time == 12) {
                    auto flushed = encoder->flush();
                    ASSERT_TRUE(flushed) << flushed.error();
                    packets.append_range(*std::move(flushed));
                    const auto again = encoder->flush();
                    ASSERT_TRUE(again && again->empty()) << "a flush in a group leaves nothing held";
                }
            }
            auto rest = encoder->flush();
            ASSERT_TRUE(rest) << rest.error();
            packets.append_range(*std::move(rest));

            ASSERT_EQ(packets.size(), frames);
            auto times =
                packets | std::views::transform(&media::packet::time) | std::ranges::to<std::vector>();
            std::ranges::sort(times);
            EXPECT_EQ(times, std::views::iota(media::ticks{0}, media::ticks{frames}) |
                                 std::ranges::to<std::vector>())
                << "every picture given once, at its tick";
            auto qps = std::vector<std::int64_t>{};
            for (auto i = 0uz; i < packets.size(); i++) {
                SCOPED_TRACE(std::format("packet {}", i));
                const auto& packet = packets[i];
                const auto b_picture = std::ranges::contains(b_times, packet.time);
                EXPECT_EQ(packet.decode_time, static_cast<media::ticks>(i) - 1)
                    << "in decode order, one tick early, never going back";
                EXPECT_LE(packet.decode_time, packet.time);
                EXPECT_EQ(packet.key,
                          packet.time == 0 || packet.time == 8 || packet.time == 11 || packet.time == 19);
                EXPECT_EQ(packet.duration, 1);
                const auto slice = slice_of(packet);
                EXPECT_EQ(slice.type == 1, b_picture);
                EXPECT_EQ(slice.reference_idc == 0, b_picture) << "a B picture is never a reference";
                qps.push_back(slice.qp);
            }
            EXPECT_EQ(std::ranges::count(qps, qps.front()), std::ssize(qps))
                << "every picture, B pictures included, at the quality's one QP";

            const auto worst = worst_psnr(device(), encoder->stream(), packets, media::chroma_siting::left);
            RecordProperty(std::format("h264_b{}_psnr", b_frames),
                           std::format("{:.2f} {:.2f} {:.2f}", worst[0], worst[1], worst[2]));
            EXPECT_GE(worst[0], h264_bound.luma);
            EXPECT_GE(worst[1], h264_bound.blue);
            EXPECT_GE(worst[2], h264_bound.red);
        }
    }

    TEST_F(media_encode, h264_b_pictures_written_into_matroska_mp4_and_fragmented_mp4_read_back_as_given) {
        constexpr auto extent = VkExtent2D{.width = 320, .height = 128};
        constexpr auto frames = 24U;
        const auto forced = std::to_array({13U});
        const auto settings = media::h264{.key_interval = 10, .b_frames = 2};
        if (!round_trips(
                device(),
                {.width = extent.width, .height = extent.height, .rate = {.numerator = 30, .denominator = 1}},
                settings)) {
            GTEST_SKIP() << "the device doesn't encode and decode H.264";
        }
        const auto into_matroska = scratch() / "h264_b.mkv";
        const auto into_mp4 = scratch() / "h264_b.mp4";
        const auto into_fragments = scratch() / "h264_b_fragmented.mp4";
        const auto by_matroska =
            written_h264<media::matroska>(device(), into_matroska, extent, frames, forced, settings);
        const auto by_mp4 = written_h264<media::mp4>(device(), into_mp4, extent, frames, forced, settings);
        const auto by_fragments =
            written_h264<media::fragmented_mp4>(device(), into_fragments, extent, frames, forced, settings);

        const auto keys = std::to_array<media::ticks>({0, 10, 13, 23});
        for (const auto& [file, written, timed] : {
                 std::tuple{into_matroska, by_matroska, false},
                 std::tuple{into_mp4, by_mp4, true},
                 std::tuple{into_fragments, by_fragments, true},
             }) {
            SCOPED_TRACE(file.filename().string());
            const auto [stream, packets] = read_clip(file.string());
            EXPECT_EQ(stream.config, written.config);
            ASSERT_EQ(packets.size(), frames);

            auto ticked = packets;
            for (auto i = 0uz; i < packets.size(); i++) {
                ticked[i].time =
                    std::llround(static_cast<double>(packets[i].time) * stream.time_base.numerator * 30.0 /
                                 stream.time_base.denominator);
                EXPECT_EQ(packets[i].key, std::ranges::contains(keys, ticked[i].time)) << "packet " << i;
                if (timed) {
#if defined(__APPLE__)
                    EXPECT_EQ(packets[i].decode_time, static_cast<media::ticks>(i) - 2)
                        << "packet " << i
                        << ": VideoToolbox's decode times, moved back by the two ticks it reorders over, "
                           "read back";
#else
                    EXPECT_EQ(packets[i].decode_time, static_cast<media::ticks>(i) - 1)
                        << "packet " << i << ": the encoder's decode times, the first before 0, read back";
#endif
                }
            }
            auto times =
                ticked | std::views::transform(&media::packet::time) | std::ranges::to<std::vector>();
            EXPECT_FALSE(std::ranges::is_sorted(times)) << "packets in decode order";
            std::ranges::sort(times);
            EXPECT_EQ(times, std::views::iota(media::ticks{0}, media::ticks{frames}) |
                                 std::ranges::to<std::vector>());

            const auto worst = worst_psnr(device(), stream, ticked, media::chroma_siting::left);
            EXPECT_GE(worst[0], h264_bound.luma);
            EXPECT_GE(worst[1], h264_bound.blue);
            EXPECT_GE(worst[2], h264_bound.red);
        }
    }

    namespace {
        using h265_encoder = media::vk::basic_video_encoder<media::h265>;

        constexpr auto h265_bound = bound{.luma = 53.0, .blue = 49.0, .red = 49.0};

        auto codes_h265(const gpu::vk::device& device) -> bool {
            return device.video_encode_queue() && device.video_decode_queue() &&
                   device.has_extension(VK_KHR_VIDEO_ENCODE_H265_EXTENSION_NAME) &&
                   device.has_extension(VK_KHR_VIDEO_DECODE_H265_EXTENSION_NAME);
        }
    } // namespace

    TEST_F(media_encode,
           an_h265_moving_picture_comes_back_through_rei_s_decoder_within_the_bound_as_planned) {
        if (!codes_h265(device())) {
            GTEST_SKIP() << "the device doesn't encode and decode H.265";
        }

        for (const auto [width, height, frames, level] : std::to_array<std::array<std::uint32_t, 4>>({
                 {384, 128, 150, 60},
                 {4096, 128, 4, 120},
                 {1280, 720, 12, 93},
                 {390, 130, 12, 60},
                 {1930, 1150, 2, 150},
             })) {
            SCOPED_TRACE(std::format("{}x{}", width, height));
            auto encoder = h265_encoder::make(
                device(), {.width = width, .height = height, .rate = {.numerator = 30, .denominator = 1}},
                {.key_interval = 1000});
            ASSERT_TRUE(encoder) << encoder.error();

            const auto& stream = encoder->stream();
            EXPECT_EQ(stream.codec, "h265");
            EXPECT_EQ(stream.frames.width, width);
            EXPECT_EQ(stream.frames.height, height);
            EXPECT_EQ(stream.frames.format, media::frame_format::nv12);
            EXPECT_EQ(stream.frames.color, (media::color_space{.primaries = media::primaries::bt709,
                                                               .transfer = media::transfer::bt709}));
            EXPECT_EQ(stream.frames.matrix, media::matrix::bt709);
            EXPECT_EQ(stream.frames.range, media::range::limited);
            EXPECT_EQ(stream.frames.siting, media::chroma_siting::left)
                << "the default, as the driver's sets say it";
            EXPECT_EQ(stream.orientation, media::orientation::upright);
            EXPECT_EQ(stream.time_base.numerator, 1U);
            EXPECT_EQ(stream.time_base.denominator, 30U);
            EXPECT_FALSE(stream.duration);
            ASSERT_GE(stream.config.size(), 23U);
            EXPECT_EQ(std::to_integer<std::uint32_t>(stream.config[12]), level)
                << "the smallest level that holds the size as it is coded, padded, at 30 frames a second";

            const auto forced = std::to_array({5U});
            const auto packets =
                encoded(device(), *encoder, {.width = width, .height = height}, frames, forced);
            ASSERT_EQ(packets.size(), frames);

            auto front = media::h265::decoder::make(stream);
            ASSERT_TRUE(front) << front.error();
            auto last_key = 0U;
            auto previous = std::uint8_t{};
            for (auto i = 0U; i < frames; i++) {
                SCOPED_TRACE(std::format("frame {}", i));
                const auto& packet = packets[i];
                const auto key = i == 0 || i == 5;
                last_key = key ? i : last_key;
                EXPECT_EQ(packet.time, static_cast<media::ticks>(i));
                EXPECT_EQ(packet.decode_time, static_cast<media::ticks>(i));
                EXPECT_EQ(packet.duration, 1);
                EXPECT_EQ(packet.key, key);

                const auto pictures = front->decode(packet);
                ASSERT_TRUE(pictures) << pictures.error();
                const auto made =
                    std::ranges::find_if(*pictures, [](const media::h265::picture& picture) -> bool {
                        return picture.decode.has_value();
                    });
                ASSERT_NE(made, pictures->end());
                const auto& decode = *made->decode;
                EXPECT_EQ(decode.type, key ? STD_VIDEO_H265_PICTURE_TYPE_IDR : STD_VIDEO_H265_PICTURE_TYPE_P);
                EXPECT_EQ(decode.info.PicOrderCntVal, static_cast<std::int32_t>(i - last_key));
                EXPECT_EQ(decode.slices.size(), 1U);
                EXPECT_EQ(decode.references.size(), key ? 0U : 1U)
                    << "nothing is kept but the picture before";
                EXPECT_EQ(decode.info.RefPicSetStCurrBefore[0],
                          key ? STD_VIDEO_H265_NO_REFERENCE_PICTURE : previous)
                    << "a P picture predicts from the picture before";
                EXPECT_EQ(decode.info.RefPicSetStCurrBefore[1], STD_VIDEO_H265_NO_REFERENCE_PICTURE);
                previous = made->slot;
            }

            const auto worst = worst_psnr(device(), stream, packets, media::chroma_siting::left);
            RecordProperty(std::format("h265_psnr_{}x{}", width, height),
                           std::format("{:.2f} {:.2f} {:.2f}", worst[0], worst[1], worst[2]));
            EXPECT_GE(worst[0], h265_bound.luma);
            EXPECT_GE(worst[1], h265_bound.blue);
            EXPECT_GE(worst[2], h265_bound.red);
        }
    }

    TEST_F(media_encode, h265_pictures_given_to_a_writer_come_back_from_matroska_and_mp4_within_the_bound) {
        constexpr auto extent = VkExtent2D{.width = 390, .height = 130};
        constexpr auto frames = 24U;
        const auto forced = std::to_array({13U});
        const auto options = media::vk::video_encoder_options{
            .width = extent.width,
            .height = extent.height,
            .rate = {.numerator = 30, .denominator = 1},
            .siting = media::chroma_siting::center,
        };
        if (!round_trips(device(), options, media::h265{.key_interval = 8})) {
            GTEST_SKIP() << "the device doesn't encode and decode H.265";
        }
        auto source = gpu::vk::image::make(
            device(), {
                          .format = gpu::vk::format::r8g8b8a8_unorm,
                          .extent = {.width = extent.width, .height = extent.height},
                          .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                          .name = "moving",
                      });
        ASSERT_TRUE(source) << source.error();
        auto record = std::vector<std::byte>{};
        const auto write_all = [&](auto created) -> void {
            ASSERT_TRUE(created) << created.error();
            record = created->stream().config;
            for (auto time = 0U; time < frames; time++) {
                draw(device(), *source, extent, time);
                const auto written = created->write(*source, {.key = std::ranges::contains(forced, time)});
                ASSERT_TRUE(written) << "frame " << time << ": " << written.error();
            }
            const auto closed = created->close();
            ASSERT_TRUE(closed) << closed.error();
        };

        const auto into_matroska = scratch() / "h265.mkv";
        const auto into_mp4 = scratch() / "h265.mp4";
        write_all(media::vk::basic_video_writer<media::basic_muxer<media::matroska>, h265_encoder>::create(
            device(), into_matroska, options, {.key_interval = 8}));
        write_all(media::vk::basic_video_writer<media::basic_muxer<media::mp4>, h265_encoder>::create(
            device(), into_mp4, options, {.key_interval = 8}));

        for (const auto& file : {into_matroska, into_mp4}) {
            SCOPED_TRACE(file.filename().string());
            const auto [stream, packets] = read_clip(file.string());
            EXPECT_EQ(stream.codec, "h265");
            EXPECT_EQ(stream.config, record) << "the record as the encoder made it";
            EXPECT_EQ(stream.frames.width, extent.width);
            EXPECT_EQ(stream.frames.height, extent.height);
            EXPECT_EQ(stream.frames.matrix, media::matrix::bt709);
            EXPECT_EQ(stream.frames.range, media::range::limited);
            ASSERT_EQ(packets.size(), frames);
            for (auto i = 0uz; i < packets.size(); i++) {
                const auto due = std::chrono::nanoseconds{static_cast<std::int64_t>(i) * 1'000'000'000 / 30};
                EXPECT_LE(std::chrono::abs(stream.time_base.to_duration(packets[i].time) - due),
                          std::chrono::microseconds{500})
                    << "packet " << i;
                EXPECT_EQ(packets[i].key, i == 0 || i == 8 || i == 13 || i == 21) << "packet " << i;
                if (packets[i].decode_time) {
                    EXPECT_EQ(packets[i].decode_time, packets[i].time) << "packet " << i;
                }
            }

            auto video = media::vk::video::open(device(), file);
            ASSERT_TRUE(video) << video.error();
            auto worst = std::array{99.0, 99.0, 99.0};
            auto shown = 0U;
            while (true) {
                const auto next = video->next();
                ASSERT_TRUE(next) << next.error();
                if (!*next) {
                    break;
                }

                ASSERT_LT(shown, frames);
                EXPECT_EQ((*next)->info().siting, media::chroma_siting::center);
                const auto planes = media::vk::read(device(), **next);
                ASSERT_TRUE(planes) << planes.error();
                const auto measured = psnr_of(
                    *planes,
                    reference(extent, media::chroma_siting::center,
                              [&](std::uint32_t across, std::uint32_t down) -> std::array<std::uint8_t, 3> {
                                  return moving(across, down, shown, extent);
                              }),
                    extent);
                for (auto plane = 0uz; plane < 3; plane++) {
                    worst[plane] = std::min(worst[plane], measured[plane]);
                }
                shown++;
            }

            EXPECT_EQ(shown, frames);
            RecordProperty(std::format("h265_psnr_{}", file.extension().string().substr(1)),
                           std::format("{:.2f} {:.2f} {:.2f}", worst[0], worst[1], worst[2]));
            EXPECT_GE(worst[0], h265_bound.luma);
            EXPECT_GE(worst[1], h265_bound.blue);
            EXPECT_GE(worst[2], h265_bound.red);
        }
    }

    TEST_F(media_encode, what_an_h265_encoder_can_t_encode_it_refuses_by_name) {
        if (!h265_encoder::supports(
                device(), {.width = 384, .height = 128, .rate = {.numerator = 30, .denominator = 1}})) {
            GTEST_SKIP() << "the device doesn't encode H.265";
        }

        const auto refused = std::to_array<
            std::tuple<media::vk::video_encoder_options, media::h265, media::error_code, std::string_view>>({
            {
                {.width = 384, .height = 129, .rate = {.numerator = 30, .denominator = 1}},
                {},
                media::error_code::not_supported,
                "rei codes h265 pictures of even width and height, and 384x129 was asked",
            },
#if defined(__APPLE__)
            {
                {
                    .width = 384,
                    .height = 128,
                    .rate = {.numerator = 30, .denominator = 1},
                    .format = media::frame_format::p012,
                },
                {},
                media::error_code::not_supported,
                "rei encodes h265 from nv12 or p010 frames, and p012 frames were asked",
            },
            {
                {.width = 16400, .height = 128, .rate = {.numerator = 30, .denominator = 1}},
                {},
                media::error_code::not_supported,
                "this Mac has no hardware h265 encoder for 16400x128 pictures",
            },
#else
            {
                {.width = 320, .height = 128, .rate = {.numerator = 30, .denominator = 1}},
                {},
                media::error_code::not_supported,
                "encodes h265 from 384x128 up to 8192x4352, and 320x128 was asked",
            },
            {
                {.width = 8192, .height = 4352, .rate = {.numerator = 61, .denominator = 1}},
                {},
                media::error_code::not_supported,
                "encodes h265 up to level 6.1, and 8192x4352 needs level 6.2",
            },
            {
                {.width = 1280, .height = 720, .rate = {.numerator = 30, .denominator = 1}},
                {.bitrate = 500'000'000},
                media::error_code::not_supported,
                "no level of h265 holds 1280x720 at the rate and bitrate asked",
            },
#endif
            {
                {.width = 384,
                 .height = 128,
                 .rate = {.numerator = 30, .denominator = 1},
                 .siting = media::chroma_siting::bottom},
                {},
                media::error_code::not_supported,
                "rei writes h265 with its chroma sited left or center or top_left, and bottom was asked",
            },
        });
        for (const auto& [asked, settings, code, mentioned] : refused) {
            SCOPED_TRACE(mentioned);
            EXPECT_TRUE(has_error(h265_encoder::supports(device(), asked, settings), code, mentioned));
            EXPECT_TRUE(has_error(h265_encoder::make(device(), asked, settings), code, mentioned));
        }

        const auto options = media::vk::video_encoder_options{
            .width = 384,
            .height = 128,
            .rate = {.numerator = 30, .denominator = 1},
        };
        EXPECT_TRUE(h265_encoder::supports(device(), options));
        EXPECT_TRUE(has_error(h265_encoder::make(device(), options, {.quality = 101}),
                              media::error_code::invalid_argument, "h265's quality goes from 0 to 100"));
        EXPECT_TRUE(has_error(h265_encoder::make(device(), options, {.key_interval = 2'147'483'648}),
                              media::error_code::invalid_argument, "at most 2147483647 frames"));
    }

    namespace {
        auto expect_same_files(const std::filesystem::path& through_gpu,
                               const std::filesystem::path& through_cpu, std::size_t frames,
                               std::size_t forced) -> void {
            const auto packets = read_clip(through_cpu.string()).packets;
            ASSERT_EQ(packets.size(), frames);
            for (auto i = 0uz; i < packets.size(); i++) {
                EXPECT_EQ(packets[i].key, i == 0 || i == forced) << "packet " << i;
            }
            EXPECT_EQ(bytes_of(through_gpu), bytes_of(through_cpu)) << "the same file, byte for byte";
        }
    } // namespace

    TEST_F(media_encode, cpu_pixels_in_rgba8_or_bgra8_write_the_file_the_same_pixels_in_a_gpu_image_write) {
        constexpr auto extent = VkExtent2D{.width = 384, .height = 128};
        constexpr auto frames = 12U;
        constexpr auto forced = 5U;
        const auto options = media::vk::video_encoder_options{
            .width = extent.width,
            .height = extent.height,
            .rate = {.numerator = 30, .denominator = 1},
        };
        const auto av1 = encodes();
        const auto hevc = h265_encoder::supports(device(), options, {.key_interval = 8}).has_value();
        if (!av1 && !hevc) {
            GTEST_SKIP() << "the device encodes neither AV1 nor H.265";
        }
        auto source = gpu::vk::image::make(
            device(), {
                          .format = gpu::vk::format::r8g8b8a8_unorm,
                          .extent = {.width = extent.width, .height = extent.height},
                          .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                          .name = "moving",
                      });
        ASSERT_TRUE(source) << source.error();
        auto rgba = media::image::make(
            {.width = extent.width, .height = extent.height, .format = media::pixel_format::rgba8});
        auto bgra = media::image::make(
            {.width = extent.width, .height = extent.height, .format = media::pixel_format::bgra8});
        ASSERT_TRUE(rgba) << rgba.error();
        ASSERT_TRUE(bgra) << bgra.error();

        enum class route : std::uint8_t { gpu, rgba, bgra_then_rgba };
        const auto write_all = [&](auto created, route given_as) -> void {
            ASSERT_TRUE(created) << created.error();
            for (auto time = 0U; time < frames; time++) {
                const auto given = media::vk::encode_options{.key = time == forced};
                auto written = std::expected<void, rei::error>{};
                auto pixels = moving_pixels(extent, time);
                if (given_as == route::gpu) {
                    draw(device(), *source, extent, time);
                    written = created->write(*source, given);
                } else if (given_as == route::rgba || time % 2 == 1) {
                    std::ranges::copy(pixels, rgba->bytes().begin());
                    written = created->write(*rgba, given);
                } else {
                    for (auto i = 0uz; i < pixels.size(); i += 4) {
                        std::swap(pixels[i], pixels[i + 2]);
                    }
                    std::ranges::copy(pixels, bgra->bytes().begin());
                    written = created->write(*bgra, given);
                }
                ASSERT_TRUE(written) << "frame " << time << ": " << written.error();
            }
            const auto closed = created->close();
            ASSERT_TRUE(closed) << closed.error();
        };

        using h265_writer = media::vk::basic_video_writer<media::basic_muxer<media::matroska>, h265_encoder>;
        const auto av1_gpu = scratch() / "av1_gpu_pixels.mkv";
        const auto av1_rgba = scratch() / "av1_rgba_pixels.mkv";
        const auto av1_both = scratch() / "av1_bgra_and_rgba_pixels.mkv";
        const auto h265_gpu = scratch() / "h265_gpu_pixels.mkv";
        const auto h265_rgba = scratch() / "h265_rgba_pixels.mkv";
        const auto h265_both = scratch() / "h265_bgra_and_rgba_pixels.mkv";
        if (av1) {
            for (const auto& [file, given_as] : {
                     std::pair{av1_gpu, route::gpu},
                     std::pair{av1_rgba, route::rgba},
                     std::pair{av1_both, route::bgra_then_rgba},
                 }) {
                write_all(media::vk::video_writer::create(device(), file, options, {.key_interval = 8}),
                          given_as);
            }
            expect_same_files(av1_gpu, av1_rgba, frames, forced);
            expect_same_files(av1_gpu, av1_both, frames, forced);
        }
        if (hevc) {
            for (const auto& [file, given_as] : {
                     std::pair{h265_gpu, route::gpu},
                     std::pair{h265_rgba, route::rgba},
                     std::pair{h265_both, route::bgra_then_rgba},
                 }) {
                write_all(h265_writer::create(device(), file, options, {.key_interval = 8}), given_as);
            }
            expect_same_files(h265_gpu, h265_rgba, frames, forced);
            expect_same_files(h265_gpu, h265_both, frames, forced);
        }
    }

    TEST_F(media_encode, planes_given_on_the_cpu_write_the_file_the_same_planes_in_a_decoded_frame_write) {
        constexpr auto frames = 12U;
        constexpr auto forced = 5U;
        constexpr auto extent = VkExtent2D{.width = 320, .height = 128};
        const auto rendered_options = media::vk::video_encoder_options{
            .width = extent.width,
            .height = extent.height,
            .rate = {.numerator = 30, .denominator = 1},
        };
        const auto av1 = converts();
#if defined(__APPLE__)
        const auto h264 = round_trips(device(), rendered_options, media::h264{.key_interval = 8});
#else
        const auto h264 = av1 && codes_h264(device());
#endif
        if (!av1 && !h264) {
            GTEST_SKIP() << "the device doesn't encode AV1 or H.264 from decoded frames";
        }

        const auto write_all = [&](auto created, std::span<const media::vk::frame> given_frames,
                                   bool on_cpu) -> void {
            ASSERT_TRUE(created) << created.error();
            for (auto i = 0uz; i < given_frames.size(); i++) {
                const auto given = media::vk::encode_options{.key = i == forced};
                auto written = std::expected<void, rei::error>{};
                if (on_cpu) {
                    const auto planes = media::vk::read(device(), given_frames[i]);
                    ASSERT_TRUE(planes) << planes.error();
                    written = created->write(*planes, given);
                } else {
                    written = created->write(given_frames[i], given);
                }
                ASSERT_TRUE(written) << "frame " << i << ": " << written.error();
            }
            const auto closed = created->close();
            ASSERT_TRUE(closed) << closed.error();
        };

        if (av1) {
            const auto cropped = read_clip("h264_cropped.mp4");
            const auto larger = decoded_frames(device(), cropped.video, cropped.packets);
            ASSERT_EQ(larger.size(), frames);
            ASSERT_GT(larger.front().image().extent().height, larger.front().info().height)
                << "the frame's picture is larger than the frame";
            const auto cropped_options = media::vk::video_encoder_options{
                .width = cropped.video.frames.width,
                .height = cropped.video.frames.height,
                .rate = {.numerator = 30, .denominator = 1},
            };
            const auto av1_gpu = scratch() / "av1_gpu_planes.mkv";
            const auto av1_cpu = scratch() / "av1_cpu_planes.mkv";
            write_all(
                media::vk::video_writer::create(device(), av1_gpu, cropped_options, {.key_interval = 8}),
                larger, false);
            write_all(
                media::vk::video_writer::create(device(), av1_cpu, cropped_options, {.key_interval = 8}),
                larger, true);
            expect_same_files(av1_gpu, av1_cpu, frames, forced);
        }
        if (h264) {
#if defined(__APPLE__)
            auto source = media::vk::basic_video_encoder<media::h264>::make(device(), rendered_options);
#else
            auto source = media::vk::video_encoder::make(device(), rendered_options);
#endif
            ASSERT_TRUE(source) << source.error();
            const auto rendered =
                decoded_frames(device(), source->stream(), encoded(device(), *source, extent, frames, {}));
            ASSERT_EQ(rendered.size(), frames);

            using h264_writer = media::vk::basic_video_writer<media::basic_muxer<media::matroska>,
                                                              media::vk::basic_video_encoder<media::h264>>;
            const auto h264_gpu = scratch() / "h264_gpu_planes.mkv";
            const auto h264_cpu = scratch() / "h264_cpu_planes.mkv";
            write_all(h264_writer::create(device(), h264_gpu, rendered_options, {.key_interval = 8}),
                      rendered, false);
            write_all(h264_writer::create(device(), h264_cpu, rendered_options, {.key_interval = 8}),
                      rendered, true);
            expect_same_files(h264_gpu, h264_cpu, frames, forced);
        }
    }

    TEST_F(media_encode,
           a_cpu_picture_the_encoder_can_t_take_is_refused_by_name_and_takes_no_time_of_the_stream) {
        if (!encodes()) {
            GTEST_SKIP() << "the device has no video encode queue for AV1";
        }

        constexpr auto width = 320U;
        constexpr auto height = 128U;
        const auto bt709 =
            media::color_space{.primaries = media::primaries::bt709, .transfer = media::transfer::bt709};
        const auto unspecified = media::color_space{
            .primaries = media::primaries::unspecified,
            .transfer = media::transfer::unspecified,
        };
        const auto refused_images = std::to_array<std::pair<media::image_info, std::string_view>>({
            {
                {.width = width, .height = height, .format = media::pixel_format::rgb8},
                "the image is in pixel format 2, and the encoder takes rgba8 or bgra8 images: convert it "
                "first",
            },
            {
                {.width = width, .height = height, .format = media::pixel_format::gray_alpha8},
                "in pixel format 1",
            },
            {{.width = width, .height = height, .format = media::pixel_format::rgba16}, "in pixel format 8"},
            {
                {
                    .width = width,
                    .height = height,
                    .format = media::pixel_format::bgra8,
                    .color = media::linear_srgb,
                },
                "the image's colour is primaries 1 and transfer 8",
            },
            {
                {.width = width, .height = height, .color = media::linear_srgb},
                "the image's colour is primaries 1 and transfer 8 in H.273's numbers, and the encoder "
                "takes images of primaries 1 and transfer 13: convert it first",
            },
            {{.width = width, .height = height, .color = media::display_p3}, "primaries 12 and transfer 13"},
            {{.width = width, .height = height, .color = bt709}, "primaries 1 and transfer 1"},
            {{.width = width, .height = height, .color = unspecified}, "primaries 2 and transfer 2"},
            {{.width = 640, .height = height}, "the image is 640x128, and the encoder's frames are 320x128"},
            {{.width = width, .height = 192}, "the image is 320x192, and the encoder's frames are 320x128"},
        });
        const auto refused_frames = std::to_array<std::pair<media::frame_info, std::string_view>>({
            {
                {.width = width, .height = height, .format = media::frame_format::p010, .color = bt709},
                "the frame has 10 bits a sample, and the encoder takes 8-bit nv12 frames",
            },
            {
                {.width = 384, .height = height, .color = bt709},
                "the frame is 384x128, and the encoder's frames are 320x128",
            },
            {
                {.width = width, .height = 192, .color = bt709},
                "the frame is 320x192, and the encoder's frames are 320x128",
            },
            {
                {.width = width, .height = height, .color = bt709, .matrix = media::matrix::bt601},
                "the frame is tagged matrix 6, primaries 1 and transfer 1 in H.273's numbers and "
                "limited range",
            },
            {
                {.width = width, .height = height, .color = bt709, .range = media::range::full},
                "tagged matrix 1, primaries 1 and transfer 1 in H.273's numbers and full range",
            },
            {
                {
                    .width = width,
                    .height = height,
                    .color = {.primaries = media::primaries::bt2020, .transfer = media::transfer::bt709},
                },
                "primaries 9 and transfer 1",
            },
            {
                {
                    .width = width,
                    .height = height,
                    .color = {.primaries = media::primaries::bt709, .transfer = media::transfer::pq},
                },
                "primaries 1 and transfer 16",
            },
            {
                {.width = width, .height = height, .color = bt709, .siting = media::chroma_siting::top_left},
                "the frame's chroma is sited top_left, and the encoder's stream sites it left",
            },
            {
                {.width = width, .height = height, .color = bt709, .siting = media::chroma_siting::bottom},
                "the frame's chroma is sited bottom",
            },
        });

        auto encoder = media::vk::video_encoder::make(
            device(), {.width = width, .height = height, .rate = {.numerator = 30, .denominator = 1}});
        ASSERT_TRUE(encoder) << encoder.error();
        auto written = std::vector<media::packet>{};
        const auto take = [&](const auto& picture) -> void {
            ASSERT_TRUE(picture) << picture.error();
            auto made = encoder->encode(*picture);
            ASSERT_TRUE(made) << made.error();
            written.append_range(*std::move(made));
        };

        take(media::image::make({.width = width, .height = height}));
        take(media::image::make({.width = width, .height = height, .format = media::pixel_format::bgra8}));
        for (const auto& [info, mentioned] : refused_images) {
            SCOPED_TRACE(mentioned);
            const auto image = media::image::make(info);
            ASSERT_TRUE(image) << image.error();
            EXPECT_TRUE(has_error(encoder->encode(*image), media::error_code::invalid_argument, mentioned));
        }
        for (const auto& [info, mentioned] : refused_frames) {
            SCOPED_TRACE(mentioned);
            const auto frame = media::frame::make(info);
            ASSERT_TRUE(frame) << frame.error();
            EXPECT_TRUE(has_error(encoder->encode(*frame), media::error_code::invalid_argument, mentioned));
        }
        const auto turned = media::frame::make({.width = width, .height = height, .color = bt709}, 0,
                                               media::orientation::rotated_90);
        ASSERT_TRUE(turned) << turned.error();
        constexpr auto turned_words =
            "the frame is shown turned, orientation 6, and the encoder's stream is upright: turn the frame "
            "first";
        EXPECT_TRUE(has_error(encoder->encode(*turned), media::error_code::invalid_argument, turned_words));
        {
            auto writer = media::vk::video_writer::create(device(), scratch() / "turned.mkv",
                                                          {
                                                              .width = width,
                                                              .height = height,
                                                              .rate = {.numerator = 30, .denominator = 1},
                                                          });
            ASSERT_TRUE(writer) << writer.error();
            EXPECT_TRUE(has_error(writer->write(*turned), media::error_code::invalid_argument, turned_words));
            EXPECT_TRUE(writer->close());
        }
        take(media::frame::make({.width = width, .height = height, .color = bt709}));
        take(media::frame::make(
            {.width = width, .height = height, .color = bt709, .siting = media::chroma_siting::left}));
        auto rest = encoder->flush();
        ASSERT_TRUE(rest) << rest.error();
        written.append_range(*std::move(rest));

        ASSERT_EQ(written.size(), 4U)
            << "two images, a frame of unspecified siting and a left one are taken, the refused ones aren't";
        EXPECT_EQ(written[0].time, 0);
        EXPECT_EQ(written[1].time, 1);
        EXPECT_EQ(written[2].time, 2) << "a refused picture takes no time of the stream";
        EXPECT_EQ(written[3].time, 3);
        EXPECT_FALSE(written[2].key);

        auto sited = media::vk::video_encoder::make(device(), {
                                                                  .width = width,
                                                                  .height = height,
                                                                  .rate = {.numerator = 30, .denominator = 1},
                                                                  .siting = media::chroma_siting::top_left,
                                                              });
        ASSERT_TRUE(sited) << sited.error();
        const auto unsited = media::frame::make({.width = width, .height = height, .color = bt709});
        ASSERT_TRUE(unsited) << unsited.error();
        EXPECT_TRUE(has_error(sited->encode(*unsited), media::error_code::invalid_argument,
                              "the frame doesn't say where its chroma sits, which rei takes as left, and the "
                              "encoder's stream sites it top_left: say the siting the frame has, or resample "
                              "the frame's chroma first"));
        const auto left = media::frame::make(
            {.width = width, .height = height, .color = bt709, .siting = media::chroma_siting::left});
        ASSERT_TRUE(left) << left.error();
        EXPECT_TRUE(
            has_error(sited->encode(*left), media::error_code::invalid_argument,
                      "the frame's chroma is sited left, and the encoder's stream sites it top_left: it "
                      "takes a frame sited so, unconverted, so resample the frame's chroma first"));
        const auto top_left = media::frame::make(
            {.width = width, .height = height, .color = bt709, .siting = media::chroma_siting::top_left});
        ASSERT_TRUE(top_left) << top_left.error();
        const auto taken = sited->encode(*top_left);
        ASSERT_TRUE(taken) << taken.error();
        const auto flushed = sited->flush();
        ASSERT_TRUE(flushed) << flushed.error();
        EXPECT_EQ(taken->size() + flushed->size(), 1U) << "only the frame sited as the stream is taken";
    }
    TEST_F(media_encode,
           frames_shown_again_come_back_from_matroska_and_mp4_through_rei_s_decoder_as_the_one_before) {
        if (!encodes() || !device().video_decode_queue() ||
            !device().has_extension(VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME)) {
            GTEST_SKIP() << "the device doesn't encode and decode AV1";
        }

        constexpr auto extent = VkExtent2D{.width = 320, .height = 128};
        constexpr auto ticks = 12U;
        constexpr auto shown_again = std::to_array({3U, 6U, 7U, 11U});
        auto source = gpu::vk::image::make(
            device(), {
                          .format = gpu::vk::format::r8g8b8a8_unorm,
                          .extent = {.width = extent.width, .height = extent.height},
                          .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                          .name = "moving",
                      });
        ASSERT_TRUE(source) << source.error();
        const auto write_all = [&](auto created) -> void {
            ASSERT_TRUE(created) << created.error();
            for (auto time = 0U; time < ticks; time++) {
                if (std::ranges::contains(shown_again, time)) {
                    const auto repeated = created->repeat();
                    ASSERT_TRUE(repeated) << "tick " << time << ": " << repeated.error();
                    continue;
                }
                if (time == 9) {
                    EXPECT_TRUE(has_error(created->repeat(), media::error_code::invalid_argument,
                                          "the frame at time 8 is a key frame, which av1 can't show again"))
                        << "the key frame the interval of 8 put after two repeats";
                }

                draw(device(), *source, extent, time);
                const auto written = created->write(*source);
                ASSERT_TRUE(written) << "tick " << time << ": " << written.error();
            }
            const auto closed = created->close();
            ASSERT_TRUE(closed) << closed.error();
        };

        const auto options = media::vk::video_encoder_options{
            .width = extent.width,
            .height = extent.height,
            .rate = {.numerator = 30, .denominator = 1},
        };
        using mp4_writer =
            media::vk::basic_video_writer<media::basic_muxer<media::mp4>, media::vk::video_encoder>;
        const auto matroska = scratch() / "shown_again.mkv";
        const auto mp4 = scratch() / "shown_again.mp4";
        const auto rated = scratch() / "shown_again_at_a_bitrate.mkv";
        write_all(media::vk::video_writer::create(device(), matroska, options, {.key_interval = 8}));
        write_all(mp4_writer::create(device(), mp4, options, {.key_interval = 8}));
        write_all(media::vk::video_writer::create(device(), rated, options,
                                                  {.bitrate = 100'000, .key_interval = 8}));

        for (const auto& file : {matroska, mp4, rated}) {
            SCOPED_TRACE(file.string());
            const auto [stream, packets] = read_clip(file.string());
            ASSERT_EQ(packets.size(), ticks);
            for (auto i = 0uz; i < ticks; i++) {
                EXPECT_EQ(packets[i].data.size() == 3, std::ranges::contains(shown_again, i))
                    << "packet " << i;
                EXPECT_EQ(packets[i].key, i == 0 || i == 8) << "packet " << i;
            }

            const auto frames = decoded_frames(device(), stream, packets);
            ASSERT_EQ(frames.size(), ticks);
            auto previous = std::optional<media::frame>{};
            for (auto i = 0uz; i < ticks; i++) {
                EXPECT_EQ(frames[i].time(), packets[i].time) << "frame " << i;
                auto planes = media::vk::read(device(), frames[i]);
                ASSERT_TRUE(planes) << planes.error();
                if (previous) {
                    EXPECT_EQ(std::ranges::equal(planes->bytes(), previous->bytes()),
                              std::ranges::contains(shown_again, i))
                        << "frame " << i << " is the one before exactly where it was shown again";
                }
                previous = *std::move(planes);
            }
        }
    }

    TEST_F(media_encode,
           frames_around_a_repeat_are_the_bytes_they_are_without_it_and_a_repeat_waits_for_nothing) {
        if (!encodes()) {
            GTEST_SKIP() << "the device has no video encode queue for AV1";
        }

        constexpr auto extent = VkExtent2D{.width = 320, .height = 128};
        constexpr auto repeats_after = std::to_array<std::uint32_t>({0, 0, 1, 2, 0, 0, 0, 1});
        const auto options = media::vk::video_encoder_options{
            .width = extent.width,
            .height = extent.height,
            .rate = {.numerator = 30, .denominator = 1},
        };
        auto repeating = media::vk::video_encoder::make(device(), options, {.key_interval = 100});
        auto plain = media::vk::video_encoder::make(device(), options, {.key_interval = 100});
        ASSERT_TRUE(repeating && plain);
        auto source = gpu::vk::image::make(
            device(), {
                          .format = gpu::vk::format::r8g8b8a8_unorm,
                          .extent = {.width = extent.width, .height = extent.height},
                          .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                          .name = "moving",
                      });
        ASSERT_TRUE(source) << source.error();

        auto with = std::vector<media::packet>{};
        auto without = std::vector<media::packet>{};
        const auto take = [](std::vector<media::packet>& into, answer made) -> void {
            ASSERT_TRUE(made) << made.error();
            into.append_range(*std::move(made));
        };
        for (auto i = 0uz; i < repeats_after.size(); i++) {
            draw(device(), *source, extent, static_cast<std::uint32_t>(i));
            take(with, repeating->encode(*source));
            take(without, plain->encode(*source));
            for (auto again = 0U; again < repeats_after[i]; again++) {
                take(with, repeating->repeat());
            }
        }
        take(with, repeating->flush());
        take(without, plain->flush());

        const auto restated = [&](std::span<const std::uint32_t> pattern, std::optional<std::size_t> key_at,
                                  bool one_at_a_time) -> std::vector<media::packet> {
            auto rated =
                media::vk::video_encoder::make(device(), options, {.bitrate = 100'000, .key_interval = 100});
            EXPECT_TRUE(rated) << rated.error();
            auto packets = std::vector<media::packet>{};
            for (auto i = 0uz; i < pattern.size() && rated; i++) {
                draw(device(), *source, extent, static_cast<std::uint32_t>(i));
                take(packets, rated->encode(*source, {.key = key_at == i}));
                for (auto again = 0U; again < pattern[i]; again++) {
                    take(packets, rated->repeat());
                }
                if (one_at_a_time) {
                    EXPECT_TRUE(device().wait_idle());
                }
            }
            if (rated) {
                take(packets, rated->flush());
            }
            return packets;
        };
        const auto flat_out = restated(repeats_after, std::nullopt, false);
        const auto paused = restated(repeats_after, std::nullopt, true);
        ASSERT_EQ(flat_out.size(), repeats_after.size() + 4);
        EXPECT_TRUE(std::ranges::equal(flat_out, paused, {}, &media::packet::data, &media::packet::data))
            << "under a bitrate, whose rate the repeats restate, the stream given flat out is the one given "
               "an "
               "encode at a time";

        constexpr auto never = std::to_array<std::uint32_t>({0, 0, 0, 0, 0, 0, 0, 0});
        constexpr auto once = std::to_array<std::uint32_t>({0, 0, 1, 0, 0, 0, 0, 0});
        const auto coded = [&](std::span<const std::uint32_t> pattern,
                               std::optional<std::size_t> key_at) -> std::vector<std::vector<std::byte>> {
            return restated(pattern, key_at, false) |
                   std::views::filter(
                       [](const media::packet& packet) -> bool { return packet.data.size() != 3; }) |
                   std::views::transform(&media::packet::data) | std::ranges::to<std::vector>();
        };
        EXPECT_NE(coded(once, std::nullopt), coded(never, std::nullopt))
            << "under a bitrate the driver is told that the frame after a repeat stands for two ticks, so "
               "its rate control doesn't code the frames it codes without the repeat";
        EXPECT_EQ(coded(once, 3), coded(never, 3))
            << "a key frame states the rate asked and the frames after it stand for one tick again, so a "
               "repeat right before a key frame changes nothing the driver is told";

        constexpr auto second = std::to_array<std::uint32_t>({0, 0, 29, 0, 0, 0, 0, 0});
        constexpr auto longer = std::to_array<std::uint32_t>({0, 0, 45, 0, 0, 0, 0, 0});
        EXPECT_EQ(coded(longer, std::nullopt), coded(second, std::nullopt))
            << "a hold longer than a second is told the driver as a second, the length of its buffer";

        ASSERT_EQ(without.size(), repeats_after.size());
        ASSERT_EQ(with.size(), repeats_after.size() + 4);
        auto next = 0uz;
        for (auto i = 0uz; i < repeats_after.size(); i++) {
            EXPECT_EQ(with[next].data, without[i].data)
                << "frame " << i << " is the bytes it is without the repeats";
            EXPECT_EQ(with[next].key, i == 0);
            EXPECT_EQ(with[next].time, static_cast<media::ticks>(next));
            next++;
            for (auto again = 0U; again < repeats_after[i]; again++) {
                EXPECT_EQ(with[next].data,
                          bytes_from({0x1a, 0x01, static_cast<std::uint8_t>(0x88U | ((i % 2) << 4U))}))
                    << "frame " << i << " shown again from its own entry";
                EXPECT_EQ(with[next].time, static_cast<media::ticks>(next));
                EXPECT_EQ(with[next].duration, 1);
                EXPECT_FALSE(with[next].key);
                next++;
            }
        }

        auto held_back = media::vk::video_encoder::make(device(), options);
        ASSERT_TRUE(held_back) << held_back.error();
        auto packets = std::vector<media::packet>{};
        {
            auto held = gpu::tests::gate{device(), *device().video_encode_queue()};
            for (auto i = 0U; i < 4; i++) {
                take(packets, held_back->encode(*source));
            }
            ASSERT_TRUE(packets.empty()) << "the gate holds every encode";
            ASSERT_TRUE(held_back->busy());

            auto opened = std::atomic<bool>{false};
            auto opener = std::thread{[&] -> void {
                std::this_thread::sleep_for(std::chrono::seconds{1});
                opened = true;
                held.open();
            }};
            const auto shown = held_back->repeat();
            EXPECT_FALSE(opened) << "a repeat waits for no encode, though four are running";
            opener.join();
            ASSERT_TRUE(shown) << shown.error();
            EXPECT_TRUE(shown->empty()) << "its packet waits behind the frames still being encoded";
            ASSERT_TRUE(device().wait_idle());
        }
        take(packets, held_back->flush());
        ASSERT_EQ(packets.size(), 5U);
        for (auto i = 0uz; i < packets.size(); i++) {
            EXPECT_EQ(packets[i].time, static_cast<media::ticks>(i));
        }
        EXPECT_EQ(packets.back().data, bytes_from({0x1a, 0x01, 0x98}));
    }

    namespace {
        struct weights {
            double red;
            double blue;
        };

        constexpr auto bt709_weights = weights{.red = 0.2126, .blue = 0.0722};
        constexpr auto bt2020_weights = weights{.red = 0.2627, .blue = 0.0593};

        template <typename ColourType>
        auto wide_reference(VkExtent2D extent, weights matrix, media::chroma_siting siting,
                            const ColourType& colour_of) -> std::vector<std::int32_t> {
            const auto luma_of = [&](std::array<double, 3> rgb) -> double {
                return (matrix.red * rgb[0]) + ((1.0 - matrix.red - matrix.blue) * rgb[1]) +
                       (matrix.blue * rgb[2]);
            };
            const auto code = [](double value) -> std::int32_t {
                return static_cast<std::int32_t>(std::clamp(std::floor(value + 0.5), 0.0, 1023.0));
            };

            auto planes = std::vector<std::int32_t>{};
            for (auto down = 0U; down < extent.height; down++) {
                for (auto across = 0U; across < extent.width; across++) {
                    planes.push_back(code(64.0 + (876.0 * luma_of(colour_of(across, down)))));
                }
            }
            for (auto down = 0U; down < extent.height; down += 2) {
                for (auto across = 0U; across < extent.width; across += 2) {
                    const auto mean = sited_mean(extent, siting, across, down, colour_of);
                    const auto level = luma_of(mean);
                    planes.push_back(code(512.0 + (896.0 * (mean[2] - level) / (2.0 * (1.0 - matrix.blue)))));
                    planes.push_back(code(512.0 + (896.0 * (mean[0] - level) / (2.0 * (1.0 - matrix.red)))));
                }
            }

            return planes;
        }

        auto widened(std::uint32_t code) -> std::uint16_t {
            return static_cast<std::uint16_t>((code << 6) | (code >> 4));
        }

        auto deep_moving(std::uint32_t across, std::uint32_t down, std::uint32_t time, VkExtent2D extent)
            -> std::array<std::uint16_t, 3> {
            const auto wave = [](std::uint32_t value) -> std::uint16_t {
                const auto phase = value % 2048;
                return widened(phase < 1024 ? phase : 2047 - phase);
            };
            const auto side = extent.height / 8;
            const auto left = (time * 4) % extent.width;
            const auto top = (extent.height / 4) + ((time * 3) % (extent.height / 2));
            if (across >= left && across < left + (2 * side) && down >= top && down < top + (2 * side)) {
                return {widened(920), widened(160), widened(240)};
            }

            return {
                wave((across * 8) + (time * 24)),
                wave((down * 12) + (time * 16) + 512),
                wave((across * 4) + (down * 4) + (time * 40) + 1200),
            };
        }

        auto deep_pixels(VkExtent2D extent, std::uint32_t time) -> std::vector<std::byte> {
            auto pixels = std::vector<std::byte>{};
            pixels.reserve(std::size_t{extent.width} * extent.height * 8);
            for (auto down = 0U; down < extent.height; down++) {
                for (auto across = 0U; across < extent.width; across++) {
                    const auto [red, green, blue] = deep_moving(across, down, time, extent);
                    for (const auto sample : {red, green, blue, std::uint16_t{0xffff}}) {
                        pixels.append_range(std::array{
                            static_cast<std::byte>(sample & 0xffU),
                            static_cast<std::byte>(sample >> 8U),
                        });
                    }
                }
            }

            return pixels;
        }

        const auto deep_stream = media::vk::video_encoder_options{
            .width = 384,
            .height = 128,
            .rate = {.numerator = 30, .denominator = 1},
            .format = media::frame_format::p010,
            .color = {.primaries = media::primaries::bt2020, .transfer = media::transfer::pq},
            .matrix = media::matrix::bt2020,
        };

        constexpr auto deep_av1_bound = bound{.luma = 51.0, .blue = 47.0, .red = 47.0};
        constexpr auto deep_h265_bound = bound{.luma = 55.0, .blue = 52.5, .red = 52.5};
    } // namespace

    TEST_F(
        media_encode,
        the_wide_pass_writes_limited_10_bit_planes_with_either_matrix_at_every_siting_and_copies_16_bit_planes) {
        if (!encodes() || !codes_h265(device())) {
            GTEST_SKIP() << "the device doesn't encode AV1 and decode H.265";
        }

        constexpr auto extent = VkExtent2D{.width = 64, .height = 32};
        constexpr auto coded = VkExtent2D{.width = 80, .height = 48};
        const auto profiles = av1_profiles{VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR};
        const auto picture = media::vk::detail::encode_input(device(), profiles.list,
                                                             media::frame_format::p010, coded, "wide");
        ASSERT_TRUE(picture) << picture.error();
        const auto rgb_of = [&](std::uint32_t across, std::uint32_t down) -> std::array<std::uint32_t, 3> {
            const auto column = std::min(across, extent.width - 1);
            const auto row = std::min(down, extent.height - 1);
            return {
                std::min((column * 33) + (row * 9), 1023U),
                ((column * 151) + (row * 67)) & 1023U,
                1023 - std::min(((column ^ row) & 7U) * 146, 1023U),
            };
        };
        const auto read_planes = [&](const gpu::vk::image& image, VkExtent2D size,
                                     std::vector<std::uint16_t>& into) -> void {
            const auto luma_bytes = std::size_t{size.width} * size.height * 2;
            const auto readback =
                gpu::vk::buffer::make(device(), {
                                                    .size = luma_bytes * 3 / 2,
                                                    .usage = gpu::vk::buffer_usage::transfer_dst,
                                                    .host = gpu::vk::host_access::read_write,
                                                    .name = "wide readback",
                                                });
            ASSERT_TRUE(readback) << readback.error();
            auto commands = device().queue().record("wide readback");
            commands.copy(image, *readback, {.plane = 0});
            commands.copy(image, *readback, {.plane = 1, .buffer_offset = luma_bytes});
            const auto ticket = device().queue().submit(std::move(commands));
            ASSERT_TRUE(ticket) << ticket.error();
            ASSERT_TRUE(device().wait(*ticket, patience));
            into.resize(luma_bytes * 3 / 4);
            ASSERT_TRUE(readback->read(std::as_writable_bytes(std::span{into})));
        };
        const auto convert = [&](const media::vk::detail::picture_pass& with, gpu::vk::format format,
                                 std::span<const std::byte> pixels, std::span<const std::int32_t> expected,
                                 std::string_view label) -> void {
            const auto source = gpu::vk::image::make(
                device(), {
                              .format = format,
                              .extent = {.width = extent.width, .height = extent.height},
                              .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                              .name = "rendered",
                          });
            ASSERT_TRUE(source) << source.error();
            auto commands = device().queue().record("convert");
            commands.upload(*source, pixels);
            ASSERT_TRUE(with.record(commands, *source, *picture));
            ASSERT_TRUE(device().queue().submit(std::move(commands)));

            auto words = std::vector<std::uint16_t>{};
            read_planes(picture->image, coded, words);
            ASSERT_EQ(words.size(), expected.size());
            auto off_by_one = 0uz;
            auto furthest = std::int32_t{};
            auto low_bits = 0uz;
            for (auto i = 0uz; i < words.size(); i++) {
                const auto apart = std::abs((words[i] >> 6) - expected[i]);
                off_by_one += apart == 1 ? 1 : 0;
                furthest = std::max(furthest, apart);
                low_bits += (words[i] & 0x3fU) != 0 ? 1 : 0;
            }
            RecordProperty(std::format("off_by_one_{}", label),
                           std::format("{} of {}", off_by_one, words.size()));
            EXPECT_LE(furthest, 1) << off_by_one << " of " << words.size() << " samples are one code off";
            EXPECT_LT(off_by_one, words.size() / 100)
                << "a code is rounded to the nearest, so only a tie between float and double is one off";
            EXPECT_EQ(low_bits, 0uz) << "a P010 sample keeps its six low bits zero";
        };
        const auto small_float = [](std::uint32_t magnitude, std::uint32_t unit_bits,
                                    std::uint32_t mantissa_bits) -> std::uint32_t {
            if (magnitude == 0) {
                return 0;
            }
            const auto top = static_cast<std::uint32_t>(std::bit_width(magnitude)) - 1;
            return ((top + 15 - unit_bits) << mantissa_bits) |
                   ((magnitude << (mantissa_bits - top)) & ((1U << mantissa_bits) - 1));
        };

        for (const auto& [matrix, weighting, siting] :
             std::to_array<std::tuple<media::matrix, weights, media::chroma_siting>>({
                 {media::matrix::bt709, bt709_weights, media::chroma_siting::center},
                 {media::matrix::bt709, bt709_weights, media::chroma_siting::left},
                 {media::matrix::bt709, bt709_weights, media::chroma_siting::top_left},
                 {media::matrix::bt2020, bt2020_weights, media::chroma_siting::center},
                 {media::matrix::bt2020, bt2020_weights, media::chroma_siting::left},
                 {media::matrix::bt2020, bt2020_weights, media::chroma_siting::top_left},
             })) {
            const auto pass =
                media::vk::detail::picture_pass::make(device(), media::frame_format::p010, matrix, siting);
            ASSERT_TRUE(pass) << pass.error();
            for (const auto format : {
                     gpu::vk::format::a2b10g10r10_unorm_pack32,
                     gpu::vk::format::a2r10g10b10_unorm_pack32,
                     gpu::vk::format::r16g16b16a16_unorm,
                 }) {
                SCOPED_TRACE(std::format("matrix {}, siting {}, VkFormat {}", std::to_underlying(matrix),
                                         std::to_underlying(siting), std::to_underlying(format)));
                const auto sixteen = format == gpu::vk::format::r16g16b16a16_unorm;
                auto pixels = std::vector<std::byte>{};
                for (auto down = 0U; down < extent.height; down++) {
                    for (auto across = 0U; across < extent.width; across++) {
                        const auto [red, green, blue] = rgb_of(across, down);
                        if (sixteen) {
                            for (const auto sample :
                                 {widened(red), widened(green), widened(blue), widened(1023)}) {
                                pixels.append_range(std::array{
                                    static_cast<std::byte>(sample & 0xffU),
                                    static_cast<std::byte>(sample >> 8U),
                                });
                            }
                            continue;
                        }

                        const auto low = format == gpu::vk::format::a2b10g10r10_unorm_pack32 ? red : blue;
                        const auto high = format == gpu::vk::format::a2b10g10r10_unorm_pack32 ? blue : red;
                        const auto word = (3U << 30) | (high << 20) | (green << 10) | low;
                        for (auto shift = 0U; shift < 32; shift += 8) {
                            pixels.push_back(static_cast<std::byte>((word >> shift) & 0xffU));
                        }
                    }
                }

                const auto expected =
                    wide_reference(coded, weighting, siting,
                                   [&](std::uint32_t across, std::uint32_t down) -> std::array<double, 3> {
                                       const auto [red, green, blue] = rgb_of(across, down);
                                       if (sixteen) {
                                           return {
                                               widened(red) / 65535.0,
                                               widened(green) / 65535.0,
                                               widened(blue) / 65535.0,
                                           };
                                       }
                                       return {red / 1023.0, green / 1023.0, blue / 1023.0};
                                   });

                convert(*pass, format, pixels, expected,
                        std::format("{}_{}_{}", std::to_underlying(matrix), std::to_underlying(siting),
                                    std::to_underlying(format)));
            }

            for (const auto format : {
                     gpu::vk::format::r16g16b16a16_sfloat,
                     gpu::vk::format::r32g32b32a32_sfloat,
                     gpu::vk::format::b10g11r11_ufloat_pack32,
                     gpu::vk::format::e5b9g9r9_ufloat_pack32,
                 }) {
                const auto packed = format == gpu::vk::format::b10g11r11_ufloat_pack32 ||
                                    format == gpu::vk::format::e5b9g9r9_ufloat_pack32;
                for (const auto outside : {false, true}) {
                    SCOPED_TRACE(std::format("matrix {}, siting {}, VkFormat {}, values {} 0..1",
                                             std::to_underlying(matrix), std::to_underlying(siting),
                                             std::to_underlying(format), outside ? "outside" : "inside"));
                    const auto unit = packed ? 32.0 : 1024.0;
                    const auto steps_of = [&](std::uint32_t code) -> std::int32_t {
                        if (packed) {
                            return static_cast<std::int32_t>(outside ? code * 48 / 1023
                                                                     : ((code * 32) + 511) / 1023);
                        }
                        return outside ? (2 * static_cast<std::int32_t>(code)) - 700
                                       : static_cast<std::int32_t>(code);
                    };

                    auto pixels = std::vector<std::byte>{};
                    const auto put = [&](std::uint32_t value, std::uint32_t bytes) -> void {
                        for (auto shift = 0U; shift < bytes * 8; shift += 8) {
                            pixels.push_back(static_cast<std::byte>((value >> shift) & 0xffU));
                        }
                    };
                    for (auto down = 0U; down < extent.height; down++) {
                        for (auto across = 0U; across < extent.width; across++) {
                            const auto codes = rgb_of(across, down);
                            const auto steps =
                                std::array{steps_of(codes[0]), steps_of(codes[1]), steps_of(codes[2])};
                            const auto magnitudes =
                                steps | std::views::transform([](std::int32_t step) -> std::uint32_t {
                                    return static_cast<std::uint32_t>(std::abs(step));
                                }) |
                                std::ranges::to<std::vector>();
                            switch (format) {
                            case gpu::vk::format::r16g16b16a16_sfloat:
                                for (auto channel = 0uz; channel < 3; channel++) {
                                    put((steps[channel] < 0 ? 0x8000U : 0U) |
                                            small_float(magnitudes[channel], 10, 10),
                                        2);
                                }
                                put(small_float(1024, 10, 10), 2);
                                break;
                            case gpu::vk::format::r32g32b32a32_sfloat:
                                for (const auto step : steps) {
                                    put(std::bit_cast<std::uint32_t>(static_cast<float>(step / unit)), 4);
                                }
                                put(std::bit_cast<std::uint32_t>(1.0f), 4);
                                break;
                            case gpu::vk::format::b10g11r11_ufloat_pack32:
                                put(small_float(magnitudes[0], 5, 6) |
                                        (small_float(magnitudes[1], 5, 6) << 11) |
                                        (small_float(magnitudes[2], 5, 5) << 22),
                                    4);
                                break;
                            default:
                                put((magnitudes[0] * 8) | ((magnitudes[1] * 8) << 9) |
                                        ((magnitudes[2] * 8) << 18) | (16U << 27),
                                    4);
                                break;
                            }
                        }
                    }

                    const auto expected = wide_reference(
                        coded, weighting, siting,
                        [&](std::uint32_t across, std::uint32_t down) -> std::array<double, 3> {
                            const auto codes = rgb_of(across, down);
                            return {
                                std::clamp(steps_of(codes[0]) / unit, 0.0, 1.0),
                                std::clamp(steps_of(codes[1]) / unit, 0.0, 1.0),
                                std::clamp(steps_of(codes[2]) / unit, 0.0, 1.0),
                            };
                        });
                    convert(*pass, format, pixels, expected,
                            std::format("{}_{}_{}_{}", std::to_underlying(matrix), std::to_underlying(siting),
                                        std::to_underlying(format), outside ? "outside" : "inside"));
                }
            }
        }

        const auto clip = read_clip("h265_10bit.mp4");
        const auto frames = decoded_frames(device(), clip.video, clip.packets);
        ASSERT_EQ(frames.size(), clip.packets.size());
        const auto size = VkExtent2D{.width = clip.video.frames.width, .height = clip.video.frames.height};
        const auto padded = VkExtent2D{.width = size.width + 16, .height = size.height + 16};
        const auto copied = media::vk::detail::encode_input(device(), profiles.list,
                                                            media::frame_format::p010, padded, "copied");
        ASSERT_TRUE(copied) << copied.error();
        const auto pass = media::vk::detail::picture_pass::make(
            device(), media::frame_format::p010, media::matrix::bt2020, media::chroma_siting::left);
        ASSERT_TRUE(pass) << pass.error();
        for (auto i = 0uz; i < frames.size(); i++) {
            SCOPED_TRACE(std::format("frame {}", i));
            const auto& frame = frames[i];
            ASSERT_EQ(frame.info().format, media::frame_format::p010);
            auto expected = media::vk::read(device(), frame);
            ASSERT_TRUE(expected) << expected.error();

            auto commands = device().queue().record("copy");
            commands.take(frame.image());
            ASSERT_TRUE(pass->copy(commands, frame.image(), size, *copied));
            ASSERT_TRUE(device().queue().submit(std::move(commands), {frame.ticket()}));

            auto words = std::vector<std::uint16_t>{};
            read_planes(copied->image, padded, words);
            EXPECT_TRUE(std::ranges::equal(std::as_bytes(std::span{words}),
                                           edge_repeated(expected->bytes(), size, padded, 2)))
                << "both planes word for word, the low bits included, and the frame's edge past them";
        }
    }

    TEST_F(
        media_encode,
        ten_bit_pictures_of_both_codecs_come_back_from_matroska_and_mp4_with_their_colour_within_the_bound) {
        const auto& av1_options = deep_stream;
        auto h265_options = deep_stream;
        h265_options.color.transfer = media::transfer::hlg;
        h265_options.matrix.reset();
        h265_options.siting = media::chroma_siting::top_left;
        const auto av1 = encodes() && device().has_extension(VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME);
        const auto hevc = round_trips(device(), h265_options, media::h265{.key_interval = 8});
        if (!av1 && !hevc) {
            GTEST_SKIP() << "the device doesn't encode and decode AV1 or H.265";
        }

        constexpr auto extent = VkExtent2D{.width = 384, .height = 128};
        constexpr auto frames = 24U;
        const auto forced = std::to_array({13U});
        auto source = gpu::vk::image::make(
            device(), {
                          .format = gpu::vk::format::r16g16b16a16_unorm,
                          .extent = {.width = extent.width, .height = extent.height},
                          .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                          .name = "deep moving",
                      });
        ASSERT_TRUE(source) << source.error();
        auto records = std::array<std::vector<std::byte>, 4>{};
        const auto write_all = [&](auto created, std::vector<std::byte>& record) -> void {
            ASSERT_TRUE(created) << created.error();
            record = created->stream().config;
            for (auto time = 0U; time < frames; time++) {
                auto drawing = device().queue().record("draw");
                drawing.upload(*source, deep_pixels(extent, time));
                ASSERT_TRUE(device().queue().submit(std::move(drawing)));
                const auto written = created->write(*source, {.key = std::ranges::contains(forced, time)});
                ASSERT_TRUE(written) << "frame " << time << ": " << written.error();
            }
            const auto closed = created->close();
            ASSERT_TRUE(closed) << closed.error();
        };
        const auto read_back = [&](const std::filesystem::path& file, const std::vector<std::byte>& record,
                                   media::transfer transfer, media::chroma_siting siting,
                                   const bound& least) -> void {
            SCOPED_TRACE(file.filename().string());
            const auto [stream, packets] = read_clip(file.string());
            EXPECT_EQ(stream.config, record) << "the record as the encoder made it";
            EXPECT_EQ(stream.frames.width, extent.width);
            EXPECT_EQ(stream.frames.height, extent.height);
            EXPECT_EQ(stream.frames.format, media::frame_format::p010);
            EXPECT_EQ(stream.frames.color,
                      (media::color_space{.primaries = media::primaries::bt2020, .transfer = transfer}));
            EXPECT_EQ(stream.frames.matrix, media::matrix::bt2020);
            EXPECT_EQ(stream.frames.range, media::range::limited);
            ASSERT_EQ(packets.size(), frames);
            for (auto i = 0uz; i < packets.size(); i++) {
                EXPECT_EQ(packets[i].key, i == 0 || i == 8 || i == 13 || i == 21) << "packet " << i;
            }

            auto video = media::vk::video::open(device(), file);
            ASSERT_TRUE(video) << video.error();
            auto worst = std::array{99.0, 99.0, 99.0};
            auto shown = 0U;
            while (true) {
                const auto next = video->next();
                ASSERT_TRUE(next) << next.error();
                if (!*next) {
                    break;
                }

                ASSERT_LT(shown, frames);
                EXPECT_EQ((*next)->info().format, media::frame_format::p010);
                EXPECT_EQ((*next)->info().siting, siting);
                const auto planes = media::vk::read(device(), **next);
                ASSERT_TRUE(planes) << planes.error();
                const auto measured = psnr_of(
                    *planes,
                    wide_reference(extent, bt2020_weights, siting,
                                   [&](std::uint32_t across, std::uint32_t down) -> std::array<double, 3> {
                                       const auto [red, green, blue] =
                                           deep_moving(across, down, shown, extent);
                                       return {red / 65535.0, green / 65535.0, blue / 65535.0};
                                   }),
                    extent);
                for (auto plane = 0uz; plane < 3; plane++) {
                    worst[plane] = std::min(worst[plane], measured[plane]);
                }
                shown++;
            }

            EXPECT_EQ(shown, frames);
            RecordProperty(std::format("psnr_10_bit_{}", file.filename().string()),
                           std::format("{:.2f} {:.2f} {:.2f}", worst[0], worst[1], worst[2]));
            EXPECT_GE(worst[0], least.luma);
            EXPECT_GE(worst[1], least.blue);
            EXPECT_GE(worst[2], least.red);
        };

        const auto files = std::to_array({
            scratch() / "av1_10_bit.mkv",
            scratch() / "av1_10_bit.mp4",
            scratch() / "h265_10_bit.mkv",
            scratch() / "h265_10_bit.mp4",
        });
        using av1_mp4 =
            media::vk::basic_video_writer<media::basic_muxer<media::mp4>, media::vk::video_encoder>;
        using h265_matroska =
            media::vk::basic_video_writer<media::basic_muxer<media::matroska>, h265_encoder>;
        using h265_mp4 = media::vk::basic_video_writer<media::basic_muxer<media::mp4>, h265_encoder>;
        if (av1) {
            write_all(media::vk::video_writer::create(device(), files[0], av1_options, {.key_interval = 8}),
                      records[0]);
            write_all(av1_mp4::create(device(), files[1], av1_options, {.key_interval = 8}), records[1]);
            EXPECT_EQ(read_clip(files[0].string()).video.codec, "av1");
            read_back(files[0], records[0], media::transfer::pq, media::chroma_siting::left, deep_av1_bound);
            read_back(files[1], records[1], media::transfer::pq, media::chroma_siting::left, deep_av1_bound);
        }
        if (hevc) {
            write_all(h265_matroska::create(device(), files[2], h265_options, {.key_interval = 8}),
                      records[2]);
            write_all(h265_mp4::create(device(), files[3], h265_options, {.key_interval = 8}), records[3]);
            EXPECT_EQ(read_clip(files[2].string()).video.codec, "h265");
            read_back(files[2], records[2], media::transfer::hlg, media::chroma_siting::top_left,
                      deep_h265_bound);
            read_back(files[3], records[3], media::transfer::hlg, media::chroma_siting::top_left,
                      deep_h265_bound);
        }
    }

    TEST_F(media_encode, ten_bit_pictures_write_the_same_file_through_the_gpu_and_through_the_cpu) {
        constexpr auto extent = VkExtent2D{.width = 384, .height = 128};
        constexpr auto frames = 12U;
        constexpr auto forced = 5U;
        const auto& options = deep_stream;
        const auto av1 = encodes() && device().has_extension(VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME);
#if defined(__APPLE__)
        const auto hevc = round_trips(device(), options, media::h265{.key_interval = 8});
#else
        const auto hevc = av1 && codes_h265(device());
#endif
        if (!av1 && !hevc) {
            GTEST_SKIP() << "the device doesn't encode and decode AV1 or H.265";
        }

        auto source = gpu::vk::image::make(
            device(), {
                          .format = gpu::vk::format::r16g16b16a16_unorm,
                          .extent = {.width = extent.width, .height = extent.height},
                          .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                          .name = "deep moving",
                      });
        ASSERT_TRUE(source) << source.error();
        auto pixels = media::image::make({
            .width = extent.width,
            .height = extent.height,
            .format = media::pixel_format::rgba16,
            .color = options.color,
        });
        ASSERT_TRUE(pixels) << pixels.error();

        const auto write_pixels = [&](auto created, bool on_cpu) -> void {
            ASSERT_TRUE(created) << created.error();
            for (auto time = 0U; time < frames; time++) {
                const auto given = media::vk::encode_options{.key = time == forced};
                auto written = std::expected<void, rei::error>{};
                if (on_cpu) {
                    std::ranges::copy(deep_pixels(extent, time), pixels->bytes().begin());
                    written = created->write(*pixels, given);
                } else {
                    auto drawing = device().queue().record("draw");
                    drawing.upload(*source, deep_pixels(extent, time));
                    ASSERT_TRUE(device().queue().submit(std::move(drawing)));
                    written = created->write(*source, given);
                }
                ASSERT_TRUE(written) << "frame " << time << ": " << written.error();
            }
            const auto closed = created->close();
            ASSERT_TRUE(closed) << closed.error();
        };
        const auto decoded_from = [&](const std::filesystem::path& file) -> std::vector<media::vk::frame> {
            const auto read = read_clip(file.string());
            auto decoded = decoded_frames(device(), read.video, read.packets);
            EXPECT_EQ(decoded.size(), frames);
            EXPECT_TRUE(decoded.empty() || decoded.front().info().format == media::frame_format::p010);
            return decoded;
        };
        const auto write_frames = [&](auto created, std::span<const media::vk::frame> decoded,
                                      bool on_cpu) -> void {
            ASSERT_TRUE(created) << created.error();
            for (auto i = 0uz; i < decoded.size(); i++) {
                const auto given = media::vk::encode_options{.key = i == forced};
                auto written = std::expected<void, rei::error>{};
                if (on_cpu) {
                    const auto planes = media::vk::read(device(), decoded[i]);
                    ASSERT_TRUE(planes) << planes.error();
                    written = created->write(*planes, given);
                } else {
                    written = created->write(decoded[i], given);
                }
                ASSERT_TRUE(written) << "frame " << i << ": " << written.error();
            }
            const auto closed = created->close();
            ASSERT_TRUE(closed) << closed.error();
        };

        const auto av1_gpu = scratch() / "av1_gpu_deep_pixels.mkv";
        if (av1) {
            const auto av1_cpu = scratch() / "av1_cpu_deep_pixels.mkv";
            write_pixels(media::vk::video_writer::create(device(), av1_gpu, options, {.key_interval = 8}),
                         false);
            write_pixels(media::vk::video_writer::create(device(), av1_cpu, options, {.key_interval = 8}),
                         true);
            expect_same_files(av1_gpu, av1_cpu, frames, forced);

            const auto decoded = decoded_from(av1_gpu);
            const auto frames_av1_gpu = scratch() / "av1_gpu_deep_planes.mkv";
            const auto frames_av1_cpu = scratch() / "av1_cpu_deep_planes.mkv";
            write_frames(
                media::vk::video_writer::create(device(), frames_av1_gpu, options, {.key_interval = 8}),
                decoded, false);
            write_frames(
                media::vk::video_writer::create(device(), frames_av1_cpu, options, {.key_interval = 8}),
                decoded, true);
            expect_same_files(frames_av1_gpu, frames_av1_cpu, frames, forced);
        }
        if (hevc) {
            using h265_writer =
                media::vk::basic_video_writer<media::basic_muxer<media::matroska>, h265_encoder>;
            const auto h265_gpu = scratch() / "h265_gpu_deep_pixels.mkv";
            const auto h265_cpu = scratch() / "h265_cpu_deep_pixels.mkv";
            write_pixels(h265_writer::create(device(), h265_gpu, options, {.key_interval = 8}), false);
            write_pixels(h265_writer::create(device(), h265_cpu, options, {.key_interval = 8}), true);
            expect_same_files(h265_gpu, h265_cpu, frames, forced);

#if defined(__APPLE__)
            const auto decoded = decoded_from(h265_gpu);
#else
            const auto decoded = decoded_from(av1_gpu);
#endif
            const auto frames_h265_gpu = scratch() / "h265_gpu_deep_planes.mkv";
            const auto frames_h265_cpu = scratch() / "h265_cpu_deep_planes.mkv";
            write_frames(h265_writer::create(device(), frames_h265_gpu, options, {.key_interval = 8}),
                         decoded, false);
            write_frames(h265_writer::create(device(), frames_h265_cpu, options, {.key_interval = 8}),
                         decoded, true);
            expect_same_files(frames_h265_gpu, frames_h265_cpu, frames, forced);
        }
    }

    TEST_F(media_encode,
           what_a_10_bit_encoder_refuses_it_refuses_by_name_and_a_refused_picture_takes_no_time) {
        constexpr auto extent = VkExtent2D{.width = 320, .height = 128};
        if (media::vk::basic_video_encoder<media::h264>::supports(
                device(), {.width = extent.width,
                           .height = extent.height,
                           .rate = {.numerator = 30, .denominator = 1}})) {
            EXPECT_TRUE(has_error(media::vk::basic_video_encoder<media::h264>::make(device(), deep_stream),
                                  media::error_code::not_supported,
                                  "rei encodes h264 from nv12 frames, and p010 frames were asked"));
        }
        if (!encodes()) {
            GTEST_SKIP() << "the device has no video encode queue for AV1";
        }

        auto options = deep_stream;
        options.width = extent.width;
        options.matrix.reset();
        auto twelve = options;
        twelve.format = media::frame_format::p012;
        auto display = options;
        display.color.primaries = media::primaries::display_p3;
        auto encoded_srgb = options;
        encoded_srgb.color.transfer = media::transfer::srgb;
        auto bt601 = options;
        bt601.matrix = media::matrix::bt601;
        auto narrow = options;
        narrow.format = media::frame_format::nv12;
        const auto refused = std::to_array<std::pair<media::vk::video_encoder_options, std::string_view>>({
            {twelve, "rei encodes av1 from nv12 or p010 frames, and p012 frames were asked"},
            {
                display,
                "rei writes the primaries BT.709 (1) or BT.2020 (9), and 12 in H.273's numbers was asked",
            },
            {encoded_srgb, "rei writes the transfer BT.709 (1), PQ (16) or HLG (18), and 13 in H.273's"},
            {bt601, "rei writes the matrix BT.709 (1) or BT.2020 non-constant (9), and 6 in H.273's"},
            {
                narrow,
                "rei writes 8-bit nv12 frames as BT.709 (1) in primaries, transfer and matrix, and the "
                "options "
                "give primaries 9, transfer 16 and matrix 9: BT.2020, PQ and HLG take 10-bit p010 frames",
            },
        });
        for (const auto& [asked, mentioned] : refused) {
            SCOPED_TRACE(mentioned);
            EXPECT_TRUE(has_error(media::vk::video_encoder::supports(device(), asked),
                                  media::error_code::not_supported, mentioned));
            EXPECT_TRUE(has_error(media::vk::video_encoder::make(device(), asked),
                                  media::error_code::not_supported, mentioned));
        }

        auto encoder = media::vk::video_encoder::make(device(), options);
        ASSERT_TRUE(encoder) << encoder.error();
        EXPECT_EQ(encoder->stream().frames.matrix, media::matrix::bt2020)
            << "a matrix not given follows BT.2020's primaries";
        auto mixed = options;
        mixed.matrix = media::matrix::bt709;
        const auto given = media::vk::video_encoder::make(device(), mixed);
        ASSERT_TRUE(given) << given.error();
        EXPECT_EQ(given->stream().frames.matrix, media::matrix::bt709)
            << "a matrix given is written, a mix too";
        const auto narrow_image = gpu::vk::image::make(
            device(), {
                          .format = gpu::vk::format::r8g8b8a8_unorm,
                          .extent = {.width = extent.width, .height = extent.height},
                          .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                          .name = "narrow",
                      });
        ASSERT_TRUE(narrow_image) << narrow_image.error();
        const auto image_of = [&](media::pixel_format format, media::color_space color) -> media::image {
            auto made = media::image::make(
                {.width = extent.width, .height = extent.height, .format = format, .color = color});
            EXPECT_TRUE(made) << made.error();
            return *std::move(made);
        };
        const auto frame_of = [&](media::frame_info info) -> media::frame {
            info.width = extent.width;
            info.height = extent.height;
            auto made = media::frame::make(info);
            EXPECT_TRUE(made) << made.error();
            return *std::move(made);
        };
        const auto untagged = media::color_space{
            .primaries = media::primaries::unspecified,
            .transfer = media::transfer::unspecified,
        };

        auto written = std::vector<media::packet>{};
        const auto take = [&](const media::frame& planes) -> void {
            auto made = encoder->encode(planes);
            ASSERT_TRUE(made) << made.error();
            written.append_range(*std::move(made));
        };
        take(frame_of(
            {.format = media::frame_format::p010, .color = options.color, .matrix = media::matrix::bt2020}));
        EXPECT_TRUE(
            has_error(encoder->encode(*narrow_image), media::error_code::invalid_argument,
                      "the picture is in VkFormat 37, and an encoder of 10-bit frames takes a2b10g10r10 or "
                      "a2r10g10b10 unorm, r16g16b16a16 unorm or sfloat, r32g32b32a32 sfloat, or b10g11r11 or "
                      "e5b9g9r9 ufloat pictures"));
        EXPECT_TRUE(has_error(encoder->encode(image_of(media::pixel_format::rgba8, options.color)),
                              media::error_code::invalid_argument,
                              "the image is in pixel format 3, and the encoder takes rgba16 images"));
        EXPECT_TRUE(has_error(encoder->encode(image_of(media::pixel_format::bgra8, options.color)),
                              media::error_code::invalid_argument,
                              "the image is in pixel format 4, and the encoder takes rgba16 images:"));
        EXPECT_TRUE(has_error(encoder->encode(image_of(media::pixel_format::rgba16, media::srgb)),
                              media::error_code::invalid_argument,
                              "the image's colour is primaries 1 and transfer 13 in H.273's numbers, and the "
                              "encoder takes images of primaries 9 and transfer 16"));
        EXPECT_TRUE(
            has_error(encoder->encode(frame_of({.color = options.color, .matrix = media::matrix::bt2020})),
                      media::error_code::invalid_argument,
                      "the frame has 8 bits a sample, and the encoder takes 10-bit p010 frames"));
        EXPECT_TRUE(
            has_error(encoder->encode(frame_of({
                          .format = media::frame_format::p010,
                          .color = untagged,
                          .matrix = media::matrix::bt709,
                      })),
                      media::error_code::invalid_argument,
                      "the frame is tagged matrix 1, primaries 2 and transfer 2 in H.273's numbers and "
                      "limited range, and the encoder's stream is matrix 9, primaries 9 and transfer 16"));
        EXPECT_TRUE(
            has_error(encoder->encode(frame_of({
                          .format = media::frame_format::p010,
                          .color = {.primaries = media::primaries::bt2020, .transfer = media::transfer::hlg},
                          .matrix = media::matrix::bt2020,
                      })),
                      media::error_code::invalid_argument, "primaries 9 and transfer 18"));
        EXPECT_TRUE(has_error(encoder->encode(frame_of({
                                  .format = media::frame_format::p010,
                                  .color = options.color,
                                  .matrix = media::matrix::bt2020,
                                  .range = media::range::full,
                              })),
                              media::error_code::invalid_argument, "and full range"));
        take(frame_of(
            {.format = media::frame_format::p010, .color = untagged, .matrix = media::matrix::unspecified}));
        auto rest = encoder->flush();
        ASSERT_TRUE(rest) << rest.error();
        written.append_range(*std::move(rest));

        ASSERT_EQ(written.size(), 2U) << "an untagged 10-bit frame is taken, the refused pictures aren't";
        EXPECT_EQ(written[0].time, 0);
        EXPECT_EQ(written[1].time, 1) << "a refused picture takes no time of the stream";
    }

    TEST_F(media_encode, a_stream_is_the_same_bytes_whatever_number_of_pictures_the_encoder_keeps_in_flight) {
        constexpr auto extent = VkExtent2D{.width = 320, .height = 128};
        const auto h264 = media::h264{.key_interval = 8, .b_frames = 2};
        const auto av1 = encodes();
        const auto avc = media::vk::basic_video_encoder<media::h264>::supports(
                             device(),
                             {.width = extent.width,
                              .height = extent.height,
                              .rate = {.numerator = 30, .denominator = 1},
                              .in_flight = 3},
                             h264)
                             .has_value();
        if (!av1 && !avc) {
            GTEST_SKIP() << "the device encodes neither AV1 nor H.264";
        }

        constexpr auto frames = 20U;
        const auto forced = std::to_array({5U, 11U});
        const auto stream_at =
            [&]<typename CodecType>(std::uint32_t in_flight,
                                    const CodecType& settings) -> std::vector<media::packet> {
            auto encoder = media::vk::basic_video_encoder<CodecType>::make(
                device(),
                {
                    .width = extent.width,
                    .height = extent.height,
                    .rate = {.numerator = 30, .denominator = 1},
                    .in_flight = in_flight,
                },
                settings);
            EXPECT_TRUE(encoder) << encoder.error();
            if (!encoder) {
                return {};
            }
            return encoded(device(), *encoder, extent, frames, forced);
        };
        const auto expect_same = [&](std::span<const media::packet> got, std::span<const media::packet> four,
                                     std::uint32_t in_flight) -> void {
            ASSERT_EQ(got.size(), frames) << in_flight << " in flight";
            ASSERT_EQ(four.size(), frames);
            for (auto i = 0uz; i < frames; i++) {
                EXPECT_EQ(got[i].data, four[i].data) << in_flight << " in flight, packet " << i;
                EXPECT_EQ(got[i].time, four[i].time) << in_flight << " in flight, packet " << i;
                EXPECT_EQ(got[i].decode_time, four[i].decode_time) << in_flight << " in flight, packet " << i;
                EXPECT_EQ(got[i].key, four[i].key) << in_flight << " in flight, packet " << i;
            }
        };

        if (av1) {
            const auto settings = media::av1{.key_interval = 8};
            const auto av1_four = stream_at(4U, settings);
            for (const auto in_flight : {1U, 2U, 8U, 16U}) {
                expect_same(stream_at(in_flight, settings), av1_four, in_flight);
            }
        }
        if (avc) {
            const auto h264_four = stream_at(4U, h264);
            for (const auto in_flight : {3U, 6U}) {
                expect_same(stream_at(in_flight, h264), h264_four, in_flight);
            }
        }
    }
    TEST_F(media_encode,
           both_records_ride_in_every_key_packet_and_the_record_and_leave_every_picture_as_it_was) {
        auto with = deep_stream;
        with.mastering = p3_display;
        with.light_level = thousand_nits;
        const auto av1 = encodes() && device().has_extension(VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME);
        const auto hevc = round_trips(device(), with, media::h265{.key_interval = 8});
        if (!av1 && !hevc) {
            GTEST_SKIP() << "the device doesn't encode and decode AV1 or H.265";
        }

        const auto extent = VkExtent2D{.width = deep_stream.width, .height = deep_stream.height};
        constexpr auto frames = 24U;
        auto source = gpu::vk::image::make(
            device(), {
                          .format = gpu::vk::format::r16g16b16a16_unorm,
                          .extent = {.width = extent.width, .height = extent.height},
                          .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                          .name = "deep moving",
                      });
        ASSERT_TRUE(source) << source.error();
        const auto draw_deep = [&](std::uint32_t time) -> void {
            auto drawing = device().queue().record("draw");
            drawing.upload(*source, deep_pixels(extent, time));
            EXPECT_TRUE(device().queue().submit(std::move(drawing)));
        };

        const auto with_units = [&](std::string_view codec, std::span<const std::byte> plain,
                                    std::span<const std::byte> record) -> std::vector<std::byte> {
            auto bytes = plain | std::ranges::to<std::vector>();
            if (codec == "av1") {
                const auto header = static_cast<std::ptrdiff_t>(record.size() - 4);
                bytes.insert_range(bytes.begin() + header, joined({light_level_obu, mastering_obu}).data);
                return bytes;
            }

            auto offset = 0uz;
            while ((std::to_integer<std::uint32_t>(bytes[offset + 4]) >> 1U) >= 32) {
                offset += 4 + media::detail::big_endian<std::uint32_t>(bytes, offset);
            }
            bytes.insert_range(bytes.begin() + static_cast<std::ptrdiff_t>(offset),
                               joined({bytes_from({0, 0, 0, 36}), records_sei}).data);
            return bytes;
        };
        const auto with_record = [&](std::string_view codec,
                                     std::vector<std::byte> plain) -> std::vector<std::byte> {
            if (codec == "av1") {
                return joined({plain, light_level_obu, mastering_obu}).data;
            }

            plain[22] = static_cast<std::byte>(std::to_integer<std::uint32_t>(plain[22]) + 1);
            return joined({plain, bytes_from({0x27, 0x00, 0x01, 0x00, 0x24}), records_sei}).data;
        };

        const auto compare = [&]<typename CodecType>() -> void {
            SCOPED_TRACE(CodecType::name());
            auto plain =
                media::vk::basic_video_encoder<CodecType>::make(device(), deep_stream, {.key_interval = 8});
            auto recorded =
                media::vk::basic_video_encoder<CodecType>::make(device(), with, {.key_interval = 8});
            ASSERT_TRUE(plain && recorded);
            auto plain_packets = std::vector<media::packet>{};
            auto recorded_packets = std::vector<media::packet>{};
            for (auto time = 0U; time < frames; time++) {
                draw_deep(time);
                auto made = plain->encode(*source);
                auto also = recorded->encode(*source);
                ASSERT_TRUE(made && also);
                plain_packets.append_range(*std::move(made));
                recorded_packets.append_range(*std::move(also));
            }
            auto rest = plain->flush();
            auto also_rest = recorded->flush();
            ASSERT_TRUE(rest && also_rest);
            plain_packets.append_range(*std::move(rest));
            recorded_packets.append_range(*std::move(also_rest));

            const auto& stream = recorded->stream();
            EXPECT_EQ(stream.mastering, p3_display);
            EXPECT_EQ(stream.light_level, thousand_nits);
            EXPECT_FALSE(plain->stream().mastering || plain->stream().light_level);
            EXPECT_EQ(stream.config, with_record(CodecType::name(), plain->stream().config));
            ASSERT_EQ(recorded_packets.size(), frames);
            ASSERT_EQ(plain_packets.size(), frames);
            auto keys = 0U;
            for (auto i = 0uz; i < frames; i++) {
                const auto& given = recorded_packets[i];
                const auto& bare = plain_packets[i];
                EXPECT_EQ(std::tuple(given.time, given.decode_time, given.duration, given.key),
                          std::tuple(bare.time, bare.decode_time, bare.duration, bare.key))
                    << "packet " << i;
                EXPECT_EQ(given.data, bare.key
                                          ? with_units(CodecType::name(), bare.data, plain->stream().config)
                                          : bare.data)
                    << "packet " << i << ": the units in every key packet and nowhere else";
                keys += bare.key ? 1 : 0;
            }
            EXPECT_EQ(keys, 3U);

            const auto expected = decoded_frames(device(), plain->stream(), plain_packets);
            const auto got = decoded_frames(device(), stream, recorded_packets);
            ASSERT_EQ(got.size(), expected.size());
            ASSERT_EQ(got.size(), frames);
            for (auto i = 0uz; i < got.size(); i++) {
                auto planes = media::vk::read(device(), got[i]);
                auto wanted = media::vk::read(device(), expected[i]);
                ASSERT_TRUE(planes && wanted);
                EXPECT_TRUE(std::ranges::equal(planes->bytes(), wanted->bytes())) << "frame " << i;
            }
        };
        if (av1) {
            compare.operator()<media::av1>();
        }
        if (hevc) {
            compare.operator()<media::h265>();

            using h265_mp4 = media::vk::basic_video_writer<media::basic_muxer<media::mp4>, h265_encoder>;
            const auto file = scratch() / "records.mp4";
            auto writer = h265_mp4::create(device(), file, with, {.key_interval = 8});
            ASSERT_TRUE(writer) << writer.error();
            for (auto time = 0U; time < frames; time++) {
                draw_deep(time);
                ASSERT_TRUE(writer->write(*source));
            }
            ASSERT_TRUE(writer->close());
            const auto read = read_clip(file.string());
            EXPECT_EQ(read.video.mastering, p3_display);
            EXPECT_EQ(read.video.light_level, thousand_nits);
            EXPECT_EQ(read.video.config, writer->stream().config);
            EXPECT_EQ(read.packets.size(), frames);
        }

        auto hybrid = with;
        hybrid.color.transfer = media::transfer::hlg;
        EXPECT_TRUE(
            has_error(media::vk::video_encoder::supports(device(), hybrid), media::error_code::not_supported,
                      "rei writes a mastering display and a content light level for the PQ transfer (16) "
                      "only, and the stream's transfer is 18"));
        EXPECT_TRUE(has_error(h265_encoder::make(device(), hybrid), media::error_code::not_supported,
                              "and the stream's transfer is 18"));
        auto standard = media::vk::video_encoder_options{
            .width = 320,
            .height = 128,
            .rate = {.numerator = 30, .denominator = 1},
        };
        standard.light_level = thousand_nits;
        EXPECT_TRUE(has_error(media::vk::video_encoder::make(device(), standard),
                              media::error_code::not_supported, "and the stream's transfer is 1"));
        EXPECT_TRUE(has_error(media::vk::basic_video_encoder<media::h264>::make(device(), standard),
                              media::error_code::not_supported,
                              "rei writes no mastering display or content light level into h264"));
        auto outside = with;
        outside.mastering->white.x = 0.8;
        EXPECT_TRUE(has_error(media::vk::video_encoder::supports(device(), outside),
                              media::error_code::invalid_argument, "the mastering display's white x is 0.8"));
    }
} // namespace rei::media::tests
